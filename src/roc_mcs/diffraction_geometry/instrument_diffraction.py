"""Single-crystal Bragg orientation for the existing ROC-MCS instrument axes.

This module joins the reciprocal-cell/cut-frame mathematics to the already
established mechanical sequence: inner horizontal psi rotation, outer LAB-Z
omega rotation, and an independent transverse translation.  It never mutates
an InstrumentGeometry instance and never commands hardware.

Mounting convention (explicit, right-handed): the crystallographic plate frame
(u, v, n) maps to the specimen body's local axes (Y, Z, X), respectively.
Thus plate width is specimen_y_mm, plate height is specimen_z_mm, and plate
thickness is specimen_x_mm.  The sample's existing tabletop yaw remains fixed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
import math

import numpy as np

from .instrument_kinematics import InstrumentGeometry, nominal_points, state
from .kinematics import (
    GeometryResult,
    MotorAxis,
    MotorSolution,
    SampleOrientation,
    SurfacePathResult,
    apply_motor_angles,
    assess_surface_path,
    build_cell_geometry,
    build_sample_orientation,
    calculate_geometry,
    solve_motor_angles,
)
from .plane_intersections import plane_box_intersection
from .sample_alignment import SampleCenteringResult, auto_center_transverse_offset

_EPS = 1.0e-12
_ANGULAR_TOLERANCE_DEG = 0.01

# Columns are plate +u, +v and +n expressed in the mechanical specimen frame.
# +u -> local +Y (width), +v -> local +Z (height), +n -> local +X (thickness).
_PLATE_TO_SPECIMEN = np.array(
    ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    dtype=np.float64,
)
_PLATE_TO_SPECIMEN.setflags(write=False)


def _unit(vector: Iterable[float], name: str) -> np.ndarray:
    value = np.asarray(tuple(vector), dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if value.shape != (3,) or not np.isfinite(value).all() or norm <= _EPS:
        raise ValueError(f"{name}: нужен ненулевой конечный 3D-вектор")
    return value / norm


def _cell_from_geometry(geometry: InstrumentGeometry):
    return build_cell_geometry(
        (geometry.diffraction_a_A, geometry.diffraction_b_A, geometry.diffraction_c_A),
        (
            geometry.diffraction_alpha_deg,
            geometry.diffraction_beta_deg,
            geometry.diffraction_gamma_deg,
        ),
    )


def _sample_orientation_from_geometry(
    geometry: InstrumentGeometry,
) -> SampleOrientation:
    return build_sample_orientation(
        _cell_from_geometry(geometry),
        (
            geometry.diffraction_surface_h,
            geometry.diffraction_surface_k,
            geometry.diffraction_surface_l,
        ),
        (
            geometry.diffraction_uvw_u,
            geometry.diffraction_uvw_v,
            geometry.diffraction_uvw_w,
        ),
        geometry.diffraction_in_plane_rotation_deg,
        geometry.diffraction_miscut_angle_deg,
        geometry.diffraction_miscut_azimuth_deg,
    )


def _crystal_to_lab_at_pose(
    geometry: InstrumentGeometry,
    orientation: SampleOrientation,
) -> np.ndarray:
    """Crystal→LAB at the actual geometry's motor pose and fixed sample mount."""
    return state(geometry).sample_rotation @ _PLATE_TO_SPECIMEN @ orientation.U_crystal_to_sample


def _zero_motor_geometry(geometry: InstrumentGeometry) -> InstrumentGeometry:
    from dataclasses import asdict

    zero = InstrumentGeometry(**asdict(geometry))
    zero.omega_deg = 0.0
    zero.psi_deg = 0.0
    return zero


def _motor_axes(geometry: InstrumentGeometry) -> tuple[MotorAxis, MotorAxis]:
    """Return [psi, omega] because the shared motor engine left-multiplies in order.

    This order produces Rz(omega) @ R_uPsi(psi) @ R0, exactly matching
    InstrumentGeometry.state(): R_omega @ R_psi @ table_basis @ specimen_yaw.
    """
    beta = math.radians(float(geometry.psi_bearing_deg))
    psi_axis = (math.cos(beta), math.sin(beta), 0.0)
    return (
        MotorAxis(
            name="psi",
            axis=psi_axis,
            frame="lab",
            minimum_deg=-180.0,
            maximum_deg=180.0,
            current_deg=float(geometry.psi_deg),
        ),
        MotorAxis(
            name="omega",
            axis=(0.0, 0.0, 1.0),
            frame="lab",
            minimum_deg=-180.0,
            maximum_deg=180.0,
            current_deg=float(geometry.omega_deg),
        ),
    )


@dataclass(frozen=True, slots=True)
class InstrumentDiffractionResult:
    """Immutable Bragg/motor/centering recommendation from one input snapshot."""

    geometry: GeometryResult
    motor_solution: MotorSolution
    target_psi_deg: float
    target_omega_deg: float
    delta_psi_deg: float
    delta_omega_deg: float
    target_transverse_offset_mm: float | None
    delta_transverse_offset_mm: float | None
    centering: SampleCenteringResult
    surface_path: SurfacePathResult
    current_orientation_error_deg: float
    mechanical_composition_error_deg: float
    note: str


@dataclass(frozen=True, slots=True)
class ReflectionPlaneSections:
    """Exact (hkl) plane cuts, decimated only for readable rendering."""

    polygons_lab_mm: tuple[np.ndarray, ...]
    normal_lab: np.ndarray
    d_spacing_A: float
    display_stride_planes: int
    display_spacing_A: float
    displayed_plane_count: int
    phase_reference: str = "центральная плоскость проходит через геометрический центр образца"


def calculate_instrument_reflection(
    geometry: InstrumentGeometry,
    *,
    angular_tolerance_deg: float = _ANGULAR_TOLERANCE_DEG,
) -> InstrumentDiffractionResult:
    """Solve selected Bragg-vector orientation on real omega/psi axes.

    Only omega and psi are optimised.  The specimen polar position/yaw,
    tabletop height, beam, and all other coordinates are retained.  Once the
    best angular pose is found, the existing independent s⊥ centring solver is
    called on a copy of that pose; the result is a proposal, not an applied move.
    """
    geometry.validate()
    tolerance = float(angular_tolerance_deg)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Угловой допуск должен быть конечным и неотрицательным")

    cell = _cell_from_geometry(geometry)
    hkl = (geometry.diffraction_h, geometry.diffraction_k, geometry.diffraction_l)
    cut_hkl = (
        geometry.diffraction_surface_h,
        geometry.diffraction_surface_k,
        geometry.diffraction_surface_l,
    )
    uvw = (
        geometry.diffraction_uvw_u,
        geometry.diffraction_uvw_v,
        geometry.diffraction_uvw_w,
    )
    reflection = calculate_geometry(
        cell,
        hkl,
        geometry.diffraction_wavelength_A,
        detector_azimuth_deg=geometry.diffraction_azimuth_deg,
        two_theta_deg=None,
    )
    orientation = build_sample_orientation(
        cell,
        cut_hkl,
        uvw,
        geometry.diffraction_in_plane_rotation_deg,
        geometry.diffraction_miscut_angle_deg,
        geometry.diffraction_miscut_azimuth_deg,
    )

    g_crystal = reflection.g_crystal_Ainv
    q_lab = reflection.q_lab_Ainv
    zero_pose = _zero_motor_geometry(geometry)
    initial_crystal_to_lab = _crystal_to_lab_at_pose(zero_pose, orientation)

    # The motor solver's active order [psi, omega] corresponds exactly to the
    # installation's nested inner-then-outer rotations.  The prismatic slide
    # does not change this rotation matrix and is deliberately not in the fit.
    motors = _motor_axes(geometry)
    current_crystal_to_lab = _crystal_to_lab_at_pose(geometry, orientation)
    current_g_lab = _unit(current_crystal_to_lab @ g_crystal, "G текущего положения")
    target_q_hat = _unit(q_lab, "Q заданной геометрии")
    current_error = math.degrees(
        math.atan2(
            float(np.linalg.norm(np.cross(current_g_lab, target_q_hat))),
            float(np.clip(np.dot(current_g_lab, target_q_hat), -1.0, 1.0)),
        )
    )

    motor_solution = solve_motor_angles(
        initial_crystal_to_lab,
        g_crystal,
        q_lab,
        motors,
        angular_tolerance_deg=tolerance,
    )
    target_psi, target_omega = motor_solution.angles_deg

    from dataclasses import asdict

    target_geometry = InstrumentGeometry(**asdict(geometry))
    target_geometry.psi_deg = float(target_psi)
    target_geometry.omega_deg = float(target_omega)
    # The current cross-slide coordinate is held fixed during orientation fit.
    target_geometry.validate()

    fitted_crystal_to_lab = apply_motor_angles(
        initial_crystal_to_lab,
        motors,
        (float(target_psi), float(target_omega)),
    )
    actual_crystal_to_lab = _crystal_to_lab_at_pose(target_geometry, orientation)
    fitted_g = _unit(fitted_crystal_to_lab @ g_crystal, "G после оптимизации")
    actual_g = _unit(actual_crystal_to_lab @ g_crystal, "G кинематической модели")
    composition_error = math.degrees(
        math.atan2(
            float(np.linalg.norm(np.cross(fitted_g, actual_g))),
            float(np.clip(np.dot(fitted_g, actual_g), -1.0, 1.0)),
        )
    )
    if composition_error > 1.0e-7:
        raise RuntimeError(
            "Порядок моторных преобразований не совпал с InstrumentGeometry.state(): "
            f"ошибка {composition_error:.3e}°"
        )

    # Surface normal sign is not encoded by an unoriented Miller plane.  Select
    # the physical plate face whose outward normal points toward the incident
    # source before checking that the diffracted ray exits on that same side.
    surface_normal_lab = _unit(
        fitted_crystal_to_lab @ orientation.surface_normal_crystal,
        "нормаль среза в LAB",
    )
    if float(np.dot(surface_normal_lab, reflection.incident_lab)) > 0.0:
        surface_normal_lab = -surface_normal_lab
    surface_path = assess_surface_path(
        reflection.incident_lab,
        reflection.exit_lab,
        surface_normal_lab,
        mode="reflection",
    )

    # This is the existing, independently validated optimizer for s⊥.  It is
    # called after omega/psi have been set on a copy and is never allowed to
    # alter specimen_position_radius/azimuth or the user's live geometry.
    centering = auto_center_transverse_offset(target_geometry)
    target_slide = centering.offset_mm if centering.success else None
    current_slide = float(geometry.carrier_transverse_offset_mm)
    delta_slide = (
        float(target_slide) - current_slide if target_slide is not None else None
    )

    note_parts = []
    if not motor_solution.orientation_reachable:
        note_parts.append(
            "Указанный рефлекс недостижим на двух вращательных осях в пределах ±180°; "
            "показано ближайшее найденное положение, не точное попадание."
        )
    if not surface_path.compatible:
        note_parts.append(
            "Проверка входа/выхода через выбранную грань не подтвердила отражательную "
            "геометрию: проверьте знак/индексы среза и физическую сторону установки."
        )
    if not centering.success:
        note_parts.append(
            "Для найденной угловой позы автоцентрирование s⊥ не нашло допустимого решения."
        )
    if reflection.ewald_satisfied:
        note_parts.append(
            "Условие по модулю вектора рассеяния выполнено расчётной конструкцией 2θ=2θB; "
            "это не экспериментальная проверка интенсивности."
        )

    return InstrumentDiffractionResult(
        geometry=reflection,
        motor_solution=motor_solution,
        target_psi_deg=float(target_psi),
        target_omega_deg=float(target_omega),
        delta_psi_deg=float(target_psi - geometry.psi_deg),
        delta_omega_deg=float(target_omega - geometry.omega_deg),
        target_transverse_offset_mm=(float(target_slide) if target_slide is not None else None),
        delta_transverse_offset_mm=delta_slide,
        centering=centering,
        surface_path=surface_path,
        current_orientation_error_deg=float(current_error),
        mechanical_composition_error_deg=float(composition_error),
        note=" ".join(note_parts),
    )


def reflection_plane_sections(
    geometry: InstrumentGeometry,
    *,
    max_half_planes: int = 3,
) -> ReflectionPlaneSections:
    """Clip selected (hkl) lattice planes to the *current* physical specimen.

    The true crystallographic spacing is ``d=2π/|G|``.  When the millimetre
    sample dimensions contain millions of atomic planes, only every Nth plane
    is drawn; N is an integer and the displayed spacing remains an exact
    multiple of d.  The lattice origin/termination is not measured, so the
    central displayed plane is explicitly a visual phase reference.
    """
    geometry.validate()
    max_half = int(max_half_planes)
    if isinstance(max_half_planes, bool) or max_half < 0 or max_half != max_half_planes:
        raise ValueError("max_half_planes должен быть неотрицательным целым числом")

    cell = _cell_from_geometry(geometry)
    orientation = _sample_orientation_from_geometry(geometry)
    hkl = (geometry.diffraction_h, geometry.diffraction_k, geometry.diffraction_l)
    g_crystal = cell.reciprocal_vector(hkl)
    d_A = cell.d_spacing_A(hkl)
    crystal_to_lab = _crystal_to_lab_at_pose(geometry, orientation)
    normal_lab = _unit(crystal_to_lab @ g_crystal, "нормаль отражающих плоскостей")

    specimen_state = state(geometry)
    box_basis = specimen_state.sample_rotation
    dimensions_mm = np.asarray(
        (geometry.specimen_x_mm, geometry.specimen_y_mm, geometry.specimen_z_mm),
        dtype=np.float64,
    )
    projected_half_width_mm = 0.5 * float(
        np.dot(np.abs(box_basis.T @ normal_lab), dimensions_mm)
    )
    d_mm = d_A * 1.0e-7
    if not math.isfinite(d_mm) or d_mm <= 0.0:
        raise ValueError("Некорректный межплоскостный период")

    planes_each_side = int(math.floor(projected_half_width_mm / d_mm + 1.0e-12))
    if max_half == 0 or planes_each_side == 0:
        stride = max(1, planes_each_side)
        indices = (0,)
    else:
        stride = max(1, int(math.ceil(planes_each_side / max_half)))
        last_index = min(max_half, planes_each_side // stride)
        indices = tuple(range(-last_index, last_index + 1))

    polygons: list[np.ndarray] = []
    for index in indices:
        offset_mm = float(index * stride) * d_mm
        polygon_local = plane_box_intersection(
            normal_lab, offset_mm, box_basis, dimensions_mm,
        )
        if len(polygon_local) >= 3:
            polygon_lab = polygon_local + specimen_state.sample_center[None, :]
            polygon_lab.setflags(write=False)
            polygons.append(polygon_lab)

    normal_copy = np.array(normal_lab, dtype=np.float64, copy=True)
    normal_copy.setflags(write=False)
    return ReflectionPlaneSections(
        polygons_lab_mm=tuple(polygons),
        normal_lab=normal_copy,
        d_spacing_A=float(d_A),
        display_stride_planes=int(stride),
        display_spacing_A=float(d_A * stride),
        displayed_plane_count=len(polygons),
    )


__all__ = [
    "InstrumentDiffractionResult",
    "ReflectionPlaneSections",
    "calculate_instrument_reflection",
    "reflection_plane_sections",
]
