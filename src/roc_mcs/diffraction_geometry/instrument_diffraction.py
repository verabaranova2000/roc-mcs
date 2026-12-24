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
from .diffracted_beam import DiffractedBeamGeometry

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
    current_detector_angle_deg: float
    diffraction_mode: str
    diffracted_beam: DiffractedBeamGeometry | None
    note: str


@dataclass(frozen=True, slots=True)
class ReflectionMotorGuidance:
    """Read-only motor guidance for one reflection and configured scattering azimuth."""

    hkl: tuple[int, int, int]
    target_psi_deg: float
    target_omega_deg: float
    delta_psi_deg: float
    delta_omega_deg: float
    orientation_error_deg: float
    orientation_reachable: bool
    surface_path_compatible: bool
    diffraction_azimuth_deg: float
    two_theta_deg: float
    note: str


def crystal_to_lab_matrix(geometry: InstrumentGeometry) -> np.ndarray:
    """Return the authoritative crystal-Cartesian → LAB rotation at this pose.

    This is the same composition used by ``calculate_instrument_reflection``
    and ``current_reflection_exit_direction``. The caller is expected to pass
    an already validated live geometry snapshot; this function deliberately
    avoids re-running expensive optional monochromator validation.
    """
    orientation = _sample_orientation_from_geometry(geometry)
    matrix = np.asarray(_crystal_to_lab_at_pose(geometry, orientation), dtype=np.float64)
    if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
            or not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-8)
            or np.linalg.det(matrix) < 0.999999):
        raise ValueError("Преобразование crystal→LAB не является правильным поворотом 3×3")
    matrix.setflags(write=False)
    return matrix


def calculate_reflection_motor_guidance(
    geometry: InstrumentGeometry,
    hkl: Iterable[int],
    *,
    angular_tolerance_deg: float = _ANGULAR_TOLERANCE_DEG,
) -> ReflectionMotorGuidance:
    """Solve ψ/ω for one HKL at the geometry's configured scattering azimuth.

    Unlike ``calculate_instrument_reflection`` this lightweight path does not
    calculate sample centring, finite-beam envelopes or detector footprints. It
    reuses the same cell, mounting, motor-axis order and least-squares solver,
    and is therefore suitable for on-demand reciprocal-space hover guidance.
    No geometry field is mutated and no motor command is issued.
    """
    if not bool(geometry.diffraction_enabled):
        raise ValueError("Кристаллографическая модель дифракции отключена")
    values = tuple(hkl)
    if (len(values) != 3 or any(isinstance(v, bool) or int(v) != v for v in values)
            or tuple(int(v) for v in values) == (0, 0, 0)):
        raise ValueError("HKL должны состоять из трёх целых индексов, не равных (000)")
    reflection_hkl = tuple(int(v) for v in values)
    tolerance = float(angular_tolerance_deg)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Угловой допуск должен быть конечным и неотрицательным")

    cell = _cell_from_geometry(geometry)
    orientation = _sample_orientation_from_geometry(geometry)
    reflection = calculate_geometry(
        cell, reflection_hkl, geometry.diffraction_wavelength_A,
        detector_azimuth_deg=geometry.diffraction_azimuth_deg,
    )
    zero_pose = _zero_motor_geometry(geometry)
    initial_crystal_to_lab = _crystal_to_lab_at_pose(zero_pose, orientation)
    motors = _motor_axes(geometry)
    solution = solve_motor_angles(
        initial_crystal_to_lab, reflection.g_crystal_Ainv,
        reflection.q_lab_Ainv, motors, angular_tolerance_deg=tolerance,
    )

    fitted_crystal_to_lab = apply_motor_angles(
        initial_crystal_to_lab, motors, solution.angles_deg,
    )
    surface_normal_lab = _unit(
        fitted_crystal_to_lab @ orientation.surface_normal_crystal,
        "нормаль целевого среза в LAB",
    )
    if float(np.dot(surface_normal_lab, reflection.incident_lab)) > 0.0:
        surface_normal_lab = -surface_normal_lab
    propagation_mode = (
        "transmission" if geometry.diffraction_geometry_mode == "laue_transmission"
        else "reflection"
    )
    surface_path = assess_surface_path(
        reflection.incident_lab, reflection.exit_lab, surface_normal_lab,
        mode=propagation_mode,
    )
    target_psi = float(solution.angles_deg[0])
    target_omega = float(solution.angles_deg[1])
    note_parts = []
    if not solution.orientation_reachable:
        note_parts.append("точное положение недостижимо на осях ψ/ω; показано ближайшее")
    if not surface_path.compatible:
        note_parts.append("путь через выбранную физическую поверхность несовместим с режимом эксперимента")
    return ReflectionMotorGuidance(
        hkl=reflection_hkl,
        target_psi_deg=target_psi,
        target_omega_deg=target_omega,
        delta_psi_deg=target_psi - float(geometry.psi_deg),
        delta_omega_deg=target_omega - float(geometry.omega_deg),
        orientation_error_deg=float(solution.orientation_error_deg),
        orientation_reachable=bool(solution.orientation_reachable),
        surface_path_compatible=bool(surface_path.compatible),
        diffraction_azimuth_deg=float(geometry.diffraction_azimuth_deg),
        two_theta_deg=float(reflection.two_theta_bragg_deg),
        note="; ".join(note_parts),
    )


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
    propagation_mode = (
        "transmission" if geometry.diffraction_geometry_mode == "laue_transmission"
        else "reflection"
    )
    surface_path = assess_surface_path(
        reflection.incident_lab,
        reflection.exit_lab,
        surface_normal_lab,
        mode=propagation_mode,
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

    # Build the finite outgoing-beam envelope at the proposed motor pose and,
    # when centring succeeded, at the proposed transverse coordinate.  This is
    # a read-only geometric preview; it never alters the caller's geometry.
    diffracted_beam = None
    try:
        from .diffracted_beam import (
            build_diffracted_beam_geometry,
            configured_incident_bundle,
            configured_incident_rays,
        )

        beam_geometry = InstrumentGeometry(**asdict(target_geometry))
        if target_slide is not None:
            beam_geometry.carrier_transverse_offset_mm = float(target_slide)
            beam_geometry.validate()
        profile, incident_direction, incident_origin = configured_incident_bundle(
            beam_geometry, reflection.wavelength_A
        )
        incident_rays = configured_incident_rays(beam_geometry, reflection.wavelength_A)
        diffracted_beam = build_diffracted_beam_geometry(
            beam_geometry,
            reflection.exit_lab,
            incident_profile_polygon_lab_mm=profile,
            incident_direction_lab=incident_direction,
            incident_ray_origin_lab_mm=incident_origin,
            incident_rays=incident_rays,
        )
    except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError) as exc:
        # Detector guidance is supplementary: a failure here must not discard
        # a valid Bragg motor solution or the existing s⊥ recommendation.
        note_beam_error = f"Геометрическая огибающая дифрагированного пучка не рассчитана: {exc}"
    else:
        note_beam_error = ""

    note_parts = []
    if not motor_solution.orientation_reachable:
        note_parts.append(
            "Указанный рефлекс недостижим на двух вращательных осях в пределах ±180°; "
            "показано ближайшее найденное положение, не точное попадание."
        )
    if not surface_path.compatible:
        expected = (
            "проходную геометрию Лауэ" if propagation_mode == "transmission"
            else "отражательную геометрию Брэгга"
        )
        note_parts.append(
            f"Проверка входа/выхода через выбранную грань не подтвердила {expected}: "
            "проверьте нормаль физической поверхности, знак и индексы среза."
        )
    if not centering.success:
        note_parts.append(
            "Для найденной угловой позы автоцентрирование s⊥ не нашло допустимого решения."
        )
    if note_beam_error:
        note_parts.append(note_beam_error)
    elif diffracted_beam is not None and not diffracted_beam.detector_target.reachable:
        note_parts.append(diffracted_beam.detector_target.message)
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
        current_detector_angle_deg=float(geometry.detector_angle_deg),
        diffraction_mode=str(geometry.diffraction_geometry_mode),
        diffracted_beam=diffracted_beam,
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


@dataclass(frozen=True, slots=True)
class InstrumentSampleFrame:
    """Immutable specimen orientation snapshot shared by instrument and FEM GUIs.

    Matrices use column vectors: ``body_to_lab`` maps Body→LAB and
    ``body_to_crystal`` maps Body→crystal-Cartesian.  The pressure vector is
    the inward normal to the tabletop, expressed in the three frames.
    ``reflection_polygons_body`` are optional exact Bragg-plane intersections
    converted from the instrument renderer's authoritative LAB polygons.
    """

    geometry: InstrumentGeometry
    cell: object
    sample_orientation: SampleOrientation
    body_to_lab: np.ndarray
    crystal_to_lab: np.ndarray
    body_to_crystal: np.ndarray
    pressure_direction_body: np.ndarray
    pressure_direction_lab: np.ndarray
    pressure_direction_crystal: np.ndarray
    cut_normal_body: np.ndarray
    reference_direction_body: np.ndarray
    sample_center_lab: np.ndarray
    reflection_polygons_body: tuple[np.ndarray, ...]


def instrument_sample_frame_from_mapping(data: dict) -> InstrumentSampleFrame:
    """Build the exact current specimen frame from an Instrument Kinematics JSON mapping.

    This reuses the same ``InstrumentGeometry.state()``, cut orientation and
    plate-to-specimen mounting convention as diffraction calculations.
    Optical subsystems (monochromator and detector) are disabled only on a
    shallow copy because they do not participate in specimen orientation; the
    caller's mapping and the motor/cut/sample parameters are not modified.
    """
    from .instrument_kinematics import geometry_from_mapping

    if not isinstance(data, dict):
        raise TypeError("Конфигурация Instrument Kinematics должна быть JSON-объектом")
    payload = dict(data)
    payload["monochromator_enabled"] = False
    payload["detector_enabled"] = False
    geometry, _notices = geometry_from_mapping(payload)
    cell = _cell_from_geometry(geometry)
    orientation = _sample_orientation_from_geometry(geometry)
    instrument_state = state(geometry)

    body_to_lab = np.array(instrument_state.sample_rotation, dtype=np.float64, copy=True)
    crystal_to_lab = np.array(
        _crystal_to_lab_at_pose(geometry, orientation), dtype=np.float64, copy=True
    )
    body_to_crystal = crystal_to_lab.T @ body_to_lab

    pressure_lab = -_unit(instrument_state.table_normal, "Нормаль столика LAB")
    pressure_body = body_to_lab.T @ pressure_lab
    pressure_crystal = crystal_to_lab.T @ pressure_lab
    cut_normal_body = body_to_crystal.T @ orientation.surface_normal_crystal
    reference_crystal = cell.direct_direction(orientation.in_plane_uvw_reference)
    reference_body = body_to_crystal.T @ reference_crystal

    for name, matrix in (("body_to_lab", body_to_lab),
                         ("crystal_to_lab", crystal_to_lab),
                         ("body_to_crystal", body_to_crystal)):
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError(f"{name}: ожидалась конечная матрица 3×3")
        if not np.allclose(matrix.T @ matrix, np.eye(3), atol=2.0e-9, rtol=0.0):
            raise ValueError(f"{name}: матрица преобразования не ортогональна")
        if not math.isclose(float(np.linalg.det(matrix)), 1.0, abs_tol=2.0e-9, rel_tol=0.0):
            raise ValueError(f"{name}: матрица должна быть правым вращением")

    # The current sample mount defines Body +Z as the tabletop normal.  A
    # discrepancy indicates a broken mounting convention, not a user setting.
    if not np.allclose(pressure_body, (0.0, 0.0, -1.0), atol=2.0e-8, rtol=0.0):
        raise RuntimeError(
            "Нормаль столика не совпадает с +Zbody установленного образца: "
            f"получено направление давления Body={pressure_body.tolist()}"
        )
    if not np.allclose(cut_normal_body, (1.0, 0.0, 0.0), atol=2.0e-8, rtol=0.0):
        raise RuntimeError(
            "Нормаль среза не совпала с +Xbody согласно PLATE_TO_SPECIMEN: "
            f"получено {cut_normal_body.tolist()}"
        )

    polygons_body: tuple[np.ndarray, ...] = ()
    if geometry.diffraction_enabled:
        sections = reflection_plane_sections(geometry, max_half_planes=1)
        center = np.asarray(instrument_state.sample_center, dtype=np.float64)
        polygons_body = tuple(
            np.array((np.asarray(poly) - center) @ body_to_lab, dtype=np.float64, copy=True)
            for poly in sections.polygons_lab_mm
        )

    arrays = {
        "body_to_lab": body_to_lab,
        "crystal_to_lab": crystal_to_lab,
        "body_to_crystal": body_to_crystal,
        "pressure_direction_body": pressure_body,
        "pressure_direction_lab": pressure_lab,
        "pressure_direction_crystal": pressure_crystal,
        "cut_normal_body": cut_normal_body,
        "reference_direction_body": reference_body,
        "sample_center_lab": np.array(instrument_state.sample_center, dtype=np.float64, copy=True),
    }
    for value in arrays.values():
        value.setflags(write=False)
    frozen_polygons = []
    for polygon in polygons_body:
        polygon.setflags(write=False)
        frozen_polygons.append(polygon)
    return InstrumentSampleFrame(
        geometry=geometry, cell=cell, sample_orientation=orientation,
        reflection_polygons_body=tuple(frozen_polygons), **arrays,
    )


__all__ = [
    "InstrumentDiffractionResult",
    "ReflectionMotorGuidance",
    "crystal_to_lab_matrix",
    "calculate_reflection_motor_guidance",
    "InstrumentSampleFrame",
    "instrument_sample_frame_from_mapping",
    "ReflectionPlaneSections",
    "calculate_instrument_reflection",
    "reflection_plane_sections",
]


def current_reflection_exit_direction(
    geometry: InstrumentGeometry,
    *,
    ewald_norm_tolerance: float = 2.0e-3,
) -> np.ndarray | None:
    """Return the elastic exit direction only when the *current* pose is on Ewald.

    This is used by renderers.  It prevents the application from drawing a
    fictitious diffracted beam merely because a target orientation was
    calculated while the motors are still at their previous settings.
    The returned direction follows ``k_f = k_i + G_lab / k`` and is rejected
    unless ``|k_f|`` is sufficiently close to one.
    """
    geometry.validate()
    tolerance = float(ewald_norm_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0 or tolerance >= 0.1:
        raise ValueError("ewald_norm_tolerance должен быть в диапазоне (0, 0.1)")
    cell = _cell_from_geometry(geometry)
    orientation = _sample_orientation_from_geometry(geometry)
    g_crystal = cell.reciprocal_vector((
        geometry.diffraction_h, geometry.diffraction_k, geometry.diffraction_l
    ))
    crystal_to_lab = _crystal_to_lab_at_pose(geometry, orientation)
    g_lab = crystal_to_lab @ g_crystal
    ki = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    wave_number = 2.0 * math.pi / float(geometry.diffraction_wavelength_A)
    kf = ki + g_lab / wave_number
    magnitude = float(np.linalg.norm(kf))
    if not math.isfinite(magnitude) or abs(magnitude - 1.0) > tolerance:
        return None
    if magnitude <= _EPS:
        return None
    exit_direction = kf / magnitude
    surface_normal_lab = _unit(
        crystal_to_lab @ orientation.surface_normal_crystal,
        "нормаль текущего среза в LAB",
    )
    if float(np.dot(surface_normal_lab, ki)) > 0.0:
        surface_normal_lab = -surface_normal_lab
    propagation_mode = (
        "transmission" if geometry.diffraction_geometry_mode == "laue_transmission"
        else "reflection"
    )
    surface_path = assess_surface_path(
        ki, exit_direction, surface_normal_lab, mode=propagation_mode
    )
    if not surface_path.compatible:
        return None
    return exit_direction
