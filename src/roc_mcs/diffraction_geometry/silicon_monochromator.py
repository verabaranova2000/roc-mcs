"""Geometric ray model for a single asymmetric Si Bragg monochromator.

This module deliberately models the central geometrical rays only. It does not
solve dynamical diffraction, Darwin curves, source phase space, absorption or
polarization. The two characteristic lines are treated as rays from one
schematic tube focal point that meet the same flat reflecting crystal at the
angles required by first-order Bragg diffraction.

The Kα1 exit ray is the reference ray and is constrained to the existing LAB
+X incident-beam direction. The crystal reflection-plane orientation follows
from that constraint. The surface cut is then rotated from the reflecting
planes by the signed asymmetry angle alpha.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

SI_LATTICE_PARAMETER_ANGSTROM = 5.431020511  # NIST value at 300 K, IUCr International Tables
MO_K_ALPHA1_ANGSTROM = 0.709316547  # project calibration value used in the quartz notebooks
MO_K_ALPHA2_ANGSTROM = 0.713595493  # project calibration value used in the quartz notebooks

# Diamond-cubic Si allowed-reflection rule: all odd, or all even with h+k+l=4n.
# Common low-index reflections shown as quick UI choices. The parser also
# accepts any positive/zero-index triplet allowed by the diamond-cubic Si
# extinction rule; Bragg accessibility is checked for both project wavelengths
# when the complete ray trace is evaluated.
SILICON_ALLOWED_REFLECTIONS: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1),
    (2, 2, 0),
    (3, 1, 1),
    (4, 0, 0),
    (3, 3, 1),
    (4, 2, 2),
    (5, 1, 1),
    (4, 4, 0),
)

_EPS = 1.0e-12


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    """Signed scalar cross product in the X–Z drawing plane."""
    return float(a[0] * b[1] - a[1] * b[0])


def _unit2(angle_rad: float) -> np.ndarray:
    return np.array((math.cos(angle_rad), math.sin(angle_rad)), dtype=float)


def format_silicon_hkl(hkl: Iterable[int]) -> str:
    """Format Miller indices without ambiguity for multi-digit components."""
    indices = tuple(int(value) for value in hkl)
    if len(indices) != 3:
        raise ValueError("Для Si требуется три индекса h k l")
    return "".join(map(str, indices)) if all(value < 10 for value in indices) else " ".join(map(str, indices))


def parse_silicon_hkl(value: str | Iterable[int]) -> tuple[int, int, int]:
    """Parse and validate an allowed diamond-cubic Si reflection."""
    if isinstance(value, str):
        token = value.strip().replace("(", "").replace(")", "").replace(",", " ")
        pieces = token.split()
        if len(pieces) == 1 and len(pieces[0]) == 3 and pieces[0].isdigit():
            hkl = tuple(int(ch) for ch in pieces[0])
        else:
            try:
                hkl = tuple(int(part) for part in pieces)
            except ValueError as exc:
                raise ValueError("Si: рефлекс задаётся тремя целыми индексами h k l") from exc
    else:
        try:
            raw = tuple(value)
            if any(isinstance(part, bool) for part in raw):
                raise ValueError
            hkl = tuple(int(part) for part in raw)
            if any(float(part) != index for part, index in zip(raw, hkl)):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Si: рефлекс задаётся тремя целыми индексами h k l") from exc
    if len(hkl) != 3 or any(index < 0 for index in hkl) or hkl == (0, 0, 0):
        raise ValueError("Si: нужны три неотрицательных индекса, не все нулевые")
    h, k, l = hkl
    parities = (h % 2, k % 2, l % 2)
    all_odd = parities == (1, 1, 1)
    all_even_allowed = parities == (0, 0, 0) and (h + k + l) % 4 == 0
    if not (all_odd or all_even_allowed):
        raise ValueError(
            f"Si({format_silicon_hkl(hkl)}) запрещён правилом погасаний алмазной структуры; "
            "разрешены все нечётные hkl или все чётные при h+k+l=4n"
        )
    return hkl  # type: ignore[return-value]


def silicon_d_spacing_angstrom(
    hkl: str | Iterable[int],
    lattice_parameter_angstrom: float = SI_LATTICE_PARAMETER_ANGSTROM,
) -> float:
    """Cubic Si interplanar spacing ``a / sqrt(h²+k²+l²)`` in ångströms."""
    indices = parse_silicon_hkl(hkl)
    a = float(lattice_parameter_angstrom)
    if not math.isfinite(a) or a <= 0.0:
        raise ValueError("Параметр решётки Si должен быть положительным и конечным")
    h, k, l = indices
    return a / math.sqrt(h*h + k*k + l*l)


def bragg_angle_rad(wavelength_angstrom: float, d_spacing_angstrom: float) -> float:
    """First-order Bragg angle in radians; raises if the reflection is inaccessible."""
    wavelength = float(wavelength_angstrom)
    spacing = float(d_spacing_angstrom)
    if not math.isfinite(wavelength) or wavelength <= 0.0:
        raise ValueError("Длина волны должна быть положительной и конечной")
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError("Межплоскостное расстояние должно быть положительным и конечным")
    ratio = wavelength / (2.0 * spacing)
    if ratio >= 1.0:
        raise ValueError(
            f"Отражение недоступно: λ/(2d)={ratio:.6g} ≥ 1; выберите Si(hkl) с большим d"
        )
    return math.asin(ratio)


@dataclass(frozen=True)
class SiliconBraggRayTrace:
    """Central-ray geometry for Kα₁ and Kα₂ at one flat Si Bragg crystal.

    Coordinates are LAB millimetres in the X–Z dispersion plane; Y is zero
    for all central rays. ``surface_offset_kalpha2_mm`` is measured along the
    crystal surface from the Kα₁ reflection point to the Kα₂ reflection point.
    """

    hkl: tuple[int, int, int]
    d_spacing_angstrom: float
    theta_kalpha1_deg: float
    theta_kalpha2_deg: float
    asymmetry_deg: float
    asymmetry_factor_magnitude: float
    asymmetry_factor_kalpha2_magnitude: float
    plane_angle_deg: float
    surface_angle_deg: float
    source_point: np.ndarray
    reflection_point_kalpha1: np.ndarray
    reflection_point_kalpha2: np.ndarray
    surface_center: np.ndarray
    surface_tangent: np.ndarray
    surface_normal: np.ndarray
    plane_tangent: np.ndarray
    incident_direction_kalpha1: np.ndarray
    incident_direction_kalpha2: np.ndarray
    exit_direction_kalpha1: np.ndarray
    exit_direction_kalpha2: np.ndarray
    exit_endpoint_kalpha1: np.ndarray
    exit_endpoint_kalpha2: np.ndarray
    crystal_vertices: np.ndarray
    surface_offset_kalpha2_mm: float

    @property
    def exit_separation_arcsec(self) -> float:
        """Signed Kα₂ exit-direction angle relative to Kα₁, in arcseconds."""
        angle = math.atan2(
            float(self.exit_direction_kalpha2[2]),
            float(self.exit_direction_kalpha2[0]),
        )
        return math.degrees(angle) * 3600.0


def trace_silicon_bragg_monochromator(
    *,
    beam_point: Iterable[float],
    hkl: str | Iterable[int] = "400",
    asymmetry_deg: float = 0.0,
    source_to_crystal_mm: float = 250.0,
    crystal_to_sample_mm: float = 250.0,
    crystal_length_mm: float = 36.0,
    crystal_thickness_mm: float = 3.0,
    crystal_width_mm: float = 20.0,
    wavelength_kalpha1_angstrom: float = MO_K_ALPHA1_ANGSTROM,
    wavelength_kalpha2_angstrom: float = MO_K_ALPHA2_ANGSTROM,
    lattice_parameter_angstrom: float = SI_LATTICE_PARAMETER_ANGSTROM,
) -> SiliconBraggRayTrace:
    """Trace the two Mo Kα central rays through one asymmetric Si Bragg plate.

    Conventions
    -----------
    * LAB +X is the existing incident direction toward the specimen; +Z is up.
    * The dispersion plane is LAB X–Z.
    * Kα₁ exits exactly along LAB +X, so this addition cannot rotate or shift
      the existing instrument beam.
    * The reflecting (hkl) planes and the crystal surface are distinct. A
      signed ``asymmetry_deg`` rotates the surface tangent from the reflecting
      plane tangent; zero means that the surface is parallel to (hkl).
    * A common point source is used as a schematic finite-divergence model:
      the two Bragg-selected incident rays leave the same focal point and hit
      different points on the plate. Actual focal-spot extent is not modelled.

    This is a central-ray construction, not a dynamical-diffraction solution.
    """
    indices = parse_silicon_hkl(hkl)
    d_spacing = silicon_d_spacing_angstrom(indices, lattice_parameter_angstrom)
    theta1 = bragg_angle_rad(wavelength_kalpha1_angstrom, d_spacing)
    theta2 = bragg_angle_rad(wavelength_kalpha2_angstrom, d_spacing)
    alpha = math.radians(float(asymmetry_deg))
    if not math.isfinite(alpha):
        raise ValueError("Асимметрия α должна быть конечной")
    theta_min = min(theta1, theta2)
    if abs(alpha) >= theta_min - 1.0e-9:
        raise ValueError(
            "Для выбранного Si(hkl) требуется |α| < меньшего угла Брэгга; "
            f"допустимый диапазон приблизительно ±{math.degrees(theta_min):.4f}°"
        )

    source_distance = float(source_to_crystal_mm)
    sample_distance = float(crystal_to_sample_mm)
    plate_length = float(crystal_length_mm)
    plate_thickness = float(crystal_thickness_mm)
    plate_width = float(crystal_width_mm)
    dimensions = (source_distance, sample_distance, plate_length, plate_thickness, plate_width)
    if not all(math.isfinite(value) and value > 0.0 for value in dimensions):
        raise ValueError("Расстояния и размеры монохроматора должны быть положительными и конечными")

    beam = np.asarray(tuple(beam_point), dtype=float)
    if beam.shape != (3,) or not np.isfinite(beam).all():
        raise ValueError("beam_point должен быть конечной точкой LAB (X, Y, Z)")
    # The existing beam is defined along +X and lies in the X-Z dispersion plane.
    # Place the Kα₁ diffraction point upstream on that exact line.
    p1 = beam - np.array((sample_distance, 0.0, 0.0), dtype=float)

    # With Kα₁ exit angle 0°, the reflecting-plane tangent is +theta₁.
    # Specular construction around the reflecting planes gives the incident
    # directions phi_i = theta_B + theta_1 and exit phi_f = theta_1 - theta_B.
    plane_angle = theta1
    phi_i1 = plane_angle + theta1
    phi_i2 = plane_angle + theta2
    phi_f1 = plane_angle - theta1  # exactly zero by construction
    phi_f2 = plane_angle - theta2

    ki1_2d = _unit2(phi_i1)
    ki2_2d = _unit2(phi_i2)
    kf1_2d = _unit2(phi_f1)
    kf2_2d = _unit2(phi_f2)
    source_xz = np.array((p1[0], p1[2]), dtype=float) - source_distance * ki1_2d

    # The cut surface is rotated by alpha relative to the reflecting planes.
    # For positive alpha, the grazing angles to the surface are theta_B-alpha
    # on incidence and theta_B+alpha on exit (standard Bragg asymmetry convention).
    surface_angle = plane_angle + alpha
    surface_tangent_2d = _unit2(surface_angle)
    ray_offset = np.array((p1[0], p1[2]), dtype=float) - source_xz
    denominator = _cross2(ki2_2d, surface_tangent_2d)
    if abs(denominator) <= _EPS:
        raise ValueError("Луч Kα₂ почти параллелен поверхности Si: точка отражения не определена")
    source_to_p2 = _cross2(ray_offset, surface_tangent_2d) / denominator
    surface_offset = _cross2(ray_offset, ki2_2d) / denominator
    if source_to_p2 <= 0.0:
        raise ValueError("Падающий луч Kα₂ пересекает поверхность позади фокуса трубки")
    p2_xz = source_xz + source_to_p2 * ki2_2d
    p2_check = np.array((p1[0], p1[2])) + surface_offset * surface_tangent_2d
    if not np.allclose(p2_xz, p2_check, atol=2e-8, rtol=0.0):
        raise RuntimeError("Внутренняя ошибка пересечения луча Kα₂ с поверхностью Si")
    if abs(surface_offset) >= 0.90 * plate_length:
        raise ValueError(
            "Расстояние между точками отражения Kα₁/Kα₂ выходит за длину пластины; "
            "увеличьте длину Si или уточните геометрию источника"
        )

    # Embed the X-Z rays in 3D LAB.
    source = np.array((source_xz[0], beam[1], source_xz[1]), dtype=float)
    p2 = np.array((p2_xz[0], beam[1], p2_xz[1]), dtype=float)
    ki1 = np.array((ki1_2d[0], 0.0, ki1_2d[1]), dtype=float)
    ki2 = np.array((ki2_2d[0], 0.0, ki2_2d[1]), dtype=float)
    kf1 = np.array((kf1_2d[0], 0.0, kf1_2d[1]), dtype=float)
    kf2 = np.array((kf2_2d[0], 0.0, kf2_2d[1]), dtype=float)
    p1_3d = p1.copy()
    p2_3d = p2.copy()

    # Output endpoints are evaluated at the existing beam reference plane X=beam.x.
    # Kα₁ returns exactly to beam_point; Kα₂ retains its predicted vertical offset.
    def at_beam_plane(point: np.ndarray, direction: np.ndarray) -> np.ndarray:
        if direction[0] <= _EPS:
            raise ValueError("Выходящий луч должен иметь положительную компоненту LAB X")
        distance = (beam[0] - point[0]) / direction[0]
        if distance <= 0.0:
            raise ValueError("Плоскость образца расположена не по ходу выходящего луча")
        return point + distance * direction

    end1 = at_beam_plane(p1_3d, kf1)
    end2 = at_beam_plane(p2_3d, kf2)

    tangent = np.array((surface_tangent_2d[0], 0.0, surface_tangent_2d[1]), dtype=float)
    normal = np.array((-surface_tangent_2d[1], 0.0, surface_tangent_2d[0]), dtype=float)
    plane_tangent = np.array((math.cos(plane_angle), 0.0, math.sin(plane_angle)), dtype=float)
    centre = 0.5 * (p1_3d + p2_3d)
    ey = np.array((0.0, 1.0, 0.0), dtype=float)
    # Keep the canonical 0..7 cuboid ordering used by BOX_EDGES/BOX_FACES
    # in plotting.py. The three edge directions are surface tangent, LAB Y,
    # and surface normal, respectively.
    vertices = np.asarray([
        centre - 0.5 * plate_length * tangent - 0.5 * plate_width * ey - 0.5 * plate_thickness * normal,
        centre + 0.5 * plate_length * tangent - 0.5 * plate_width * ey - 0.5 * plate_thickness * normal,
        centre + 0.5 * plate_length * tangent + 0.5 * plate_width * ey - 0.5 * plate_thickness * normal,
        centre - 0.5 * plate_length * tangent + 0.5 * plate_width * ey - 0.5 * plate_thickness * normal,
        centre - 0.5 * plate_length * tangent - 0.5 * plate_width * ey + 0.5 * plate_thickness * normal,
        centre + 0.5 * plate_length * tangent - 0.5 * plate_width * ey + 0.5 * plate_thickness * normal,
        centre + 0.5 * plate_length * tangent + 0.5 * plate_width * ey + 0.5 * plate_thickness * normal,
        centre - 0.5 * plate_length * tangent + 0.5 * plate_width * ey + 0.5 * plate_thickness * normal,
    ], dtype=float)

    sin_in_1 = math.sin(theta1 - alpha)
    sin_out_1 = math.sin(theta1 + alpha)
    sin_in_2 = math.sin(theta2 - alpha)
    sin_out_2 = math.sin(theta2 + alpha)
    if min(sin_in_1, sin_out_1, sin_in_2, sin_out_2) <= 0.0:
        raise ValueError("Невозможные углы падения/выхода относительно поверхности при данной α")
    asymmetry_factor_1 = sin_in_1 / sin_out_1
    asymmetry_factor_2 = sin_in_2 / sin_out_2

    return SiliconBraggRayTrace(
        hkl=indices,
        d_spacing_angstrom=float(d_spacing),
        theta_kalpha1_deg=math.degrees(theta1),
        theta_kalpha2_deg=math.degrees(theta2),
        asymmetry_deg=math.degrees(alpha),
        asymmetry_factor_magnitude=float(asymmetry_factor_1),
        asymmetry_factor_kalpha2_magnitude=float(asymmetry_factor_2),
        plane_angle_deg=math.degrees(plane_angle),
        surface_angle_deg=math.degrees(surface_angle),
        source_point=source,
        reflection_point_kalpha1=p1_3d,
        reflection_point_kalpha2=p2_3d,
        surface_center=centre,
        surface_tangent=tangent,
        surface_normal=normal,
        plane_tangent=plane_tangent,
        incident_direction_kalpha1=ki1,
        incident_direction_kalpha2=ki2,
        exit_direction_kalpha1=kf1,
        exit_direction_kalpha2=kf2,
        exit_endpoint_kalpha1=end1,
        exit_endpoint_kalpha2=end2,
        crystal_vertices=vertices,
        surface_offset_kalpha2_mm=float(surface_offset),
    )
