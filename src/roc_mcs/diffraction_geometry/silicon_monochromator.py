"""Central-ray geometry for a flat, asymmetric Si Bragg monochromator.

Crystallographic data and Bragg angles are obtained from xraylib at runtime:
``Crystal_GetCrystal('Si')``, ``Crystal_dSpacing`` and ``Bragg_angle``.
The ray paths, source point, crystal pose and detector-plane intersections are
then constructed explicitly with vector geometry. xraylib is not a ray tracer
and does not determine the laboratory orientation of the crystal.

The Kα1 exit ray is the instrument reference direction (+LAB X). A signed
roll rotates the complete monochromator/source construction around that ray.
This leaves Kα1 unchanged while rotating the Kα2 dispersion from vertical
(X-Z) towards horizontal (X-Y). The point-source location is rotated together
with the crystal so both spectral paths remain geometrically consistent.

This is a central-ray model. It does not calculate dynamical diffraction,
rocking curves, Darwin width, reflectivity, source phase space, tube spectrum,
absorption or polarization.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib
import math
from typing import Iterable

import numpy as np

# Primary source: Agilent/Oxford Diffraction Xcalibur & Gemini User Manual,
# Version 2.4 (September 2011), Appendix 1, Mo row. Parenthetical values are
# the tabulated wavelength uncertainties in the final quoted digits.
MO_K_ALPHA1_ANGSTROM = 0.7093187
MO_K_ALPHA1_UNCERTAINTY_ANGSTROM = 0.0000004
MO_K_ALPHA2_ANGSTROM = 0.713609
MO_K_ALPHA2_UNCERTAINTY_ANGSTROM = 0.000006
MO_K_BETA1_ANGSTROM = 0.632305
MO_K_BETA1_UNCERTAINTY_ANGSTROM = 0.000009
MO_ATOMIC_NUMBER = 42
SI_LATTICE_PARAMETER_ANGSTROM = 5.431020511  # NIST CODATA, natural Si at 22.5 °C

SILICON_ALLOWED_REFLECTIONS: tuple[tuple[int, int, int], ...] = (
    (1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0),
    (3, 3, 1), (4, 2, 2), (5, 1, 1), (4, 4, 0),
)

_EPS = 1.0e-12


def _cross2(a: np.ndarray, b: np.ndarray) -> float:
    """Signed scalar cross product in the local X-Z dispersion plane."""
    return float(a[0] * b[1] - a[1] * b[0])


def _unit2(angle_rad: float) -> np.ndarray:
    return np.array((math.cos(angle_rad), math.sin(angle_rad)), dtype=float)


@lru_cache(maxsize=1)
def _load_xraylib():
    """Load the diffraction-capable xraylib API lazily.

    xraylib is only required when the monochromator is enabled; the legacy
    instrument geometry with the monochromator switched off remains usable
    without importing it.
    """
    try:
        xraylib = importlib.import_module("xraylib")
    except ImportError as exc:
        raise RuntimeError(
            "Для расчёта монохроматора требуется xraylib >= 4.3.0. "
            "Установите пакет в то же Python-окружение, из которого запускается "
            "launch_instrument_kinematics.bat: python -m pip install 'xraylib>=4.3.0'."
        ) from exc

    required = (
        "Crystal_GetCrystal", "Crystal_dSpacing", "Bragg_angle", "KEV2ANGST",
        "LineEnergy", "KA1_LINE", "KA2_LINE",
    )
    missing = [name for name in required if not hasattr(xraylib, name)]
    if missing:
        raise RuntimeError(
            "Установленная xraylib не предоставляет полный API дифракции/линий "
            f"(отсутствуют {', '.join(missing)}); требуется xraylib >= 4.3.0."
        )
    return xraylib


@lru_cache(maxsize=1)
def _silicon_record():
    xraylib = _load_xraylib()
    try:
        record = xraylib.Crystal_GetCrystal("Si")
    except Exception as exc:  # xraylib reports its own native errors
        raise RuntimeError(f"xraylib не смог загрузить кристалл Si: {exc}") from exc
    if not record:
        raise RuntimeError("В базе xraylib отсутствует запись кристалла 'Si'.")
    return record


def format_silicon_hkl(hkl: Iterable[int]) -> str:
    """Format Miller indices without ambiguity for multi-digit components."""
    indices = tuple(int(value) for value in hkl)
    if len(indices) != 3:
        raise ValueError("Для Si требуется три индекса h k l")
    return "".join(map(str, indices)) if all(value < 10 for value in indices) else " ".join(map(str, indices))


def parse_silicon_hkl(value: str | Iterable[int]) -> tuple[int, int, int]:
    """Parse a Si reflection and apply its exact diamond-cubic extinction rule."""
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
            "разрешены все нечётные индексы либо все чётные при h+k+l=4n"
        )
    return hkl  # type: ignore[return-value]


def _validated_silicon_crystal(
    hkl: tuple[int, int, int],
    lattice_parameter_angstrom: float | None = None,
    cell_source: str = "nist_codata_2018",
):
    """Return an isolated xraylib Si record with an explicitly selected cell metric.

    The xraylib Si record can carry a legacy 298.15 K lattice parameter
    (5.43070 Å in the database snapshot verified for this implementation). The project previously used the
    NIST CODATA value 5.431020511 Å at 22.5 °C. To avoid silently changing
    existing geometry, that NIST metric remains the default, but the d-spacing
    and Bragg-angle calculations are still performed by xraylib. Select
    ``xraylib_database`` to use the cell metric exactly as supplied by the
    installed xraylib crystal database. Any override is applied to a copy;
    the cached database record is never mutated.
    """
    del hkl  # validated by the caller; retained in the signature for readability
    record = _silicon_record()
    source = str(cell_source).strip().lower()
    if source not in {"nist_codata_2018", "xraylib_database"}:
        raise ValueError(
            "Источник метрики Si должен быть 'nist_codata_2018' или 'xraylib_database'"
        )
    if lattice_parameter_angstrom is not None:
        a = float(lattice_parameter_angstrom)
    elif source == "nist_codata_2018":
        a = SI_LATTICE_PARAMETER_ANGSTROM
    else:
        a = float(record["a"])
    if not math.isfinite(a) or a <= 0.0:
        raise ValueError("Параметр решётки Si должен быть положительным и конечным")
    copied = dict(record)
    copied.update(a=a, b=a, c=a, alpha=90.0, beta=90.0, gamma=90.0, volume=a ** 3)
    return copied


def silicon_d_spacing_angstrom(
    hkl: str | Iterable[int],
    lattice_parameter_angstrom: float | None = None,
    *,
    cell_source: str = "nist_codata_2018",
) -> float:
    """Return Si d-spacing from xraylib ``Crystal_dSpacing`` in ångströms."""
    indices = parse_silicon_hkl(hkl)
    xraylib = _load_xraylib()
    crystal = _validated_silicon_crystal(indices, lattice_parameter_angstrom, cell_source)
    try:
        spacing = float(xraylib.Crystal_dSpacing(crystal, *indices))
    except Exception as exc:
        raise ValueError(f"xraylib не вычислил d для Si({format_silicon_hkl(indices)}): {exc}") from exc
    if not math.isfinite(spacing) or spacing <= 0.0:
        raise ValueError(f"xraylib вернул недопустимое d для Si({format_silicon_hkl(indices)})")
    return spacing


def bragg_angle_rad(wavelength_angstrom: float, d_spacing_angstrom: float) -> float:
    """Generic first-order Bragg relation; retained as a transparent reference helper."""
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


def normalize_molybdenum_wavelength_source(source: str) -> str:
    """Return the canonical identifier for the selected Mo wavelength table.

    ``project_calibrated`` is accepted as a legacy JSON/API alias for the
    Oxford Xcalibur table. It no longer selects the former provisional values.
    """
    key = str(source).strip().lower()
    oxford_aliases = {
        "oxford_xcalibur", "oxford", "oxford_manual",
        "project", "project_calibrated", "calibrated",
    }
    if key in oxford_aliases:
        return "oxford_xcalibur"
    if key == "xraylib":
        return "xraylib"
    raise ValueError("Источник спектральных данных должен быть 'oxford_xcalibur' или 'xraylib'")


def molybdenum_kalpha_wavelengths_angstrom(source: str = "oxford_xcalibur") -> tuple[float, float]:
    """Return Mo Kα wavelengths from Oxford Xcalibur or xraylib.

    Oxford values are tabulated wavelengths from the Xcalibur/Gemini manual.
    xraylib uses Mo KL3/KL2 transition energies from its NIST-derived
    ``fluor_lines.dat`` table and converts them using ``KEV2ANGST``. The two
    scientific data sources are intentionally distinct and are not forced to
    coincide.
    """
    key = normalize_molybdenum_wavelength_source(source)
    if key == "oxford_xcalibur":
        return MO_K_ALPHA1_ANGSTROM, MO_K_ALPHA2_ANGSTROM
    xraylib = _load_xraylib()
    e1 = float(xraylib.LineEnergy(MO_ATOMIC_NUMBER, int(xraylib.KA1_LINE)))
    e2 = float(xraylib.LineEnergy(MO_ATOMIC_NUMBER, int(xraylib.KA2_LINE)))
    conversion = float(xraylib.KEV2ANGST)
    if not all(math.isfinite(value) and value > 0.0 for value in (e1, e2, conversion)):
        raise ValueError("xraylib вернул недопустимую энергию Mo Kα или константу KEV2ANGST")
    if e1 <= e2:
        raise ValueError("xraylib Mo Kα: ожидается E(Kα₁) > E(Kα₂)")
    return conversion / e1, conversion / e2


def _xraylib_bragg_data(
    hkl: tuple[int, int, int],
    wavelengths_angstrom: tuple[float, float],
    lattice_parameter_angstrom: float | None = None,
    cell_source: str = "nist_codata_2018",
) -> tuple[float, float, float, float, float, float]:
    """Return d, theta1, theta2, E1/E2 and selected cubic a using xraylib."""
    xraylib = _load_xraylib()
    crystal = _validated_silicon_crystal(hkl, lattice_parameter_angstrom, cell_source)
    wavelength1, wavelength2 = map(float, wavelengths_angstrom)
    hc = float(xraylib.KEV2ANGST)
    energy1, energy2 = hc / wavelength1, hc / wavelength2
    try:
        d_spacing = float(xraylib.Crystal_dSpacing(crystal, *hkl))
        theta1 = float(xraylib.Bragg_angle(crystal, energy1, *hkl))
        theta2 = float(xraylib.Bragg_angle(crystal, energy2, *hkl))
    except Exception as exc:
        raise ValueError(
            f"xraylib не смог рассчитать Si({format_silicon_hkl(hkl)}) для "
            f"Mo Kα (E₁={energy1:.8g}, E₂={energy2:.8g} keV): {exc}"
        ) from exc
    if not all(math.isfinite(value) and value > 0.0 for value in (d_spacing, theta1, theta2)):
        raise ValueError("xraylib вернул недопустимое d-spacing или угол Брэгга")
    if max(theta1, theta2) >= math.pi / 2.0:
        raise ValueError("xraylib вернул угол Брэгга вне интервала (0°, 90°)")
    # Cross-check two independent xraylib outputs against the first-order Bragg law.
    for wavelength, theta in ((wavelength1, theta1), (wavelength2, theta2)):
        expected = wavelength / (2.0 * d_spacing)
        if not math.isclose(math.sin(theta), expected, rel_tol=2.0e-8, abs_tol=2.0e-11):
            raise RuntimeError(
                "Несогласованные результаты xraylib: Bragg_angle и Crystal_dSpacing "
                "не удовлетворяют sin(theta_B)=lambda/(2d). Проверьте версию xraylib и единицы."
            )
    return d_spacing, theta1, theta2, energy1, energy2, float(crystal["a"])


def silicon_bragg_angles_deg(
    hkl: str | Iterable[int] = "440",
    *,
    wavelength_source: str = "oxford_xcalibur",
    cell_source: str = "nist_codata_2018",
    lattice_parameter_angstrom: float | None = None,
) -> tuple[float, float]:
    """Return the Mo Kα₁/Kα₂ Bragg angles for the selected Si reflection.

    This is the single source of Bragg-angle data for UI conversions between
    surface asymmetry α and the Kα₁ asymmetry-factor magnitude b₁.
    """
    indices = parse_silicon_hkl(hkl)
    wavelengths = molybdenum_kalpha_wavelengths_angstrom(wavelength_source)
    _, theta1, theta2, *_ = _xraylib_bragg_data(
        indices, wavelengths, lattice_parameter_angstrom, cell_source
    )
    return math.degrees(theta1), math.degrees(theta2)


def asymmetry_factor_from_angle(theta_bragg_deg: float, asymmetry_deg: float) -> float:
    r"""Return positive magnitude ``b=sin(θB−α)/sin(θB+α)``.

    The sign convention is the one used by the monochromator ray tracer.
    Both numerator and denominator must be positive, which requires
    ``|α| < θB < 90°`` for the supported first-order geometry.
    """
    theta = math.radians(float(theta_bragg_deg))
    alpha = math.radians(float(asymmetry_deg))
    if not (math.isfinite(theta) and math.isfinite(alpha) and 0.0 < theta < math.pi / 2.0):
        raise ValueError("Угол Брэгга должен лежать в интервале (0°, 90°)")
    if abs(alpha) >= theta:
        raise ValueError("Для положительного коэффициента асимметрии требуется |α| < θB")
    numerator = math.sin(theta - alpha)
    denominator = math.sin(theta + alpha)
    if numerator <= 0.0 or denominator <= 0.0:
        raise ValueError("Невозможная геометрия входа/выхода для заданной асимметрии")
    factor = numerator / denominator
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("Коэффициент асимметрии должен быть положительным и конечным")
    return factor


def asymmetry_angle_from_factor(theta_bragg_deg: float, asymmetry_factor: float) -> float:
    r"""Invert the positive-magnitude asymmetry relation and return α in degrees.

    From ``b=sin(θ−α)/sin(θ+α)`` follows
    ``tan(α)=((1−b)/(1+b))*tan(θ)``.  The returned α uses the same sign
    convention as :func:`trace_silicon_bragg_monochromator`.
    """
    theta = math.radians(float(theta_bragg_deg))
    factor = float(asymmetry_factor)
    if not math.isfinite(theta) or not 0.0 < theta < math.pi / 2.0:
        raise ValueError("Угол Брэгга должен лежать в интервале (0°, 90°)")
    if not math.isfinite(factor) or factor <= 0.0:
        raise ValueError("Коэффициент асимметрии b₁ должен быть положительным и конечным")
    alpha = math.atan(((1.0 - factor) / (1.0 + factor)) * math.tan(theta))
    alpha_deg = math.degrees(alpha)
    if not math.isfinite(alpha_deg) or abs(alpha) >= theta:
        raise ValueError("Не удалось получить физически допустимый угол асимметрии")
    # Guard the inverse against implementation/precision mistakes.
    recovered = asymmetry_factor_from_angle(math.degrees(theta), alpha_deg)
    if not math.isclose(recovered, factor, rel_tol=2.0e-12, abs_tol=1.0e-14):
        raise ArithmeticError("Нарушена обратимость преобразования α↔b₁")
    return alpha_deg


def _rotation_about_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=float)


@dataclass(frozen=True)
class SiliconBraggRayTrace:
    """Central-ray geometry in LAB millimetres after the monochromator roll."""

    hkl: tuple[int, int, int]
    d_spacing_angstrom: float
    theta_kalpha1_deg: float
    theta_kalpha2_deg: float
    energy_kalpha1_kev: float
    energy_kalpha2_kev: float
    wavelength_kalpha1_angstrom: float
    wavelength_kalpha2_angstrom: float
    spectral_source: str
    cell_source: str
    lattice_parameter_angstrom: float
    asymmetry_deg: float
    roll_deg: float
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
    dispersion_direction: np.ndarray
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
        """Signed Kα₂/Kα₁ angular split along the rotated dispersion direction."""
        k1 = self.exit_direction_kalpha1 / np.linalg.norm(self.exit_direction_kalpha1)
        k2 = self.exit_direction_kalpha2 / np.linalg.norm(self.exit_direction_kalpha2)
        transverse = float(np.dot(k2, self.dispersion_direction))
        longitudinal = float(np.dot(k2, k1))
        return math.degrees(math.atan2(transverse, longitudinal)) * 3600.0

    @property
    def sample_plane_separation_mm(self) -> np.ndarray:
        """Kα₂ minus Kα₁ intersection displacement in the Y-Z sample plane."""
        return self.exit_endpoint_kalpha2 - self.exit_endpoint_kalpha1


def trace_silicon_bragg_monochromator(
    *,
    beam_point: Iterable[float],
    hkl: str | Iterable[int] = "400",
    asymmetry_deg: float = 0.0,
    roll_deg: float = 0.0,
    source_to_crystal_mm: float = 250.0,
    crystal_to_sample_mm: float = 250.0,
    crystal_length_mm: float = 36.0,
    crystal_thickness_mm: float = 3.0,
    crystal_width_mm: float = 20.0,
    wavelength_kalpha1_angstrom: float | None = None,
    wavelength_kalpha2_angstrom: float | None = None,
    wavelength_source: str = "oxford_xcalibur",
    cell_source: str = "nist_codata_2018",
    lattice_parameter_angstrom: float | None = None,
) -> SiliconBraggRayTrace:
    """Trace Mo Kα₁/Kα₂ central rays through a flat single-crystal Si plate.

    The unrolled local dispersion plane is X-Z. The reflecting lattice planes
    are oriented so that the Kα₁ reflected ray is exactly +LAB X. ``roll_deg``
    is a right-handed rotation of the complete optical construction about the
    Kα₁ exit line (parallel to +X and passing through its reflection point).
    Positive +90° rotates the original negative-Z Kα₂ split towards +Y.

    The point source is not assigned two emission directions. It emits both
    characteristic wavelengths into a continuum of directions; the Si Bragg
    condition selects the two central incident directions. The common source
    point is derived from the Kα₁ reflection point, Bragg geometry and the
    configured source-to-crystal distance. It is rotated with the monochromator.
    """
    indices = parse_silicon_hkl(hkl)
    selected_wavelengths = molybdenum_kalpha_wavelengths_angstrom(wavelength_source)
    wavelength1 = selected_wavelengths[0] if wavelength_kalpha1_angstrom is None else float(wavelength_kalpha1_angstrom)
    wavelength2 = selected_wavelengths[1] if wavelength_kalpha2_angstrom is None else float(wavelength_kalpha2_angstrom)
    if not all(math.isfinite(value) and value > 0.0 for value in (wavelength1, wavelength2)):
        raise ValueError("Длины волн Mo Kα должны быть положительными и конечными")
    if wavelength1 >= wavelength2:
        raise ValueError("Для дублета Mo ожидается λ(Kα₁) < λ(Kα₂)")

    d_spacing, theta1, theta2, energy1, energy2, lattice_parameter = _xraylib_bragg_data(
        indices, (wavelength1, wavelength2), lattice_parameter_angstrom, cell_source
    )
    alpha_deg = float(asymmetry_deg)
    roll_deg_value = float(roll_deg)
    if not math.isfinite(alpha_deg) or not math.isfinite(roll_deg_value):
        raise ValueError("Асимметрия α и поворот монохроматора должны быть конечными")
    alpha = math.radians(alpha_deg)
    roll = math.radians(roll_deg_value)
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
    p1 = beam - np.array((sample_distance, 0.0, 0.0), dtype=float)

    # Local X-Z dispersion plane; directions follow the vector Bragg/reflection
    # condition. Kα1 is the fixed +X reference reflected direction.
    plane_angle = theta1
    phi_i1 = 2.0 * theta1
    phi_i2 = theta1 + theta2
    phi_f1 = 0.0
    phi_f2 = theta1 - theta2
    ki1_2d = _unit2(phi_i1)
    ki2_2d = _unit2(phi_i2)
    kf1_2d = _unit2(phi_f1)
    kf2_2d = _unit2(phi_f2)
    source_xz = np.array((p1[0], p1[2]), dtype=float) - source_distance * ki1_2d

    # The cut surface differs from the reflecting lattice planes by alpha.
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

    source_local = np.array((source_xz[0], beam[1], source_xz[1]), dtype=float)
    p2_local = np.array((p2_xz[0], beam[1], p2_xz[1]), dtype=float)
    ki1_local = np.array((ki1_2d[0], 0.0, ki1_2d[1]), dtype=float)
    ki2_local = np.array((ki2_2d[0], 0.0, ki2_2d[1]), dtype=float)
    kf1_local = np.array((kf1_2d[0], 0.0, kf1_2d[1]), dtype=float)
    kf2_local = np.array((kf2_2d[0], 0.0, kf2_2d[1]), dtype=float)
    tangent_local = np.array((surface_tangent_2d[0], 0.0, surface_tangent_2d[1]), dtype=float)
    normal_local = np.array((-surface_tangent_2d[1], 0.0, surface_tangent_2d[0]), dtype=float)
    plane_tangent_local = np.array((math.cos(plane_angle), 0.0, math.sin(plane_angle)), dtype=float)
    centre_local = 0.5 * (p1 + p2_local)
    ey = np.array((0.0, 1.0, 0.0), dtype=float)
    vertices_local = np.asarray([
        centre_local - 0.5 * plate_length * tangent_local - 0.5 * plate_width * ey - 0.5 * plate_thickness * normal_local,
        centre_local + 0.5 * plate_length * tangent_local - 0.5 * plate_width * ey - 0.5 * plate_thickness * normal_local,
        centre_local + 0.5 * plate_length * tangent_local + 0.5 * plate_width * ey - 0.5 * plate_thickness * normal_local,
        centre_local - 0.5 * plate_length * tangent_local + 0.5 * plate_width * ey - 0.5 * plate_thickness * normal_local,
        centre_local - 0.5 * plate_length * tangent_local - 0.5 * plate_width * ey + 0.5 * plate_thickness * normal_local,
        centre_local + 0.5 * plate_length * tangent_local - 0.5 * plate_width * ey + 0.5 * plate_thickness * normal_local,
        centre_local + 0.5 * plate_length * tangent_local + 0.5 * plate_width * ey + 0.5 * plate_thickness * normal_local,
        centre_local - 0.5 * plate_length * tangent_local + 0.5 * plate_width * ey + 0.5 * plate_thickness * normal_local,
    ], dtype=float)

    # Find the two exit intersections with the existing sample reference plane.
    def at_beam_plane(point: np.ndarray, direction: np.ndarray) -> np.ndarray:
        if direction[0] <= _EPS:
            raise ValueError("Выходящий луч должен иметь положительную компоненту LAB X")
        distance = (beam[0] - point[0]) / direction[0]
        if distance <= 0.0:
            raise ValueError("Плоскость образца расположена не по ходу выходящего луча")
        return point + distance * direction

    end1_local = at_beam_plane(p1, kf1_local)
    end2_local = at_beam_plane(p2_local, kf2_local)

    # Rotate every optical point/vector with one proper SO(3) rotation about
    # the Kα1 exit line. This moves the source and Si plate consistently.
    rotation = _rotation_about_x(roll)

    def rotate_point(point: np.ndarray) -> np.ndarray:
        return p1 + rotation @ (np.asarray(point, dtype=float) - p1)

    def rotate_vector(vector: np.ndarray) -> np.ndarray:
        return rotation @ np.asarray(vector, dtype=float)

    source = rotate_point(source_local)
    p2 = rotate_point(p2_local)
    tangent = rotate_vector(tangent_local)
    normal = rotate_vector(normal_local)
    plane_tangent = rotate_vector(plane_tangent_local)
    dispersion_direction = rotate_vector(np.array((0.0, 0.0, 1.0), dtype=float))
    ki1 = rotate_vector(ki1_local)
    ki2 = rotate_vector(ki2_local)
    kf1 = rotate_vector(kf1_local)
    kf2 = rotate_vector(kf2_local)
    centre = rotate_point(centre_local)
    vertices = np.asarray([rotate_point(vertex) for vertex in vertices_local], dtype=float)
    end1 = beam.copy()  # the Kα1 exit line is the rotation axis and remains exact
    end2 = rotate_point(end2_local)

    sin_in_1 = math.sin(theta1 - alpha)
    sin_out_1 = math.sin(theta1 + alpha)
    sin_in_2 = math.sin(theta2 - alpha)
    sin_out_2 = math.sin(theta2 + alpha)
    if min(sin_in_1, sin_out_1, sin_in_2, sin_out_2) <= 0.0:
        raise ValueError("Невозможные углы падения/выхода относительно поверхности при данной α")

    return SiliconBraggRayTrace(
        hkl=indices,
        d_spacing_angstrom=float(d_spacing),
        theta_kalpha1_deg=math.degrees(theta1),
        theta_kalpha2_deg=math.degrees(theta2),
        energy_kalpha1_kev=float(energy1),
        energy_kalpha2_kev=float(energy2),
        wavelength_kalpha1_angstrom=float(wavelength1),
        wavelength_kalpha2_angstrom=float(wavelength2),
        spectral_source=normalize_molybdenum_wavelength_source(wavelength_source),
        cell_source=str(cell_source),
        lattice_parameter_angstrom=float(lattice_parameter),
        asymmetry_deg=alpha_deg,
        roll_deg=roll_deg_value,
        asymmetry_factor_magnitude=float(sin_in_1 / sin_out_1),
        asymmetry_factor_kalpha2_magnitude=float(sin_in_2 / sin_out_2),
        plane_angle_deg=math.degrees(plane_angle),
        surface_angle_deg=math.degrees(surface_angle),
        source_point=source,
        reflection_point_kalpha1=p1.copy(),
        reflection_point_kalpha2=p2,
        surface_center=centre,
        surface_tangent=tangent,
        surface_normal=normal,
        plane_tangent=plane_tangent,
        dispersion_direction=dispersion_direction,
        incident_direction_kalpha1=ki1,
        incident_direction_kalpha2=ki2,
        exit_direction_kalpha1=kf1,
        exit_direction_kalpha2=kf2,
        exit_endpoint_kalpha1=end1,
        exit_endpoint_kalpha2=end2,
        crystal_vertices=vertices,
        surface_offset_kalpha2_mm=float(surface_offset),
    )
