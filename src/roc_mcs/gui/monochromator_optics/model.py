from __future__ import annotations

"""Pure configuration and aperture-aware post-monochromator ray model.

Coordinate convention:
    +X: output-beam propagation; this is LEFT on drawing 2_1_33.
    +Y: transverse direction in the monochromator roll plane.
    +Z: vertical direction in the unrolled diffraction plane.

The actual Bragg vectors, crystal pose, K-alpha source point and central rays
are delegated to ``silicon_monochromator.trace_silicon_bragg_monochromator``.
This module only places the drawing envelope and performs ray/plane/aperture
intersections in that same LAB frame.
"""

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

import numpy as np

from roc_mcs.diffraction_geometry.silicon_monochromator import (
    parse_silicon_hkl,
    trace_silicon_bragg_monochromator,
)
from roc_mcs.diffraction_geometry.xray_tube_source import INSTALLED_XRAY_TUBE, tube_profile_summary
from roc_mcs.diffraction_geometry.source_model import ProjectedSpot, SourceFrame, projected_spot
from .finite_beam import FiniteBeamResult, calculate_finite_beam
from .apertures import capsule_mask
from roc_mcs.diffraction_geometry.source_model import Profile1D, SourceConfig

_EPS = 1.0e-12


@dataclass(frozen=True)
class MonochromatorOpticsConfig:
    """Editable optical and drawing-envelope parameters, all lengths in mm."""

    # HKL and |α| are inherited from the project nominal setup.  The signed
    # alpha branch is selected against the supplied direct-beam frame for the
    # current 80 mm source-to-crystal datum; the legacy project config is not
    # edited by this standalone model.
    hkl: str = "440"
    asymmetry_deg: float = -20.713270835304993
    roll_deg: float = 90.0
    source_to_crystal_mm: float = 80.0
    crystal_to_reference_mm: float = 250.0
    crystal_length_mm: float = 36.0
    crystal_thickness_mm: float = 3.0
    crystal_width_mm: float = 20.0
    wavelength_source: str = "oxford_xcalibur"
    cell_source: str = "nist_codata_2018"

    # Physical anode take-off alpha. 6° is a published reference analogue;
    # it is not asserted as metrology of the installed tube. The old 3°
    # project-pitch field lives separately in InstrumentGeometry.
    takeoff_angle_deg: float = 6.0

    # Finite-focus and ideal dynamical Darwin model. The source dimensions are
    # inherited from the project tube preset; the transverse intensity shape
    # remains a declared model choice rather than a measured tube map.
    finite_beam_enabled: bool = True
    source_spot_profile: str = "uniform"
    source_focus_azimuth_deg: float = 0.0
    # J-Lab finite-anode source model. Physical dimensions are inherited from
    # the OD 2275/20 hardware profile; alpha, beta and gamma are loaded from
    # fixed installation geometry. Profile supports are the real anode dimensions,
    # while FWHM values are independent measured/statistical parameters and are
    # required for non-uniform profiles. The selected output window is unverified.
    source_focus_view: str = "line"
    source_view_azimuth_deg: float | None = 90.0
    source_long_profile_kind: str | None = None
    source_short_profile_kind: str | None = None
    source_long_profile_fwhm_mm: float = 0.0
    source_short_profile_fwhm_mm: float = 0.0
    source_long_profile_exponent: float = 4.0
    source_short_profile_exponent: float = 4.0
    source_angular_law: str = "isotropic_per_sr"
    source_angular_power: float = 1.0
    source_self_absorption_tau: float = 0.0
    # Deprecated tensor-grid settings retained only to load earlier JSON files.
    # The finite-source engine now uses randomized Sobol phase-space integration.
    source_quadrature_order: int = 5
    angular_quadrature_order: int = 9
    sagittal_quadrature_order: int = 9
    phase_space_power: int = 14
    phase_space_replicates: int = 16
    phase_space_seed: int = 20261223
    darwin_span: float = 12.0
    polarization: str = "unpolarized"

    # Simplified assembly envelope from the supplied assembly sheets. Some
    # source dimensions are reference dimensions; this is not a full CAD solid.
    housing_outer_diameter_mm: float = 103.0
    housing_height_mm: float = 71.5
    housing_cover_width_mm: float = 62.0
    collimator_start_x_mm: float = 96.0
    collimator_length_mm: float = 255.0
    collimator_bore_diameter_mm: float = 18.0
    collimator_outer_diameter_mm: float = 24.0

    # The drawing dimensions 95* and the transition-port location set X=95 mm.
    # A 2 mm adapter depth is a visible/assembly reconstruction assumption;
    # hence the straight circular tube starts at its rear face, X=96 mm.
    # Its ~255 mm length is recovered from the drawing scale (not dimensioned
    # as a single size) and must remain tagged as an estimate.
    slit_position_x_mm: float = 95.0
    slit_opening_y_mm: float = 10.0
    slit_opening_z_mm: float = 27.0
    slit_center_y_mm: float = 0.0
    slit_center_z_mm: float = 0.0

    # Position of the optical subsystem (crystal/source) relative to the mechanical
    # housing axis. The housing, slit and collimator remain fixed at the drawing datum.
    crystal_offset_x_mm: float = 0.0
    crystal_offset_y_mm: float = 0.0
    crystal_offset_z_mm: float = 0.0

    # Detector-plane model. The 450 mm starting value is inferred from the
    # existing 250 mm mono-to-sample + 200 mm sample-to-detector geometry;
    # detector roll is calibrated from the supplied direct-beam Event frame.
    detector_distance_mm: float = 450.0
    detector_pixel_pitch_mm: float = 0.055
    detector_pixels_x: int = 256
    detector_pixels_y: int = 256
    detector_roll_deg: float = 2.897327318354585
    detector_column_sign: int = 1
    detector_apply_collimator: bool = True

    def __post_init__(self) -> None:
        hkl = parse_silicon_hkl(self.hkl)
        object.__setattr__(self, "hkl", "".join(str(v) for v in hkl))

        numeric_fields = (
            "asymmetry_deg", "roll_deg", "source_to_crystal_mm",
            "crystal_to_reference_mm", "crystal_length_mm", "crystal_thickness_mm",
            "crystal_width_mm", "takeoff_angle_deg", "housing_outer_diameter_mm",
            "housing_height_mm", "housing_cover_width_mm", "collimator_start_x_mm",
            "collimator_length_mm",
            "collimator_bore_diameter_mm", "collimator_outer_diameter_mm",
            "slit_position_x_mm", "slit_opening_y_mm", "slit_opening_z_mm",
            "slit_center_y_mm", "slit_center_z_mm", "crystal_offset_x_mm",
            "crystal_offset_y_mm", "crystal_offset_z_mm",
            "source_focus_azimuth_deg", "darwin_span", "detector_distance_mm",
            "detector_pixel_pitch_mm", "detector_roll_deg",
        )
        for name in numeric_fields:
            value = getattr(self, name)
            if isinstance(value, bool):
                raise ValueError(f"{name} не может быть логическим значением")
            try:
                converted = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} должен быть числом") from exc
            if not math.isfinite(converted):
                raise ValueError(f"{name} должен быть конечным числом")
            object.__setattr__(self, name, converted)

        positive = {
            "source_to_crystal_mm": self.source_to_crystal_mm,
            "crystal_to_reference_mm": self.crystal_to_reference_mm,
            "crystal_length_mm": self.crystal_length_mm,
            "crystal_thickness_mm": self.crystal_thickness_mm,
            "crystal_width_mm": self.crystal_width_mm,
            "takeoff_angle_deg": self.takeoff_angle_deg,
            "housing_outer_diameter_mm": self.housing_outer_diameter_mm,
            "housing_height_mm": self.housing_height_mm,
            "housing_cover_width_mm": self.housing_cover_width_mm,
            "collimator_start_x_mm": self.collimator_start_x_mm,
            "collimator_length_mm": self.collimator_length_mm,
            "collimator_bore_diameter_mm": self.collimator_bore_diameter_mm,
            "collimator_outer_diameter_mm": self.collimator_outer_diameter_mm,
            "slit_position_x_mm": self.slit_position_x_mm,
            "slit_opening_y_mm": self.slit_opening_y_mm,
            "slit_opening_z_mm": self.slit_opening_z_mm,
            "detector_distance_mm": self.detector_distance_mm,
            "detector_pixel_pitch_mm": self.detector_pixel_pitch_mm,
        }
        for name, value in positive.items():
            v = float(value)
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{name} должен быть положительным конечным числом")
        finite = {
            "asymmetry_deg": self.asymmetry_deg,
            "roll_deg": self.roll_deg,
            "slit_center_y_mm": self.slit_center_y_mm,
            "slit_center_z_mm": self.slit_center_z_mm,
            "crystal_offset_x_mm": self.crystal_offset_x_mm,
            "crystal_offset_y_mm": self.crystal_offset_y_mm,
            "crystal_offset_z_mm": self.crystal_offset_z_mm,
            "source_focus_azimuth_deg": self.source_focus_azimuth_deg,
            "source_long_profile_fwhm_mm": self.source_long_profile_fwhm_mm,
            "source_short_profile_fwhm_mm": self.source_short_profile_fwhm_mm,
            "source_long_profile_exponent": self.source_long_profile_exponent,
            "source_short_profile_exponent": self.source_short_profile_exponent,
            "source_angular_power": self.source_angular_power,
            "source_self_absorption_tau": self.source_self_absorption_tau,
            "detector_roll_deg": self.detector_roll_deg,
        }
        for name, value in finite.items():
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} должен быть конечным числом")
        # Legacy values are validated for backward-compatible config loading,
        # but are not used by the Sobol phase-space engine.
        for name in ("source_quadrature_order", "angular_quadrature_order", "sagittal_quadrature_order",
                     "phase_space_power", "phase_space_replicates", "phase_space_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{name} должен быть целым числом")
        if not 1 <= int(self.source_quadrature_order) <= 21:
            raise ValueError("source_quadrature_order должен быть в диапазоне 1…21")
        if not 4 <= int(self.angular_quadrature_order) <= 31:
            raise ValueError("angular_quadrature_order должен быть в диапазоне 4…31")
        if not 4 <= int(self.sagittal_quadrature_order) <= 31:
            raise ValueError("sagittal_quadrature_order должен быть в диапазоне 4…31")
        if not 8 <= int(self.phase_space_power) <= 15:
            raise ValueError("phase_space_power должен быть в диапазоне 8…15")
        if not 2 <= int(self.phase_space_replicates) <= 16:
            raise ValueError("phase_space_replicates должен быть в диапазоне 2…16")
        if not 0 <= int(self.phase_space_seed) <= 2**31 - 1:
            raise ValueError("phase_space_seed должен быть в диапазоне 0…2³¹−1")
        for name in ("source_quadrature_order", "angular_quadrature_order", "sagittal_quadrature_order",
                     "phase_space_power", "phase_space_replicates", "phase_space_seed"):
            object.__setattr__(self, name, int(getattr(self, name)))
        if not isinstance(self.finite_beam_enabled, bool):
            raise ValueError("finite_beam_enabled должен быть логическим значением")
        for name in ("detector_pixels_x", "detector_pixels_y"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or not 1 <= int(value) <= 8192:
                raise ValueError(f"{name} должен быть целым числом 1…8192")
            object.__setattr__(self, name, int(value))
        try:
            detector_sign = int(self.detector_column_sign)
            detector_sign_is_integral = float(self.detector_column_sign) == float(detector_sign)
        except (TypeError, ValueError, OverflowError):
            detector_sign, detector_sign_is_integral = 0, False
        if (isinstance(self.detector_column_sign, bool) or not detector_sign_is_integral
                or detector_sign not in (-1, 1)):
            raise ValueError("detector_column_sign должен быть целым значением -1 или +1")
        object.__setattr__(self, "detector_column_sign", detector_sign)
        if not isinstance(self.detector_apply_collimator, bool):
            raise ValueError("detector_apply_collimator должен быть bool")
        # ``source_spot_profile`` is the legacy shared profile selector. New
        # configs use independent long/short profiles; when those keys are
        # absent, preserve the old selector as an alias for both axes.
        if self.source_spot_profile not in {"uniform", "gaussian"}:
            raise ValueError("source_spot_profile должен быть uniform или gaussian")
        long_kind = self.source_long_profile_kind
        short_kind = self.source_short_profile_kind
        if long_kind is None:
            long_kind = self.source_spot_profile
            object.__setattr__(self, "source_long_profile_kind", long_kind)
        if short_kind is None:
            short_kind = self.source_spot_profile
            object.__setattr__(self, "source_short_profile_kind", short_kind)
        allowed_profiles = {"uniform", "gaussian", "super_gaussian"}
        if long_kind not in allowed_profiles or short_kind not in allowed_profiles:
            raise ValueError("Профили длинной/короткой осей должны быть uniform, gaussian или super_gaussian")
        if long_kind != "uniform" and float(self.source_long_profile_fwhm_mm) <= 0.0:
            # Backward-compatibility for older saved files that selected a
            # shared Gaussian profile. Their historical FWHM was the full
            # projected source width, so retain that interpretation only for
            # the legacy shared selector. New per-axis profile controls must
            # provide independent FWHM values explicitly.
            if self.source_long_profile_kind == self.source_spot_profile and self.source_spot_profile == "gaussian":
                object.__setattr__(self, "source_long_profile_fwhm_mm", 0.0)
            else:
                raise ValueError("Для профиля длинной оси задайте положительный измеренный FWHM")
        if short_kind != "uniform" and float(self.source_short_profile_fwhm_mm) <= 0.0:
            if self.source_short_profile_kind == self.source_spot_profile and self.source_spot_profile == "gaussian":
                object.__setattr__(self, "source_short_profile_fwhm_mm", 0.0)
            else:
                raise ValueError("Для профиля короткой оси задайте положительный измеренный FWHM")
        for name in ("source_long_profile_exponent", "source_short_profile_exponent"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or not 2.0 <= value <= 16.0:
                raise ValueError(f"{name} должен лежать в диапазоне [2, 16]")
        if self.source_focus_view not in {"point", "line", "custom"}:
            raise ValueError("source_focus_view должен быть point, line или custom")
        if self.source_focus_view == "custom" and self.source_view_azimuth_deg is None:
            raise ValueError("Для custom source_focus_view задайте source_view_azimuth_deg")
        if self.source_view_azimuth_deg is not None and not math.isfinite(float(self.source_view_azimuth_deg)):
            raise ValueError("source_view_azimuth_deg должен быть конечным числом")
        if self.source_angular_law not in {"isotropic_per_sr", "cosine_power"}:
            raise ValueError("source_angular_law должен быть isotropic_per_sr или cosine_power")
        if float(self.source_angular_power) < 0.0 or float(self.source_self_absorption_tau) < 0.0:
            raise ValueError("Параметры углового закона источника и самопоглощения не могут быть отрицательными")
        if not all(math.isfinite(float(v)) for v in (
            self.source_angular_power, self.source_self_absorption_tau,
            self.source_long_profile_fwhm_mm, self.source_short_profile_fwhm_mm,
            self.source_long_profile_exponent, self.source_short_profile_exponent,
        )):
            raise ValueError("Параметры профиля/излучения источника должны быть конечными")
        if self.polarization not in {"unpolarized", "sigma", "pi"}:
            raise ValueError("polarization должен быть unpolarized, sigma или pi")
        if not 2.0 < self.darwin_span <= 100.0:
            raise ValueError("darwin_span должен быть в диапазоне (2, 100]")
        if self.collimator_outer_diameter_mm <= self.collimator_bore_diameter_mm:
            raise ValueError("Наружный диаметр трубы должен быть больше диаметра прохода")
        if self.slit_opening_y_mm > self.slit_opening_z_mm:
            raise ValueError("Для вертикального капсульного окна высота должна быть не меньше ширины")
        tube_start = self.collimator_start_x_mm
        tube_end = tube_start + self.collimator_length_mm
        if not (0.0 < self.slit_position_x_mm < tube_start < tube_end):
            raise ValueError("Плоскость переходного окна должна находиться перед прямой трубой и её выходом")
        if not 0.0 < self.takeoff_angle_deg < 90.0:
            raise ValueError("Угол выхода трубки должен лежать между 0° и 90°")
        if self.wavelength_source not in {"oxford_xcalibur", "xraylib"}:
            raise ValueError("Источник длин волн должен быть oxford_xcalibur или xraylib")
        if self.cell_source not in {"nist_codata_2018", "xraylib_database"}:
            raise ValueError("Источник параметра решётки должен быть nist_codata_2018 или xraylib_database")

    def source_model_config(self) -> SourceConfig:
        """Return the validated finite-anode source submodel for this setup."""
        long_kind = str(self.source_long_profile_kind)
        short_kind = str(self.source_short_profile_kind)
        legacy_gaussian = (
            self.source_spot_profile == "gaussian"
            and self.source_long_profile_fwhm_mm == 0.0
            and self.source_short_profile_fwhm_mm == 0.0
        )
        if legacy_gaussian:
            # Historical compatibility: the old code used an unbounded
            # Gaussian in the already projected plane. Keep that branch only
            # for old configurations. The migrated profile remains clearly
            # identified in the calculation summary.
            long_profile = Profile1D("uniform")
            short_profile = Profile1D("uniform")
        else:
            long_profile = Profile1D(
                long_kind,
                None if long_kind == "uniform" else float(self.source_long_profile_fwhm_mm),
                float(self.source_long_profile_exponent),
            )
            short_profile = Profile1D(
                short_kind,
                None if short_kind == "uniform" else float(self.source_short_profile_fwhm_mm),
                float(self.source_short_profile_exponent),
            )
        tube = INSTALLED_XRAY_TUBE
        return SourceConfig(
            tube_label=(f"{tube.manufacturer} {tube.model_code} · установленный профиль; "
                        "сверить маркировку"),
            target_material=tube.anode_material,
            focal_long_mm=float(tube.physical_focus_long_mm),
            focal_short_mm=float(tube.physical_focus_short_mm),
            takeoff_angle_deg=float(self.takeoff_angle_deg),
            focus_view=self.source_focus_view,
            view_azimuth_deg=(
                float(self.source_view_azimuth_deg)
                if self.source_focus_view == "custom" else None
            ),
            # The central Bragg ray is already fixed by the crystal ray tracer.
            # A free 3-angle source pose would over-parameterize the remaining
            # orientation about that ray; the one identifiable mount DOF is
            # source_focus_azimuth_deg, passed to build_frame_aligned below.
            world_rotation_deg=(0.0, 0.0, 0.0),
            long_profile=long_profile,
            short_profile=short_profile,
            angular_law=self.source_angular_law,
            angular_power=float(self.source_angular_power),
            self_absorption_tau=float(self.source_self_absorption_tau),
        )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "MonochromatorOpticsConfig":
        if not isinstance(values, Mapping):
            raise TypeError("Конфигурация должна быть отображением ключ → значение")
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError("Неизвестные параметры конфигурации: " + ", ".join(sorted(map(str, unknown))))
        selected = {key: values[key] for key in allowed if key in values}
        # Old versions had one shared, unbounded Gaussian selected by
        # ``source_spot_profile``. Preserve that legacy branch on load; new
        # configs select finite-support profiles independently per anode axis.
        if "source_long_profile_kind" not in values and "source_short_profile_kind" not in values:
            if values.get("source_spot_profile", "uniform") == "gaussian":
                selected["source_long_profile_kind"] = "gaussian"
                selected["source_short_profile_kind"] = "gaussian"
                selected["source_long_profile_fwhm_mm"] = 0.0
                selected["source_short_profile_fwhm_mm"] = 0.0
        return cls(**selected)


@dataclass(frozen=True)
class OpticalRay:
    """A characteristic-line central ray and its stop/acceptance diagnostics."""

    name: str
    wavelength_angstrom: float
    energy_kev: float
    source_point: np.ndarray
    crystal_point: np.ndarray
    direction: np.ndarray
    slit_point: np.ndarray
    reference_point: np.ndarray
    slit_y_offset_mm: float
    slit_z_offset_mm: float
    tube_clearance_mm: float
    passes_slit: bool
    passes_collimator: bool

    @property
    def passes_system(self) -> bool:
        return self.passes_slit and self.passes_collimator


@dataclass(frozen=True)
class MonochromatorOpticsResult:
    """Complete immutable output of one central-ray calculation."""

    config: MonochromatorOpticsConfig
    bragg_trace: Any
    rays: tuple[OpticalRay, ...]
    focal_spot_short_mm: float
    focal_spot_long_mm: float
    source_description: str
    source_frame: SourceFrame | None = None
    source_patch_corners_world_mm: np.ndarray | None = None
    source_projected_corners_uv_mm: np.ndarray | None = None
    source_projected_spot: ProjectedSpot | None = None
    finite_beam: FiniteBeamResult | None = None
    slit_is_drawing_defined: bool = True
    crystal_datum_is_drawing_defined: bool = False
    collimator_start_is_drawing_defined: bool = False
    collimator_length_is_drawing_defined: bool = False
    collimator_diameters_are_drawing_defined: bool = True

    @property
    def angular_separation_arcsec(self) -> float:
        return float(self.bragg_trace.exit_separation_arcsec)

    @property
    def sample_plane_separation_mm(self) -> tuple[float, float, float]:
        value = np.asarray(self.bragg_trace.sample_plane_separation_mm, dtype=float)
        return tuple(float(x) for x in value)


def _intersect_x_plane(origin: np.ndarray, direction: np.ndarray, x_mm: float) -> np.ndarray:
    dx = float(direction[0])
    if abs(dx) <= _EPS:
        raise ValueError("Выходящий луч параллелен плоскости щели X=const")
    t = (float(x_mm) - float(origin[0])) / dx
    if t < -_EPS:
        raise ValueError("Плоскость щели расположена позади точки отражения")
    return np.asarray(origin, dtype=float) + max(0.0, t) * np.asarray(direction, dtype=float)


def _tube_clearance(
    origin: np.ndarray,
    direction: np.ndarray,
    config: MonochromatorOpticsConfig,
) -> float:
    """Minimum radial clearance at both ends of a straight cylindrical bore.

    For a straight ray and a circular cross-section centred on the X axis,
    radial distance is a convex function of X, so its maximum on a finite
    segment occurs at an endpoint. Checking both ends is therefore sufficient.
    """
    radius = config.collimator_bore_diameter_mm / 2.0
    tube_start_x = config.collimator_start_x_mm
    tube_end_x = tube_start_x + config.collimator_length_mm
    origin_x = float(origin[0])
    if float(direction[0]) <= _EPS:
        raise ValueError("Выходящий луч должен иметь положительную компоненту X")
    if origin_x >= tube_end_x - _EPS:
        raise ValueError(
            "Точка отражения находится за выходным торцом коллиматора; "
            "проверьте смещение кристалла относительно корпуса"
        )
    # If the reflection point is already inside the cylindrical envelope, the
    # physically relevant segment begins there rather than behind the ray.
    segment_start_x = max(tube_start_x, origin_x)
    p_start = _intersect_x_plane(origin, direction, segment_start_x)
    p_end = _intersect_x_plane(origin, direction, tube_end_x)
    r_start = math.hypot(float(p_start[1]), float(p_start[2]))
    r_end = math.hypot(float(p_end[1]), float(p_end[2]))
    return radius - max(r_start, r_end)


def calculate_optics(
    config: MonochromatorOpticsConfig, *, compute_backend: str = "auto", cancel_event=None,
    ray_chunk_callback=None, replicate_complete_callback=None,
    finite_beam_chunk_size: int = 4096, progress_callback=None,
) -> MonochromatorOpticsResult:
    """Calculate Mo Kα₁/Kα₂ central rays and their transmission through the transition port.

    The outgoing Kα₁ line is defined as +X. ``crystal_to_reference_mm`` sets
    the downstream reference plane used by the existing ray tracer; by choosing
    the reference point at (L,0,0), the first reflection point is the optical
    origin (0,0,0). The drawing housing and collimator are then placed around
    this optical origin. Their alignment is an explicit first-stage datum,
    not a verified crystal-to-housing location.
    """
    if not isinstance(config, MonochromatorOpticsConfig):
        raise TypeError("calculate_optics ожидает MonochromatorOpticsConfig")

    reference = np.array((config.crystal_to_reference_mm, 0.0, 0.0), dtype=float)
    trace = trace_silicon_bragg_monochromator(
        beam_point=reference,
        hkl=config.hkl,
        asymmetry_deg=config.asymmetry_deg,
        roll_deg=config.roll_deg,
        source_to_crystal_mm=config.source_to_crystal_mm,
        crystal_to_sample_mm=config.crystal_to_reference_mm,
        crystal_length_mm=config.crystal_length_mm,
        crystal_thickness_mm=config.crystal_thickness_mm,
        crystal_width_mm=config.crystal_width_mm,
        wavelength_source=config.wavelength_source,
        cell_source=config.cell_source,
    )

    source_shift = np.array((
        config.crystal_offset_x_mm,
        config.crystal_offset_y_mm,
        config.crystal_offset_z_mm,
    ), dtype=float)
    # The optical subsystem is offset relative to the housing. The aperture and
    # collimator stay fixed in the mechanical housing frame and are tested against
    # the translated optical rays.
    slit_x = config.slit_position_x_mm
    slit_centre_y = config.slit_center_y_mm
    slit_centre_z = config.slit_center_z_mm

    source_model = config.source_model_config()
    incident_k1 = np.asarray(trace.incident_direction_kalpha1, dtype=float)
    incident_k1 /= np.linalg.norm(incident_k1)
    lattice_normal = np.asarray(trace.incident_direction_kalpha1, dtype=float) - np.asarray(
        trace.exit_direction_kalpha1, dtype=float,
    )
    lattice_normal /= np.linalg.norm(lattice_normal)
    meridional = lattice_normal - float(np.dot(lattice_normal, incident_k1)) * incident_k1
    meridional /= np.linalg.norm(meridional)
    sagittal = np.cross(incident_k1, meridional)
    sagittal /= np.linalg.norm(sagittal)
    source_center = np.asarray(trace.source_point, dtype=float) + source_shift
    source_frame = source_model.build_frame_aligned(
        incident_k1, meridional, sagittal,
        center_world_mm=source_center,
        focus_azimuth_deg=float(config.source_focus_azimuth_deg),
    )
    source_projection = projected_spot(source_model, source_frame)
    spot_short = source_projection.short_edge_length_mm
    spot_long = source_projection.long_edge_length_mm
    rays: list[OpticalRay] = []
    definitions = (
        ("Kα₁", trace.wavelength_kalpha1_angstrom, trace.energy_kalpha1_kev,
         trace.source_point, trace.reflection_point_kalpha1, trace.exit_direction_kalpha1,
         trace.exit_endpoint_kalpha1),
        ("Kα₂", trace.wavelength_kalpha2_angstrom, trace.energy_kalpha2_kev,
         trace.source_point, trace.reflection_point_kalpha2, trace.exit_direction_kalpha2,
         trace.exit_endpoint_kalpha2),
    )
    for name, wavelength, energy, source, crystal_point, direction, reference_point in definitions:
        p_source = np.asarray(source, dtype=float) + source_shift
        p_crystal = np.asarray(crystal_point, dtype=float) + source_shift
        d = np.asarray(direction, dtype=float)
        p_slit = _intersect_x_plane(p_crystal, d, slit_x)
        y_offset = float(p_slit[1] - slit_centre_y)
        z_offset = float(p_slit[2] - slit_centre_z)
        passes_slit = bool(capsule_mask(
            y_offset, z_offset,
            config.slit_opening_y_mm, config.slit_opening_z_mm,
            tolerance_mm=_EPS,
        ))
        clearance = _tube_clearance(p_crystal, d, config)
        p_ref = np.asarray(reference_point, dtype=float) + source_shift
        rays.append(OpticalRay(
            name=name,
            wavelength_angstrom=float(wavelength),
            energy_kev=float(energy),
            source_point=p_source,
            crystal_point=p_crystal,
            direction=d.copy(),
            slit_point=p_slit,
            reference_point=p_ref,
            slit_y_offset_mm=y_offset,
            slit_z_offset_mm=z_offset,
            tube_clearance_mm=float(clearance),
            passes_slit=bool(passes_slit),
            passes_collimator=bool(clearance >= -_EPS),
        ))

    finite_beam = calculate_finite_beam(
        trace=trace,
        config=config,
        focal_spot_short_mm=float(spot_short),
        focal_spot_long_mm=float(spot_long),
        source_frame=source_frame,
        compute_backend=compute_backend,
        cancel_event=cancel_event,
        ray_chunk_callback=ray_chunk_callback,
        replicate_complete_callback=replicate_complete_callback,
        finite_beam_chunk_size=finite_beam_chunk_size,
        progress_callback=progress_callback,
    )

    return MonochromatorOpticsResult(
        config=config,
        bragg_trace=trace,
        rays=tuple(rays),
        focal_spot_short_mm=float(spot_short),
        focal_spot_long_mm=float(spot_long),
        source_description=(
            tube_profile_summary()
            + " · физическая геометрия анодного пятна; профиль и закон излучения заданы в настройках"
        ),
        source_frame=source_frame,
        source_patch_corners_world_mm=source_projection.corners_world_mm.copy(),
        source_projected_corners_uv_mm=source_projection.corners_uv_mm.copy(),
        source_projected_spot=source_projection,
        finite_beam=finite_beam,
        slit_is_drawing_defined=True,
        crystal_datum_is_drawing_defined=False,
        collimator_start_is_drawing_defined=False,
        collimator_length_is_drawing_defined=False,
        collimator_diameters_are_drawing_defined=True,
    )


def config_from_mapping(values: Mapping[str, Any]) -> MonochromatorOpticsConfig:
    return MonochromatorOpticsConfig.from_mapping(values)


def config_from_installation_mappings(
    optics_values: Mapping[str, Any],
    instrument_geometry_values: Mapping[str, Any],
) -> MonochromatorOpticsConfig:
    """Load optics parameters while taking physical source geometry from the installation.

    ``instrument_kinematics_nominal.json`` is authoritative for the installed
    tube's take-off angle and mounting azimuth.  The optics JSON still stores
    mirrored values for portability/backwards compatibility, but those values
    must not silently diverge from the fixed-geometry settings.
    """
    if not isinstance(optics_values, Mapping) or not isinstance(instrument_geometry_values, Mapping):
        raise TypeError("Обе конфигурации должны быть отображениями JSON-параметров")
    merged = dict(optics_values)
    # Never map the historical 3° project pitch to the physical anode alpha.
    # Older installation JSON files without the new keys receive the same
    # explicitly unverified reference priors as the migrated geometry model.
    alpha = instrument_geometry_values.get("source_anode_takeoff_angle_deg", 6.0)
    beta = instrument_geometry_values.get("source_focus_beta_deg", 90.0)
    gamma = instrument_geometry_values.get("monochromator_focus_azimuth_deg",
                                            merged.get("source_focus_azimuth_deg", 0.0))
    beta = float(beta)
    if not math.isfinite(beta) or not 0.0 <= beta <= 180.0:
        raise ValueError("source_focus_beta_deg должен лежать в диапазоне 0…180°")
    # The spot axes are unoriented lines. beta=180° is exactly the same
    # physical rectangle/profile orientation as beta=0°. Canonicalize it.
    beta = beta % 180.0
    merged["takeoff_angle_deg"] = alpha
    merged["source_view_azimuth_deg"] = beta
    if math.isclose(beta, 0.0, rel_tol=0.0, abs_tol=1.0e-12):
        merged["source_focus_view"] = "point"
    elif math.isclose(beta, 90.0, rel_tol=0.0, abs_tol=1.0e-12):
        merged["source_focus_view"] = "line"
    else:
        merged["source_focus_view"] = "custom"
    merged["source_focus_azimuth_deg"] = gamma
    return config_from_mapping(merged)


def config_to_mapping(config: MonochromatorOpticsConfig) -> dict[str, Any]:
    if not isinstance(config, MonochromatorOpticsConfig):
        raise TypeError("config_to_mapping ожидает MonochromatorOpticsConfig")
    return asdict(config)
