"""Deterministic ray-bundle model for an ideal, undeformed single crystal.

This module models geometric transport and the Bragg condition for a single
reciprocal-lattice vector. It is deliberately not a dynamical-diffraction
solver: the finite rocking acceptance is an explicit Gaussian model input.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal

import numpy as np

from .kinematics import (
    CellGeometry, MotorAxis, SampleOrientation, apply_motor_angles, build_cell_geometry,
    build_sample_orientation, rotation_matrix,
)
from .sample_volume import (
    gauss_legendre_path_quadrature,
    intersect_rays_with_sample_slab,
)
from .beam_profiles import profile_quantile, profile_quadrature, validate_profile

_PROFILE = Literal["gaussian", "uniform"]
_SAMPLING_METHOD = Literal["tensor_gauss", "sobol_qmc"]
_ROTATION_ORDER = Literal["omega_outer", "azimuth_outer"]
FINITE_THICKNESS_QUADRATURE_ORDER = 7
_AXIS_FRAME = Literal["lab", "stage", "sample"]
_ARCSEC_PER_RAD = 180.0 * 3600.0 / math.pi
_ARCSEC_PER_MRAD = _ARCSEC_PER_RAD / 1000.0
_TOL = 1.0e-12


def _unit(vector: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name}: нужен конечный 3-вектор")
    norm = float(np.linalg.norm(vector))
    if norm <= _TOL:
        raise ValueError(f"{name}: нулевой вектор")
    return vector / norm


def _validate_hkl(hkl) -> tuple[int, int, int]:
    values = tuple(hkl)
    if len(values) != 3 or any(isinstance(v, bool) or int(v) != v for v in values):
        raise ValueError("HKL должен содержать три целых индекса")
    result = tuple(int(v) for v in values)
    if result == (0, 0, 0):
        raise ValueError("Рефлекс (000) не определён")
    return result


def _quadrature_1d(order: int, fwhm: float, profile: _PROFILE) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic normalized quadrature for a 1D angular/spatial profile."""
    if isinstance(order, bool) or int(order) != order or not 1 <= int(order) <= 101:
        raise ValueError("Порядок квадратуры должен быть целым числом от 1 до 101")
    width = float(fwhm)
    if not math.isfinite(width) or width < 0.0:
        raise ValueError("Ширина распределения должна быть конечной и неотрицательной")
    if width <= 0.0 or int(order) == 1:
        return np.array([0.0]), np.array([1.0])
    if profile == "gaussian":
        # For a normal distribution, FWHM = 2*sqrt(2*ln(2))*sigma.
        from numpy.polynomial.hermite import hermgauss
        x, weights = hermgauss(int(order))
        sigma = width / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        return math.sqrt(2.0) * sigma * x, weights / math.sqrt(math.pi)
    if profile == "uniform":
        from numpy.polynomial.legendre import leggauss
        x, weights = leggauss(int(order))
        return 0.5 * width * x, 0.5 * weights
    raise ValueError(f"Неизвестный профиль {profile!r}; используйте 'gaussian' или 'uniform'")


@dataclass(frozen=True, slots=True)
class BeamParameters:
    """Incident beam distribution at a reference plane upstream of the sample.

    Divergences and transverse sizes are FWHM for Gaussian profiles; for a
    uniform profile they are full widths of the top-hat distribution. The
    legacy ``gaussian`` model retains its original joint phase-space settings.
    The ``wide_rectangular`` model now accepts independent H/V spatial
    profiles; its angular half-ranges remain uniform for compatibility.
    """

    divergence_h_fwhm_arcsec: float = 30.0
    divergence_v_fwhm_arcsec: float = 30.0
    width_fwhm_mm: float = 8.0
    height_fwhm_mm: float = 8.0
    angular_profile: _PROFILE = "gaussian"
    spatial_profile: _PROFILE = "gaussian"
    sampling_method: _SAMPLING_METHOD = "tensor_gauss"
    angular_order: int = 31
    spatial_order: int = 21
    qmc_power: int = 18
    qmc_seed: int = 1731
    source_distance_mm: float = 250.0
    # Pearson correlations in the Gaussian phase-space marginals:
    # rho_y_alpha_h = corr(y0, alpha_h), rho_z_alpha_v = corr(z0, alpha_v).
    rho_y_alpha_h: float = 0.0
    rho_z_alpha_v: float = 0.0
    # Optional top-hat beam model. Legacy Gaussian fields above remain intact
    # so switching models never overwrites the user's Gaussian configuration.
    beam_model: Literal["gaussian", "wide_rectangular"] = "gaussian"
    wide_width_mm: float = 8.25
    wide_height_mm: float = 14.08
    wide_half_divergence_h_mrad: float = 0.0
    wide_half_divergence_v_mrad: float = 0.0
    wide_profile_azimuth_deg: float = 0.0
    # Independent spatial intensity profiles along the two local transverse
    # axes. Uniform defaults preserve the original wide_rectangular API.
    wide_spatial_profile_h: Literal["gaussian", "super_gaussian", "uniform"] = "uniform"
    wide_spatial_profile_v: Literal["gaussian", "super_gaussian", "uniform"] = "uniform"
    wide_super_gaussian_order_h: float = 4.0
    wide_super_gaussian_order_v: float = 4.0

    def validate(self) -> None:
        values = (
            self.divergence_h_fwhm_arcsec,
            self.divergence_v_fwhm_arcsec,
            self.width_fwhm_mm,
            self.height_fwhm_mm,
            self.source_distance_mm,
        )
        if not all(math.isfinite(float(v)) and float(v) >= 0.0 for v in values):
            raise ValueError("Параметры пучка должны быть конечными и неотрицательными")
        if self.source_distance_mm <= 0.0:
            raise ValueError("Расстояние входной опорной плоскости должно быть положительным")
        if self.beam_model not in {"gaussian", "wide_rectangular"}:
            raise ValueError("Модель пучка должна быть gaussian или wide_rectangular")
        wide_values = (
            self.wide_width_mm, self.wide_height_mm,
            self.wide_half_divergence_h_mrad, self.wide_half_divergence_v_mrad,
            self.wide_profile_azimuth_deg,
        )
        if not all(math.isfinite(float(v)) for v in wide_values):
            raise ValueError("Параметры широкого пучка должны быть конечными")
        if self.wide_width_mm <= 0.0 or self.wide_height_mm <= 0.0:
            raise ValueError("Ширина и высота широкого пучка должны быть положительными")
        if self.wide_half_divergence_h_mrad < 0.0 or self.wide_half_divergence_v_mrad < 0.0:
            raise ValueError("Полурасходимости широкого пучка должны быть неотрицательными")
        validate_profile(
            self.wide_spatial_profile_h, self.wide_super_gaussian_order_h,
            name="Горизонтальный пространственный профиль",
        )
        validate_profile(
            self.wide_spatial_profile_v, self.wide_super_gaussian_order_v,
            name="Вертикальный пространственный профиль",
        )
        for name, rho in (
            ("rho_y_alpha_h", self.rho_y_alpha_h),
            ("rho_z_alpha_v", self.rho_z_alpha_v),
        ):
            if not math.isfinite(float(rho)) or not -1.0 <= float(rho) <= 1.0:
                raise ValueError(f"{name} должен лежать в диапазоне [-1, 1]")
            if float(rho) != 0.0 and self.beam_model == "gaussian":
                if self.angular_profile != "gaussian" or self.spatial_profile != "gaussian":
                    raise ValueError("Ненулевая фазовая корреляция реализована только для Gaussian-профилей")
                if name == "rho_y_alpha_h" and (self.divergence_h_fwhm_arcsec <= 0.0 or self.width_fwhm_mm <= 0.0):
                    raise ValueError("Для rho_y_alpha_h нужны ненулевые H-расходимость и ширина пучка")
                if name == "rho_z_alpha_v" and (self.divergence_v_fwhm_arcsec <= 0.0 or self.height_fwhm_mm <= 0.0):
                    raise ValueError("Для rho_z_alpha_v нужны ненулевые V-расходимость и высота пучка")
        if self.angular_profile not in {"gaussian", "uniform"}:
            raise ValueError("Угловой профиль должен быть gaussian или uniform")
        if self.spatial_profile not in {"gaussian", "uniform"}:
            raise ValueError("Пространственный профиль должен быть gaussian или uniform")
        if self.sampling_method not in {"tensor_gauss", "sobol_qmc"}:
            raise ValueError("Метод распределения лучей: tensor_gauss или sobol_qmc")
        if self.sampling_method == "tensor_gauss":
            _quadrature_1d(self.angular_order, self.divergence_h_fwhm_arcsec, self.angular_profile)
            _quadrature_1d(self.angular_order, self.divergence_v_fwhm_arcsec, self.angular_profile)
            _quadrature_1d(self.spatial_order, self.width_fwhm_mm, self.spatial_profile)
            _quadrature_1d(self.spatial_order, self.height_fwhm_mm, self.spatial_profile)
        else:
            if isinstance(self.qmc_power, bool) or int(self.qmc_power) != self.qmc_power or not 12 <= int(self.qmc_power) <= 20:
                raise ValueError("Sobol QMC: qmc_power должен быть целым числом от 12 до 20")
            if isinstance(self.qmc_seed, bool) or int(self.qmc_seed) != self.qmc_seed or int(self.qmc_seed) < 0:
                raise ValueError("Sobol QMC: seed должен быть неотрицательным целым числом")


@dataclass(frozen=True, slots=True)
class DetectorParameters:
    distance_mm: float = 500.0
    pixels_x: int = 256
    pixels_y: int = 256
    pixel_size_mm: float = 0.15
    two_theta_deg: float | None = None  # None: set to the exact Bragg 2theta
    azimuth_deg: float = 0.0
    psf_sigma_pixels: float = 0.55

    def validate(self) -> None:
        if not math.isfinite(float(self.distance_mm)) or self.distance_mm <= 0.0:
            raise ValueError("Расстояние до детектора должно быть положительным")
        for name, value in (("pixels_x", self.pixels_x), ("pixels_y", self.pixels_y)):
            if isinstance(value, bool) or int(value) != value or not 16 <= int(value) <= 2048:
                raise ValueError(f"{name}: допустим диапазон 16…2048")
        if not math.isfinite(float(self.pixel_size_mm)) or self.pixel_size_mm <= 0.0:
            raise ValueError("Размер пикселя должен быть положительным")
        if not math.isfinite(float(self.azimuth_deg)):
            raise ValueError("Азимут детектора должен быть конечным")
        if self.two_theta_deg is not None and (
            not math.isfinite(float(self.two_theta_deg)) or not 0.0 < self.two_theta_deg < 180.0
        ):
            raise ValueError("2θ детектора должен лежать между 0° и 180°")
        if not math.isfinite(float(self.psf_sigma_pixels)) or self.psf_sigma_pixels < 0.0:
            raise ValueError("PSF должен быть конечным и неотрицательным")


@dataclass(frozen=True, slots=True)
class GoniometerParameters:
    omega_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    azimuth_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    omega_axis_frame: _AXIS_FRAME = "lab"
    azimuth_axis_frame: _AXIS_FRAME = "lab"
    azimuth_deg: float = 0.0
    # Physical scan-centre offset relative to the nominal pre-motor R0 pose;
    # not an encoder readback unless its zero is calibrated to R0.
    omega_zero_arcsec: float = 0.0
    omega_start_arcsec: float = -50.0
    omega_stop_arcsec: float = 50.0
    omega_step_arcsec: float = 5.0
    rotation_order: _ROTATION_ORDER = "omega_outer"

    def validate(self) -> None:
        _unit(np.asarray(self.omega_axis), "Ось ω")
        _unit(np.asarray(self.azimuth_axis), "Ось азимута")
        if self.omega_axis_frame not in {"lab", "stage", "sample"}:
            raise ValueError("Система координат оси ω должна быть lab, stage или sample")
        if self.azimuth_axis_frame not in {"lab", "stage", "sample"}:
            raise ValueError("Система координат оси азимута должна быть lab, stage или sample")
        for name in ("azimuth_deg", "omega_zero_arcsec", "omega_start_arcsec", "omega_stop_arcsec", "omega_step_arcsec"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} должен быть конечным")
        if self.omega_step_arcsec <= 0.0 or self.omega_stop_arcsec < self.omega_start_arcsec:
            raise ValueError("Некорректный диапазон или шаг ω")
        n = int(math.floor((self.omega_stop_arcsec - self.omega_start_arcsec) / self.omega_step_arcsec + 1e-10)) + 1
        if not 3 <= n <= 501:
            raise ValueError("Число точек ω должно находиться в диапазоне 3…501")
        if self.rotation_order not in {"omega_outer", "azimuth_outer"}:
            raise ValueError("Неизвестный порядок вращений")

    def omega_values_arcsec(self) -> np.ndarray:
        self.validate()
        n = int(math.floor(
            (self.omega_stop_arcsec - self.omega_start_arcsec)
            / self.omega_step_arcsec + 1.0e-10
        )) + 1
        # Construct from the validated point count. Using stop + 0.5*step in
        # arange can accidentally include a final point beyond the requested
        # scan range when the interval is not an integer multiple of the step.
        values = self.omega_start_arcsec + self.omega_step_arcsec * np.arange(n, dtype=np.float64)
        return values + self.omega_zero_arcsec


@dataclass(frozen=True, slots=True)
class SampleParameters:
    """Physical plate geometry and its cut orientation relative to the lattice.

    ``in_plane_rotation_deg`` twists the plate edges about the nominal cut
    normal. ``miscut_angle_deg`` and ``miscut_azimuth_deg`` tilt the actual
    surface normal away from that nominal normal. They are independent of
    ``mount_roll_about_G_deg``, which rotates the sample pose about diffraction
    vector G in the laboratory geometry.
    """

    surface_hkl: tuple[int, int, int] = (0, 0, 1)
    in_plane_uvw: tuple[int, int, int] = (1, 0, 0)
    width_mm: float = 20.0
    height_mm: float = 20.0
    thickness_mm: float = 0.5
    finite_thickness_enabled: bool = False
    mount_roll_about_G_deg: float = 0.0
    in_plane_rotation_deg: float = 0.0
    miscut_angle_deg: float = 0.0
    miscut_azimuth_deg: float = 0.0

    def validate(self) -> None:
        _validate_hkl(self.surface_hkl)
        values = tuple(self.in_plane_uvw)
        if len(values) != 3 or any(isinstance(v, bool) or int(v) != v for v in values) or values == (0, 0, 0):
            raise ValueError("[uvw] должен быть ненулевым целочисленным направлением")
        if not all(
            math.isfinite(float(v)) and float(v) > 0.0
            for v in (self.width_mm, self.height_mm, self.thickness_mm)
        ):
            raise ValueError("Ширина, высота и толщина образца должны быть положительными")
        if not isinstance(self.finite_thickness_enabled, (bool, np.bool_)):
            raise ValueError("finite_thickness_enabled должен быть логическим значением")
        if not math.isfinite(float(self.mount_roll_about_G_deg)):
            raise ValueError("Монтажный ролл вокруг G должен быть конечным")
        orientation_angles = (
            self.in_plane_rotation_deg, self.miscut_angle_deg, self.miscut_azimuth_deg,
        )
        if any(isinstance(value, (bool, np.bool_)) for value in orientation_angles):
            raise ValueError("Углы ориентации поверхности должны быть числовыми, не логическими")
        if not all(math.isfinite(float(value)) for value in orientation_angles):
            raise ValueError("Углы ориентации поверхности должны быть конечными")
        if not 0.0 <= float(self.miscut_angle_deg) < 90.0:
            raise ValueError("Угол miscut должен лежать в диапазоне [0°, 90°)")


@dataclass(frozen=True, slots=True)
class SimulationParameters:
    wavelength_A: float = 0.7093
    hkl: tuple[int, int, int] = (1, 0, 1)
    acceptance_fwhm_arcsec: float = 20.0
    beam: BeamParameters = BeamParameters()
    detector: DetectorParameters = DetectorParameters()
    goniometer: GoniometerParameters = GoniometerParameters()
    sample: SampleParameters = SampleParameters()

    def validate(self, cell: CellGeometry) -> None:
        _validate_hkl(self.hkl)
        if not math.isfinite(float(self.wavelength_A)) or self.wavelength_A <= 0.0:
            raise ValueError("Длина волны должна быть положительной")
        if not math.isfinite(float(self.acceptance_fwhm_arcsec)) or self.acceptance_fwhm_arcsec <= 0.0:
            raise ValueError("Эффективная ширина rocking-acceptance должна быть положительной")
        self.beam.validate()
        self.detector.validate()
        self.goniometer.validate()
        self.sample.validate()
        d = cell.d_spacing_A(self.hkl)
        if self.wavelength_A >= 2.0 * d:
            raise ValueError(
                f"Для λ={self.wavelength_A:g} Å и d={d:g} Å условие Брэгга не имеет решения (λ≥2d)"
            )
        n_frames = len(self.goniometer.omega_values_arcsec())
        incident_rays_per_frame = (
            2 ** int(self.beam.qmc_power)
            if self.beam.sampling_method == "sobol_qmc"
            else int(self.beam.angular_order) ** 2 * int(self.beam.spatial_order) ** 2
        )
        # The volume mode projects a deterministic set of Gauss–Legendre
        # scattering-depth nodes for each ray crossing the slab. Budget this
        # extra event work before the worker starts to bound memory use.
        volume_node_count = (
            FINITE_THICKNESS_QUADRATURE_ORDER if self.sample.finite_thickness_enabled else 1
        )
        rays_per_frame = incident_rays_per_frame * volume_node_count
        if rays_per_frame > 2_000_000:
            raise ValueError(
                "Один кадр потребовал бы более 2 млн лучей (расчётных событий с учётом узлов глубины) "
                "и превысил бы безопасный "
                "предел памяти. Уменьшите порядок угловой и/или пространственной квадратуры."
            )
        if rays_per_frame * n_frames > 40_000_000:
            raise ValueError(
                "Расчёт превышает безопасный бюджет 40 млн луче-кадров. "
                "Уменьшите порядок квадратуры или число точек ω."
            )
        estimated_stack_bytes = (
            n_frames * int(self.detector.pixels_x) * int(self.detector.pixels_y) * 8
        )
        if estimated_stack_bytes > 512 * 1024**2:
            raise ValueError(
                "Стек детекторных кадров превышает безопасный лимит 512 MiB. "
                "Уменьшите число кадров, размер матрицы детектора или используйте меньшую сетку."
            )
        # Constructing the frame also validates the exact index relationship
        # and all orientation angles before a worker is started.
        try:
            build_sample_orientation(
                cell, self.sample.surface_hkl, self.sample.in_plane_uvw,
                self.sample.in_plane_rotation_deg, self.sample.miscut_angle_deg,
                self.sample.miscut_azimuth_deg,
            )
        except ValueError as exc:
            message = str(exc)
            if "лежать в плоскости" in message:
                raise ValueError(
                    "[uvw] должен лежать в поверхности (hₛkₛlₛ): hₛu+kₛv+lₛw=0"
                ) from exc
            raise


@dataclass(frozen=True, slots=True)
class SimulationDiagnostics:
    bragg_theta_deg: float
    detector_two_theta_deg: float
    detector_azimuth_deg: float
    incident_rays_per_frame: int
    accepted_weight_sum: tuple[float, ...]
    detector_hit_fraction: tuple[float, ...]
    sample_hit_fraction: tuple[float, ...]
    ewald_deviation_fwhm_arcsec: float
    note: str


@dataclass(frozen=True, slots=True)
class SimulationResult:
    omega_arcsec: np.ndarray
    detector_u_mm: np.ndarray
    detector_v_mm: np.ndarray
    intensity: np.ndarray  # [omega, detector_y, detector_x]
    integrated_intensity: np.ndarray
    orientations_crystal_to_lab: np.ndarray  # [omega, 3, 3]
    diagnostics: SimulationDiagnostics
    metadata: dict


def _frame_from_correspondence(source_a: np.ndarray, source_b: np.ndarray, target_a: np.ndarray, target_b: np.ndarray) -> np.ndarray:
    """Proper rotation mapping two non-collinear directions between frames."""
    a1 = _unit(source_a, "Первое направление исходного базиса")
    b1 = _unit(source_b - a1 * float(np.dot(source_b, a1)), "Второе направление исходного базиса")
    a2 = _unit(target_a, "Первое направление лабораторного базиса")
    b2 = _unit(target_b - a2 * float(np.dot(target_b, a2)), "Второе направление лабораторного базиса")
    source = np.column_stack((a1, b1, _unit(np.cross(a1, b1), "Третья ось исходного базиса")))
    target = np.column_stack((a2, b2, _unit(np.cross(a2, b2), "Третья ось лабораторного базиса")))
    rotation = target @ source.T
    if np.linalg.det(rotation) < 0.999999 or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9):
        raise RuntimeError("Начальная ориентация не является правильным вращением")
    return rotation


def _make_initial_orientation(
    cell: CellGeometry, hkl, sample_orientation: SampleOrientation, qhat_lab,
) -> np.ndarray:
    """Map crystal Cartesian coordinates into LAB using a canonical sample frame.

    ``sample_orientation`` is the single source of the physical sample frame;
    its ``U_sample_to_crystal`` matrix is used by the roll reference and later
    by every sample-frame motor and sample-volume transform.
    """
    g_cr = _unit(cell.reciprocal_vector(hkl), "G кристалла")
    ns_cr = sample_orientation.surface_normal_crystal
    u_cr = sample_orientation.u_axis_crystal
    roll_ref_cr = ns_cr - g_cr * float(np.dot(ns_cr, g_cr))
    if np.linalg.norm(roll_ref_cr) <= 1e-9:
        roll_ref_cr = u_cr - g_cr * float(np.dot(u_cr, g_cr))
    lab_up = np.array([0.0, 0.0, 1.0])
    roll_ref_lab = lab_up - qhat_lab * float(np.dot(lab_up, qhat_lab))
    if np.linalg.norm(roll_ref_lab) <= 1e-9:
        lab_up = np.array([0.0, 1.0, 0.0])
        roll_ref_lab = lab_up - qhat_lab * float(np.dot(lab_up, qhat_lab))
    return _frame_from_correspondence(g_cr, roll_ref_cr, qhat_lab, roll_ref_lab)


def _effective_beam_sampling(beam: BeamParameters):
    """Resolve the legacy Gaussian model to its original phase-space inputs."""
    if beam.beam_model != "gaussian":
        raise ValueError("_effective_beam_sampling применяется только к legacy Gaussian-модели")
    return (
        float(beam.divergence_h_fwhm_arcsec),
        float(beam.divergence_v_fwhm_arcsec),
        float(beam.width_fwhm_mm),
        float(beam.height_fwhm_mm),
        beam.angular_profile,
        beam.spatial_profile,
        float(beam.rho_y_alpha_h),
        float(beam.rho_z_alpha_v),
        0.0,
    )


def _build_wide_beam_bundle(beam: BeamParameters) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the wide beam using independently selected H/V intensity profiles.

    The spatial distribution is separable at the reference plane. Horizontal
    and vertical ray positions are sampled from their own normalized
    intensities; the angular distribution remains the explicitly specified
    independent uniform half-range in each direction. This keeps the phase-
    space assumptions visible and avoids interpreting a single detector image
    as a unique measurement of source divergence.
    """
    width = float(beam.wide_width_mm)
    height = float(beam.wide_height_mm)
    profile_h = beam.wide_spatial_profile_h
    profile_v = beam.wide_spatial_profile_v
    order_h = float(beam.wide_super_gaussian_order_h)
    order_v = float(beam.wide_super_gaussian_order_v)
    div_h_arcsec = 2.0 * float(beam.wide_half_divergence_h_mrad) * _ARCSEC_PER_MRAD
    div_v_arcsec = 2.0 * float(beam.wide_half_divergence_v_mrad) * _ARCSEC_PER_MRAD
    phi = math.radians(float(beam.wide_profile_azimuth_deg))
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)

    if beam.sampling_method == "sobol_qmc":
        try:
            from scipy.stats import qmc
        except ImportError as exc:  # pragma: no cover - SciPy is a project dependency
            raise RuntimeError(
                "Для метода Sobol QMC необходим SciPy (scipy.stats.qmc). "
                "Установите scipy или выберите тензорную квадратуру."
            ) from exc
        engine = qmc.Sobol(d=4, scramble=True, seed=int(beam.qmc_seed))
        uv = engine.random_base2(int(beam.qmc_power))
        y = profile_quantile(uv[:, 0], width, profile_h, order_h)
        z = profile_quantile(uv[:, 1], height, profile_v, order_v)
        alpha_h = (uv[:, 2] - 0.5) * div_h_arcsec
        alpha_v = (uv[:, 3] - 0.5) * div_v_arcsec
        weights = np.full(len(uv), 1.0 / len(uv), dtype=np.float64)
    else:
        py, wy = profile_quadrature(
            beam.spatial_order, width, profile_h, order_h,
        )
        pz, wz = profile_quadrature(
            beam.spatial_order, height, profile_v, order_v,
        )
        # Divergence remains a uniform angular half-range, as in the original
        # wide-rectangular model. Its Gauss-Legendre nodes are not FWHM values.
        ah, wh = _quadrature_1d(beam.angular_order, div_h_arcsec, "uniform")
        av, wv = _quadrature_1d(beam.angular_order, div_v_arcsec, "uniform")
        y_grid, z_grid, ah_grid, av_grid = np.broadcast_arrays(
            py[:, None, None, None],
            pz[None, :, None, None],
            ah[None, None, :, None],
            av[None, None, None, :],
        )
        y = y_grid.ravel()
        z = z_grid.ravel()
        alpha_h = ah_grid.ravel()
        alpha_v = av_grid.ravel()
        weights = (
            wy[:, None, None, None]
            * wz[None, :, None, None]
            * wh[None, None, :, None]
            * wv[None, None, None, :]
        ).ravel()

    # One and the same transverse rotation is applied to positions and slopes.
    y_rot = cos_phi * y - sin_phi * z
    z_rot = sin_phi * y + cos_phi * z
    tan_h_local = np.tan(np.deg2rad(alpha_h / 3600.0))
    tan_v_local = np.tan(np.deg2rad(alpha_v / 3600.0))
    tan_h = cos_phi * tan_h_local - sin_phi * tan_v_local
    tan_v = sin_phi * tan_h_local + cos_phi * tan_v_local
    directions = np.column_stack((np.ones_like(tan_h), tan_h, tan_v))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    origins = np.column_stack((
        np.full(len(y), -beam.source_distance_mm, dtype=np.float64),
        y_rot,
        z_rot,
    ))
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise RuntimeError("Квадратура широкого пучка имеет нулевой вес")
    weights = np.asarray(weights, dtype=np.float64) / total
    return directions, origins, weights


def _build_beam_bundle(beam: BeamParameters) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return incident directions, upstream origins and normalized ray weights.

    ``tensor_gauss`` uses a product Gauss-Hermite/Legendre rule. ``sobol_qmc``
    uses a fixed-seed scrambled Sobol low-discrepancy set in the four-dimensional
    input phase space. Both are deterministic and preserve the requested beam
    probability distribution; they have different convergence/error behaviour.
    """
    if beam.beam_model == "wide_rectangular":
        return _build_wide_beam_bundle(beam)

    (div_h, div_v, width, height, angular_profile, spatial_profile,
     rho_y_alpha_h, rho_z_alpha_v, profile_azimuth) = _effective_beam_sampling(beam)
    cos_phi, sin_phi = math.cos(profile_azimuth), math.sin(profile_azimuth)
    if beam.sampling_method == "sobol_qmc":
        try:
            from scipy.special import ndtri
            from scipy.stats import qmc
        except ImportError as exc:
            raise RuntimeError(
                "Для метода Sobol QMC необходим SciPy (scipy.stats.qmc и scipy.special.ndtri). "
                "Установите scipy или выберите тензорную квадратуру."
            ) from exc
        engine = qmc.Sobol(d=4, scramble=True, seed=int(beam.qmc_seed))
        uv = engine.random_base2(int(beam.qmc_power))
        eps = np.finfo(np.float64).eps

        def marginal(values: np.ndarray, fwhm: float, profile: _PROFILE) -> np.ndarray:
            if fwhm <= 0.0:
                return np.zeros_like(values)
            if profile == "gaussian":
                sigma = float(fwhm) / (2.0 * math.sqrt(2.0 * math.log(2.0)))
                return sigma * ndtri(np.clip(values, eps, 1.0 - eps))
            return (values - 0.5) * float(fwhm)

        # Sobol coordinates are ordered (y0, z0, alpha_h, alpha_v). For a
        # correlated Gaussian pair, transform independent normal coordinates
        # with the exact Cholesky factor of its 2x2 covariance matrix.
        if spatial_profile == "gaussian":
            z_y = ndtri(np.clip(uv[:, 0], eps, 1.0 - eps))
            z_z = ndtri(np.clip(uv[:, 1], eps, 1.0 - eps))
        else:
            z_y = z_z = None
        y = marginal(uv[:, 0], width, spatial_profile)
        z = marginal(uv[:, 1], height, spatial_profile)
        if rho_y_alpha_h != 0.0:
            z_alpha_h = ndtri(np.clip(uv[:, 2], eps, 1.0 - eps))
            sigma_alpha_h = div_h / (2.0 * math.sqrt(2.0 * math.log(2.0)))
            alpha_h = sigma_alpha_h * (
                rho_y_alpha_h * z_y
                + math.sqrt(max(0.0, 1.0 - rho_y_alpha_h ** 2)) * z_alpha_h
            )
        else:
            alpha_h = marginal(uv[:, 2], div_h, angular_profile)
        if rho_z_alpha_v != 0.0:
            z_alpha_v = ndtri(np.clip(uv[:, 3], eps, 1.0 - eps))
            sigma_alpha_v = div_v / (2.0 * math.sqrt(2.0 * math.log(2.0)))
            alpha_v = sigma_alpha_v * (
                rho_z_alpha_v * z_z
                + math.sqrt(max(0.0, 1.0 - rho_z_alpha_v ** 2)) * z_alpha_v
            )
        else:
            alpha_v = marginal(uv[:, 3], div_v, angular_profile)

        # Rotate the transverse rectangular phase-space frame about +X.
        y_rot = cos_phi * y - sin_phi * z
        z_rot = sin_phi * y + cos_phi * z
        tan_h_local = np.tan(np.deg2rad(alpha_h / 3600.0))
        tan_v_local = np.tan(np.deg2rad(alpha_v / 3600.0))
        tan_h = cos_phi * tan_h_local - sin_phi * tan_v_local
        tan_v = sin_phi * tan_h_local + cos_phi * tan_v_local
        directions = np.column_stack((np.ones_like(tan_h), tan_h, tan_v))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        origins = np.column_stack((
            np.full(len(uv), -beam.source_distance_mm, dtype=np.float64), y_rot, z_rot,
        ))
        weights = np.full(len(uv), 1.0 / len(uv), dtype=np.float64)
        return directions, origins, weights

    ah, wh = _quadrature_1d(beam.angular_order, div_h, angular_profile)
    av, wv = _quadrature_1d(beam.angular_order, div_v, angular_profile)
    py, wy = _quadrature_1d(beam.spatial_order, width, spatial_profile)
    pz, wz = _quadrature_1d(beam.spatial_order, height, spatial_profile)

    if rho_y_alpha_h != 0.0:
        sigma_y = width / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        sigma_ah = div_h / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        z_y = py / sigma_y
        z_ah = ah / sigma_ah
        rho = float(rho_y_alpha_h)
        ah_by_y = sigma_ah * (
            rho * z_y[:, None] + math.sqrt(max(0.0, 1.0 - rho * rho)) * z_ah[None, :]
        )
    else:
        ah_by_y = np.broadcast_to(ah[None, :], (len(py), len(ah)))

    if rho_z_alpha_v != 0.0:
        sigma_z = height / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        sigma_av = div_v / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        z_z = pz / sigma_z
        z_av = av / sigma_av
        rho = float(rho_z_alpha_v)
        av_by_z = sigma_av * (
            rho * z_z[:, None] + math.sqrt(max(0.0, 1.0 - rho * rho)) * z_av[None, :]
        )
    else:
        av_by_z = np.broadcast_to(av[None, :], (len(pz), len(av)))

    # Tensor axes are (y0, z0, alpha_h, alpha_v). The input phase-space
    # coordinates are defined at the fixed plane x=-L in LAB.
    y_grid, z_grid, ah_grid, av_grid = np.broadcast_arrays(
        py[:, None, None, None],
        pz[None, :, None, None],
        ah_by_y[:, None, :, None],
        av_by_z[None, :, None, :],
    )
    # Rotate the transverse rectangular phase-space frame about +X.
    y_rot = cos_phi * y_grid - sin_phi * z_grid
    z_rot = sin_phi * y_grid + cos_phi * z_grid
    tan_h_local = np.tan(np.deg2rad(ah_grid.ravel() / 3600.0))
    tan_v_local = np.tan(np.deg2rad(av_grid.ravel() / 3600.0))
    tan_h = cos_phi * tan_h_local - sin_phi * tan_v_local
    tan_v = sin_phi * tan_h_local + cos_phi * tan_v_local
    directions = np.column_stack((np.ones_like(tan_h), tan_h, tan_v))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    origins = np.column_stack((
        np.full(y_grid.size, -beam.source_distance_mm, dtype=np.float64),
        y_rot.ravel(),
        z_rot.ravel(),
    ))
    weights = (
        wy[:, None, None, None]
        * wz[None, :, None, None]
        * wh[None, None, :, None]
        * wv[None, None, None, :]
    ).ravel()
    total = float(np.sum(weights))
    if not math.isfinite(total) or total <= 0.0:
        raise RuntimeError("Квадратура пучка имеет нулевой вес")
    weights /= total
    return directions, origins, weights


def _compose_goniometer_orientation(
    initial_orientation: np.ndarray,
    U_sample_to_crystal: np.ndarray,
    parameters: GoniometerParameters,
    omega_deg: float,
) -> np.ndarray:
    """Compose the two ordered motor rotations using the shared kinematics core."""
    omega_motor = MotorAxis(
        "omega", parameters.omega_axis, parameters.omega_axis_frame,
        -720.0, 720.0, float(omega_deg), True,
    )
    azimuth_motor = MotorAxis(
        "azimuth", parameters.azimuth_axis, parameters.azimuth_axis_frame,
        -720.0, 720.0, float(parameters.azimuth_deg), True,
    )
    motors = (azimuth_motor, omega_motor) if parameters.rotation_order == "omega_outer" else (omega_motor, azimuth_motor)
    angles = (float(parameters.azimuth_deg), float(omega_deg)) if parameters.rotation_order == "omega_outer" else (float(omega_deg), float(parameters.azimuth_deg))
    return apply_motor_angles(initial_orientation, motors, angles, U_sample_to_crystal)


def _bilinear_splat(image: np.ndarray, x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> None:
    """Accumulate weighted ray hits in a detector image using bilinear splatting."""
    ny, nx = image.shape
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    dx = x - x0
    dy = y - y0
    for ox, oy, factor in (
        (0, 0, (1.0 - dx) * (1.0 - dy)),
        (1, 0, dx * (1.0 - dy)),
        (0, 1, (1.0 - dx) * dy),
        (1, 1, dx * dy),
    ):
        xx = x0 + ox
        yy = y0 + oy
        valid = (xx >= 0) & (xx < nx) & (yy >= 0) & (yy < ny) & (factor > 0.0)
        if np.any(valid):
            np.add.at(image, (yy[valid], xx[valid]), weights[valid] * factor[valid])


def simulate_ideal_crystal_detector(
    cell: CellGeometry,
    parameters: SimulationParameters,
) -> SimulationResult:
    """Simulate a single-reflection detector stack for an ideal crystal.

    Geometry:
      * incident central ray is +X in LAB;
      * detector centre is set at the nominal Bragg 2theta unless overridden;
      * initial orientation maps G(hkl) to the nominal scattering vector;
      * motor axes are expressed in their selected LAB/STAGE/SAMPLE frames;
      * azimuth is constant during a scan; omega changes at each scan point.

    Diffraction:
      * each incident ray is reflected specularly by the selected lattice planes;
      * the exact scalar Bragg deviation is computed from asin(|s_i·Ghat|)-theta_B;
      * a user-specified Gaussian rocking-acceptance envelope weights rays;
      * an optional finite-volume mode distributes incoherent geometric scattering
        events along each ray's exact chord through the rectangular sample slab;
      * no spatial lattice strain, mosaic spread, or crystal bending is included.

    The model is a deterministic incoherent ray-bundle approximation. The
    optional finite-volume path is a geometric source-distribution model, not a
    coherent kinematic volume integral or a dynamical-diffraction calculation.
    Structure factors, extinction, refraction, polarization, absorption and
    coherent interference are not calculated.
    """
    parameters.validate(cell)
    hkl = _validate_hkl(parameters.hkl)
    g_cr = cell.reciprocal_vector(hkl)
    g_mag = float(np.linalg.norm(g_cr))
    d_A = 2.0 * math.pi / g_mag
    wavelength = float(parameters.wavelength_A)
    k = 2.0 * math.pi / wavelength
    theta_b = math.asin(wavelength / (2.0 * d_A))
    two_theta_b = 2.0 * theta_b
    detector = parameters.detector
    detector_two_theta = two_theta_b if detector.two_theta_deg is None else math.radians(float(detector.two_theta_deg))
    eta = math.radians(float(detector.azimuth_deg))

    si0 = np.array([1.0, 0.0, 0.0])
    sf0 = np.array([
        math.cos(detector_two_theta),
        math.sin(detector_two_theta) * math.cos(eta),
        math.sin(detector_two_theta) * math.sin(eta),
    ])
    q0 = k * (sf0 - si0)
    qhat0 = _unit(q0, "Номинальный вектор рассеяния")
    # Build the immutable sample→crystal transform once. Every downstream
    # sample-frame calculation consumes this exact matrix rather than rebuilding
    # an independent trio of axis vectors.
    sample_orientation = build_sample_orientation(
        cell, parameters.sample.surface_hkl, parameters.sample.in_plane_uvw,
        parameters.sample.in_plane_rotation_deg, parameters.sample.miscut_angle_deg,
        parameters.sample.miscut_azimuth_deg,
    )
    # The orientation is referenced to the exact Bragg scattering vector. If
    # detector 2theta is overridden, magnitude mismatch is retained in metadata.
    R0 = _make_initial_orientation(cell, hkl, sample_orientation, qhat0)
    ns_cr = sample_orientation.surface_normal_crystal
    su_cr = sample_orientation.u_axis_crystal
    sv_cr = sample_orientation.v_axis_crystal
    # A roll about G leaves the selected Bragg vector unchanged but changes
    # the physical cut/plate orientation and therefore its beam footprint.
    if abs(float(parameters.sample.mount_roll_about_G_deg)) > 0.0:
        R0 = rotation_matrix(qhat0, parameters.sample.mount_roll_about_G_deg) @ R0
    U_sample_to_crystal = sample_orientation.U_sample_to_crystal
    detector_q_mismatch = (float(np.linalg.norm(q0)) - g_mag) / g_mag

    # Fixed detector plane. u is tangent to increasing 2theta; v is the
    # orthogonal detector coordinate (increasing azimuth at the centre).
    detector_normal = _unit(sf0, "Нормаль детектора")
    detector_u = _unit(np.array([
        -math.sin(detector_two_theta),
        math.cos(detector_two_theta) * math.cos(eta),
        math.cos(detector_two_theta) * math.sin(eta),
    ]), "Ось u детектора")
    detector_v = _unit(np.cross(detector_normal, detector_u), "Ось v детектора")
    detector_centre = float(detector.distance_mm) * detector_normal
    nx, ny = int(detector.pixels_x), int(detector.pixels_y)
    pitch = float(detector.pixel_size_mm)
    u_axis = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * pitch
    v_axis = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * pitch

    si, origins, ray_weights = _build_beam_bundle(parameters.beam)
    omega_values = parameters.goniometer.omega_values_arcsec()
    # Axis vectors are interpreted in their explicitly selected LAB/STAGE/SAMPLE frames.
    # The common kinematics engine handles the ordered composition.
    acceptance_rad = math.radians(float(parameters.acceptance_fwhm_arcsec) / 3600.0)
    cos_theta = max(math.cos(theta_b), 1.0e-10)

    stack = np.zeros((len(omega_values), ny, nx), dtype=np.float64)
    orientations = np.empty((len(omega_values), 3, 3), dtype=np.float64)
    accepted_weights: list[float] = []
    detector_fractions: list[float] = []
    sample_fractions: list[float] = []
    g_hat_cr = _unit(g_cr, "Нормаль отражающих плоскостей")

    for frame_index, omega_arcsec in enumerate(omega_values):
        omega_deg = float(omega_arcsec) / 3600.0
        R = _compose_goniometer_orientation(R0, U_sample_to_crystal, parameters.goniometer, omega_deg)
        orientations[frame_index] = R

        g_lab = R @ g_cr
        g_hat = _unit(g_lab, "G в лабораторной системе")
        surface_n = _unit(R @ ns_cr, "Нормаль поверхности")
        surface_u = _unit(R @ su_cr, "Ось u образца")
        surface_v = _unit(R @ sv_cr, "Ось v образца")
        # The physical plate has two equivalent faces; choose the illuminated
        # face so the central incident ray approaches the plane from outside.
        if float(np.dot(surface_n, si0)) > 0.0:
            surface_n = -surface_n
            surface_v = -surface_v

        if parameters.sample.finite_thickness_enabled:
            sample_basis_lab = np.column_stack((surface_u, surface_v, surface_n))
            entry_mm, exit_mm, valid_in = intersect_rays_with_sample_slab(
                origins, si, sample_basis_lab,
                parameters.sample.width_mm,
                parameters.sample.height_mm,
                parameters.sample.thickness_mm,
            )
            sample_fraction = float(np.sum(ray_weights[valid_in]))
            sample_fractions.append(sample_fraction)
            if not np.any(valid_in):
                accepted_weights.append(0.0)
                detector_fractions.append(0.0)
                continue

            valid_indices = np.flatnonzero(valid_in)
            si_hit = si[valid_indices]
            w_hit = ray_weights[valid_indices]
            path_entry = entry_mm[valid_indices]
            path_exit = exit_mm[valid_indices]
            cos_incidence = np.clip(np.abs(si_hit @ g_hat), 0.0, 1.0)
            theta_incidence = np.arcsin(cos_incidence)
            delta_theta = theta_incidence - theta_b
            reflectivity = np.exp(
                -4.0 * math.log(2.0) * (delta_theta / acceptance_rad) ** 2
            )
            sf = si_hit - 2.0 * (si_hit @ g_hat)[:, None] * g_hat[None, :]
            sf /= np.linalg.norm(sf, axis=1)[:, None]

            # The finite-volume model treats each infinitesimal path element as
            # an incoherent source with dW ∝ incident ray weight × R(Δθ) × dℓ.
            # Seven-point Gauss–Legendre quadrature resolves the depth/parallax
            # distribution without introducing a stochastic depth sampler.
            event_distances, path_weights = gauss_legendre_path_quadrature(
                path_entry, path_exit, order=FINITE_THICKNESS_QUADRATURE_ORDER
            )
            scatter_positions = (
                origins[valid_indices, None, :]
                + event_distances[:, :, None] * si_hit[:, None, :]
            ).reshape(-1, 3)
            scatter_directions = np.repeat(
                sf, FINITE_THICKNESS_QUADRATURE_ORDER, axis=0
            )
            scatter_weights = (
                (w_hit * reflectivity)[:, None] * path_weights
            ).reshape(-1)
            accepted_sum = float(np.sum(scatter_weights))
        else:
            # Keep the legacy zero-thickness-surface path unchanged: this branch
            # preserves the previous numerical result when the new option is off.
            denom_in = si @ surface_n
            valid_in = denom_in < -1.0e-12
            t_sample = np.full(len(si), np.nan, dtype=np.float64)
            t_sample[valid_in] = -np.einsum("ij,j->i", origins[valid_in], surface_n) / denom_in[valid_in]
            valid_in &= t_sample > 0.0
            hit_positions = np.full_like(origins, np.nan)
            hit_positions[valid_in] = origins[valid_in] + t_sample[valid_in, None] * si[valid_in]
            local_u = np.einsum("ij,j->i", hit_positions[valid_in], surface_u)
            local_v = np.einsum("ij,j->i", hit_positions[valid_in], surface_v)
            in_plate = (
                (np.abs(local_u) <= 0.5 * parameters.sample.width_mm)
                & (np.abs(local_v) <= 0.5 * parameters.sample.height_mm)
            )
            valid_indices = np.flatnonzero(valid_in)
            valid_in[valid_indices[~in_plate]] = False
            sample_fraction = float(np.sum(ray_weights[valid_in]))
            sample_fractions.append(sample_fraction)
            if not np.any(valid_in):
                accepted_weights.append(0.0)
                detector_fractions.append(0.0)
                continue

            si_hit = si[valid_in]
            r_hit = hit_positions[valid_in]
            w_hit = ray_weights[valid_in]

            # Exact specular outgoing direction for a reciprocal-lattice plane
            # normal. q=k(sf-si) is parallel to G; exact Bragg occurs when |q|=|G|.
            cos_incidence = np.clip(np.abs(si_hit @ g_hat), 0.0, 1.0)
            theta_incidence = np.arcsin(cos_incidence)
            delta_theta = theta_incidence - theta_b
            reflectivity = np.exp(-4.0 * math.log(2.0) * (delta_theta / acceptance_rad) ** 2)
            reflected_weight = w_hit * reflectivity
            accepted_sum = float(np.sum(reflected_weight))
            sf = si_hit - 2.0 * (si_hit @ g_hat)[:, None] * g_hat[None, :]
            sf /= np.linalg.norm(sf, axis=1)[:, None]
            scatter_positions = r_hit
            scatter_directions = sf
            scatter_weights = reflected_weight

        accepted_weights.append(accepted_sum)
        if accepted_sum <= 0.0:
            detector_fractions.append(0.0)
            continue

        denom_det = scatter_directions @ detector_normal
        valid_det = denom_det > 1.0e-12
        t_det = np.full(len(scatter_directions), np.nan, dtype=np.float64)
        t_det[valid_det] = (
            (detector_centre - scatter_positions[valid_det]) @ detector_normal
        ) / denom_det[valid_det]
        valid_det &= t_det > 0.0
        hit_det = np.full_like(scatter_positions, np.nan)
        hit_det[valid_det] = (
            scatter_positions[valid_det]
            + t_det[valid_det, None] * scatter_directions[valid_det]
        )
        rel = hit_det[valid_det] - detector_centre
        u_mm = rel @ detector_u
        v_mm = rel @ detector_v
        x_pix = u_mm / pitch + 0.5 * (nx - 1)
        y_pix = v_mm / pitch + 0.5 * (ny - 1)
        within = (
            (x_pix >= 0.0) & (x_pix <= nx - 1)
            & (y_pix >= 0.0) & (y_pix <= ny - 1)
        )
        detector_weight = scatter_weights[valid_det]
        detector_fractions.append(float(np.sum(detector_weight[within])))
        if np.any(within):
            _bilinear_splat(
                stack[frame_index], x_pix[within], y_pix[within],
                detector_weight[within],
            )

    if detector.psf_sigma_pixels > 0.0:
        try:
            from scipy.ndimage import gaussian_filter
            for i in range(len(stack)):
                stack[i] = gaussian_filter(stack[i], float(detector.psf_sigma_pixels), mode="constant")
        except ImportError:
            # Bilinear splatting remains a valid pixel-integrated representation;
            # Gaussian PSF is optional only when SciPy is absent.
            pass

    integrated = np.sum(stack, axis=(1, 2))
    note = (
        "Идеальный однородный кристалл; единичный HKL; один монохроматический λ; "
        "неинтерферирующий пучок лучей. Ширина acceptance задана пользователем. "
        + (
            "Конечная толщина учтена геометрически: вклады распределены по длине "
            "пути в параллелепипеде (7-точечная квадратура); поглощение и "
            "динамическая дифракция не включены. "
            if parameters.sample.finite_thickness_enabled else
            "Использована прежняя модель пересечения с поверхностью (без объёмного пути). "
        )
        + "Абсолютная отражательная способность не рассчитывается."
    )
    diagnostics = SimulationDiagnostics(
        bragg_theta_deg=math.degrees(theta_b),
        detector_two_theta_deg=math.degrees(detector_two_theta),
        detector_azimuth_deg=float(detector.azimuth_deg),
        incident_rays_per_frame=int(len(si)),
        accepted_weight_sum=tuple(accepted_weights),
        detector_hit_fraction=tuple(detector_fractions),
        sample_hit_fraction=tuple(sample_fractions),
        ewald_deviation_fwhm_arcsec=float(parameters.acceptance_fwhm_arcsec),
        note=note,
    )
    # Orientation at the scan reference (physical model omega offset =
    # omega_zero_arcsec) after the fixed azimuth setting. This is included so downstream tools can
    # inspect the exact reference pose without guessing Euler angles.
    R_reference = _compose_goniometer_orientation(
        R0, U_sample_to_crystal, parameters.goniometer,
        float(parameters.goniometer.omega_zero_arcsec) / 3600.0,
    )
    # The companion planner receives the pre-motor pose and the two explicit
    # motor settings/frames. The scan-centre pose is stored verbatim.
    initial_surface_normal = R0 @ ns_cr
    initial_surface_u = R0 @ su_cr
    initial_surface_v = R0 @ sv_cr
    sample_normal_reference = R_reference @ ns_cr
    sample_u_reference = R_reference @ su_cr
    sample_v_reference = R_reference @ sv_cr
    metadata = {
        "model": "ideal_crystal_incoherent_ray_bundle",
        "sample_volume_model": {
            "enabled": bool(parameters.sample.finite_thickness_enabled),
            "width_mm": float(parameters.sample.width_mm),
            "height_mm": float(parameters.sample.height_mm),
            "thickness_mm": float(parameters.sample.thickness_mm),
            "local_bounds_mm": {
                "u": [-0.5 * float(parameters.sample.width_mm), 0.5 * float(parameters.sample.width_mm)],
                "v": [-0.5 * float(parameters.sample.height_mm), 0.5 * float(parameters.sample.height_mm)],
                "n_surface": [-float(parameters.sample.thickness_mm), 0.0],
            },
            "depth_quadrature_order": (
                FINITE_THICKNESS_QUADRATURE_ORDER
                if parameters.sample.finite_thickness_enabled else 0
            ),
            "weighting": (
                "ray_weight * rocking_acceptance * d_path_mm; relative_weight_mm"
                if parameters.sample.finite_thickness_enabled
                else "surface_hit_weight * rocking_acceptance; relative_weight"
            ),
            "event_weight_unit": (
                "relative_weight·mm" if parameters.sample.finite_thickness_enabled
                else "relative_weight"
            ),
            "assumptions": [
                "straight incident and outgoing rays",
                "incoherent addition of local scattering-event weights",
                "constant material and rocking acceptance through the sample depth",
                "no absorption, refraction, polarization, extinction or multiple scattering",
            ],
        },
        "initial_orientation_crystal_to_lab": R0.tolist(),
        "initial_orientation_sample_to_lab": (R0 @ U_sample_to_crystal).tolist(),
        # Legacy alias retained for existing 3D companion consumers.
        "sample_basis_crystal": U_sample_to_crystal.tolist(),
        "sample_orientation_transform": {
            "matrix_name": "U_sample_to_crystal",
            "U_nominal_sample_to_crystal": sample_orientation.U_nominal_sample_to_crystal.tolist(),
            "R_nominal_to_actual": sample_orientation.R_nominal_to_actual.tolist(),
            "U_sample_to_crystal": sample_orientation.U_sample_to_crystal.tolist(),
            "U_crystal_to_sample": sample_orientation.U_crystal_to_sample.tolist(),
            "vector_convention": "column vectors; matrix acts from the left",
            "sample_to_crystal_mapping": "r_crystal = U_sample_to_crystal @ r_sample",
            "crystal_to_sample_mapping": "r_sample = U_crystal_to_sample @ r_crystal",
            "matrix_columns": [
                "+u_sample expressed in crystal Cartesian coordinates",
                "+v_sample expressed in crystal Cartesian coordinates",
                "+n_sample expressed in crystal Cartesian coordinates",
            ],
            "inverse_relation": "U_crystal_to_sample = transpose(U_sample_to_crystal)",
            "determinant": float(np.linalg.det(sample_orientation.U_sample_to_crystal)),
            "orthogonality_residual_fro": float(np.linalg.norm(
                sample_orientation.U_sample_to_crystal.T @ sample_orientation.U_sample_to_crystal - np.eye(3)
            )),
            "literature_crosswalk": (
                "xrayutilities defines its U as crystal-to-sample for orthonormal frames; "
                "under matching Cartesian frame definitions that is U_crystal_to_sample here"
            ),
            "sample_to_lab_mapping": "R_crystal_to_lab @ U_sample_to_crystal",
        },
        "sample_cut_orientation": {
            "surface_hkl_nominal": list(parameters.sample.surface_hkl),
            "in_plane_uvw_reference": list(parameters.sample.in_plane_uvw),
            "in_plane_rotation_deg": float(parameters.sample.in_plane_rotation_deg),
            "miscut_angle_deg": float(parameters.sample.miscut_angle_deg),
            "miscut_azimuth_deg": float(parameters.sample.miscut_azimuth_deg),
            "angle_convention": "active right-hand rotations; degrees",
            "composition": "R_miscut(axis=n0×d(psi), alpha) @ R_twist(axis=n0, phi)",
            "miscut_azimuth_reference": "from +u after in-plane rotation toward +v",
            "actual_frame_columns": ["u_crystal", "v_crystal", "n_surface_crystal"],
            "distinction": (
                "in_plane_rotation rotates only the plate u/v frame about the nominal normal; "
                "miscut tilts the actual surface normal; mount_roll_about_G is a separate "
                "rigid mounting rotation about the diffraction vector"
            ),
        },
        "initial_surface_normal_lab": initial_surface_normal.tolist(),
        "initial_surface_u_lab": initial_surface_u.tolist(),
        "initial_surface_v_lab": initial_surface_v.tolist(),
        "scan_reference_orientation_crystal_to_lab": R_reference.tolist(),
        "scan_reference_orientation_sample_to_lab": (R_reference @ U_sample_to_crystal).tolist(),
        "scan_reference_surface_normal_lab": sample_normal_reference.tolist(),
        "scan_reference_surface_u_lab": sample_u_reference.tolist(),
        "scan_reference_surface_v_lab": sample_v_reference.tolist(),
        "kinematic_limitations": [
            "no structure factor or systematic absences",
            "no dynamical diffraction / Darwin reflectivity calculation",
            "no refraction, absorption, polarization or extinction",
            "no spatial strain, mosaicity or curvature",
            "no coherent interference between rays",
        ],
        "cell_lengths_A": list(cell.cell_lengths_A),
        "cell_angles_deg": list(cell.cell_angles_deg),
        "hkl": list(hkl),
        "d_A": d_A,
        "wavelength_A": wavelength,
        "theta_bragg_deg": math.degrees(theta_b),
        "nominal_detector_q_relative_mismatch": detector_q_mismatch,
        "parameters": asdict(parameters),
        "beam_phase_space": {
            "sampling_method": parameters.beam.sampling_method,
            "qmc_power": int(parameters.beam.qmc_power) if parameters.beam.sampling_method == "sobol_qmc" else None,
            "qmc_seed": int(parameters.beam.qmc_seed) if parameters.beam.sampling_method == "sobol_qmc" else None,
            "tensor_angular_order": int(parameters.beam.angular_order) if parameters.beam.sampling_method == "tensor_gauss" else None,
            "tensor_spatial_order": int(parameters.beam.spatial_order) if parameters.beam.sampling_method == "tensor_gauss" else None,
            "reference_plane_lab": "x=-source_distance_mm",
            "transverse_coordinates": ["y0_mm", "z0_mm"],
            "angular_coordinates": ["alpha_h_arcsec", "alpha_v_arcsec"],
            "pearson_correlations": {
                "rho_y_alpha_h": float(parameters.beam.rho_y_alpha_h),
                "rho_z_alpha_v": float(parameters.beam.rho_z_alpha_v),
            },
            "correlation_model": (
                "Within each transverse plane, (position, angle) is a bivariate Gaussian; "
                "horizontal and vertical pairs are independent. Cross-plane covariances are zero."
            ),
            "omitted_covariances": [
                "corr(y0, alpha_v)", "corr(z0, alpha_h)",
                "corr(alpha_h, alpha_v)", "corr(y0, z0)",
            ],
        },
        "rotation_convention": {
            "incident_lab": [1.0, 0.0, 0.0],
            "active_positive_rotation": "right-hand rule",
            "rotation_order_semantics": (
                "The order labels specify motor application sequence. The actual matrix "
                "product is composed by apply_motor_angles and depends on each axis frame "
                "(LAB/STAGE/SAMPLE); simple left-multiplication labels apply only when "
                "the involved axes are LAB-fixed."
            ),
            "omega_outer": "apply azimuth first, then omega",
            "azimuth_outer": "apply omega first, then azimuth",
            "omega_axis_frame": parameters.goniometer.omega_axis_frame,
            "azimuth_axis_frame": parameters.goniometer.azimuth_axis_frame,
            "azimuth_is_fixed_during_scan": True,
            "omega_zero_semantics": (
                "physical rotation of scan centre relative to nominal pre-motor R0; "
                "not an encoder readback unless the encoder zero is calibrated to R0"
            ),
            "beam_reference_plane_lab": "x=-source_distance_mm; transverse coordinates are y,z in LAB",
        },
    }
    return SimulationResult(
        omega_arcsec=omega_values,
        detector_u_mm=u_axis,
        detector_v_mm=v_axis,
        intensity=stack,
        integrated_intensity=integrated,
        orientations_crystal_to_lab=orientations,
        diagnostics=diagnostics,
        metadata=metadata,
    )


def estimate_rotation_sensitivity(
    cell: CellGeometry,
    parameters: SimulationParameters,
    epsilon_arcsec: float = 0.1,
) -> float:
    """Finite-difference |d theta_B / d omega| for the central incident ray.

    This is a geometry diagnostic at the scan reference orientation. It is not
    inferred from detector-map morphology and does not include peak fitting.
    """
    parameters.validate(cell)
    eps = float(epsilon_arcsec)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("epsilon_arcsec должен быть положительным")
    g_cr = cell.reciprocal_vector(parameters.hkl)
    theta_b = math.asin(parameters.wavelength_A * float(np.linalg.norm(g_cr)) / (4.0 * math.pi))
    k = 2.0 * math.pi / parameters.wavelength_A
    detector = parameters.detector
    two_theta = 2.0 * theta_b if detector.two_theta_deg is None else math.radians(float(detector.two_theta_deg))
    eta = math.radians(detector.azimuth_deg)
    sf0 = np.array([math.cos(two_theta), math.sin(two_theta) * math.cos(eta), math.sin(two_theta) * math.sin(eta)])
    qhat = _unit(k * (sf0 - np.array([1.0, 0.0, 0.0])), "Qhat")
    sample_orientation = build_sample_orientation(
        cell, parameters.sample.surface_hkl, parameters.sample.in_plane_uvw,
        parameters.sample.in_plane_rotation_deg, parameters.sample.miscut_angle_deg,
        parameters.sample.miscut_azimuth_deg,
    )
    R0 = _make_initial_orientation(cell, parameters.hkl, sample_orientation, qhat)
    if abs(float(parameters.sample.mount_roll_about_G_deg)) > 0.0:
        R0 = rotation_matrix(qhat, parameters.sample.mount_roll_about_G_deg) @ R0
    U_sample_to_crystal = sample_orientation.U_sample_to_crystal
    si = np.array([1.0, 0.0, 0.0])

    def local_theta(omega_arcsec):
        R = _compose_goniometer_orientation(
            R0, U_sample_to_crystal, parameters.goniometer,
            float(omega_arcsec) / 3600.0,
        )
        gh = _unit(R @ g_cr, "Ghat")
        return math.asin(float(np.clip(abs(np.dot(si, gh)), 0.0, 1.0)))

    # omega_zero_arcsec is the physical model offset of the scan centre from
    # the nominal R0 pose. Differentiate locally at that pose, not at an
    # implicitly assumed zero motor angle. It is not automatically an encoder
    # readback unless the user's encoder zero has been calibrated to R0.
    omega_reference = float(parameters.goniometer.omega_zero_arcsec)
    derivative = (
        local_theta(omega_reference + eps) - local_theta(omega_reference - eps)
    ) / (2.0 * math.radians(eps / 3600.0))
    return abs(float(derivative))


__all__ = [
    "BeamParameters", "DetectorParameters", "GoniometerParameters",
    "SampleParameters", "SimulationParameters", "SimulationDiagnostics",
    "SimulationResult", "simulate_ideal_crystal_detector",
    "estimate_rotation_sensitivity",
]
