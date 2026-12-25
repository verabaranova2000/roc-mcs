"""Controlled simulation of rocking-curve distortion caused by θ(ω) geometry.

This module is deliberately a *coordinate-transform study*, not a dynamical
diffraction solver.  It maps an explicitly chosen intrinsic pseudo-Voigt
profile in true Bragg-angle detuning onto the actual motor coordinate using
the same reciprocal-plane normal, incident-ray direction and ω axis as the
theta_omega analysis.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .theta_omega import ThetaOmegaAnalysis

_ARCSEC_PER_DEG = 3600.0
_DEG_TOL = 1.0e-10


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    result.setflags(write=False)
    return result


def pseudo_voigt_profile(
    offset_arcsec: np.ndarray | float,
    *,
    fwhm_arcsec: float,
    lorentz_fraction: float,
) -> np.ndarray:
    """Unit-height pseudo-Voigt with a common, exact FWHM for both components.

    ``lorentz_fraction=0`` is Gaussian; ``1`` is Lorentzian.  Each component
    equals 1/2 at |offset| = FWHM/2, so every mixture has the requested FWHM.
    """
    width = float(fwhm_arcsec)
    eta = float(lorentz_fraction)
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("FWHM должна быть положительной и конечной")
    if not math.isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError("Доля Лоренца должна принадлежать диапазону 0…1")
    x = np.asarray(offset_arcsec, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Аргумент профиля содержит NaN или бесконечность")
    scaled = x / width
    gaussian = np.exp(-4.0 * math.log(2.0) * scaled * scaled)
    lorentzian = 1.0 / (1.0 + 4.0 * scaled * scaled)
    return (1.0 - eta) * gaussian + eta * lorentzian


@dataclass(frozen=True, slots=True)
class ProfileDistortionResult:
    """Immutable synthetic rocking-curve mapping for one spectral branch."""

    hkl: tuple[int, int, int]
    branch_name: str
    wavelength_A: float
    theta_bragg_deg: float
    omega_bragg_readout_deg: float
    fwhm_true_arcsec: float
    lorentz_fraction: float
    omega_readout_deg: np.ndarray
    true_theta_detuning_arcsec: np.ndarray
    naive_theta_detuning_arcsec: np.ndarray
    intensity: np.ndarray
    ideal_theta_arcsec: np.ndarray
    ideal_intensity: np.ndarray
    dtheta_domega_at_peak: float
    d2theta_domega2_at_peak_per_deg: float
    encoder_scale_factor: float
    fwhm_naive_arcsec: float
    fwhm_corrected_arcsec: float
    width_ratio_naive_to_true: float
    left_hwhm_naive_arcsec: float
    right_hwhm_naive_arcsec: float
    asymmetry_percent: float
    epsilon_normal_deg: float
    epsilon_beam_deg: float
    epsilon_axis_x_deg: float
    epsilon_axis_y_deg: float
    projection_offset_A: float
    harmonic_amplitude_C: float
    phase_gamma_deg: float


def _rotation_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=float)


def _rotation_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=float)


def _unit(vector: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if value.shape != (3,) or not np.isfinite(value).all() or norm <= 1.0e-14:
        raise ValueError(f"{name}: ожидался конечный ненулевой 3D-вектор")
    return value / norm


def _tilt_out_of_axis_plane(vector: np.ndarray, axis: np.ndarray, delta_deg: float) -> tuple[np.ndarray, float]:
    """Add an out-of-plane tilt while preserving the vector's azimuth around axis."""
    parallel = float(np.dot(vector, axis))
    perpendicular = vector - parallel * axis
    perpendicular_norm = float(np.linalg.norm(perpendicular))
    if perpendicular_norm <= 1.0e-12:
        raise ValueError("Нельзя задать внеплоскостной наклон вектора, параллельного оси ω")
    base_angle = math.atan2(parallel, perpendicular_norm)
    new_angle = base_angle + math.radians(float(delta_deg))
    result = math.cos(new_angle) * perpendicular / perpendicular_norm + math.sin(new_angle) * axis
    result = _unit(result, "наклонённый вектор")
    return result, math.degrees(new_angle)


def _fwhm_and_half_widths(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Find FWHM and left/right HWHM using linearly interpolated crossings."""
    order = np.argsort(x)
    xs = np.asarray(x, dtype=float)[order]
    ys = np.asarray(y, dtype=float)[order]
    if len(xs) < 3 or not np.isfinite(xs).all() or not np.isfinite(ys).all():
        return (math.nan, math.nan, math.nan)
    unique = np.concatenate(([True], np.diff(xs) > 1.0e-12))
    xs, ys = xs[unique], ys[unique]
    peak = int(np.argmax(ys))
    peak_x = float(xs[peak])
    half = 0.5 * float(ys[peak])
    if peak == 0 or peak == len(xs) - 1:
        return (math.nan, math.nan, math.nan)

    left_cross = math.nan
    for i in range(peak, 0, -1):
        if ys[i - 1] <= half <= ys[i]:
            dy = ys[i] - ys[i - 1]
            fraction = 0.0 if abs(dy) < 1.0e-15 else (half - ys[i - 1]) / dy
            left_cross = float(xs[i - 1] + fraction * (xs[i] - xs[i - 1]))
            break

    right_cross = math.nan
    for i in range(peak, len(xs) - 1):
        if ys[i] >= half >= ys[i + 1]:
            dy = ys[i + 1] - ys[i]
            fraction = 0.0 if abs(dy) < 1.0e-15 else (half - ys[i]) / dy
            right_cross = float(xs[i] + fraction * (xs[i + 1] - xs[i]))
            break

    if not (math.isfinite(left_cross) and math.isfinite(right_cross)):
        return (math.nan, math.nan, math.nan)
    left_hwhm = peak_x - left_cross
    right_hwhm = right_cross - peak_x
    return (right_cross - left_cross, left_hwhm, right_hwhm)


def _bragg_root_near_current(
    *,
    A: float,
    B: float,
    D: float,
    theta_bragg_deg: float,
    encoder_zero_readout_deg: float,
    encoder_sign: int,
    encoder_scale_factor: float,
    current_omega_readout_deg: float,
) -> float:
    """Solve the signed +G(hkl) Bragg crossing nearest the current encoder pose."""
    amplitude = math.hypot(B, D)
    if amplitude <= 1.0e-14:
        raise ValueError("Проекция не зависит от ω: изолированное положение пика не определяется")
    target = -math.sin(math.radians(theta_bragg_deg))
    cosine_value = (target - A) / amplitude
    if cosine_value < -1.0 - 1.0e-12 or cosine_value > 1.0 + 1.0e-12:
        raise ValueError("Для выбранного компонента нет решения Брэгга при заданной геометрии")
    alpha = math.acos(float(np.clip(cosine_value, -1.0, 1.0)))
    gamma = math.atan2(-D, B)
    bases = (alpha - gamma, -alpha - gamma)
    current_model = (
        encoder_sign * encoder_scale_factor
        * (current_omega_readout_deg - encoder_zero_readout_deg)
    )
    candidates: list[float] = []
    for base in bases:
        nearest_turn = round((math.radians(current_model) - base) / (2.0 * math.pi))
        for turn in range(nearest_turn - 2, nearest_turn + 3):
            model_deg = math.degrees(base + turn * 2.0 * math.pi)
            readout = (
                encoder_zero_readout_deg
                + model_deg / (encoder_sign * encoder_scale_factor)
            )
            candidates.append(float(readout))
    return min(candidates, key=lambda value: abs(value - current_omega_readout_deg))



def _bisect_detuning_crossing(
    target_arcsec: float,
    *,
    omega_left_deg: float,
    omega_right_deg: float,
    projection_offset_A: float,
    coefficient_B: float,
    coefficient_D: float,
    theta_bragg_deg: float,
    encoder_zero_readout_deg: float,
    encoder_sign: int,
    encoder_scale_factor: float,
) -> float:
    """Find one local omega crossing of a target angular detuning."""
    def value(omega_readout_deg: float) -> float:
        model = (
            encoder_sign * encoder_scale_factor
            * (omega_readout_deg - encoder_zero_readout_deg)
        )
        angle = math.radians(model)
        projection = (
            projection_offset_A
            + coefficient_B * math.cos(angle)
            + coefficient_D * math.sin(angle)
        )
        theta = math.degrees(math.asin(min(1.0, abs(projection))))
        return (theta - theta_bragg_deg) * _ARCSEC_PER_DEG - target_arcsec

    lo = float(omega_left_deg)
    hi = float(omega_right_deg)
    flo = value(lo)
    fhi = value(hi)
    if flo == 0.0:
        return lo
    if fhi == 0.0:
        return hi
    if flo * fhi > 0.0:
        raise ValueError(
            "Не удалось заключить полувысотный уровень в локальный диапазон: "
            "увеличьте диапазон профиля или уменьшите отклонение от симметрии"
        )
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        fmid = value(mid)
        if abs(fmid) <= 1.0e-10 or abs(hi - lo) <= 1.0e-13:
            return mid
        if flo * fmid <= 0.0:
            hi = mid
            fhi = fmid
        else:
            lo = mid
            flo = fmid
    return 0.5 * (lo + hi)

def calculate_profile_distortion(
    analysis: ThetaOmegaAnalysis,
    *,
    branch_index: int = 0,
    fwhm_true_arcsec: float = 120.0,
    lorentz_fraction: float = 0.35,
    normal_out_of_plane_delta_deg: float = 0.0,
    beam_out_of_plane_delta_deg: float = 0.0,
    omega_axis_tilt_x_deg: float = 0.0,
    omega_axis_tilt_y_deg: float = 0.0,
    encoder_scale_error_ppm: float = 0.0,
    points: int = 1601,
    half_range_fwhm: float = 4.5,
) -> ProfileDistortionResult:
    """Map a synthetic intrinsic profile through θgeom(ω) into encoder space.

    The deviations are additive, explicitly defined geometric experiments:
    * normal_out_of_plane_delta_deg: extra tilt of G(hkl) out of the plane
      perpendicular to the ω axis, preserving its in-plane azimuth;
    * beam_out_of_plane_delta_deg: analogous extra tilt of the incident ray;
    * omega_axis_tilt_x/y_deg: additional active rotations of the ω-axis
      direction about LAB X then LAB Y, with beam and crystal pose fixed at
      model ω=0.
    * encoder_scale_error_ppm: independent multiplicative encoder scale error;
      +100 ppm means 1.0001 model degrees per readout degree.

    A unit-slope, sign-correct encoder coordinate is used for the deliberately
    naive θ=ω labelling.  The exact θgeom coordinate is provided separately.
    """
    if not 0 <= int(branch_index) < len(analysis.branches):
        raise ValueError("Индекс спектральной компоненты вне диапазона")
    if isinstance(points, bool) or int(points) != points or not 201 <= int(points) <= 20001:
        raise ValueError("Число точек профиля должно быть целым в диапазоне 201…20001")
    if not math.isfinite(float(half_range_fwhm)) or not 2.0 <= float(half_range_fwhm) <= 20.0:
        raise ValueError("Полудиапазон профиля должен составлять 2…20 FWHM")

    branch = analysis.branches[int(branch_index)]
    if branch.theta_bragg_deg is None:
        raise ValueError(f"{branch.name}: закон Брэгга недостижим для заданных λ и d")

    values = (
        fwhm_true_arcsec, lorentz_fraction, normal_out_of_plane_delta_deg,
        beam_out_of_plane_delta_deg, omega_axis_tilt_x_deg, omega_axis_tilt_y_deg,
        encoder_scale_error_ppm,
    )
    if not all(math.isfinite(float(v)) for v in values):
        raise ValueError("Параметры профиля и геометрических отклонений должны быть конечными")
    if float(fwhm_true_arcsec) <= 0.0:
        raise ValueError("Истинная FWHM должна быть положительной")
    if not 0.0 <= float(lorentz_fraction) <= 1.0:
        raise ValueError("Доля Лоренца должна лежать в диапазоне 0…1")
    encoder_scale_factor = 1.0 + float(encoder_scale_error_ppm) * 1.0e-6
    if not 0.5 <= encoder_scale_factor <= 1.5:
        raise ValueError("Масштаб энкодера должен оставаться в диапазоне 0.5…1.5")

    axis = _unit(np.asarray(analysis.omega_axis_lab), "ось ω")
    normal = _unit(np.asarray(analysis.normal_lab_at_model_zero), "нормаль (hkl)")
    beam = _unit(np.asarray(branch.direction_lab), "падающий луч")

    # Mechanical-axis tilt is applied to the axis only; the fixed beam and
    # zero-pose crystal orientation are intentionally not moved.
    axis = _rotation_y(math.radians(float(omega_axis_tilt_y_deg))) @ (
        _rotation_x(math.radians(float(omega_axis_tilt_x_deg))) @ axis
    )
    axis = _unit(axis, "наклонённая ось ω")

    normal, epsilon_normal = _tilt_out_of_axis_plane(
        normal, axis, float(normal_out_of_plane_delta_deg),
    )
    beam, epsilon_beam = _tilt_out_of_axis_plane(
        beam, axis, float(beam_out_of_plane_delta_deg),
    )

    normal_parallel = float(np.dot(normal, axis)) * axis
    normal_perp = normal - normal_parallel
    A = float(np.dot(beam, axis) * np.dot(normal, axis))
    B = float(np.dot(beam, normal_perp))
    D = float(np.dot(beam, np.cross(axis, normal_perp)))
    amplitude = math.hypot(B, D)
    gamma_deg = math.degrees(math.atan2(-D, B)) if amplitude > 1.0e-14 else math.nan

    root = _bragg_root_near_current(
        A=A, B=B, D=D,
        theta_bragg_deg=float(branch.theta_bragg_deg),
        encoder_zero_readout_deg=float(analysis.omega_zero_readout_deg),
        encoder_sign=int(analysis.encoder_sign),
        current_omega_readout_deg=float(analysis.current_omega_readout_deg),
        encoder_scale_factor=encoder_scale_factor,
    )

    model_at_root = (
        int(analysis.encoder_sign) * encoder_scale_factor
        * (root - float(analysis.omega_zero_readout_deg))
    )
    t0 = math.radians(model_at_root)
    projection_root = A + B * math.cos(t0) + D * math.sin(t0)
    projection_derivative_root = -B * math.sin(t0) + D * math.cos(t0)
    denominator = math.sqrt(max(0.0, 1.0 - projection_root * projection_root))
    if denominator <= 1.0e-12 or abs(projection_root) <= 1.0e-14:
        raise ValueError("В выбранной точке производная θ(ω) сингулярна или не определена")
    slope = (
        math.copysign(1.0, projection_root)
        * projection_derivative_root / denominator
        * int(analysis.encoder_sign) * encoder_scale_factor
    )
    second_derivative_model_rad = math.copysign(1.0, projection_root) * (
        (-B * math.cos(t0) - D * math.sin(t0)) / denominator
        + projection_root * projection_derivative_root**2 / denominator**3
    )
    curvature_per_deg = (
        second_derivative_model_rad * encoder_scale_factor**2 * math.pi / 180.0
    )
    if not math.isfinite(slope) or abs(slope) <= 1.0e-9:
        raise ValueError("dθ/dω≈0: локальное обратное преобразование плохо обусловлено")

    fwhm = float(fwhm_true_arcsec)
    half_span_deg = float(half_range_fwhm) * fwhm / _ARCSEC_PER_DEG / abs(slope)
    omega = np.linspace(root - half_span_deg, root + half_span_deg, int(points), dtype=np.float64)
    omega_model = (
        int(analysis.encoder_sign) * encoder_scale_factor
        * (omega - float(analysis.omega_zero_readout_deg))
    )
    angle_rad = np.deg2rad(omega_model)
    projection = A + B * np.cos(angle_rad) + D * np.sin(angle_rad)
    if np.max(np.abs(projection)) > 1.0 + 2.0e-10:
        raise ArithmeticError("Геометрическая проекция вышла за физический диапазон")
    theta = np.rad2deg(np.arcsin(np.clip(np.abs(projection), 0.0, 1.0)))
    true_detuning = (theta - float(branch.theta_bragg_deg)) * _ARCSEC_PER_DEG

    # "Naively called theta": the local sign is corrected, but its scale is
    # assumed to be exactly 1 degree of theta per degree of motor movement.
    naive_detuning = math.copysign(1.0, slope) * (omega - root) * _ARCSEC_PER_DEG
    intensity = pseudo_voigt_profile(
        true_detuning, fwhm_arcsec=fwhm,
        lorentz_fraction=float(lorentz_fraction),
    )
    ideal_x = np.linspace(
        -float(half_range_fwhm) * fwhm,
        +float(half_range_fwhm) * fwhm,
        int(points),
        dtype=np.float64,
    )
    ideal_y = pseudo_voigt_profile(
        ideal_x, fwhm_arcsec=fwhm,
        lorentz_fraction=float(lorentz_fraction),
    )

    omega_minus_half = _bisect_detuning_crossing(
        -0.5 * fwhm,
        omega_left_deg=float(omega[0]),
        omega_right_deg=float(omega[-1]),
        projection_offset_A=A,
        coefficient_B=B,
        coefficient_D=D,
        theta_bragg_deg=float(branch.theta_bragg_deg),
        encoder_zero_readout_deg=float(analysis.omega_zero_readout_deg),
        encoder_sign=int(analysis.encoder_sign),
        encoder_scale_factor=encoder_scale_factor,
    )
    omega_plus_half = _bisect_detuning_crossing(
        +0.5 * fwhm,
        omega_left_deg=float(omega[0]),
        omega_right_deg=float(omega[-1]),
        projection_offset_A=A,
        coefficient_B=B,
        coefficient_D=D,
        theta_bragg_deg=float(branch.theta_bragg_deg),
        encoder_zero_readout_deg=float(analysis.omega_zero_readout_deg),
        encoder_sign=int(analysis.encoder_sign),
        encoder_scale_factor=encoder_scale_factor,
    )
    naive_sign = math.copysign(1.0, slope)
    x_minus = naive_sign * (omega_minus_half - root) * _ARCSEC_PER_DEG
    x_plus = naive_sign * (omega_plus_half - root) * _ARCSEC_PER_DEG
    left_cross_x, right_cross_x = sorted((x_minus, x_plus))
    left_hwhm = -left_cross_x
    right_hwhm = right_cross_x
    fwhm_naive = right_cross_x - left_cross_x
    # In the exact corrected coordinate the profile is, by construction,
    # precisely the requested pseudo-Voigt in Δθ.  Report the analytic width.
    fwhm_corrected = fwhm
    ratio = fwhm_naive / fwhm if math.isfinite(fwhm_naive) else math.nan
    mean_half = 0.5 * (left_hwhm + right_hwhm)
    asymmetry = (
        100.0 * (right_hwhm - left_hwhm) / mean_half
        if math.isfinite(mean_half) and mean_half > 0.0 else math.nan
    )

    return ProfileDistortionResult(
        hkl=analysis.hkl,
        branch_name=branch.name,
        wavelength_A=float(branch.wavelength_A),
        theta_bragg_deg=float(branch.theta_bragg_deg),
        omega_bragg_readout_deg=float(root),
        fwhm_true_arcsec=fwhm,
        lorentz_fraction=float(lorentz_fraction),
        omega_readout_deg=_readonly(omega),
        true_theta_detuning_arcsec=_readonly(true_detuning),
        naive_theta_detuning_arcsec=_readonly(naive_detuning),
        intensity=_readonly(intensity),
        ideal_theta_arcsec=_readonly(ideal_x),
        ideal_intensity=_readonly(ideal_y),
        dtheta_domega_at_peak=float(slope),
        d2theta_domega2_at_peak_per_deg=float(curvature_per_deg),
        encoder_scale_factor=float(encoder_scale_factor),
        fwhm_naive_arcsec=float(fwhm_naive),
        fwhm_corrected_arcsec=float(fwhm_corrected),
        width_ratio_naive_to_true=float(ratio),
        left_hwhm_naive_arcsec=float(left_hwhm),
        right_hwhm_naive_arcsec=float(right_hwhm),
        asymmetry_percent=float(asymmetry),
        epsilon_normal_deg=float(epsilon_normal),
        epsilon_beam_deg=float(epsilon_beam),
        epsilon_axis_x_deg=float(omega_axis_tilt_x_deg),
        epsilon_axis_y_deg=float(omega_axis_tilt_y_deg),
        projection_offset_A=float(A),
        harmonic_amplitude_C=float(amplitude),
        phase_gamma_deg=float(gamma_deg),
    )
