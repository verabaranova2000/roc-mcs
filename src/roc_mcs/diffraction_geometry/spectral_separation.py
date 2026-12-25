"""Sensitivity of the Kα1/Kα2 Bragg-motor separation to setup errors.

This is a central-ray kinematic sensitivity model.  It reuses the two
spectral branches already produced by :mod:`theta_omega`; it does not
approximate the doublet by shifting one profile or by applying one branch's
sensitivity twice.

Each perturbation is applied to *both* incident components, with the
monochromator-roll perturbation acting differentially through the two actual
post-monochromator ray directions.  The two Bragg roots are then solved
independently and paired by reciprocal-vector sign.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Final

import numpy as np

from .theta_omega import ThetaOmegaAnalysis

_ARCSEC_PER_DEG: Final[float] = 3600.0


@dataclass(frozen=True, slots=True)
class SeparationParameter:
    key: str
    label: str
    unit: str
    minimum: float
    maximum: float
    step: float


SEPARATION_PARAMETERS: Final[tuple[SeparationParameter, ...]] = (
    SeparationParameter("normal_tilt", "Наклон нормали (hkl)", "°", -2.0, 2.0, 0.05),
    SeparationParameter("beam_tilt", "Общий наклон выходящих лучей", "°", -2.0, 2.0, 0.05),
    SeparationParameter("axis_tilt_x", "Наклон оси ω вокруг LAB X", "°", -2.0, 2.0, 0.05),
    SeparationParameter("axis_tilt_y", "Наклон оси ω вокруг LAB Y", "°", -2.0, 2.0, 0.05),
    SeparationParameter("monochromator_roll", "Ошибка roll Si(440) вокруг LAB X", "°", -3.0, 3.0, 0.05),
    SeparationParameter("encoder_scale", "Ошибка масштаба энкодера", "ppm", -2000.0, 2000.0, 10.0),
    SeparationParameter("encoder_zero", "Ошибка нуля энкодера", "″", -300.0, 300.0, 1.0),
)
_PARAMETER_BY_KEY = {item.key: item for item in SEPARATION_PARAMETERS}


def _readonly(values, *, dtype=float) -> np.ndarray:
    array = np.asarray(values, dtype=dtype).copy()
    array.setflags(write=False)
    return array


def _unit(vector: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if value.shape != (3,) or not np.isfinite(value).all() or norm <= 1.0e-14:
        raise ValueError(f"{name}: ожидался конечный ненулевой 3D-вектор")
    return value / norm


def _rotation_x(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)), dtype=float)


def _rotation_y(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)), dtype=float)


def _tilt_out_of_axis_plane(vector: np.ndarray, axis: np.ndarray, delta_deg: float) -> np.ndarray:
    parallel = float(np.dot(vector, axis))
    perpendicular = vector - parallel * axis
    perpendicular_norm = float(np.linalg.norm(perpendicular))
    if perpendicular_norm <= 1.0e-12:
        if abs(float(delta_deg)) <= 1.0e-14:
            return vector.copy()
        raise ValueError("Нельзя наклонить вектор, параллельный оси ω")
    base_angle = math.atan2(parallel, perpendicular_norm)
    new_angle = base_angle + math.radians(float(delta_deg))
    result = (
        math.cos(new_angle) * perpendicular / perpendicular_norm
        + math.sin(new_angle) * axis
    )
    return _unit(result, "наклонённый вектор")


@dataclass(frozen=True, slots=True)
class SpectralSeparationPair:
    """One pair of corresponding Kα Bragg roots for a signed reciprocal vector."""

    projection_sign: int
    first_branch_name: str
    second_branch_name: str
    omega_first_readout_deg: float
    omega_second_readout_deg: float
    delta_omega_signed_arcsec: float
    separation_arcsec: float
    first_root_in_scan: bool
    second_root_in_scan: bool

    @property
    def reciprocal_vector_label(self) -> str:
        return "+G(hkl)" if self.projection_sign == -1 else "−G(hkl)"


@dataclass(frozen=True, slots=True)
class SpectralSeparationSeries:
    projection_sign: int
    label: str
    omega_first_readout_deg: np.ndarray
    omega_second_readout_deg: np.ndarray
    delta_omega_signed_arcsec: np.ndarray
    separation_arcsec: np.ndarray
    change_from_nominal_arcsec: np.ndarray
    first_root_in_scan: np.ndarray
    second_root_in_scan: np.ndarray
    nominal_separation_arcsec: float
    sensitivity_at_zero_arcsec_per_unit: float


@dataclass(frozen=True, slots=True)
class SpectralSeparationSweepResult:
    hkl: tuple[int, int, int]
    first_branch_name: str
    second_branch_name: str
    first_wavelength_A: float
    second_wavelength_A: float
    nominal_root_pairs: tuple[SpectralSeparationPair, ...]
    omega_axis_lab: tuple[float, float, float]
    normal_lab_at_model_zero: tuple[float, float, float]
    first_direction_lab: tuple[float, float, float]
    second_direction_lab: tuple[float, float, float]
    encoder_sign: int
    omega_zero_readout_deg: float
    current_omega_readout_deg: float
    parameter: SeparationParameter
    parameter_values: np.ndarray
    series: tuple[SpectralSeparationSeries, ...]
    sample_scan_start_deg: float
    sample_scan_stop_deg: float
    monochromator_trace_used: bool

    def series_for_sign(self, projection_sign: int) -> SpectralSeparationSeries | None:
        return next((item for item in self.series if item.projection_sign == projection_sign), None)


def _projection_coefficients(
    analysis: ThetaOmegaAnalysis,
    branch_index: int,
    *,
    normal_tilt_deg: float = 0.0,
    beam_tilt_deg: float = 0.0,
    axis_tilt_x_deg: float = 0.0,
    axis_tilt_y_deg: float = 0.0,
    monochromator_roll_delta_deg: float = 0.0,
) -> tuple[float, float, float]:
    """Return A,B,D for one spectral branch under a defined setup perturbation."""
    axis = _unit(np.asarray(analysis.omega_axis_lab), "ось ω")
    axis = _rotation_y(math.radians(axis_tilt_y_deg)) @ (
        _rotation_x(math.radians(axis_tilt_x_deg)) @ axis
    )
    axis = _unit(axis, "наклонённая ось ω")

    normal = _unit(np.asarray(analysis.normal_lab_at_model_zero), "нормаль (hkl)")
    normal = _tilt_out_of_axis_plane(normal, axis, normal_tilt_deg)

    # The geometry model defines monochromator roll about the outgoing Kα1
    # line (+LAB X).  Kα1 is on that axis; the angular Kα2 split is rotated
    # around it.  Applying the same rigid rotation to both rays also supports
    # non-ideal directions without special-casing either component.
    beam = _unit(np.asarray(analysis.branches[branch_index].direction_lab), "падающий луч")
    beam = _rotation_x(math.radians(monochromator_roll_delta_deg)) @ beam
    beam = _unit(beam, "луч после поправки roll Si(440)")
    beam = _tilt_out_of_axis_plane(beam, axis, beam_tilt_deg)

    normal_parallel = float(np.dot(normal, axis)) * axis
    normal_perp = normal - normal_parallel
    A = float(np.dot(beam, normal_parallel))
    B = float(np.dot(beam, normal_perp))
    D = float(np.dot(beam, np.cross(axis, normal_perp)))
    return A, B, D


def _root_near_anchor(
    *, A: float, B: float, D: float, theta_bragg_deg: float,
    projection_sign: int, anchor_model_deg: float,
) -> float:
    """Solve A+B cosω+D sinω = sign·sin(θB), nearest to a reference root."""
    amplitude = math.hypot(B, D)
    if amplitude <= 1.0e-14:
        raise ValueError("Проекция не зависит от ω: изолированный корень отсутствует")
    target = float(projection_sign) * math.sin(math.radians(theta_bragg_deg))
    cosine = (target - A) / amplitude
    if cosine < -1.0 - 1.0e-12 or cosine > 1.0 + 1.0e-12:
        raise ValueError("При заданном отклонении условие Брэгга недостижимо")
    alpha = math.acos(float(np.clip(cosine, -1.0, 1.0)))
    gamma = math.atan2(-D, B)
    bases = (alpha - gamma, -alpha - gamma)
    anchor_rad = math.radians(anchor_model_deg)
    candidates: list[float] = []
    for base in bases:
        nearest_turn = round((anchor_rad - base) / (2.0 * math.pi))
        for turn in range(nearest_turn - 2, nearest_turn + 3):
            candidates.append(math.degrees(base + turn * 2.0 * math.pi))
    return min(candidates, key=lambda value: abs(value - anchor_model_deg))


def calculate_spectral_separation_pairs(
    analysis: ThetaOmegaAnalysis,
    *,
    normal_tilt_deg: float = 0.0,
    beam_tilt_deg: float = 0.0,
    axis_tilt_x_deg: float = 0.0,
    axis_tilt_y_deg: float = 0.0,
    monochromator_roll_delta_deg: float = 0.0,
    encoder_scale_error_ppm: float = 0.0,
    encoder_zero_error_arcsec: float = 0.0,
) -> tuple[SpectralSeparationPair, ...]:
    """Calculate both Kα Bragg motor positions under one setup-error scenario.

    All geometric errors are shared physical setup perturbations.  Each
    spectral branch keeps its own λ and post-monochromator ray direction.
    The root of each branch is solved independently and only then paired.
    The two reciprocal-vector sign families are returned separately.
    """
    if len(analysis.branches) < 2:
        raise ValueError("Для разделения дублета нужны как минимум две спектральные компоненты")
    values = (
        normal_tilt_deg, beam_tilt_deg, axis_tilt_x_deg, axis_tilt_y_deg,
        monochromator_roll_delta_deg, encoder_scale_error_ppm,
        encoder_zero_error_arcsec,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Все ошибки настройки должны быть конечными числами")
    scale = 1.0 + float(encoder_scale_error_ppm) * 1.0e-6
    if not 0.5 <= scale <= 1.5:
        raise ValueError("Масштаб энкодера должен лежать в диапазоне 0.5…1.5")

    current_model = int(analysis.encoder_sign) * (
        float(analysis.current_omega_readout_deg) - float(analysis.omega_zero_readout_deg)
    )
    base_coefficients: list[tuple[float, float, float]] = []
    perturbed_coefficients: list[tuple[float, float, float]] = []
    for index in range(2):
        branch = analysis.branches[index]
        if branch.theta_bragg_deg is None:
            return ()
        base_coefficients.append(_projection_coefficients(analysis, index))
        perturbed_coefficients.append(_projection_coefficients(
            analysis, index,
            normal_tilt_deg=float(normal_tilt_deg),
            beam_tilt_deg=float(beam_tilt_deg),
            axis_tilt_x_deg=float(axis_tilt_x_deg),
            axis_tilt_y_deg=float(axis_tilt_y_deg),
            monochromator_roll_delta_deg=float(monochromator_roll_delta_deg),
        ))

    readout_zero = float(analysis.omega_zero_readout_deg) + float(encoder_zero_error_arcsec) / _ARCSEC_PER_DEG
    scan_min = float(np.min(analysis.omega_readout_deg))
    scan_max = float(np.max(analysis.omega_readout_deg))
    pairs: list[SpectralSeparationPair] = []
    for projection_sign in (-1, 1):
        model_roots: list[float] = []
        for index in range(2):
            branch = analysis.branches[index]
            A0, B0, D0 = base_coefficients[index]
            anchor = _root_near_anchor(
                A=A0, B=B0, D=D0,
                theta_bragg_deg=float(branch.theta_bragg_deg),
                projection_sign=projection_sign,
                anchor_model_deg=current_model,
            )
            A, B, D = perturbed_coefficients[index]
            root_model = _root_near_anchor(
                A=A, B=B, D=D,
                theta_bragg_deg=float(branch.theta_bragg_deg),
                projection_sign=projection_sign,
                anchor_model_deg=anchor,
            )
            model_roots.append(root_model)

        readout_roots = [
            readout_zero + root / (int(analysis.encoder_sign) * scale)
            for root in model_roots
        ]
        delta_signed = (readout_roots[1] - readout_roots[0]) * _ARCSEC_PER_DEG
        pairs.append(SpectralSeparationPair(
            projection_sign=projection_sign,
            first_branch_name=analysis.branches[0].name,
            second_branch_name=analysis.branches[1].name,
            omega_first_readout_deg=float(readout_roots[0]),
            omega_second_readout_deg=float(readout_roots[1]),
            delta_omega_signed_arcsec=float(delta_signed),
            separation_arcsec=abs(float(delta_signed)),
            first_root_in_scan=scan_min <= readout_roots[0] <= scan_max,
            second_root_in_scan=scan_min <= readout_roots[1] <= scan_max,
        ))
    return tuple(pairs)


def calculate_spectral_separation_sweep(
    analysis: ThetaOmegaAnalysis,
    *,
    parameter_key: str,
    minimum: float | None = None,
    maximum: float | None = None,
    sample_count: int = 121,
) -> SpectralSeparationSweepResult:
    """Run a one-factor-at-a-time sweep of Kα2−Kα1 Bragg-root separation.

    All non-selected perturbations are zero.  The nominal separation is the
    exact two-line result with no additional setup error; every plotted change
    is reported relative to that value.  ``encoder_zero`` is expected to leave
    the separation invariant while translating both absolute roots together.
    """
    try:
        parameter = _PARAMETER_BY_KEY[str(parameter_key)]
    except KeyError as exc:
        raise ValueError(f"Неизвестный параметр чувствительности: {parameter_key}") from exc
    lo = parameter.minimum if minimum is None else float(minimum)
    hi = parameter.maximum if maximum is None else float(maximum)
    if not math.isfinite(lo) or not math.isfinite(hi) or not lo < hi:
        raise ValueError("Диапазон чувствительности должен быть конечным и min < max")
    if isinstance(sample_count, bool) or int(sample_count) != sample_count or not 11 <= int(sample_count) <= 2001:
        raise ValueError("Число точек sweep должно быть целым в диапазоне 11…2001")
    if lo < parameter.minimum or hi > parameter.maximum:
        raise ValueError(
            f"Для {parameter.label} допустим диапазон {parameter.minimum:g}…{parameter.maximum:g} {parameter.unit}"
        )
    if len(analysis.branches) < 2:
        raise ValueError("Для анализа Kα-разделения необходимы две спектральные компоненты")

    nominal_pairs = calculate_spectral_separation_pairs(analysis)
    # The current scan must contain both nominal line roots.  Do not plot the
    # mathematically valid opposite reciprocal-vector family as if it were
    # part of the measured scan when both roots lie elsewhere.
    nominal_by_sign = {
        pair.projection_sign: pair.separation_arcsec
        for pair in nominal_pairs
        if pair.first_root_in_scan and pair.second_root_in_scan
    }
    if not nominal_by_sign:
        raise ValueError(
            "В текущем диапазоне ω нет пары корней Kα₁/Kα₂. "
            "Расширьте диапазон сканирования так, чтобы оба пика попали внутрь."
        )
    parameter_values = np.linspace(lo, hi, int(sample_count), dtype=np.float64)
    active_signs = tuple(sorted(nominal_by_sign))
    storage: dict[int, dict[str, list[float | bool]]] = {
        sign: {
            "first": [], "second": [], "signed": [], "separation": [],
            "inside_first": [], "inside_second": [],
        }
        for sign in active_signs
    }

    for value in parameter_values:
        kwargs = {
            "normal_tilt_deg": 0.0,
            "beam_tilt_deg": 0.0,
            "axis_tilt_x_deg": 0.0,
            "axis_tilt_y_deg": 0.0,
            "monochromator_roll_delta_deg": 0.0,
            "encoder_scale_error_ppm": 0.0,
            "encoder_zero_error_arcsec": 0.0,
        }
        mapping = {
            "normal_tilt": "normal_tilt_deg",
            "beam_tilt": "beam_tilt_deg",
            "axis_tilt_x": "axis_tilt_x_deg",
            "axis_tilt_y": "axis_tilt_y_deg",
            "monochromator_roll": "monochromator_roll_delta_deg",
            "encoder_scale": "encoder_scale_error_ppm",
            "encoder_zero": "encoder_zero_error_arcsec",
        }
        kwargs[mapping[parameter.key]] = float(value)
        try:
            pairs = calculate_spectral_separation_pairs(analysis, **kwargs)
            pair_by_sign = {pair.projection_sign: pair for pair in pairs}
        except (ValueError, ArithmeticError, OverflowError):
            pair_by_sign = {}
        for sign in active_signs:
            pair = pair_by_sign.get(sign)
            bucket = storage[sign]
            if pair is None:
                for key in ("first", "second", "signed", "separation"):
                    bucket[key].append(math.nan)
                bucket["inside_first"].append(False)
                bucket["inside_second"].append(False)
            else:
                bucket["first"].append(pair.omega_first_readout_deg)
                bucket["second"].append(pair.omega_second_readout_deg)
                bucket["signed"].append(pair.delta_omega_signed_arcsec)
                bucket["separation"].append(pair.separation_arcsec)
                bucket["inside_first"].append(pair.first_root_in_scan)
                bucket["inside_second"].append(pair.second_root_in_scan)

    # A small symmetric finite difference estimates the local derivative at
    # zero independently of the user-selected plotting interval.
    derivative_step = {
        "encoder_scale": 0.1,
        "encoder_zero": 0.1,
    }.get(parameter.key, 1.0e-4)
    derivative_mapping = {
        "normal_tilt": "normal_tilt_deg",
        "beam_tilt": "beam_tilt_deg",
        "axis_tilt_x": "axis_tilt_x_deg",
        "axis_tilt_y": "axis_tilt_y_deg",
        "monochromator_roll": "monochromator_roll_delta_deg",
        "encoder_scale": "encoder_scale_error_ppm",
        "encoder_zero": "encoder_zero_error_arcsec",
    }
    derivative_kwargs_plus = {key: 0.0 for key in (
        "normal_tilt_deg", "beam_tilt_deg", "axis_tilt_x_deg", "axis_tilt_y_deg",
        "monochromator_roll_delta_deg", "encoder_scale_error_ppm", "encoder_zero_error_arcsec",
    )}
    derivative_kwargs_minus = dict(derivative_kwargs_plus)
    derivative_kwargs_plus[derivative_mapping[parameter.key]] = derivative_step
    derivative_kwargs_minus[derivative_mapping[parameter.key]] = -derivative_step
    derivative_plus = {
        item.projection_sign: item.separation_arcsec
        for item in calculate_spectral_separation_pairs(analysis, **derivative_kwargs_plus)
    }
    derivative_minus = {
        item.projection_sign: item.separation_arcsec
        for item in calculate_spectral_separation_pairs(analysis, **derivative_kwargs_minus)
    }

    series: list[SpectralSeparationSeries] = []
    for sign in active_signs:
        nominal = nominal_by_sign.get(sign)
        bucket = storage[sign]
        separation = np.asarray(bucket["separation"], dtype=np.float64)
        change = separation - nominal if nominal is not None else np.full_like(separation, np.nan)
        if parameter.key == "encoder_zero":
            # The common additive zero cancels algebraically in omega_2-omega_1.
            sensitivity = 0.0
        elif nominal is not None and sign in derivative_plus and sign in derivative_minus:
            sensitivity = (derivative_plus[sign] - derivative_minus[sign]) / (2.0 * derivative_step)
        else:
            sensitivity = math.nan
        # Avoid emitting an empty reciprocal-vector family.
        if nominal is None and not np.isfinite(separation).any():
            continue
        label = "+G(hkl)" if sign == -1 else "−G(hkl)"
        series.append(SpectralSeparationSeries(
            projection_sign=sign,
            label=label,
            omega_first_readout_deg=_readonly(bucket["first"]),
            omega_second_readout_deg=_readonly(bucket["second"]),
            delta_omega_signed_arcsec=_readonly(bucket["signed"]),
            separation_arcsec=_readonly(separation),
            change_from_nominal_arcsec=_readonly(change),
            first_root_in_scan=_readonly(bucket["inside_first"], dtype=bool),
            second_root_in_scan=_readonly(bucket["inside_second"], dtype=bool),
            nominal_separation_arcsec=float(nominal) if nominal is not None else math.nan,
            sensitivity_at_zero_arcsec_per_unit=float(sensitivity),
        ))

    return SpectralSeparationSweepResult(
        hkl=analysis.hkl,
        first_branch_name=analysis.branches[0].name,
        second_branch_name=analysis.branches[1].name,
        first_wavelength_A=float(analysis.branches[0].wavelength_A),
        second_wavelength_A=float(analysis.branches[1].wavelength_A),
        nominal_root_pairs=tuple(
            pair for pair in nominal_pairs if pair.projection_sign in active_signs
        ),
        omega_axis_lab=tuple(float(v) for v in analysis.omega_axis_lab),
        normal_lab_at_model_zero=tuple(float(v) for v in analysis.normal_lab_at_model_zero),
        first_direction_lab=tuple(float(v) for v in analysis.branches[0].direction_lab),
        second_direction_lab=tuple(float(v) for v in analysis.branches[1].direction_lab),
        encoder_sign=int(analysis.encoder_sign),
        omega_zero_readout_deg=float(analysis.omega_zero_readout_deg),
        current_omega_readout_deg=float(analysis.current_omega_readout_deg),
        parameter=parameter,
        parameter_values=_readonly(parameter_values),
        series=tuple(series),
        sample_scan_start_deg=float(np.min(analysis.omega_readout_deg)),
        sample_scan_stop_deg=float(np.max(analysis.omega_readout_deg)),
        monochromator_trace_used=analysis.used_monochromator_trace,
    )
