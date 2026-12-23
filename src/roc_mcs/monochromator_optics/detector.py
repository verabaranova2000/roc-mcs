from __future__ import annotations

"""Detector-plane projection and measurement-constrained K-alpha decomposition.

The module deliberately separates three things:
1. ideal geometric ray projection from the finite-beam bundle;
2. direct detector measurement (Pixet ASCII Event/iToT frames);
3. empirical two-line decomposition constrained by the Bragg-predicted line
   separation.  The latter estimates an *effective instrument profile*; it is
   not a unique measurement of the individual spectral-line intensities.

All lengths are mm, all image arrays use [row, column] order, and positive LAB
Y maps to increasing detector columns at zero detector roll.
"""

from dataclasses import dataclass, replace
from pathlib import Path
import math
import re
from typing import Any

import numpy as np

_PIXET_WIDTH = 256
_PIXET_HEIGHT = 256
_DEFAULT_PIXEL_PITCH_MM = 0.055
_EPS = 1.0e-12


@dataclass(frozen=True)
class DetectorGeometry:
    """Flat detector plane perpendicular to +LAB X.

    ``distance_from_crystal_mm=450`` is an initial inferred distance formed
    from the existing 250 mm monochromator-to-sample plus 200 mm
    sample-to-detector settings.  It must be replaced with the measured
    crystal-to-sensor distance when that mechanical dimension is confirmed.
    ``detector_roll_deg`` is calibrated from the supplied direct-beam frame;
    it is not read from the detector descriptor.
    """

    distance_from_crystal_mm: float = 450.0
    pixel_pitch_mm: float = _DEFAULT_PIXEL_PITCH_MM
    pixels_x: int = _PIXET_WIDTH
    pixels_y: int = _PIXET_HEIGHT
    detector_roll_deg: float = 2.897327318354585
    apply_collimator: bool = True
    apply_slit: bool = False
    slit_is_confirmed: bool = False
    column_sign: int = 1

    def __post_init__(self) -> None:
        for name in ("distance_from_crystal_mm", "pixel_pitch_mm", "detector_roll_deg"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} должен быть конечным числом")
            object.__setattr__(self, name, value)
        if self.distance_from_crystal_mm <= 0.0:
            raise ValueError("distance_from_crystal_mm должен быть > 0")
        if self.pixel_pitch_mm <= 0.0:
            raise ValueError("pixel_pitch_mm должен быть > 0")
        for name in ("pixels_x", "pixels_y"):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or not 1 <= int(value) <= 8192:
                raise ValueError(f"{name} должен быть целым числом 1…8192")
            object.__setattr__(self, name, int(value))
        try:
            sign = int(self.column_sign)
            sign_is_integral = float(self.column_sign) == float(sign)
        except (TypeError, ValueError, OverflowError):
            sign, sign_is_integral = 0, False
        if isinstance(self.column_sign, bool) or not sign_is_integral or sign not in (-1, 1):
            raise ValueError("column_sign должен быть целым значением -1 или +1")
        object.__setattr__(self, "column_sign", sign)
        if self.apply_slit and not self.slit_is_confirmed:
            raise ValueError(
                "Нельзя включить апертуру щели как физически достоверную: её размер/положение "
                "не подтверждены чертежом. Сначала явно установите slit_is_confirmed=True."
            )

    @property
    def active_width_mm(self) -> float:
        return self.pixels_x * self.pixel_pitch_mm

    @property
    def active_height_mm(self) -> float:
        return self.pixels_y * self.pixel_pitch_mm


@dataclass(frozen=True)
class DetectorMeasurement:
    counts: np.ndarray
    frame_name: str
    path: Path
    acquisition_time_s: float | None = None
    threshold_kev: float | None = None
    mpx_type: int | None = None
    chipboard_id: str | None = None
    pixel_pitch_mm: float = _DEFAULT_PIXEL_PITCH_MM

    def __post_init__(self) -> None:
        array = np.asarray(self.counts)
        if array.ndim != 2 or not np.isfinite(array).all():
            raise ValueError("Измерение детектора должно быть конечной двумерной матрицей")
        if np.any(array < 0.0):
            raise ValueError("Измерение детектора не может содержать отрицательные отсчёты")
        object.__setattr__(self, "counts", array.astype(np.float64, copy=False))
        try:
            pixel_pitch = float(self.pixel_pitch_mm)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("pixel_pitch_mm должен быть положительным конечным числом") from exc
        if not math.isfinite(pixel_pitch) or pixel_pitch <= 0.0:
            raise ValueError("pixel_pitch_mm должен быть положительным конечным числом")
        object.__setattr__(self, "pixel_pitch_mm", pixel_pitch)


@dataclass(frozen=True)
class DetectorImageAnalysis:
    measurement: DetectorMeasurement
    background_counts_per_pixel: float
    signal_map: np.ndarray
    row_profile: np.ndarray
    column_profile: np.ndarray
    centroid_column_px: float
    centroid_row_px: float
    centerline_slope_col_per_row: float
    centerline_intercept_col: float
    centerline_reference_row_px: float
    detector_roll_deg: float
    cross_profile_aligned: np.ndarray
    cross_profile_axis_px: np.ndarray
    horizontal_fwhm_px: float
    horizontal_fwhm_mm: float
    vertical_90_width_px: float
    vertical_90_width_mm: float
    vertical_edge_fraction: float
    horizontal_edge_fraction: float
    total_counts: float


@dataclass(frozen=True)
class TwoLineFit:
    """Empirical two-line fit under a geometry-constrained separation."""

    center_column_px: float
    center_row_px: float
    line_separation_column_px: float
    line_separation_row_px: float
    component_scale_px: float
    super_gaussian_power: float
    kalpha2_to_kalpha1_area_ratio: float
    kalpha1_fwhm_px: float
    kalpha2_fwhm_px: float
    kalpha1_fwhm_mm: float
    kalpha2_fwhm_mm: float
    overlap_fraction_of_weaker_line: float
    profile_r2: float
    profile_rmse_relative_to_peak: float
    fitted_background_per_column: float
    fit_success: bool
    fit_message: str


@dataclass(frozen=True)
class DetectorDecomposition:
    analysis: DetectorImageAnalysis
    fit: TwoLineFit
    kalpha1_map: np.ndarray
    kalpha2_map: np.ndarray
    reconstructed_map: np.ndarray
    residual_map: np.ndarray
    fitted_profile: np.ndarray
    kalpha1_profile: np.ndarray
    kalpha2_profile: np.ndarray
    detector_geometry: DetectorGeometry
    geometric_ray_maps: tuple[np.ndarray, np.ndarray] | None = None
    geometric_ray_map_status: str = "not calculated"


def _parse_descriptor(path: Path) -> dict[str, Any]:
    descriptor = path.with_suffix(path.suffix + ".dsc")
    if not descriptor.exists():
        # Pixet commonly uses ``frame.txt.dsc``; also accept ``frame.dsc``.
        alternate = path.with_suffix(".dsc")
        descriptor = alternate if alternate.exists() else descriptor
    metadata: dict[str, Any] = {}
    if not descriptor.exists():
        return metadata
    text = descriptor.read_text(encoding="utf-8-sig", errors="replace")
    for key, pattern, cast in (
        ("acquisition_time_s", r'"Acq time"[^\n]*\n[^\n]*\n\s*([-+\d.eE]+)', float),
        ("threshold_kev", r'"Threshold"[^\n]*\n[^\n]*\n\s*([-+\d.eE]+)', float),
        ("mpx_type", r'"Mpx type"[^\n]*\n[^\n]*\n\s*(\d+)', int),
        ("chipboard_id", r'"ChipboardID"[^\n]*\n[^\n]*\n\s*([^\s]+)', str),
        ("frame_name", r'"Frame name"[^\n]*\n[^\n]*\n\s*([^\s]+)', str),
    ):
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            try:
                metadata[key] = cast(match.group(1))
            except (TypeError, ValueError):
                continue
    shape = re.search(r"matrix\s+width=(\d+)\s+height=(\d+)", text, flags=re.IGNORECASE)
    if shape:
        metadata["pixels_x"] = int(shape.group(1))
        metadata["pixels_y"] = int(shape.group(2))
    return metadata


def load_pixet_ascii(path: str | Path, *, pixel_pitch_mm: float = _DEFAULT_PIXEL_PITCH_MM) -> DetectorMeasurement:
    """Load a Pixet matrix export and its optional ``.txt.dsc`` descriptor."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    data = np.loadtxt(source, dtype=np.float64)
    if data.ndim != 2 or not data.size:
        raise ValueError(f"Файл {source.name}: ожидалась двумерная матрица Pixet")
    meta = _parse_descriptor(source)
    expected = (meta.get("pixels_y", data.shape[0]), meta.get("pixels_x", data.shape[1]))
    if data.shape != expected:
        raise ValueError(f"Файл {source.name}: форма {data.shape} не совпадает с дескриптором {expected}")
    if meta.get("mpx_type") == 4 and data.shape != (256, 256):
        raise ValueError("Для Timepix3 ожидается матрица 256×256")
    return DetectorMeasurement(
        counts=data,
        frame_name=str(meta.get("frame_name", source.stem)),
        path=source,
        acquisition_time_s=meta.get("acquisition_time_s"),
        threshold_kev=meta.get("threshold_kev"),
        mpx_type=meta.get("mpx_type"),
        chipboard_id=meta.get("chipboard_id"),
        pixel_pitch_mm=float(pixel_pitch_mm),
    )


def _integral(values: np.ndarray, axis: np.ndarray) -> float:
    """Version-independent trapezoidal integration for one-dimensional arrays."""
    y = np.asarray(values, dtype=float)
    x = np.asarray(axis, dtype=float)
    if y.ndim != 1 or x.shape != y.shape or y.size < 2:
        return 0.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    x = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    keep = np.isfinite(x) & np.isfinite(w) & (w > 0.0)
    if not np.any(keep):
        return math.nan
    order = np.argsort(x[keep])
    xx, ww = x[keep][order], w[keep][order]
    cumulative = np.cumsum(ww)
    return float(np.interp(float(quantile) * cumulative[-1], cumulative, xx))


def _fwhm_from_profile(profile: np.ndarray) -> float:
    values = np.asarray(profile, dtype=float)
    if values.ndim != 1 or values.size < 3 or not np.isfinite(values).all():
        return math.nan
    peak = float(np.max(values))
    if peak <= 0.0:
        return math.nan
    mask = values >= 0.5 * peak
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return math.nan
    left, right = int(indices[0]), int(indices[-1])
    def crossing(i0: int, i1: int) -> float:
        y0, y1 = float(values[i0]), float(values[i1])
        if abs(y1 - y0) <= _EPS:
            return float(i0)
        return i0 + (0.5 * peak - y0) / (y1 - y0)
    x_left = crossing(max(0, left - 1), left) if left > 0 else float(left)
    x_right = crossing(right, min(values.size - 1, right + 1)) if right < values.size - 1 else float(right)
    return max(0.0, x_right - x_left)


def analyze_detector_image(measurement: DetectorMeasurement) -> DetectorImageAnalysis:
    """Measure detector orientation, transverse profile, extent and clipping."""
    data = np.asarray(measurement.counts, dtype=float)
    height, width = data.shape
    # The descriptor has no dark frame. Estimate a robust constant baseline
    # from the outer 8% border; do not fit/subtract the bright beam itself.
    border = max(3, int(round(min(height, width) * 0.08)))
    edge_values = np.concatenate((
        data[:border, :].ravel(), data[-border:, :].ravel(),
        data[:, :border].ravel(), data[:, -border:].ravel(),
    ))
    background = max(0.0, float(np.median(edge_values)))
    signal = np.maximum(data - background, 0.0)
    total = float(np.sum(signal))
    if total <= 0.0:
        raise ValueError("В матрице детектора нет положительного сигнала после оценки фона")

    rows = np.arange(height, dtype=float)
    columns = np.arange(width, dtype=float)
    row_profile = np.sum(signal, axis=1)
    column_profile = np.sum(signal, axis=0)
    centroid_row = float(np.sum(rows * row_profile) / total)
    centroid_column = float(np.sum(columns * column_profile) / total)

    row_centers = np.full(height, np.nan, dtype=float)
    valid_rows = row_profile > max(1.0, 0.015 * float(np.max(row_profile)))
    row_centers[valid_rows] = (signal[valid_rows] @ columns) / row_profile[valid_rows]
    fit_rows = np.flatnonzero(valid_rows & np.isfinite(row_centers))
    if fit_rows.size < 8:
        raise ValueError("Недостаточно освещённых строк для оценки наклона пучка")
    fit_weights = row_profile[fit_rows]
    reference_row = float(np.average(fit_rows, weights=fit_weights))
    centered_rows = fit_rows.astype(float) - reference_row
    design = np.column_stack((centered_rows, np.ones_like(centered_rows)))
    root_w = np.sqrt(fit_weights)
    slope, center_at_reference = np.linalg.lstsq(
        design * root_w[:, None], row_centers[fit_rows] * root_w, rcond=None,
    )[0]
    intercept = float(center_at_reference - slope * reference_row)
    detector_roll = float(np.degrees(np.arctan(-slope)))

    aligned_profile = np.zeros(width, dtype=float)
    for row_index in range(height):
        if row_profile[row_index] <= 0.0:
            continue
        predicted_center = slope * (row_index - reference_row) + center_at_reference
        observed_center = row_centers[row_index]
        if not math.isfinite(float(observed_center)):
            observed_center = predicted_center
        shift = float(observed_center - predicted_center)
        aligned_profile += np.interp(columns + shift, columns, signal[row_index], left=0.0, right=0.0)

    # Width is taken from the aligned transverse profile; vertical occupancy
    # is the weighted 5–95% interval and can be detector-truncated.
    horizontal_fwhm = _fwhm_from_profile(aligned_profile)
    row_axis = np.arange(height, dtype=float)
    q05 = _weighted_quantile(row_axis, row_profile, 0.05)
    q95 = _weighted_quantile(row_axis, row_profile, 0.95)
    vertical_90 = max(0.0, q95 - q05)
    vertical_edge_fraction = float(
        (np.sum(row_profile[:border]) + np.sum(row_profile[-border:])) / total
    )
    horizontal_edge_fraction = float(
        (np.sum(column_profile[:border]) + np.sum(column_profile[-border:])) / total
    )
    return DetectorImageAnalysis(
        measurement=measurement,
        background_counts_per_pixel=background,
        signal_map=signal,
        row_profile=row_profile,
        column_profile=column_profile,
        centroid_column_px=centroid_column,
        centroid_row_px=centroid_row,
        centerline_slope_col_per_row=float(slope),
        centerline_intercept_col=intercept,
        centerline_reference_row_px=reference_row,
        detector_roll_deg=detector_roll,
        cross_profile_aligned=aligned_profile,
        cross_profile_axis_px=columns,
        horizontal_fwhm_px=horizontal_fwhm,
        horizontal_fwhm_mm=horizontal_fwhm * measurement.pixel_pitch_mm,
        vertical_90_width_px=vertical_90,
        vertical_90_width_mm=vertical_90 * measurement.pixel_pitch_mm,
        vertical_edge_fraction=vertical_edge_fraction,
        horizontal_edge_fraction=horizontal_edge_fraction,
        total_counts=total,
    )


def line_separation_on_detector(trace, geometry: DetectorGeometry) -> tuple[float, float, float]:
    """Return signed Kα2−Kα1 detector separation in pixels and mm.

    Exact flat-plane intersection is evaluated separately from each wavelength's
    Bragg reflection point and outgoing direction. Detector roll rotates the
    LAB Y/Z offsets into pixel axes.
    """
    d1 = np.asarray(trace.exit_direction_kalpha1, dtype=float)
    d2 = np.asarray(trace.exit_direction_kalpha2, dtype=float)
    p1 = np.asarray(trace.reflection_point_kalpha1, dtype=float)
    p2 = np.asarray(trace.reflection_point_kalpha2, dtype=float)
    if any(value.shape != (3,) or not np.isfinite(value).all() for value in (d1, d2, p1, p2)):
        raise ValueError("Точки отражения и центральные выходные направления должны быть конечными 3-векторами")
    if d1[0] <= _EPS or d2[0] <= _EPS:
        raise ValueError("Центральные выходные направления должны иметь положительную компоненту +X")
    # The detector plane is x = distance_from_crystal_mm in the optical
    # reference frame.  Intersect each wavelength from its own Bragg point;
    # Kα1/Kα2 generally do not share an identical point of reflection.
    x_detector = float(geometry.distance_from_crystal_mm)
    t1 = (x_detector - float(p1[0])) / float(d1[0])
    t2 = (x_detector - float(p2[0])) / float(d2[0])
    if t1 < -_EPS or t2 < -_EPS:
        raise ValueError("Плоскость детектора должна находиться после обеих точек отражения")
    hit1 = p1 + max(0.0, t1) * d1
    hit2 = p2 + max(0.0, t2) * d2
    delta_y_mm = float(hit2[1] - hit1[1])
    delta_z_mm = float(hit2[2] - hit1[2])
    roll = math.radians(geometry.detector_roll_deg)
    delta_col_mm = delta_y_mm * math.cos(roll) + delta_z_mm * math.sin(roll)
    delta_row_mm = delta_y_mm * math.sin(roll) - delta_z_mm * math.cos(roll)
    column_px = geometry.column_sign * delta_col_mm / geometry.pixel_pitch_mm
    row_px = delta_row_mm / geometry.pixel_pitch_mm
    return float(column_px), float(row_px), float(math.hypot(delta_col_mm, delta_row_mm))


def fit_two_line_profile(
    analysis: DetectorImageAnalysis,
    *,
    line_separation_column_px: float,
    line_separation_row_px: float = 0.0,
) -> tuple[TwoLineFit, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a shared super-Gaussian cross profile with fixed geometric split.

    The fit uses Poisson-deviance residuals and reports profile shape, relative
    area ratio, overlap and fit quality.  Separation is not fitted from this
    single unresolved integrated frame: it is supplied by the Bragg geometry.
    """
    from scipy.optimize import least_squares

    profile = np.asarray(analysis.cross_profile_aligned, dtype=float)
    x = np.asarray(analysis.cross_profile_axis_px, dtype=float)
    separation = float(line_separation_column_px)
    if not math.isfinite(separation) or abs(separation) < 0.05:
        raise ValueError("Разнос линий должен быть конечным и отличным от нуля")
    if profile.shape != x.shape or np.any(profile < 0.0):
        raise ValueError("Поперечный профиль имеет некорректную форму или значения")
    peak = float(np.max(profile))
    if peak <= 0.0:
        raise ValueError("Профиль детектора пуст")

    center0 = float(np.sum(x * profile) / np.sum(profile))
    baseline0 = max(0.0, float(np.percentile(profile, 12)))
    amp0 = max(1.0, (peak - baseline0) / 2.0)
    p0 = np.array((center0, 10.0, 2.8, math.log(amp0), math.log(amp0), baseline0), dtype=float)
    lower = np.array((0.0, 0.35, 1.05, 0.0, 0.0, 0.0), dtype=float)
    upper_amp = max(peak * 200.0, 2.0)
    upper = np.array((float(x[-1]), 120.0, 12.0, math.log(upper_amp), math.log(upper_amp), peak), dtype=float)
    observed = np.maximum(profile, 0.0)

    def components(parameters):
        center, scale, power, log_a1, log_a2, _background = parameters
        center1 = center - 0.5 * separation
        center2 = center + 0.5 * separation
        g1 = np.exp(-np.power(np.abs((x - center1) / scale), power))
        g2 = np.exp(-np.power(np.abs((x - center2) / scale), power))
        return math.exp(log_a1) * g1, math.exp(log_a2) * g2

    def model(parameters):
        c1, c2 = components(parameters)
        return np.maximum(parameters[5] + c1 + c2, 1.0e-9)

    def poisson_deviance_residual(parameters):
        mu = model(parameters)
        y = observed
        term = np.zeros_like(y)
        positive = y > 0.0
        term[positive] = y[positive] * np.log(y[positive] / mu[positive])
        deviance = np.maximum(2.0 * (mu - y + term), 0.0)
        return np.sign(mu - y) * np.sqrt(deviance)

    fit = least_squares(
        poisson_deviance_residual, p0, bounds=(lower, upper),
        max_nfev=30000, x_scale="jac", ftol=1.0e-10, xtol=1.0e-10, gtol=1.0e-10,
    )
    fitted = model(fit.x)
    k1, k2 = components(fit.x)
    center, scale, power, log_a1, log_a2, background = map(float, fit.x)
    ratio = math.exp(log_a2 - log_a1)
    fwhm = 2.0 * scale * math.pow(math.log(2.0), 1.0 / power)
    ss_res = float(np.sum(np.square(observed - fitted)))
    ss_total = float(np.sum(np.square(observed - float(np.mean(observed)))))
    r2 = 1.0 - ss_res / ss_total if ss_total > 0.0 else 0.0
    rmse = math.sqrt(float(np.mean(np.square(observed - fitted)))) / peak
    dense_x = np.linspace(-4.0 * x.size, 5.0 * x.size, 12000)
    dense1 = math.exp(log_a1) * np.exp(-np.power(np.abs((dense_x - (center - 0.5 * separation)) / scale), power))
    dense2 = math.exp(log_a2) * np.exp(-np.power(np.abs((dense_x - (center + 0.5 * separation)) / scale), power))
    area1 = _integral(dense1, dense_x)
    area2 = _integral(dense2, dense_x)
    overlap = float(_integral(np.minimum(dense1, dense2), dense_x) / max(min(area1, area2), _EPS))

    reference_row = float(analysis.centerline_reference_row_px)
    center_row = float(analysis.centroid_row_px)
    k1_center = center - 0.5 * separation
    k2_center = center + 0.5 * separation
    fit_summary = TwoLineFit(
        center_column_px=center,
        center_row_px=center_row,
        line_separation_column_px=separation,
        line_separation_row_px=float(line_separation_row_px),
        component_scale_px=scale,
        super_gaussian_power=power,
        kalpha2_to_kalpha1_area_ratio=ratio,
        kalpha1_fwhm_px=fwhm,
        kalpha2_fwhm_px=fwhm,
        kalpha1_fwhm_mm=fwhm * analysis.measurement.pixel_pitch_mm,
        kalpha2_fwhm_mm=fwhm * analysis.measurement.pixel_pitch_mm,
        overlap_fraction_of_weaker_line=overlap,
        profile_r2=r2,
        profile_rmse_relative_to_peak=rmse,
        fitted_background_per_column=background,
        fit_success=bool(fit.success),
        fit_message=str(fit.message),
    )
    return fit_summary, fitted, k1, k2, np.array((k1_center, k2_center), dtype=float)


def decompose_direct_beam(
    measurement: DetectorMeasurement,
    *,
    trace,
    geometry: DetectorGeometry,
) -> DetectorDecomposition:
    """Analyze a direct-beam image and split it into two constrained components."""
    expected_shape = (geometry.pixels_y, geometry.pixels_x)
    if tuple(measurement.counts.shape) != expected_shape:
        raise ValueError(
            f"Размер кадра {measurement.counts.shape[::-1]} не совпадает с настройкой детектора "
            f"{geometry.pixels_x}×{geometry.pixels_y}"
        )
    if not math.isclose(measurement.pixel_pitch_mm, geometry.pixel_pitch_mm, rel_tol=0.0, abs_tol=1.0e-12):
        measurement = replace(measurement, pixel_pitch_mm=geometry.pixel_pitch_mm)
    analysis = analyze_detector_image(measurement)
    delta_col, delta_row, _distance = line_separation_on_detector(trace, geometry)
    fit, fitted_profile, _k1_profile, _k2_profile, centers = fit_two_line_profile(
        analysis,
        line_separation_column_px=delta_col,
        line_separation_row_px=delta_row,
    )
    height, width = analysis.signal_map.shape
    columns = np.arange(width, dtype=float)
    rows = np.arange(height, dtype=float)
    row_signal = np.sum(analysis.signal_map, axis=1)
    amp_ratio = float(fit.kalpha2_to_kalpha1_area_ratio)
    fraction1 = 1.0 / (1.0 + amp_ratio)
    fraction2 = amp_ratio / (1.0 + amp_ratio)
    k1_map = np.zeros((height, width), dtype=float)
    k2_map = np.zeros((height, width), dtype=float)
    # The central-ray separation has both a column and a row component after
    # detector roll. Shift the measured longitudinal envelope for each line,
    # then partition each detector row so Kα1+Kα2 exactly preserves measured
    # row counts. This honours the known small vertical line offset without
    # inventing unmeasured intensity beyond the cropped sensor area.
    shifted_env1 = np.interp(rows + 0.5 * delta_row, rows, row_signal, left=0.0, right=0.0)
    shifted_env2 = np.interp(rows - 0.5 * delta_row, rows, row_signal, left=0.0, right=0.0)
    for row in range(height):
        row_center = (
            fit.center_column_px
            + analysis.centerline_slope_col_per_row * (row - analysis.centerline_reference_row_px)
        )
        g1 = np.exp(-np.power(np.abs((columns - (row_center - 0.5 * delta_col)) / fit.component_scale_px), fit.super_gaussian_power))
        g2 = np.exp(-np.power(np.abs((columns - (row_center + 0.5 * delta_col)) / fit.component_scale_px), fit.super_gaussian_power))
        norm1, norm2 = float(np.sum(g1)), float(np.sum(g2))
        vertical1 = fraction1 * shifted_env1[row]
        vertical2 = fraction2 * shifted_env2[row]
        vertical_total = vertical1 + vertical2
        if vertical_total > _EPS and row_signal[row] > 0.0:
            k1_mass = row_signal[row] * vertical1 / vertical_total
            k2_mass = row_signal[row] * vertical2 / vertical_total
        else:
            k1_mass = row_signal[row] * fraction1
            k2_mass = row_signal[row] * fraction2
        if norm1 > _EPS:
            k1_map[row] = k1_mass * g1 / norm1
        if norm2 > _EPS:
            k2_map[row] = k2_mass * g2 / norm2
    reconstructed = k1_map + k2_map
    residual = analysis.signal_map - reconstructed
    return DetectorDecomposition(
        analysis=analysis,
        fit=fit,
        kalpha1_map=k1_map,
        kalpha2_map=k2_map,
        reconstructed_map=reconstructed,
        residual_map=residual,
        fitted_profile=fitted_profile,
        kalpha1_profile=_k1_profile,
        kalpha2_profile=_k2_profile,
        detector_geometry=geometry,
    )


def project_finite_beam_to_detector(
    finite_beam,
    *,
    geometry: DetectorGeometry,
    center_column_px: float,
    center_row_px: float,
    kalpha2_to_kalpha1_ratio: float = 1.0,
    slit_masks: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Histogram ideal finite-beam rays on the detector plane before calibration.

    This is the geometrical/Darwin prediction. It is intentionally not blurred
    to mimic the measured direct-beam profile; that measured response is shown
    as a separate empirical reconstruction.
    """
    if finite_beam is None or len(finite_beam.bundles) != 2:
        return np.zeros((geometry.pixels_y, geometry.pixels_x)), np.zeros((geometry.pixels_y, geometry.pixels_x)), "finite-beam bundle unavailable"
    maps: list[np.ndarray] = []
    roll = math.radians(geometry.detector_roll_deg)
    cos_roll, sin_roll = math.cos(roll), math.sin(roll)
    x_det = float(geometry.distance_from_crystal_mm)
    for index, bundle in enumerate(finite_beam.bundles):
        origin = np.asarray(bundle.crystal_points, dtype=float)
        directions = np.asarray(bundle.exit_directions, dtype=float)
        dx = directions[:, 0]
        valid = (
            np.asarray(bundle.hit_crystal, dtype=bool)
            & (dx > _EPS)
            & (origin[:, 0] < x_det - _EPS)
        )
        valid &= np.asarray(bundle.passes_collimator, dtype=bool) if geometry.apply_collimator else True
        if geometry.apply_slit:
            if slit_masks is not None and bundle.name in slit_masks:
                valid &= np.asarray(slit_masks[bundle.name], dtype=bool)
            else:
                valid &= np.asarray(bundle.passes_slit, dtype=bool)
        pixel_weights = np.asarray(bundle.weights, dtype=float) * np.asarray(bundle.reflectivity, dtype=float)
        valid &= np.isfinite(pixel_weights) & (pixel_weights > 0.0)
        if not np.any(valid):
            maps.append(np.zeros((geometry.pixels_y, geometry.pixels_x), dtype=float))
            continue
        travel = (x_det - origin[valid, 0]) / dx[valid]
        py = origin[valid, 1] + travel * directions[valid, 1]
        pz = origin[valid, 2] + travel * directions[valid, 2]
        col_mm = geometry.column_sign * (py * cos_roll + pz * sin_roll)
        row_mm = py * sin_roll - pz * cos_roll
        col = float(center_column_px) + col_mm / geometry.pixel_pitch_mm
        row = float(center_row_px) + row_mm / geometry.pixel_pitch_mm
        weights = pixel_weights[valid].copy()
        if index == 1:
            weights *= float(kalpha2_to_kalpha1_ratio)
        if np.sum(weights) <= _EPS:
            maps.append(np.zeros((geometry.pixels_y, geometry.pixels_x), dtype=float))
            continue
        image, _, _ = np.histogram2d(
            row, col,
            bins=(geometry.pixels_y, geometry.pixels_x),
            range=((-.5, geometry.pixels_y - .5), (-.5, geometry.pixels_x - .5)),
            weights=weights,
        )
        maps.append(image.astype(float))
    status = "geometric rays projected; ideal maps are not detector-response calibrated"
    return maps[0], maps[1], status
