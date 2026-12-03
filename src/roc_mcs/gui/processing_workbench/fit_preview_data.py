"""Prepare a bounded, scientifically faithful input for the Fit form preview.

The preview deliberately shows one measured detector-pixel ROC, not a smoothed
neighbourhood average. Fit consumes the measured Scan trace and the peak seeds
from the upstream peak catalogue; optional Spike detection contributes only its
validity mask. The helper keeps these contracts explicit and testable without Qt.
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _nearest_axis_index(axis: Any, coordinate: float, name: str) -> int:
    values = np.asarray(axis, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"Ось {name} не является конечной одномерной осью")
    if values.size > 1:
        delta = np.diff(values)
        if not (np.all(delta > 0) or np.all(delta < 0)):
            raise ValueError(f"Ось {name} должна быть строго монотонной")
        half_step = float(np.median(np.abs(delta))) / 2.0
        low = min(float(values[0]), float(values[-1])) - half_step
        high = max(float(values[0]), float(values[-1])) + half_step
        if not low <= float(coordinate) <= high:
            raise ValueError(
                f"Координата {name}={float(coordinate):.6g} вне текущей detector-grid"
            )
    elif not np.isclose(float(values[0]), float(coordinate), rtol=0.0, atol=1e-9):
        raise ValueError(f"Координата {name} не соответствует единственному пикселю")
    return int(np.argmin(np.abs(values - float(coordinate))))


def theta0_fit_bounds(
    theta: Any,
    theta_detected: float,
    center_window: float,
    *,
    allow_center_shift: bool = True,
) -> tuple[float, float]:
    """Return the exact ``theta0`` interval used by ``initialize_component``.

    ``center_window`` is a half-width (±), not a full width. When center shift
    is disabled the parameter is fixed at the detected seed centre and the
    interval collapses to that value. Active bounds are clipped to the acquired
    theta-axis endpoints exactly as in ``roc_mcs.fitting.preparation``.
    """
    axis = np.asarray(theta, dtype=float)
    if axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all():
        raise ValueError("Ось θ должна содержать не менее двух конечных значений")
    if np.any(np.diff(axis) <= 0):
        raise ValueError("Ось θ должна быть строго возрастающей")
    center = float(theta_detected)
    half_width = float(center_window)
    if not np.isfinite(center) or not np.isfinite(half_width) or half_width <= 0.0:
        raise ValueError("Центр пика и center_window должны быть конечными; center_window > 0")
    if not bool(allow_center_shift):
        return center, center
    low = max(float(axis[0]), center - half_width)
    high = min(float(axis[-1]), center + half_width)
    if low >= high:
        raise ValueError(
            f"Недопустимый интервал theta0 для seed θ={center:.6g}: "
            f"[{low:.6g}, {high:.6g}]"
        )
    return low, high


def build_fit_center_window_preview_data(
    scan_bundle: Any,
    peak_catalog: Any,
    spikes_bundle: Any | None,
    detector_x: float,
    detector_y: float,
    *,
    use_spike_mask: bool = True,
    peak_grid_id: str | None = None,
) -> dict[str, Any]:
    """Build the exact single-pixel measured ROC and Fit seed centres.

    This is a display-only reader. It does not fit, interpolate, smooth or alter
    the Scan data. The optional Spike artifact is used only for the same
    ``valid_mask_yxt`` intersection as the production ``fit.scan`` operation.
    """
    arrays = scan_bundle.arrays
    measured = np.asarray(arrays["data_yxt"], dtype=float)
    theta = np.asarray(arrays["theta"], dtype=float)
    x_coords = np.asarray(arrays["x_coords"], dtype=float)
    y_coords = np.asarray(arrays["y_coords"], dtype=float)
    if measured.ndim != 3:
        raise ValueError("Scan data_yxt должен иметь форму Y×X×θ")
    ny, nx, ntheta = measured.shape
    if theta.shape != (ntheta,) or theta.size < 2 or not np.isfinite(theta).all():
        raise ValueError("Ось θ не согласована с Scan-входом или содержит нечисловые значения")
    if np.any(np.diff(theta) <= 0):
        raise ValueError("Fit требует строго возрастающую ось θ")
    if x_coords.shape != (nx,) or y_coords.shape != (ny,):
        raise ValueError("Координатные оси не согласованы с Scan-входом")

    scan_grid = str(scan_bundle.metadata.get("grid_id", ""))
    # DataFrames do not normally carry artifact metadata. The Qt worker passes
    # the peak artifact's immutable grid_id explicitly; a DataFrame attrs value
    # remains a useful fallback for direct callers and isolated tests.
    peak_grid = str(
        peak_grid_id or getattr(peak_catalog, "attrs", {}).get("grid_id", "")
    )
    if peak_grid and scan_grid and peak_grid != scan_grid:
        raise ValueError("Каталог пиков и Scan относятся к разным spatial-grid")

    ix = _nearest_axis_index(x_coords, detector_x, "X")
    iy = _nearest_axis_index(y_coords, detector_y, "Y")

    valid = np.isfinite(theta) & np.isfinite(measured[iy, ix])
    scan_valid_value = arrays.get("valid_mask_yxt")
    if scan_valid_value is not None:
        scan_valid = np.asarray(scan_valid_value, dtype=bool)
        if scan_valid.shape != measured.shape:
            raise ValueError("Scan valid_mask_yxt не согласована с data_yxt")
        valid &= scan_valid[iy, ix]

    analysis_valid_value = arrays.get("analysis_valid_mask_yx")
    if analysis_valid_value is not None:
        analysis_valid = np.asarray(analysis_valid_value, dtype=bool)
        if analysis_valid.shape != (ny, nx):
            raise ValueError("Scan analysis_valid_mask_yx не согласована с data_yxt")
        if not bool(analysis_valid[iy, ix]):
            valid[:] = False

    if use_spike_mask and spikes_bundle is not None:
        spike_grid = str(spikes_bundle.metadata.get("grid_id", ""))
        if scan_grid and spike_grid != scan_grid:
            raise ValueError("Spike mask и Scan относятся к разным spatial-grid")
        spike_valid_value = spikes_bundle.arrays.get("valid_mask_yxt")
        if spike_valid_value is None:
            raise ValueError("Spike artifact не содержит valid_mask_yxt, необходимый для Fit")
        spike_valid = np.asarray(spike_valid_value, dtype=bool)
        if spike_valid.shape != measured.shape:
            raise ValueError("Spike valid_mask_yxt не согласована с Scan data_yxt")
        valid &= spike_valid[iy, ix]

    catalog = peak_catalog
    required = {"x", "y", "theta"}
    missing = required.difference(getattr(catalog, "columns", ()))
    if missing:
        raise ValueError(f"peak_catalog не содержит обязательные столбцы: {sorted(missing)}")
    peak_x = np.asarray(catalog["x"], dtype=float)
    peak_y = np.asarray(catalog["y"], dtype=float)
    peak_theta = np.asarray(catalog["theta"], dtype=float)
    if not (peak_x.shape == peak_y.shape == peak_theta.shape):
        raise ValueError("Столбцы x/y/theta в peak_catalog имеют разные размеры")
    if not (np.isfinite(peak_x).all() and np.isfinite(peak_y).all() and np.isfinite(peak_theta).all()):
        raise ValueError("peak_catalog содержит неконечные координаты или θ")
    if np.any(peak_x != np.rint(peak_x)) or np.any(peak_y != np.rint(peak_y)):
        raise ValueError("Координаты x/y в peak_catalog должны быть целочисленными индексами")
    if np.any((peak_x < 0) | (peak_x >= nx) | (peak_y < 0) | (peak_y >= ny)):
        raise ValueError("В peak_catalog обнаружены координаты вне Scan detector-grid")
    selected = (peak_x.astype(np.int64) == ix) & (peak_y.astype(np.int64) == iy)
    centers = peak_theta[selected]
    centers = centers[np.argsort(centers, kind="stable")]
    if centers.size and np.any((centers < theta[0]) | (centers > theta[-1])):
        raise ValueError("θ-затравка peak_catalog выходит за диапазон Scan-оси θ")

    curve = np.array(measured[iy, ix, :], dtype=float, copy=True)
    curve[~valid] = np.nan
    return {
        "theta": theta.copy(),
        "intensity": curve,
        "valid_mask": valid.copy(),
        "peak_centers": np.asarray(centers, dtype=float),
        "pixel_x": int(ix),
        "pixel_y": int(iy),
        "detector_x": float(x_coords[ix]),
        "detector_y": float(y_coords[iy]),
        "grid_id": scan_grid,
        "n_valid": int(np.count_nonzero(valid)),
        "n_total": int(ntheta),
        "use_spike_mask": bool(use_spike_mask and spikes_bundle is not None),
    }
