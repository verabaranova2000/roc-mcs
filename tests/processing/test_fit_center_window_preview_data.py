from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from roc_mcs.gui.processing_workbench.fit_preview_data import (
    build_fit_center_window_preview_data,
    theta0_fit_bounds,
)


def _bundle(arrays, *, grid_id="grid-A"):
    return SimpleNamespace(arrays=arrays, metadata={"grid_id": grid_id})


def test_theta0_bounds_are_a_clipped_half_width_and_can_be_fixed():
    theta = np.linspace(0.0, 100.0, 11)

    assert theta0_fit_bounds(theta, 5.0, 20.0) == (0.0, 25.0)
    assert theta0_fit_bounds(theta, 95.0, 20.0) == (75.0, 100.0)
    assert theta0_fit_bounds(theta, 50.0, 20.0) == (30.0, 70.0)
    assert theta0_fit_bounds(
        theta, 50.0, 20.0, allow_center_shift=False
    ) == (50.0, 50.0)


def test_theta0_bounds_reject_non_monotonic_or_invalid_inputs():
    with pytest.raises(ValueError, match="возрастающей"):
        theta0_fit_bounds([0.0, 2.0, 1.0], 1.0, 0.5)
    with pytest.raises(ValueError, match="center_window"):
        theta0_fit_bounds([0.0, 1.0, 2.0], 1.0, 0.0)
    with pytest.raises(ValueError, match="Недопустимый интервал"):
        theta0_fit_bounds([0.0, 1.0, 2.0], -10.0, 1.0)


def test_fit_preview_uses_single_measured_pixel_trace_and_actual_peak_seeds():
    theta = np.arange(6.0)
    data = np.arange(2 * 2 * 6, dtype=float).reshape(2, 2, 6)
    scan = _bundle(
        {
            "data_yxt": data,
            "theta": theta,
            "x_coords": np.array([10.0, 20.0]),
            "y_coords": np.array([100.0, 200.0]),
            "valid_mask_yxt": np.ones_like(data, dtype=bool),
            "analysis_valid_mask_yx": np.ones((2, 2), dtype=bool),
        }
    )
    catalog = pd.DataFrame(
        {
            "x": [1, 1, 0],
            "y": [0, 0, 1],
            "theta": [2.0, 4.0, 3.0],
        }
    )

    payload = build_fit_center_window_preview_data(
        scan, catalog, None, 20.0, 100.0, use_spike_mask=False
    )

    np.testing.assert_array_equal(payload["theta"], theta)
    np.testing.assert_array_equal(payload["intensity"], data[0, 1, :])
    np.testing.assert_array_equal(payload["peak_centers"], np.array([2.0, 4.0]))
    assert payload["pixel_x"] == 1
    assert payload["pixel_y"] == 0
    assert payload["n_valid"] == 6
    assert payload["use_spike_mask"] is False


def test_fit_preview_intersects_scan_analysis_and_optional_spike_validity():
    theta = np.arange(5.0)
    data = np.ones((2, 2, 5), dtype=float)
    scan_valid = np.ones_like(data, dtype=bool)
    scan_valid[0, 1, 1] = False
    analysis_valid = np.ones((2, 2), dtype=bool)
    spike_valid = np.ones_like(data, dtype=bool)
    spike_valid[0, 1, 3] = False
    scan = _bundle(
        {
            "data_yxt": data,
            "theta": theta,
            "x_coords": np.array([0.0, 1.0]),
            "y_coords": np.array([0.0, 1.0]),
            "valid_mask_yxt": scan_valid,
            "analysis_valid_mask_yx": analysis_valid,
        }
    )
    spikes = _bundle({"valid_mask_yxt": spike_valid})
    catalog = pd.DataFrame({"x": [1], "y": [0], "theta": [2.0]})

    with_spike_mask = build_fit_center_window_preview_data(
        scan, catalog, spikes, 1.0, 0.0, use_spike_mask=True
    )
    without_spike_mask = build_fit_center_window_preview_data(
        scan, catalog, spikes, 1.0, 0.0, use_spike_mask=False
    )

    assert np.isnan(with_spike_mask["intensity"][1])
    assert np.isnan(with_spike_mask["intensity"][3])
    assert np.isnan(without_spike_mask["intensity"][1])
    assert np.isfinite(without_spike_mask["intensity"][3])
    assert with_spike_mask["n_valid"] == 3
    assert without_spike_mask["n_valid"] == 4
    assert with_spike_mask["use_spike_mask"] is True
    assert without_spike_mask["use_spike_mask"] is False


def test_fit_preview_rejects_coordinates_outside_the_detector_grid():
    scan = _bundle(
        {
            "data_yxt": np.ones((1, 2, 4), dtype=float),
            "theta": np.arange(4.0),
            "x_coords": np.array([10.0, 20.0]),
            "y_coords": np.array([5.0]),
        }
    )
    catalog = pd.DataFrame({"x": [0], "y": [0], "theta": [2.0]})

    with pytest.raises(ValueError, match="вне текущей detector-grid"):
        build_fit_center_window_preview_data(
            scan, catalog, None, 100.0, 5.0, use_spike_mask=False
        )
