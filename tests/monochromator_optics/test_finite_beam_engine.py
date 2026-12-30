from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from roc_mcs.monochromator_optics.finite_beam_engine import (
    NUMBA_AVAILABLE,
    trace_finite_beam_rays,
)


def _inputs(count: int = 1024):
    rng = np.random.default_rng(20261229)
    theta = 0.42
    central_i = np.array((-np.cos(theta), np.sin(theta), 0.0))
    central_o = np.array((np.cos(theta), np.sin(theta), 0.0))
    sources = np.zeros((count, 3), dtype=np.float64)
    sources[:, 0] = 12.0
    sources[:, 1:] = rng.normal(0.0, 0.7, (count, 2))
    dy = rng.normal(0.0, 3e-4, count)
    dz = rng.normal(0.0, 3e-4, count)
    directions = np.column_stack((-np.sqrt(1.0-dy*dy-dz*dz), dy, dz))
    base_weights = rng.random(count)
    base_weights /= base_weights.sum()
    theta_bragg = np.arcsin(abs(float(np.dot(central_i, np.array((1.0, 0.0, 0.0))))))
    config = SimpleNamespace(
        slit_position_x_mm=2.0,
        slit_opening_y_mm=6.0,
        slit_opening_z_mm=6.0,
        slit_center_y_mm=0.0,
        slit_center_z_mm=0.0,
        collimator_start_x_mm=2.0,
        collimator_length_mm=8.0,
        collimator_bore_diameter_mm=10.0,
    )
    args = dict(
        sources=sources,
        directions=directions,
        base_weights=base_weights,
        surface_center=np.zeros(3),
        surface_normal=np.array((1.0, 0.0, 0.0)),
        surface_tangent=np.array((0.0, 1.0, 0.0)),
        width_axis=np.array((0.0, 0.0, 1.0)),
        crystal_length_mm=8.0,
        crystal_width_mm=8.0,
        lattice_normal=np.array((1.0, 0.0, 0.0)),
        theta_bragg_rad=theta_bragg,
        sigma_width_rad=2e-3,
        pi_width_rad=1.8e-3,
        polarization="unpolarized",
        central_incident=central_i,
        central_exit=central_o,
        wavelength_angstrom=1.0,
        config=config,
    )
    return args


def test_numpy_ray_engine_returns_finite_contract_and_conserves_input_weights():
    args = _inputs(128)
    result = trace_finite_beam_rays(**args, backend="numpy")
    assert result.backend == "numpy"
    assert result.crystal_points.shape == (128, 3)
    assert result.exit_directions.shape == (128, 3)
    assert np.isclose(result.weights.sum(), args["base_weights"].sum())
    assert np.allclose(np.linalg.norm(result.exit_directions, axis=1), 1.0, atol=2e-12)
    assert np.isfinite(result.reflectivity).all()
    assert np.all((result.reflectivity >= 0.0) & (result.reflectivity <= 1.0))


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba optional backend is not installed")
def test_numba_backend_matches_numpy_reference_without_fastmath_drift():
    args = _inputs(4096)
    reference = trace_finite_beam_rays(**args, backend="numpy")
    compiled = trace_finite_beam_rays(**args, backend="numba")
    assert compiled.backend == "numba"
    for name in (
        "crystal_points", "exit_directions", "slit_points", "weights",
        "deviation_rad", "reflectivity_sigma", "reflectivity_pi", "reflectivity",
        "tube_clearance_mm",
    ):
        left = getattr(reference, name)
        right = getattr(compiled, name)
        np.testing.assert_allclose(left, right, rtol=2e-12, atol=2e-13, equal_nan=True)
    for name in (
        "hit_crystal", "passes_slit", "passes_collimator", "passes_system",
    ):
        np.testing.assert_array_equal(getattr(reference, name), getattr(compiled, name))


def test_invalid_backend_is_rejected():
    with pytest.raises(ValueError, match="backend"):
        trace_finite_beam_rays(**_inputs(4), backend="gpu-magic")


def test_zero_direction_vector_is_rejected_before_backend_dispatch():
    args = _inputs(4)
    args["directions"][2] = 0.0
    with pytest.raises(ValueError, match="non-zero"):
        trace_finite_beam_rays(**args, backend="numpy")
    if NUMBA_AVAILABLE:
        with pytest.raises(ValueError, match="non-zero"):
            trace_finite_beam_rays(**args, backend="numba")
