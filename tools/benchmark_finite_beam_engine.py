from __future__ import annotations

"""Reproducible NumPy-vs-Numba microbenchmark for the finite-beam ray kernel.

Run from the ROC-MCS root with ``python tools/benchmark_finite_beam_engine.py``.
The script measures a warmed kernel and checks numerical parity before timing.
It does not require xraylib because it benchmarks only the geometry kernel.
"""

import argparse
import time
from types import SimpleNamespace

import numpy as np

from roc_mcs.monochromator_optics.finite_beam_engine import (
    NUMBA_AVAILABLE, NUMBA_VERSION, trace_finite_beam_rays,
)


def _build_inputs(count: int, seed: int):
    rng = np.random.default_rng(seed)
    sources = np.zeros((count, 3), dtype=np.float64)
    sources[:, 1:] = rng.normal(0.0, 0.15, (count, 2))
    directions = rng.normal(0.0, 7e-4, (count, 3))
    directions[:, 0] += 1.0
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    weights = np.full(count, 1.0 / count, dtype=np.float64)
    normal = np.array((0.30, -0.40, np.sqrt(0.75)), dtype=np.float64)
    tangent = np.array((0.0, 1.0, 0.0), dtype=np.float64)
    width = np.cross(normal, tangent)
    width /= np.linalg.norm(width)
    central_i = np.array((1.0, 0.0, 0.0), dtype=np.float64)
    central_o = np.array((0.80, 0.50, -0.331662479), dtype=np.float64)
    central_o /= np.linalg.norm(central_o)
    config = SimpleNamespace(
        slit_position_x_mm=300.0, slit_opening_y_mm=18.0, slit_opening_z_mm=18.0,
        slit_center_y_mm=0.0, slit_center_z_mm=0.0,
        collimator_start_x_mm=320.0, collimator_length_mm=255.0,
        collimator_bore_diameter_mm=18.0,
    )
    kwargs = dict(
        surface_center=np.array((80.0, 0.0, 0.0)), surface_normal=normal,
        surface_tangent=tangent, width_axis=width,
        crystal_length_mm=36.0, crystal_width_mm=20.0,
        lattice_normal=normal, theta_bragg_rad=float(np.arcsin(0.30)),
        sigma_width_rad=2e-5, pi_width_rad=1.5e-5,
        polarization="unpolarized", central_incident=central_i,
        central_exit=central_o, wavelength_angstrom=0.7093, config=config,
    )
    return sources, directions, weights, kwargs


def _timed(callable_, repeats: int) -> tuple[float, object]:
    samples = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = callable_()
        samples.append(time.perf_counter() - started)
    return float(np.median(samples)), result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rays", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    if args.rays < 1024 or args.repeats < 1:
        parser.error("--rays must be >=1024 and --repeats must be >=1")
    sources, directions, weights, kwargs = _build_inputs(args.rays, args.seed)
    numpy_time, numpy_result = _timed(
        lambda: trace_finite_beam_rays(
            sources=sources, directions=directions, base_weights=weights,
            backend="numpy", **kwargs,
        ), args.repeats,
    )
    print(f"Numba available: {NUMBA_AVAILABLE} ({NUMBA_VERSION})")
    if not NUMBA_AVAILABLE:
        print(f"NumPy reference median: {numpy_time:.6f} s")
        return 0
    # First call includes compilation/cache load; perform it separately.
    started = time.perf_counter()
    compiled_result = trace_finite_beam_rays(
        sources=sources, directions=directions, base_weights=weights,
        backend="numba", **kwargs,
    )
    warmup_time = time.perf_counter() - started
    numba_time, compiled_result = _timed(
        lambda: trace_finite_beam_rays(
            sources=sources, directions=directions, base_weights=weights,
            backend="numba", **kwargs,
        ), args.repeats,
    )
    for name in (
        "crystal_points", "exit_directions", "slit_points", "weights",
        "deviation_rad", "reflectivity_sigma", "reflectivity_pi",
        "reflectivity", "tube_clearance_mm",
    ):
        # Near |deviation / Darwin_width| = 1, the analytic Darwin branch has
        # a square-root cusp.  One-ulp differences in the angle calculation
        # can therefore be magnified to a few ppb in R, even though the ray
        # geometry itself agrees at ~1e-13 mm / ~1e-15 in direction.
        # Bound those reflectivity values separately; acceptance masks remain
        # bitwise identical and no physical model or fast-math is introduced.
        tolerance = 4e-9 if name in {"reflectivity_sigma", "reflectivity_pi", "reflectivity"} else 4e-10
        np.testing.assert_allclose(
            getattr(numpy_result, name), getattr(compiled_result, name),
            rtol=tolerance, atol=3e-13, equal_nan=True,
        )
    for name in ("hit_crystal", "passes_slit", "passes_collimator", "passes_system"):
        np.testing.assert_array_equal(getattr(numpy_result, name), getattr(compiled_result, name))
    print(f"NumPy median: {numpy_time:.6f} s")
    print(f"Numba warm-up/compile: {warmup_time:.6f} s")
    print(f"Numba warmed median: {numba_time:.6f} s")
    print(f"Speed-up: {numpy_time / numba_time:.3f}x")
    print("Parity: all checked float arrays and acceptance masks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
