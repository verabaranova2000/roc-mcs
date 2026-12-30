from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import qmc

from roc_mcs.monochromator_optics import finite_beam as finite_module
from roc_mcs.monochromator_optics.instrument_adapter import InstrumentOpticsFrame
from roc_mcs.monochromator_optics.finite_beam_engine import NUMBA_AVAILABLE
from roc_mcs.monochromator_optics.instrument_detector import (
    _StreamingDetectorAccumulator, _bundle_stage_transmission, _project_one_bundle,
)
from roc_mcs.monochromator_optics.model import MonochromatorOpticsConfig


def test_sobol_chunk_iterator_is_bitwise_equal_to_random_base2():
    for power in (8, 10):
        expected = qmc.Sobol(d=4, scramble=True, seed=713).random_base2(power)
        actual = np.concatenate(
            [points for _offset, points in finite_module._sobol_chunk_iterator(power, 713, 0, 256)],
            axis=0,
        )
        assert np.array_equal(actual, expected)


def _reference_trace():
    theta1 = math.radians(21.679042)
    theta2 = math.radians(21.816260)
    incident1 = np.array((math.cos(2.0 * theta1), math.sin(2.0 * theta1), 0.0))
    incident2 = np.array((math.cos(2.0 * theta2), math.sin(2.0 * theta2), 0.0))
    exit_direction = np.array((1.0, 0.0, 0.0))
    return SimpleNamespace(
        hkl=(4, 4, 0),
        wavelength_kalpha1_angstrom=0.7093187,
        energy_kalpha1_kev=17.479,
        wavelength_kalpha2_angstrom=0.713607,
        energy_kalpha2_kev=17.374,
        theta_kalpha1_deg=math.degrees(theta1),
        theta_kalpha2_deg=math.degrees(theta2),
        asymmetry_factor_magnitude=0.5,
        asymmetry_factor_kalpha2_magnitude=0.5,
        incident_direction_kalpha1=incident1,
        incident_direction_kalpha2=incident2,
        reflection_point_kalpha1=np.zeros(3),
        reflection_point_kalpha2=np.zeros(3),
        exit_direction_kalpha1=exit_direction,
        exit_direction_kalpha2=exit_direction,
        lattice_parameter_angstrom=5.4310205,
        source_point=-80.0 * incident1,
        surface_center=np.zeros(3),
        surface_normal=np.array((1.0, 0.0, 0.0)),
        surface_tangent=np.array((0.0, 1.0, 0.0)),
    )


def _test_config():
    return MonochromatorOpticsConfig(
        phase_space_power=8,
        phase_space_replicates=2,
        phase_space_seed=123,
        collimator_start_x_mm=96.0,
        collimator_length_mm=255.0,
        slit_position_x_mm=95.0,
        crystal_length_mm=5.0,
        crystal_width_mm=5.0,
    )


@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("numba", marks=pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba is optional"))],
)
def test_streamed_chunks_preserve_ray_trace_and_detector_histogram(monkeypatch, backend):
    # Structure factors are fixed here so this numerical equivalence test does
    # not depend on the optional xraylib installation. Physics kernel inputs
    # and all ray geometry are otherwise the same as the full-bundle route.
    monkeypatch.setattr(
        finite_module, "_structure_factor_pair",
        lambda hkl, energy, lattice: (80.0 + 0.0j, 80.0 + 0.0j, 160.0),
    )
    trace = _reference_trace()
    config = _test_config()
    kwargs = dict(
        trace=trace, config=config, focal_spot_short_mm=0.4,
        focal_spot_long_mm=12.0, compute_backend=backend,
    )
    full = finite_module.calculate_finite_beam(**kwargs)

    chunks = []
    normalization = {}
    def on_chunk(chunk):
        chunks.append(chunk)
    def on_complete(branch, name, replicate, weight_sum):
        normalization[(branch, replicate)] = weight_sum

    streamed = finite_module.calculate_finite_beam(
        **kwargs, ray_chunk_callback=on_chunk,
        replicate_complete_callback=on_complete,
        finite_beam_chunk_size=256,
    )
    assert [bundle.ray_count for bundle in streamed.bundles] == [0, 0]
    assert len(chunks) == 4
    assert len(normalization) == 4

    frame = InstrumentOpticsFrame(np.zeros(3))
    center = np.array((400.0, 0.0, 0.0))
    axis_u = np.array((0.0, 1.0, 0.0))
    axis_v = np.array((0.0, 0.0, 1.0))
    axis_n = np.array((1.0, 0.0, 0.0))
    accumulator = _StreamingDetectorAccumulator(
        frame=frame, detector_center=center, detector_u=axis_u,
        detector_v=axis_v, detector_n=axis_n,
        matrix_size_mm=14.08, pixels=256, replicates=2,
    )
    for chunk in chunks:
        accumulator.on_chunk(chunk)
    for (branch, replicate), weight_sum in normalization.items():
        accumulator.on_replicate_complete(branch, "Kα", replicate, weight_sum)
    result = accumulator.finish()
    assert np.count_nonzero(result["images"]) > 0, "Parity fixture must exercise non-empty detector pixels"

    for branch, bundle in enumerate(full.bundles):
        branch_chunks = [chunk for chunk in chunks if chunk.branch_index == branch]
        assert len(branch_chunks) == 2
        np.testing.assert_allclose(
            np.concatenate([chunk.source_points for chunk in branch_chunks]),
            bundle.source_points, rtol=2e-13, atol=2e-13,
        )
        np.testing.assert_allclose(
            np.concatenate([chunk.incident_directions for chunk in branch_chunks]),
            bundle.incident_directions, rtol=2e-13, atol=2e-13,
        )
        for chunk_field, bundle_field in (
            ("crystal_points", "crystal_points"),
            ("exit_directions", "exit_directions"),
            ("slit_points", "slit_points"),
            ("reflectivity", "reflectivity"),
        ):
            np.testing.assert_allclose(
                np.concatenate([getattr(chunk.ray_trace, chunk_field) for chunk in branch_chunks]),
                getattr(bundle, bundle_field), rtol=2e-12, atol=2e-13, equal_nan=True,
            )
        normalized_chunk_weights = np.concatenate([
            chunk.importance_weights / normalization[(branch, chunk.replicate_index)] / 2.0
            for chunk in branch_chunks
        ])
        np.testing.assert_allclose(
            normalized_chunk_weights, bundle.weights, rtol=2e-13, atol=2e-15,
        )
        for chunk_field, bundle_field in (
            ("hit_crystal", "hit_crystal"),
            ("passes_slit", "passes_slit"),
            ("passes_collimator", "passes_collimator"),
            ("passes_system", "passes_system"),
        ):
            np.testing.assert_array_equal(
                np.concatenate([getattr(chunk.ray_trace, chunk_field) for chunk in branch_chunks]),
                getattr(bundle, bundle_field),
            )

        image, replicate_images, deposited, transmission, capture = _project_one_bundle(
            bundle, frame=frame, detector_center=center,
            detector_u=axis_u, detector_v=axis_v, detector_n=axis_n,
            matrix_size_mm=14.08, pixels=256,
        )
        np.testing.assert_allclose(result["images"][branch], image, rtol=2e-12, atol=2e-14)
        np.testing.assert_allclose(
            result["replicate_images"][branch], replicate_images, rtol=2e-12, atol=2e-14,
        )
        assert result["deposited"][branch] == pytest.approx(deposited, rel=2e-12, abs=2e-14)
        assert result["transmission"][branch] == pytest.approx(transmission, rel=2e-12, abs=2e-14)
        assert result["sensor_capture"][branch] == pytest.approx(capture, rel=2e-12, abs=2e-14)
        assert result["slit_transmission"][branch] == pytest.approx(
            _bundle_stage_transmission(bundle, "passes_slit"), rel=2e-12, abs=2e-14,
        )
        assert result["collimator_transmission"][branch] == pytest.approx(
            _bundle_stage_transmission(bundle, "passes_collimator"), rel=2e-12, abs=2e-14,
        )

    # The full reference retained N rays per line; streaming retained no ray
    # bundles after the callbacks, only the compact image accumulator.
    assert [bundle.ray_count for bundle in full.bundles] == [512, 512]


@pytest.mark.parametrize(
    "backend", ["numpy", pytest.param("numba", marks=pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba is optional"))],
)
def test_streaming_accumulator_handles_zero_detector_hits_without_error(backend):
    frame = InstrumentOpticsFrame(np.zeros(3))
    accumulator = _StreamingDetectorAccumulator(
        frame=frame, detector_center=np.array((-10.0, 0.0, 0.0)),
        detector_u=np.array((0.0, 1.0, 0.0)), detector_v=np.array((0.0, 0.0, 1.0)),
        detector_n=np.array((1.0, 0.0, 0.0)), matrix_size_mm=4.0,
        pixels=4, replicates=2,
    )
    trace = SimpleNamespace(
        crystal_points=np.zeros((2, 3)),
        exit_directions=np.tile((1.0, 0.0, 0.0), (2, 1)),
        reflectivity=np.ones(2),
        hit_crystal=np.ones(2, dtype=bool),
        passes_slit=np.ones(2, dtype=bool),
        passes_collimator=np.ones(2, dtype=bool),
        passes_system=np.ones(2, dtype=bool),
        backend=backend,
    )
    for branch in (0, 1):
        for replicate in (0, 1):
            chunk = SimpleNamespace(
                branch_index=branch, replicate_index=replicate,
                ray_trace=trace, importance_weights=np.ones(2),
            )
            # The detector plane is deliberately behind the outgoing rays.
            accumulator.on_chunk(chunk)
            accumulator.on_replicate_complete(branch, "Kα", replicate, 2.0)
    result = accumulator.finish()
    assert np.count_nonzero(result["images"]) == 0
    assert np.all(result["sensor_capture"] == 0.0)
    assert np.all(result["transmission"] == 1.0)


def test_streaming_rejects_bad_chunk_sizes():
    with pytest.raises(ValueError, match="степенью двойки"):
        list(finite_module._sobol_chunk_iterator(8, 1, 0, 300))
