from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from roc_mcs.monochromator_optics.instrument_adapter import InstrumentOpticsFrame
from roc_mcs.monochromator_optics.instrument_detector import _project_one_bundle


def test_projection_uses_detector_local_axes_pixel_bins_and_flux_conservation():
    # Detector plane: x=10, U=+Y, V=+Z, normal=+X.  Pixel pitch=1 mm.
    points = np.array((
        (0.0, -0.5, -0.5),
        (0.0,  0.5,  0.5),
        (0.0, -1.5,  1.5),
        (0.0,  1.5, -1.5),
    ))
    directions = np.tile((1.0, 0.0, 0.0), (4, 1))
    bundle = SimpleNamespace(
        replicate_count=2,
        crystal_points=points,
        exit_directions=directions,
        passes_system=np.ones(4, dtype=bool),
        hit_crystal=np.ones(4, dtype=bool),
        replicate_ids=np.array((0, 0, 1, 1), dtype=np.int16),
        weights=np.full(4, 0.5, dtype=np.float64),
        reflectivity=np.ones(4, dtype=np.float64),
    )
    image, replicate_images, deposited, transmitted_fraction, sensor_fraction = _project_one_bundle(
        bundle,
        frame=InstrumentOpticsFrame(np.zeros(3)),
        detector_center=np.array((10.0, 0.0, 0.0)),
        detector_u=np.array((0.0, 1.0, 0.0)),
        detector_v=np.array((0.0, 0.0, 1.0)),
        detector_n=np.array((1.0, 0.0, 0.0)),
        matrix_size_mm=4.0,
        pixels=4,
    )
    assert image.shape == (4, 4)
    assert replicate_images.shape == (2, 4, 4)
    # Detector row 0 is +V, column 0 is -U.
    assert image[2, 1] == 0.5
    assert image[1, 2] == 0.5
    assert image[0, 0] == 0.5
    assert image[3, 3] == 0.5
    assert np.isclose(image.sum(), 2.0)
    assert np.isclose(transmitted_fraction, 1.0)
    assert np.isclose(sensor_fraction, 1.0)
    assert np.isclose(deposited, 2.0)


def test_projection_discards_rays_that_miss_finite_active_area_or_go_away():
    points = np.array(((0.0, 20.0, 0.0), (0.0, 0.0, 0.0)))
    directions = np.array(((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)))
    bundle = SimpleNamespace(
        replicate_count=1,
        crystal_points=points,
        exit_directions=directions,
        passes_system=np.array((True, False), dtype=bool),
        hit_crystal=np.ones(2, dtype=bool),
        replicate_ids=np.zeros(2, dtype=np.int16),
        weights=np.array((0.5, 0.5)),
        reflectivity=np.ones(2),
    )
    image, _, deposited, transmission_fraction, sensor_fraction = _project_one_bundle(
        bundle,
        frame=InstrumentOpticsFrame(np.zeros(3)),
        detector_center=np.array((10.0, 0.0, 0.0)),
        detector_u=np.array((0.0, 1.0, 0.0)),
        detector_v=np.array((0.0, 0.0, 1.0)),
        detector_n=np.array((1.0, 0.0, 0.0)),
        matrix_size_mm=4.0,
        pixels=4,
    )
    assert deposited == 0.0
    # Both rays were accepted by the beamline masks, but neither intersects
    # the active detector area in the forward half-space.
    assert transmission_fraction == 0.5
    assert sensor_fraction == 0.0
    assert np.count_nonzero(image) == 0


def test_projection_respects_a_tilted_detector_local_basis():
    gamma = np.deg2rad(31.0)
    normal = np.array((np.cos(gamma), np.sin(gamma), 0.0))
    tangent = np.array((-np.sin(gamma), np.cos(gamma), 0.0))
    vertical = np.array((0.0, 0.0, 1.0))
    detector_center = np.array((10.0, -3.0, 2.0))
    # Ray reaches the detector at u=+1.5 mm, v=+0.5 mm.
    hit = detector_center + 1.5*tangent + 0.5*vertical
    start = hit - 12.0*normal
    bundle = SimpleNamespace(
        replicate_count=1,
        crystal_points=start[None, :],
        exit_directions=normal[None, :],
        passes_system=np.array((True,)),
        hit_crystal=np.array((True,)),
        replicate_ids=np.array((0,), dtype=np.int16),
        weights=np.array((1.0,)),
        reflectivity=np.array((1.0,)),
    )
    image, _, deposited, transmission, sensor = _project_one_bundle(
        bundle, frame=InstrumentOpticsFrame(np.zeros(3)),
        detector_center=detector_center, detector_u=tangent,
        detector_v=vertical, detector_n=normal,
        matrix_size_mm=4.0, pixels=4,
    )
    # +U column 3, +V row 1 in the detector-local pixel convention.
    assert image[1, 3] == 1.0
    assert deposited == 1.0
    assert transmission == 1.0
    assert sensor == 1.0
