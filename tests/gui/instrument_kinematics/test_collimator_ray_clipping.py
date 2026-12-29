from types import SimpleNamespace

import numpy as np
import pytest

from roc_mcs.gui.instrument_kinematics.vtk_scene import _collimator_ray_terminal_point


@pytest.fixture

def config():
    return SimpleNamespace(
        collimator_start_x_mm=96.0,
        collimator_length_mm=255.0,
        collimator_bore_diameter_mm=18.0,
    )


def test_on_axis_ray_reaches_outlet(config):
    point, accepted = _collimator_ray_terminal_point(
        np.array((0.0, 0.0, 0.0)), np.array((1.0, 0.0, 0.0)), config,
    )
    assert accepted is True
    np.testing.assert_allclose(point, (351.0, 0.0, 0.0), atol=1e-12)


def test_ray_that_hits_circular_bore_wall_stops_at_first_contact(config):
    direction = np.array((1.0, 0.05, 0.0))
    point, accepted = _collimator_ray_terminal_point(
        np.array((0.0, 0.0, 0.0)), direction, config,
    )
    assert accepted is False
    assert point[0] == pytest.approx(180.0, abs=1e-9)
    assert np.hypot(point[1], point[2]) == pytest.approx(9.0, abs=1e-9)


def test_ray_outside_entrance_bore_stops_at_entrance(config):
    point, accepted = _collimator_ray_terminal_point(
        np.array((0.0, 0.0, 0.0)), np.array((1.0, 0.1, 0.0)), config,
    )
    assert accepted is False
    assert point[0] == pytest.approx(96.0)
