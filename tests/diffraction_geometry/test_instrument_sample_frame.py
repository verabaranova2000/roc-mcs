from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_diffraction import (
    instrument_sample_frame_from_mapping,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOMINAL_CONFIG = PROJECT_ROOT / "config" / "instrument_kinematics_nominal.json"


def _nominal_mapping():
    return json.loads(NOMINAL_CONFIG.read_text(encoding="utf-8"))


def test_nominal_instrument_config_maps_table_pressure_and_cut_to_body_axes():
    payload = _nominal_mapping()
    original = deepcopy(payload)

    frame = instrument_sample_frame_from_mapping(payload)

    assert (frame.geometry.specimen_x_mm, frame.geometry.specimen_y_mm,
            frame.geometry.specimen_z_mm) == pytest.approx((1.5, 9.0, 15.0))
    np.testing.assert_allclose(frame.pressure_direction_body, (0.0, 0.0, -1.0), atol=2e-8)
    np.testing.assert_allclose(frame.cut_normal_body, (1.0, 0.0, 0.0), atol=2e-8)
    np.testing.assert_allclose(
        frame.body_to_crystal @ frame.pressure_direction_body,
        frame.pressure_direction_crystal, atol=2e-10,
    )
    np.testing.assert_allclose(
        frame.body_to_lab @ frame.pressure_direction_body,
        frame.pressure_direction_lab, atol=2e-10,
    )
    for rotation in (frame.body_to_lab, frame.crystal_to_lab, frame.body_to_crystal):
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=2e-9)
        assert np.linalg.det(rotation) == pytest.approx(1.0, abs=2e-9)
    assert len(frame.reflection_polygons_body) == 3
    assert payload == original, "Orientation import must not mutate the caller's JSON mapping."


def test_instrument_motor_pose_changes_lab_direction_but_not_body_crystal_mounting():
    base = _nominal_mapping()
    moved = deepcopy(base)
    moved["omega_deg"] += 7.0
    moved["psi_deg"] -= 4.0

    frame_a = instrument_sample_frame_from_mapping(base)
    frame_b = instrument_sample_frame_from_mapping(moved)

    np.testing.assert_allclose(frame_a.body_to_crystal, frame_b.body_to_crystal, atol=2e-9)
    np.testing.assert_allclose(frame_a.pressure_direction_body, frame_b.pressure_direction_body, atol=2e-9)
    assert not np.allclose(frame_a.body_to_lab, frame_b.body_to_lab, atol=1e-6)
    assert not np.allclose(frame_a.pressure_direction_lab, frame_b.pressure_direction_lab, atol=1e-6)


def test_invalid_non_mapping_config_is_rejected():
    with pytest.raises(TypeError, match="JSON-объект"):
        instrument_sample_frame_from_mapping([])
