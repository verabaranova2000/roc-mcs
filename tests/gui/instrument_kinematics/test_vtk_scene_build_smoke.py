"""Regression coverage for the interactive instrument VTK scene builder."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping
from roc_mcs.gui.instrument_kinematics.vtk_scene import build_instrument_scene_data


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _load_scene_geometry(*, show_press_columns: bool):
    config_path = PROJECT_ROOT / "config" / "instrument_kinematics_nominal.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    # The scene geometry test must not depend on the optional xraylib wheel.
    # The monochromator is covered by its dedicated numerical regression tests.
    payload["monochromator_enabled"] = False
    payload["show_press_columns"] = bool(show_press_columns)
    geometry, _notices = geometry_from_mapping(payload)
    return geometry


def test_vtk_scene_data_builds_all_mechanical_support_groups():
    """The 3D scene must build successfully with ring, plates and both washers."""
    geometry = _load_scene_geometry(show_press_columns=False)
    scene = build_instrument_scene_data(geometry, theme="light")

    for material in (
        "ring_face",
        "support_base_plate",
        "support_upper_plate",
        "sample_carrier_washer_lower",
        "sample_carrier_washer_upper",
    ):
        assert scene.solids[material], f"3D group {material!r} is unexpectedly empty"

    assert not scene.solids["press_column"]
    assert np.isfinite(np.asarray(scene.bounds, dtype=float)).all()
    assert scene.bounds[0] < scene.bounds[1]
    assert scene.bounds[2] < scene.bounds[3]
    assert scene.bounds[4] < scene.bounds[5]

    for material, polygons in scene.solids.items():
        for polygon in polygons:
            assert np.isfinite(np.asarray(polygon, dtype=float)).all(), material


def test_vtk_scene_data_builds_press_columns_when_enabled():
    geometry = _load_scene_geometry(show_press_columns=True)
    scene = build_instrument_scene_data(geometry, theme="dark")
    assert len(scene.solids["press_column"]) == 4 * (3 * 32)
