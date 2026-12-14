from __future__ import annotations

import numpy as np
import pytest

vtk_rendering = pytest.importorskip("vtkmodules.vtkRenderingCore")

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from roc_mcs.gui.instrument_kinematics.vtk_scene import (
    InstrumentKinematicsVTKScene,
    build_instrument_scene_data,
)


def _camera_scene(geometry: InstrumentGeometry):
    scene = InstrumentKinematicsVTKScene.__new__(InstrumentKinematicsVTKScene)
    scene._renderer = vtk_rendering.vtkRenderer()
    scene._scene_data = build_instrument_scene_data(geometry, "light")
    scene._initial_camera_direction = scene._scene_data.initial_camera_direction
    return scene


def test_vtk_camera_restore_preserves_projection_zoom_orientation_and_pan():
    original = InstrumentGeometry()
    changed = InstrumentGeometry(omega_deg=14.0, psi_deg=-8.0)
    scene = _camera_scene(original)
    camera = scene._renderer.GetActiveCamera()

    bounds = scene._scene_data.bounds
    low = np.asarray((bounds[0], bounds[2], bounds[4]), dtype=float)
    high = np.asarray((bounds[1], bounds[3], bounds[5]), dtype=float)
    extents = high - low
    focal = low + np.asarray((0.63, 0.41, 0.57)) * extents
    direction = np.asarray((0.4, -0.8, 0.45), dtype=float)
    direction /= np.linalg.norm(direction)
    camera.SetFocalPoint(*focal)
    camera.SetPosition(*(focal + direction * 310.0))
    camera.SetViewUp(0.0, 0.0, 1.0)
    camera.SetViewAngle(27.0)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(105.0)

    state = scene._capture_camera_state()
    updated_data = build_instrument_scene_data(changed, "dark")
    scene._restore_camera_state(state, updated_data.bounds)

    new_bounds = updated_data.bounds
    new_low = np.asarray((new_bounds[0], new_bounds[2], new_bounds[4]), dtype=float)
    new_high = np.asarray((new_bounds[1], new_bounds[3], new_bounds[5]), dtype=float)
    expected_focal = new_low + np.asarray((0.63, 0.41, 0.57)) * (new_high - new_low)
    assert camera.GetParallelProjection() == 1
    assert np.allclose(camera.GetFocalPoint(), expected_focal)
    assert np.allclose(
        (np.asarray(camera.GetPosition()) - expected_focal)
        / np.linalg.norm(np.asarray(camera.GetPosition()) - expected_focal),
        direction,
    )
    assert camera.GetViewAngle() == pytest.approx(27.0)
    assert camera.GetParallelScale() == pytest.approx(state["parallel_scale_ratio"] * np.linalg.norm(new_high - new_low))


def test_fit_camera_can_preserve_orthographic_projection():
    scene = _camera_scene(InstrumentGeometry())
    camera = scene._renderer.GetActiveCamera()
    camera.ParallelProjectionOn()
    scene._set_initial_camera(preserve_projection=True)
    assert camera.GetParallelProjection() == 1
    assert camera.GetParallelScale() > 0.0
    scene._set_initial_camera(preserve_projection=False)
    assert camera.GetParallelProjection() == 0
