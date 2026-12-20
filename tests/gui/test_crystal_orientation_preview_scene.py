from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_diffraction import instrument_sample_frame_from_mapping
from roc_mcs.gui.crystal_mechanics.orientation_scene import support_plate_bounds, support_plate_center


ROOT = Path(__file__).resolve().parents[2]


class _RenderWindowStub:
    def __init__(self):
        self.render_count = 0
        self.removed = []

    def Render(self):
        self.render_count += 1

    def RemoveRenderer(self, renderer):
        self.removed.append(renderer)


def _make_scene():
    vtk = pytest.importorskip("vtkmodules.vtkRenderingCore")
    from roc_mcs.gui.crystal_mechanics.orientation_scene import SpecimenOrientationScene

    scene = object.__new__(SpecimenOrientationScene)
    scene._render_window = _RenderWindowStub()
    scene._interactor = None
    scene.theme = "light"
    scene._renderer = vtk.vtkRenderer()
    scene._axes_widget = None
    scene._preview = None
    scene._objects = ()
    scene._actors = []
    scene._caption = None
    scene._has_camera = False
    scene._closed = False
    return scene


def _preview_payload():
    config = json.loads((ROOT / "config" / "instrument_kinematics_nominal.json").read_text(encoding="utf-8"))
    frame = instrument_sample_frame_from_mapping(config)
    return {
        "dimensions_mm": [frame.geometry.specimen_x_mm, frame.geometry.specimen_y_mm,
                          frame.geometry.specimen_z_mm],
        "body_to_crystal": frame.body_to_crystal.tolist(),
        "body_to_lab": frame.body_to_lab.tolist(),
        "load_face": "z+",
        "pressure_MPa": 10.0,
        "cut_normal_body": frame.cut_normal_body.tolist(),
        "cut_label": "срез (110)",
        "reflection_label": "(0 0 -3)",
        "reference_direction_body": frame.reference_direction_body.tolist(),
        "reference_label": "[001]",
        "reflection_polygons_body": [p.tolist() for p in frame.reflection_polygons_body],
        "cell_geometry": frame.cell,
    }


def test_preview_scene_builds_sample_support_cut_reflection_planes_and_pressure_arrows():
    scene = _make_scene()
    try:
        scene.set_preview(_preview_payload())
        assert scene._renderer.GetActors().GetNumberOfItems() >= 25
        assert scene._caption is not None
        caption = scene._caption.GetInput()
        assert "1.5 × 9 × 15 мм" in caption
        assert "срез (110)" in caption
        assert "r=[001]" in caption
        assert "−Zbody" in caption
        assert "отражение (0 0 -3)" in caption
        assert scene._render_window.render_count >= 1
    finally:
        scene.finalize()


def test_preview_update_preserves_camera_and_custom_objects_are_visual_only():
    scene = _make_scene()
    try:
        payload = _preview_payload()
        scene.set_preview(payload)
        camera = scene._renderer.GetActiveCamera()
        before_position = np.asarray(camera.GetPosition())
        before_focal = np.asarray(camera.GetFocalPoint())
        scene.set_objects((
            {"kind": "plane", "indices": (1, 1, 0), "color": "#e6a23c",
             "opacity": 0.24, "visible": True, "offset_mm": 0.0},
            {"kind": "direction", "indices": (0, 0, 1), "color": "#46a1a0",
             "opacity": 1.0, "visible": True, "origin_mm": (0, 0, 0), "length_mm": 4.0},
        ))
        payload["pressure_MPa"] = 15.0
        scene.set_preview(payload)
        np.testing.assert_allclose(camera.GetPosition(), before_position, atol=1e-10)
        np.testing.assert_allclose(camera.GetFocalPoint(), before_focal, atol=1e-10)
        assert len(scene._objects) == 2
        assert "p=15 MPa" in scene._caption.GetInput()
        scene.clear_preview()
        assert scene._preview is None
        assert scene._renderer.GetActors().GetNumberOfItems() == 0
    finally:
        scene.finalize()
        scene.finalize()  # shutdown is deliberately idempotent


def test_gui_keeps_orientation_inside_fixed_mdi_panel_c_and_removes_redundant_b():
    workspace_text = (ROOT / "src/roc_mcs/gui/crystal_mechanics/workspace.py").read_text(encoding="utf-8")
    window_text = (ROOT / "src/roc_mcs/gui/crystal_mechanics/window.py").read_text(encoding="utf-8")
    tools_text = (ROOT / "src/roc_mcs/gui/crystal_mechanics/orientation_tools_widget.py").read_text(encoding="utf-8")
    ast.parse(workspace_text)
    ast.parse(window_text)
    ast.parse(tools_text)
    assert '("c", "orientation", "C · ОБРАЗЕЦ · ОРИЕНТАЦИЯ")' in workspace_text
    assert 'closable=(key != "c")' in workspace_text
    assert '("b",' not in workspace_text
    assert 'self.workspace.set_orientation_preview(preview_payload)' in window_text
    assert '_build_instrument_config_orientation_page' in window_text
    assert 'self.setObjectName("InstrumentPlotToolsWidget")' in tools_text
    assert 'insertWidget(2, self.objects_button)' in tools_text


def test_support_plate_is_always_on_the_face_opposite_the_pressure():
    dims = (1.5, 9.0, 15.0)
    thickness = 0.2
    for face in ("x+", "x-", "y+", "y-", "z+", "z-"):
        bounds = support_plate_bounds(dims, face, thickness)
        axis = "xyz".index(face[0])
        sign = 1.0 if face[1] == "+" else -1.0
        lo, hi = bounds[2*axis], bounds[2*axis+1]
        expected = (-dims[axis] / 2 - thickness, -dims[axis] / 2) if sign > 0 else (
            dims[axis] / 2, dims[axis] / 2 + thickness
        )
        assert (lo, hi) == pytest.approx(expected)


def test_orientation_panel_is_a_fixed_mdi_panel_and_teardown_is_idempotent():
    root = Path(__file__).resolve().parents[2]
    workspace_text = (root / "src/roc_mcs/gui/crystal_mechanics/workspace.py").read_text(encoding="utf-8")
    window_text = (root / "src/roc_mcs/gui/crystal_mechanics/window.py").read_text(encoding="utf-8")
    shared_mdi_text = (root / "src/roc_mcs/gui/instrument_kinematics/workspace.py").read_text(encoding="utf-8")
    assert "def finalize(self):" in workspace_text
    assert "if self._finalized:" in workspace_text
    assert "self.destroyed.connect(lambda _obj=None, ref=scene: ref.finalize())" not in workspace_text
    assert "process.blockSignals(True)" in window_text
    assert "process.kill()" in window_text and "process.waitForFinished(1500)" in window_text
    assert 'if not getattr(window, "_closable", True):' in shared_mdi_text
    assert "visible = True" in shared_mdi_text


def test_support_plate_camera_focus_is_derived_for_each_face():
    dims = (1.5, 9.0, 15.0)
    thickness = 0.2
    for face in ("x+", "x-", "y+", "y-", "z+", "z-"):
        center = support_plate_center(dims, face, thickness)
        axis = "xyz".index(face[0])
        sign = 1.0 if face[1] == "+" else -1.0
        expected = -(sign) * (dims[axis] / 2 + thickness / 2)
        assert center[axis] == pytest.approx(expected)
        assert np.count_nonzero(center) == 1
