from __future__ import annotations

from pathlib import Path


def test_sample_visibility_is_a_dedicated_3d_toolbar_control():
    root = Path(__file__).parents[3] / "src/roc_mcs/gui/instrument_kinematics"
    toolbar = (root / "tools_widget.py").read_text(encoding="utf-8")
    workspace = (root / "workspace.py").read_text(encoding="utf-8")
    scene = (root / "vtk_scene.py").read_text(encoding="utf-8")
    assert "sample_visibility_changed = pyqtSignal(bool)" in toolbar
    assert '"instrumentSampleVisibility"' in toolbar
    assert "tools.sample_visibility_changed.connect(scene.set_sample_visible)" in workspace
    assert 'if material == "sample":' in scene
    assert "def set_sample_visible(self, visible: bool)" in scene
    assert "self._sample_actors = new_sample_actors" in scene


def test_sample_visibility_changes_only_specimen_actors_without_vtk_window():
    from roc_mcs.gui.instrument_kinematics.vtk_scene import InstrumentKinematicsVTKScene

    class Actor:
        def __init__(self):
            self.visibility = None

        def SetVisibility(self, value):
            self.visibility = value

    class RenderWindow:
        def __init__(self):
            self.calls = 0

        def Render(self):
            self.calls += 1

    scene = object.__new__(InstrumentKinematicsVTKScene)
    specimen = Actor()
    second_specimen_actor = Actor()
    stage_actor = Actor()
    scene._finalized = False
    scene._sample_visible = True
    scene._sample_actors = [specimen, second_specimen_actor]
    scene._actors = [specimen, second_specimen_actor, stage_actor]
    scene._render_window = RenderWindow()

    scene.set_sample_visible(False)
    assert scene._sample_visible is False
    assert specimen.visibility == 0
    assert second_specimen_actor.visibility == 0
    assert stage_actor.visibility is None
    assert scene._render_window.calls == 1

    scene.set_sample_visible(True)
    assert specimen.visibility == 1
    assert second_specimen_actor.visibility == 1
    assert stage_actor.visibility is None
    assert scene._render_window.calls == 2
