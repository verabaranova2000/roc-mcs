from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping, state
from roc_mcs.diffraction_geometry.instrument_diffraction import (
    calculate_reflection_motor_guidance, current_reflection_exit_direction,
)
from roc_mcs.diffraction_geometry.reciprocal_space import build_reciprocal_space_snapshot
from roc_mcs.gui.instrument_kinematics.reciprocal_space_options import (
    DEFAULT_RECIPROCAL_SPACE_OPTIONS,
    normalize_reciprocal_space_options,
)
from roc_mcs.gui.instrument_kinematics.vtk_scene import (
    InstrumentKinematicsVTKScene,
    _vtk_modules,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _nominal_geometry():
    payload = json.loads(
        (PROJECT_ROOT / "config" / "instrument_kinematics_nominal.json").read_text(
            encoding="utf-8"
        )
    )
    payload["monochromator_enabled"] = False
    geometry, _notices = geometry_from_mapping(payload)
    return geometry


def _prepared_scene():
    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._vtk = _vtk_modules()
    scene._theme = "dark"
    scene._selected_reciprocal_hkl = None
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True,
        "show_ewald_sphere": True,
        "show_nodes": True,
        "show_hkl_labels": True,
        "index_limit": 3,
    })
    return scene, scene._prepare_reciprocal_scene(_nominal_geometry(), "dark")


def test_reciprocal_view_settings_are_strict_and_defensive():
    options = normalize_reciprocal_space_options({
        "visible": True, "index_limit": 8, "display_scale": 1.35,
    })
    assert options["visible"] is True
    assert options["index_limit"] == 8
    assert options["display_scale"] == pytest.approx(1.35)
    options["visible"] = False
    assert DEFAULT_RECIPROCAL_SPACE_OPTIONS["visible"] is False

    with pytest.raises(ValueError):
        normalize_reciprocal_space_options({"index_limit": 0})
    with pytest.raises(ValueError):
        normalize_reciprocal_space_options({"display_scale": float("nan")})
    with pytest.raises(ValueError):
        normalize_reciprocal_space_options({"display_scale": 8.0})
    with pytest.raises(ValueError):
        normalize_reciprocal_space_options({"unrecognized": True})


def test_stars_are_anchored_at_real_sample_center_and_use_one_display_scale():
    scene, payload = _prepared_scene()
    geometry = _nominal_geometry()
    snapshot = payload["snapshot"]
    assert snapshot.selected_node.hkl == (0, 0, -3)

    expected_origin = state(geometry).sample_center
    assert np.allclose(payload["display_origin_lab_mm"], expected_origin, atol=1e-10)
    scale = payload["display_scale_mm_per_Ainv"]
    selected_index = next(i for i, node in enumerate(snapshot.nodes) if node.hkl == (0, 0, -3))
    expected_position = expected_origin + scale * np.asarray(snapshot.nodes[selected_index].g_lab_Ainv)
    assert np.allclose(payload["node_positions_lab_mm"][selected_index], expected_position, atol=1e-10)
    assert scale > 0.0
    specimen_half_diagonal = 0.5 * float(np.linalg.norm((
        geometry.specimen_x_mm, geometry.specimen_y_mm, geometry.specimen_z_mm,
    )))
    assert np.linalg.norm(expected_position - expected_origin) > specimen_half_diagonal

    # The sphere's centre and radius are an exact affine mapping of the Ewald
    # construction, rather than a second independently parameterized sphere.
    sphere_actor = next(
        actor for actor in payload["actors"]
        if actor.GetMapper() is not None
        and actor.GetMapper().GetInputConnection(0, 0) is not None
        and actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetClassName() == "vtkSphereSource"
    )
    sphere_source = sphere_actor.GetMapper().GetInputConnection(0, 0).GetProducer()
    expected_center = expected_origin + scale * np.asarray(snapshot.ewald_center_Ainv)
    assert np.allclose(sphere_source.GetCenter(), expected_center, atol=1e-9)
    assert sphere_source.GetRadius() == pytest.approx(scale * snapshot.ewald_radius_Ainv)


def test_reciprocal_actors_are_real_scene_overlay_props_and_hkl_only_is_pickable():
    _scene, payload = _prepared_scene()
    assert payload["draw"] is True
    assert payload["polydata"].GetNumberOfPoints() == len(payload["snapshot"].nodes)
    assert payload["node_actor"].GetMapper() is not None
    assert payload["node_actor"].GetPickable() == 1
    assert payload["caption"] is None  # no separate square/miniview caption
    assert len(payload["actors"]) > 3
    assert all(
        actor.GetPickable() == 0
        for actor in payload["actors"] if actor is not payload["node_actor"]
    )



def test_ewald_sphere_stays_fixed_in_reciprocal_lab_while_hkl_nodes_rotate():
    geometry = _nominal_geometry()
    initial = build_reciprocal_space_snapshot(geometry, index_limit=3)
    changed = type(geometry)(**asdict(geometry))
    changed.psi_deg += 13.0
    changed.omega_deg -= 9.0
    changed.validate()
    rotated = build_reciprocal_space_snapshot(changed, index_limit=3)

    assert np.allclose(
        initial.incident_wavevector_lab_Ainv,
        rotated.incident_wavevector_lab_Ainv,
        atol=1e-12,
    )
    assert np.allclose(initial.ewald_center_Ainv, rotated.ewald_center_Ainv, atol=1e-12)
    assert initial.ewald_radius_Ainv == pytest.approx(rotated.ewald_radius_Ainv)
    initial_node = next(node for node in initial.nodes if node.hkl == (1, 0, 0))
    rotated_node = next(node for node in rotated.nodes if node.hkl == (1, 0, 0))
    assert not np.allclose(initial_node.g_lab_Ainv, rotated_node.g_lab_Ainv, atol=1e-8)

def test_hidden_reciprocal_overlay_creates_no_vtk_props():
    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._vtk = _vtk_modules()
    scene._reciprocal_space_options = normalize_reciprocal_space_options({"visible": False})

    payload = scene._prepare_reciprocal_scene(_nominal_geometry(), "light")

    assert payload["draw"] is False
    assert payload["actors"] == []
    assert payload["caption"] is None
    assert payload["snapshot"] is None


@pytest.mark.parametrize("hkl", [(0, 0, -3), (1, 0, 0), (0, 1, -1), (1, 1, 1)])
def test_motor_solution_can_be_applied_to_virtual_geometry_and_places_hkl_on_ewald(hkl):
    geometry = _nominal_geometry()
    guidance = calculate_reflection_motor_guidance(geometry, hkl)
    assert guidance.orientation_reachable
    assert guidance.surface_path_compatible

    candidate = type(geometry)(**asdict(geometry))
    candidate.psi_deg = guidance.target_psi_deg
    candidate.omega_deg = guidance.target_omega_deg
    candidate.validate()
    snapshot = build_reciprocal_space_snapshot(candidate, index_limit=3)
    node = next(node for node in snapshot.nodes if node.hkl == hkl)
    assert abs(node.ewald_signed_distance_Ainv) < 1e-9
    assert abs(node.ewald_relative_residual) < 1e-10


def test_nominal_configured_reflection_exit_direction_remains_valid_after_solver_application():
    geometry = _nominal_geometry()
    guidance = calculate_reflection_motor_guidance(geometry, (0, 0, -3))
    candidate = type(geometry)(**asdict(geometry))
    candidate.psi_deg = guidance.target_psi_deg
    candidate.omega_deg = guidance.target_omega_deg
    candidate.validate()
    exit_direction = current_reflection_exit_direction(candidate)
    assert exit_direction is not None
    assert np.isclose(np.linalg.norm(exit_direction), 1.0, atol=1e-10)


def test_workspace_has_click_selection_and_explicit_virtual_pose_actions():
    root = PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics"
    workspace_source = (root / "workspace.py").read_text(encoding="utf-8")
    tools_source = (root / "tools_widget.py").read_text(encoding="utf-8")
    window_source = (root / "window.py").read_text(encoding="utf-8")
    assert '"MouseMoveEvent"' in workspace_source
    assert '"LeftButtonReleaseEvent"' in workspace_source
    assert "pick_reciprocal_node_at_display" in workspace_source
    assert "set_reciprocal_node_selection" in workspace_source
    assert "reciprocal_pose_apply_requested" in workspace_source
    assert "instrumentReciprocalApplyMotorPose" in tools_source
    assert "instrumentReciprocalRestoreMotorPose" in tools_source
    assert "_apply_reciprocal_motor_pose" in window_source
    assert "_restore_reciprocal_motor_pose" in window_source
    assert "Команды реальным моторам не отправлялись" in window_source


def test_reciprocal_stars_are_in_primary_3d_renderer_not_a_mini_viewport():
    source = (PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "vtk_scene.py").read_text(
        encoding="utf-8"
    )
    assert "self._renderer.AddActor(actor)" in source
    assert "self._renderer.RemoveActor(actor)" in source
    assert "self._reciprocal_picker.Pick(float(x), float(y), 0.0, self._renderer)" in source
    assert "self._reciprocal_picker.PickFromListOff()" in source
    assert "physically occluded nodes cannot be selected" in source
    assert "self._reciprocal_renderer" not in source
    assert "SetViewport(0.655, 0.675, 0.988, 0.988)" not in source
    assert "SetActiveCamera(self._renderer.GetActiveCamera())" not in source



def test_star_picker_respects_opaque_mechanical_occlusion():
    vtk = _vtk_modules()
    renderer = vtk["vtkRenderer"]()
    camera = renderer.GetActiveCamera()
    camera.SetPosition(0.0, 0.0, 10.0)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetViewUp(0.0, 1.0, 0.0)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(2.0)

    points = vtk["vtkPoints"]()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    vertices = vtk["vtkCellArray"]()
    vertices.InsertNextCell(1)
    vertices.InsertCellPoint(0)
    polydata = vtk["vtkPolyData"]()
    polydata.SetPoints(points)
    polydata.SetVerts(vertices)
    glyph = vtk["vtkSphereSource"]()
    glyph.SetRadius(0.4)
    glyph_mapper = vtk["vtkGlyph3DMapper"]()
    glyph_mapper.SetInputData(polydata)
    glyph_mapper.SetSourceConnection(glyph.GetOutputPort())
    glyph_mapper.SetScaleModeToNoDataScaling()
    node_actor = vtk["vtkActor"]()
    node_actor.SetMapper(glyph_mapper)
    renderer.AddActor(node_actor)

    obstruction = vtk["vtkSphereSource"]()
    obstruction.SetCenter(0.0, 0.0, 1.0)
    obstruction.SetRadius(0.5)
    obstruction_mapper = vtk["vtkPolyDataMapper"]()
    obstruction_mapper.SetInputConnection(obstruction.GetOutputPort())
    mechanical_actor = vtk["vtkActor"]()
    mechanical_actor.SetMapper(obstruction_mapper)
    renderer.AddActor(mechanical_actor)
    renderer.ResetCameraClippingRange()

    class _RenderWindowStub:
        @staticmethod
        def GetSize():
            return 500, 500

    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._finalized = False
    scene._render_window = _RenderWindowStub()
    scene._renderer = renderer
    scene._reciprocal_actors = [node_actor]
    scene._reciprocal_node_actor = node_actor
    scene._reciprocal_nodes = (object(),)
    scene._reciprocal_picker = vtk["vtkPointPicker"]()
    scene._reciprocal_picker.SetTolerance(0.05)

    # The mechanical actor is nearer along the camera ray, so the hidden star
    # must not be selectable through it.
    assert scene.pick_reciprocal_node_at_display(250.0, 250.0) is None
    renderer.RemoveActor(mechanical_actor)
    assert scene.pick_reciprocal_node_at_display(250.0, 250.0) == 0

def test_hover_tooltip_cache_key_invalidates_after_scene_commit():
    root = PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics"
    vtk_source = (root / "vtk_scene.py").read_text(encoding="utf-8")
    workspace_source = (root / "workspace.py").read_text(encoding="utf-8")
    assert 'self._scene_revision = int(getattr(self, "_scene_revision", 0)) + 1' in vtk_source
    assert '"scene_revision": int(getattr(self, "_scene_revision", 0))' in vtk_source
    assert 'key = (tuple(info.get("hkl", ())), int(info.get("scene_revision", 0)))' in workspace_source


def test_reciprocal_settings_dialog_constructs_scale_control_before_setting_value():
    source = (PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "reciprocal_space_dialog.py").read_text(
        encoding="utf-8"
    )
    create_at = source.index("self.scale_spin = QDoubleSpinBox(self)")
    set_at = source.index("self.scale_spin.setValue(self._options[\"display_scale\"])")
    assert create_at < set_at
    assert "рисуются вокруг образца в основной 3D-сцене" in source
