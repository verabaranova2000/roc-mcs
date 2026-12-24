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
    InstrumentKinematicsVTKScene, build_instrument_scene_data, _vtk_modules,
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
        "display_scale": 1.0,
    })
    geometry = _nominal_geometry()
    scene_data = build_instrument_scene_data(geometry, "dark")
    return scene, scene._prepare_reciprocal_scene(geometry, "dark", scene_data=scene_data)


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
    # m is a display-only multiplier; values above one are intentionally valid.
    spread_options = normalize_reciprocal_space_options({"display_scale": 8.0})
    assert spread_options["display_scale"] == pytest.approx(8.0)
    with pytest.raises(ValueError):
        normalize_reciprocal_space_options({"display_scale": 10.1})
    with pytest.raises(ValueError):
        normalize_reciprocal_space_options({"unrecognized": True})


def test_reciprocal_nodes_are_anchored_at_real_sample_center_and_use_one_display_scale():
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


def test_visual_options_drive_node_rgba_size_and_ewald_style():
    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._vtk = _vtk_modules()
    scene._theme = "dark"
    scene._selected_reciprocal_hkl = None
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True, "show_ewald_sphere": True, "show_nodes": True,
        "index_limit": 3, "display_scale": 2.5, "node_size_factor": 2.0,
        "node_opacity": 0.4, "node_color": "#123456", "ewald_color": "#2468AC",
        "ewald_line_width": 2.25, "ewald_opacity": 0.35,
    })
    payload = scene._prepare_reciprocal_scene(_nominal_geometry(), "dark")
    scalars = payload["polydata"].GetPointData().GetScalars()
    assert scalars.GetNumberOfComponents() == 4
    assert scalars.GetTuple4(0)[3] == pytest.approx(round(255 * 0.4))
    assert payload["node_glyph_radius_mm"] > 0
    assert payload["display_scale_mm_per_Ainv"] > 0
    sphere_actor = next(
        actor for actor in payload["actors"]
        if actor.GetMapper() is not None
        and actor.GetMapper().GetInputConnection(0, 0) is not None
        and actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetClassName() == "vtkSphereSource"
    )
    prop = sphere_actor.GetProperty()
    assert prop.GetColor() == pytest.approx((36/255, 104/255, 172/255))
    assert prop.GetLineWidth() == pytest.approx(2.25)
    assert prop.GetOpacity() == pytest.approx(0.35)


def test_selected_reciprocal_node_has_dedicated_nonpickable_halo():
    scene, payload = _prepared_scene()
    selected_hkl = (1, 0, 0)
    scene._selected_reciprocal_hkl = selected_hkl
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True, "show_nodes": True, "index_limit": 3,
    })
    selected_payload = scene._prepare_reciprocal_scene(_nominal_geometry(), "dark")
    halo = selected_payload["selection_actor"]
    assert halo is not None
    assert halo.GetPickable() == 0
    assert selected_payload["selection_label_actor"] is not None
    assert selected_payload["selection_label_actor"].GetPickable() == 0
    assert selected_payload["selection_label_actor"].GetVisibility() == 1
    assert "(1 0 0)" in selected_payload["selection_label_actor"].GetInput()
    assert halo.GetProperty().GetRepresentationAsString() == "Wireframe"
    assert np.allclose(
        selected_payload["selection_source"].GetCenter(),
        selected_payload["node_positions_lab_mm"][next(
            i for i, node in enumerate(selected_payload["snapshot"].nodes)
            if node.hkl == selected_hkl
        )],
    )


def test_occluded_node_mode_builds_nonpickable_ghost_layer_and_hardware_locator():
    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._vtk = _vtk_modules()
    scene._theme = "dark"
    scene._selected_reciprocal_hkl = None
    scene._renderer = scene._vtk["vtkRenderer"]()
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True, "show_nodes": True, "show_occluded_nodes": True,
        "index_limit": 2,
    })
    geometry = _nominal_geometry()
    scene_data = build_instrument_scene_data(geometry, "dark")
    payload = scene._prepare_reciprocal_scene(geometry, "dark", scene_data=scene_data)
    assert payload["occlusion_locator"] is not None
    assert payload["occlusion_polydata"].GetNumberOfPolys() > 0
    assert payload["ghost_polydata"] is not None
    assert len(payload["ghost_actors"]) == 1
    assert payload["ghost_actors"][0].GetPickable() == 0
    assert payload["ghost_actors"][0].GetProperty().GetRepresentationAsString() == "Wireframe"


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
    assert "set_reciprocal_click_callback" in workspace_source
    assert "pick_reciprocal_node_at_display" in workspace_source
    assert "set_reciprocal_node_selection" in workspace_source
    assert "reciprocal_pose_apply_requested" in workspace_source
    assert "instrumentReciprocalApplyMotorPose" in tools_source
    assert "instrumentReciprocalRestoreMotorPose" in tools_source
    assert "_apply_reciprocal_motor_pose" in window_source
    assert "_restore_reciprocal_motor_pose" in window_source
    assert "Команды реальным моторам не отправлялись" in window_source


def test_reciprocal_nodes_are_in_primary_3d_renderer_not_a_mini_viewport():
    source = (PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "vtk_scene.py").read_text(
        encoding="utf-8"
    )
    assert "self._renderer.AddActor(actor)" in source
    assert "self._renderer.RemoveActor(actor)" in source
    constructor = source[source.index("def __init__(self, render_window"):source.index("# Layer 1 is reserved")]
    assert 'self._reciprocal_node_point_picker = self._vtk["vtkPointPicker"]()' in constructor
    assert "self._reciprocal_node_point_picker.PickFromListOn()" in constructor
    assert "self._reciprocal_node_point_picker = None" not in constructor
    assert "picker.Pick(float(x), float(y), 0.0, self._renderer)" in source
    assert "picker.GetPointId()" in source
    assert "vtkStaticCellLocator" in source
    assert "_node_is_occluded_by_hardware" in source
    assert "vtkPropPicker" not in source
    assert "self._reciprocal_renderer" not in source
    assert "SetViewport(0.655, 0.675, 0.988, 0.988)" not in source
    assert "self._occluded_renderer.SetActiveCamera(self._renderer.GetActiveCamera())" in source
    assert "self._occluded_renderer.SetDraw(0)" in source
    assert "self._detail_renderer.SetActiveCamera(self._renderer.GetActiveCamera())" not in source



def test_reciprocal_node_picker_uses_roi_point_picker_and_respects_hardware_occlusion():
    from vtkmodules.vtkRenderingCore import vtkRenderWindow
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
    node_actor.PickableOn()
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

    render_window = vtkRenderWindow()
    render_window.SetSize(500, 500)
    render_window.SetOffScreenRendering(1)
    render_window.AddRenderer(renderer)
    render_window.Render()

    locator_mesh = vtk["vtkPolyData"]()
    obstruction.Update()
    locator_mesh.DeepCopy(obstruction.GetOutput())
    locator = vtk["vtkStaticCellLocator"]()
    locator.SetDataSet(locator_mesh)
    locator.BuildLocator()

    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._finalized = False
    scene._render_window = render_window
    scene._renderer = renderer
    scene._detail_renderer = None
    scene._reciprocal_actors = [node_actor]
    scene._reciprocal_node_actor = node_actor
    scene._reciprocal_node_point_picker = vtk["vtkPointPicker"]()
    scene._reciprocal_node_point_picker.SetTolerance(0.03)
    scene._reciprocal_node_point_picker.PickFromListOn()
    scene._reciprocal_node_point_picker.InitializePickList()
    scene._reciprocal_node_point_picker.AddPickList(node_actor)
    scene._reciprocal_nodes = (object(),)
    scene._reciprocal_node_positions_lab_mm = ((0.0, 0.0, 0.0),)
    scene._reciprocal_node_glyph_radius_mm = 0.4
    scene._reciprocal_occlusion_locator = locator
    scene._reciprocal_occlusion_points = vtk["vtkPoints"]()
    scene._reciprocal_occlusion_cell_ids = vtk["vtkIdList"]()
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True, "show_nodes": True, "show_occluded_nodes": False,
    })

    # vtkPointPicker hits the glyph source polydata by its original point id,
    # but the separate opaque-solid locator correctly rejects hidden hardware hits.
    assert scene.pick_reciprocal_node_at_display(250.0, 250.0) is None
    far_sphere = vtk["vtkSphereSource"]()
    far_sphere.SetCenter(1000.0, 1000.0, 1000.0)
    far_sphere.SetRadius(0.5)
    far_sphere.Update()
    empty_locator = vtk["vtkStaticCellLocator"]()
    empty_locator.SetDataSet(far_sphere.GetOutput())
    empty_locator.BuildLocator()
    scene._reciprocal_occlusion_locator = empty_locator
    assert scene.pick_reciprocal_node_at_display(250.0, 250.0) == 0
    assert scene._reciprocal_node_point_picker.GetPickFromList() == 1
    render_window.Finalize()

def test_pick_pipeline_falls_back_to_real_source_node_when_glyph_picker_has_no_hit():
    vtk = _vtk_modules()
    from vtkmodules.vtkRenderingCore import vtkRenderWindow
    renderer = vtk["vtkRenderer"]()
    camera = renderer.GetActiveCamera()
    camera.SetPosition(0.0, 0.0, 10.0)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetViewUp(0.0, 1.0, 0.0)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(2.0)
    actor = vtk["vtkActor"]()
    actor.SetVisibility(1)
    renderer.AddActor(actor)
    render_window = vtkRenderWindow()
    render_window.SetSize(500, 500)
    render_window.SetOffScreenRendering(1)
    render_window.AddRenderer(renderer)
    render_window.Render()

    class _MissPicker:
        def SetTolerance(self, _value):
            pass

        def Pick(self, *_args):
            return 0

    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._finalized = False
    scene._render_window = render_window
    scene._renderer = renderer
    scene._detail_renderer = None
    scene._reciprocal_actors = [actor]
    scene._reciprocal_node_actor = actor
    scene._reciprocal_node_point_picker = _MissPicker()
    scene._reciprocal_nodes = (object(),)
    scene._reciprocal_node_positions_lab_mm = ((0.0, 0.0, 0.0),)
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True, "show_nodes": True, "show_occluded_nodes": False,
    })
    scene._node_is_occluded_by_hardware = lambda _position: False
    renderer.SetWorldPoint(0.0, 0.0, 0.0, 1.0)
    renderer.WorldToDisplay()
    x, y, _z = renderer.GetDisplayPoint()
    assert scene.pick_reciprocal_node_at_display(x + 15.0, y, hit_radius_px=20.0) == 0
    render_window.Finalize()


def test_hover_tooltip_cache_key_invalidates_after_scene_commit():
    root = PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics"
    vtk_source = (root / "vtk_scene.py").read_text(encoding="utf-8")
    workspace_source = (root / "workspace.py").read_text(encoding="utf-8")
    assert 'self._scene_revision = int(getattr(self, "_scene_revision", 0)) + 1' in vtk_source
    assert '"scene_revision": int(getattr(self, "_scene_revision", 0))' in vtk_source
    assert 'key = (tuple(info.get("hkl", ())), int(info.get("scene_revision", 0)))' in workspace_source


def test_reciprocal_settings_dialog_is_scrollable_tabbed_and_screen_clamped():
    source = (PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "reciprocal_space_dialog.py").read_text(
        encoding="utf-8"
    )
    assert "QTabWidget" in source
    assert "QScrollArea" in source
    assert "self._build_nodes_page()" in source
    assert "self._build_sphere_page()" in source
    assert "self._build_depth_page()" in source
    assert "def _fit_to_available_screen" in source
    assert "availableGeometry()" in source
    assert "QTimer.singleShot(0, self._fit_to_available_screen)" in source
    assert "self.setMinimumSize(target_width, target_height)" in source
    assert "target_width = max(1, min(440, area.width()))" in source
    assert "target_height = max(1, min(440, area.height()))" in source
    assert "self.close_button.clicked.connect(self.reject)" in source
    assert "QShortcut(QKeySequence(Qt.Key.Key_Escape), self)" in source
    assert "Рекомендуемые" in source
    assert "1,7·D_eff" in source
    assert "m>1" in source


def test_live_scene_updates_ghost_nodes_and_selects_only_visible_node_centres():
    """Exercise the complete VTK render pass with the real nominal instrument solids."""
    try:
        import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
        from vtkmodules.vtkRenderingCore import vtkRenderWindow, vtkRenderWindowInteractor
    except Exception as exc:  # pragma: no cover - optional runtime backend
        pytest.skip(f"VTK off-screen runtime is unavailable: {exc}")

    geometry = _nominal_geometry()
    render_window = vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetSize(900, 700)
    render_window.SetAlphaBitPlanes(1)
    render_window.SetMultiSamples(0)
    interactor = vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    scene = None
    try:
        try:
            scene = InstrumentKinematicsVTKScene(render_window, interactor, geometry, theme="dark")
        except Exception as exc:  # pragma: no cover - graphics driver dependent
            pytest.skip(f"VTK off-screen OpenGL context is unavailable: {exc}")
        assert scene._occluded_renderer.GetDraw() == 0
        scene.set_reciprocal_space_options({
            "visible": True, "show_nodes": True, "show_ewald_sphere": True,
            "show_occluded_nodes": True, "occluded_opacity": 0.18,
            "occluded_node_color": "#778899", "depth_cue_enabled": True,
            "depth_cue_strength": 0.55, "display_scale": 1.5,
        })
        render_window.Render()
        assert scene._reciprocal_occlusion_locator is not None
        assert scene._reciprocal_ghost_polydata is not None
        assert scene._reciprocal_ghost_polydata.GetNumberOfPoints() > 0
        assert scene._reciprocal_ghost_actors[0].GetVisibility() == 1
        assert scene._occluded_renderer.GetDraw() == 1
        assert scene._reciprocal_ghost_actors[0].GetPickable() == 0

        visible_index = None
        for index, position in enumerate(scene._reciprocal_node_positions_lab_mm):
            if not scene._node_is_occluded_by_hardware(position):
                visible_index = index
                break
        assert visible_index is not None
        position = scene._reciprocal_node_positions_lab_mm[visible_index]
        scene._renderer.SetWorldPoint(*position, 1.0)
        scene._renderer.WorldToDisplay()
        display = scene._renderer.GetDisplayPoint()
        picked = scene.pick_reciprocal_node_at_display(display[0], display[1])
        assert picked == visible_index
        info = scene.set_selected_reciprocal_node(picked)
        assert info["hkl"] == scene._reciprocal_nodes[visible_index].hkl
        assert scene._reciprocal_selection_actor.GetVisibility() == 1

        # With the explicit ghost layer enabled, hidden nodes are also
        # selectable; the picked point is the nearest/frontmost projected node.
        configured_index = next(
            i for i, node in enumerate(scene._reciprocal_nodes) if node.hkl == (0, 0, -3)
        )
        configured_position = scene._reciprocal_node_positions_lab_mm[configured_index]
        scene._renderer.SetWorldPoint(*configured_position, 1.0)
        scene._renderer.WorldToDisplay()
        configured_display = scene._renderer.GetDisplayPoint()
        if scene._node_is_occluded_by_hardware(configured_position):
            assert scene.pick_reciprocal_node_at_display(
                configured_display[0], configured_display[1]
            ) is not None
        scene.set_reciprocal_space_options({
            **scene.reciprocal_space_options, "show_occluded_nodes": False,
        })
        assert scene._occluded_renderer.GetDraw() == 0
    finally:
        if scene is not None:
            scene.finalize()
        render_window.Finalize()


def test_reciprocal_display_parameters_apply_custom_palette_and_visual_scale():
    scene, baseline = _prepared_scene()
    geometry = _nominal_geometry()
    options = normalize_reciprocal_space_options({
        "visible": True,
        "show_nodes": True,
        "show_ewald_sphere": True,
        "display_scale": 2.0,
        "node_size_factor": 1.8,
        "node_opacity": 0.63,
        "node_color": "#123456",
        "ewald_candidate_color": "#234567",
        "configured_reflection_color": "#345678",
        "selected_node_color": "#456789",
        "occluded_node_color": "#56789A",
        "ewald_color": "#6789AB",
        "ewald_line_width": 2.4,
        "ewald_opacity": 0.37,
    })
    scene._reciprocal_space_options = options
    payload = scene._prepare_reciprocal_scene(geometry, "dark", scene_data=build_instrument_scene_data(geometry, "dark"))
    assert payload["display_scale_mm_per_Ainv"] == pytest.approx(
        2.0 * baseline["display_scale_mm_per_Ainv"]
    )
    d_effective_mm = max(
        geometry.specimen_x_mm, geometry.specimen_y_mm, geometry.specimen_z_mm, 1.0,
    )
    assert payload["display_scale_mm_per_Ainv"] * payload["snapshot"].wave_number_Ainv == pytest.approx(
        1.7 * 2.0 * d_effective_mm
    )
    node_source = payload["node_actor"].GetMapper().GetInput()
    selected_index = next(i for i, node in enumerate(payload["snapshot"].nodes) if node.is_configured_reflection)
    rgba = node_source.GetPointData().GetScalars().GetTuple4(selected_index)
    assert tuple(int(v) for v in rgba[:3]) == (0x34, 0x56, 0x78)
    assert rgba[3] == pytest.approx(round(255 * 0.63))
    assert payload["node_glyph_radius_mm"] == pytest.approx(
        max(0.11, (payload["display_scale_mm_per_Ainv"] * payload["snapshot"].wave_number_Ainv) * 0.012) * 1.8
    )
    sphere_actor = next(actor for actor in payload["actors"] if actor.GetMapper() is not None
                        and actor.GetMapper().GetInputConnection(0, 0) is not None
                        and actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetClassName() == "vtkSphereSource")
    prop = sphere_actor.GetProperty()
    assert prop.GetColor() == pytest.approx((0x67 / 255, 0x89 / 255, 0xAB / 255))
    assert prop.GetLineWidth() == pytest.approx(2.4)
    assert prop.GetOpacity() == pytest.approx(0.37)


def test_reciprocal_selection_halo_is_visible_and_uses_configurable_selected_color():
    scene, payload = _prepared_scene()
    scene._reciprocal_nodes = payload["snapshot"].nodes
    scene._reciprocal_polydata = payload["polydata"]
    scene._reciprocal_selection_source = payload["selection_source"]
    scene._reciprocal_selection_actor = payload["selection_actor"]
    scene._reciprocal_selection_label_actor = payload["selection_label_actor"]
    scene._reciprocal_node_positions_lab_mm = payload["node_positions_lab_mm"]
    scene._reciprocal_node_base_rgb = payload["node_base_rgb"]
    scene._reciprocal_depth_last_update = 0.0
    scene._reciprocal_depth_cue_observer_id = None
    scene._renderer = _vtk_modules()["vtkRenderer"]()
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True, "show_nodes": True, "selected_node_color": "#ABCDEF",
    })
    from collections import OrderedDict
    scene._geometry = _nominal_geometry()
    scene._guidance_cache = OrderedDict()
    scene._reciprocal_display_scale_mm_per_Ainv = payload["display_scale_mm_per_Ainv"]
    scene._reciprocal_display_origin_lab_mm = payload["display_origin_lab_mm"]
    scene._reciprocal_node_glyph_radius_mm = payload["node_glyph_radius_mm"]
    scene._selected_reciprocal_hkl = None
    selected = next(i for i, node in enumerate(payload["snapshot"].nodes) if node.hkl == (0, 0, -3))
    info = scene.set_selected_reciprocal_node(selected)
    assert info["hkl"] == (0, 0, -3)
    assert payload["selection_actor"].GetVisibility() == 1
    assert payload["selection_source"].GetPoints().GetNumberOfPoints() == 1
    assert payload["selection_source"].GetPoints().GetPoint(0) == pytest.approx(
        payload["node_positions_lab_mm"][selected]
    )
    assert payload["selection_label_actor"].GetVisibility() == 1
    assert "(0 0 -3)" in payload["selection_label_actor"].GetInput()
    rgba = payload["polydata"].GetPointData().GetScalars().GetTuple4(selected)
    assert tuple(int(v) for v in rgba[:3]) == (0xAB, 0xCD, 0xEF)
    scene.set_selected_reciprocal_node(None)
    assert payload["selection_actor"].GetVisibility() == 0
    assert payload["selection_label_actor"].GetVisibility() == 0


def test_reciprocal_ctrl_selection_toggles_multiple_hkls_and_keeps_last_as_active():
    scene, payload = _prepared_scene()
    scene._reciprocal_nodes = payload["snapshot"].nodes
    scene._reciprocal_polydata = payload["polydata"]
    scene._reciprocal_selection_source = payload["selection_source"]
    scene._reciprocal_selection_actor = payload["selection_actor"]
    scene._reciprocal_selection_label_actor = payload["selection_label_actor"]
    scene._reciprocal_node_positions_lab_mm = payload["node_positions_lab_mm"]
    scene._reciprocal_node_base_rgb = payload["node_base_rgb"]
    scene._reciprocal_depth_last_update = 0.0
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True, "show_nodes": True, "depth_cue_enabled": False,
    })
    scene._geometry = _nominal_geometry()
    from collections import OrderedDict
    scene._guidance_cache = OrderedDict()
    scene._reciprocal_display_scale_mm_per_Ainv = payload["display_scale_mm_per_Ainv"]
    scene._reciprocal_display_origin_lab_mm = payload["display_origin_lab_mm"]
    scene._reciprocal_node_glyph_radius_mm = payload["node_glyph_radius_mm"]
    scene._selected_reciprocal_hkl = None
    scene._selected_reciprocal_hkls = ()
    scene._update_reciprocal_node_depth_cue = lambda **_kwargs: None
    scene._update_reciprocal_occlusion = lambda **_kwargs: None
    first = next(i for i, node in enumerate(payload["snapshot"].nodes) if node.hkl == (0, 0, -3))
    second = next(i for i, node in enumerate(payload["snapshot"].nodes) if node.hkl == (1, 0, 0))
    scene.set_selected_reciprocal_node(first)
    info = scene.set_selected_reciprocal_node(second, additive=True)
    assert info["hkl"] == payload["snapshot"].nodes[second].hkl
    assert scene.selected_reciprocal_node_count == 2
    assert payload["selection_source"].GetPoints().GetNumberOfPoints() == 2
    active_text = payload["selection_label_actor"].GetInput()
    assert "+1" in active_text
    # Ctrl+clicking the active node a second time removes only that node.
    info = scene.set_selected_reciprocal_node(second, additive=True)
    assert info["hkl"] == payload["snapshot"].nodes[first].hkl
    assert scene.selected_reciprocal_node_count == 1
    assert payload["selection_source"].GetPoints().GetNumberOfPoints() == 1
    scene.set_selected_reciprocal_node(None)
    assert scene.selected_reciprocal_node_count == 0
    assert payload["selection_actor"].GetVisibility() == 0


def test_reciprocal_default_view_has_useful_initial_coverage_and_restrained_sphere_mesh():
    options = normalize_reciprocal_space_options(None)
    assert options["index_limit"] == 5
    assert options["display_scale"] == pytest.approx(2.0)
    assert options["node_size_factor"] == pytest.approx(0.90)
    assert options["ewald_opacity"] <= 0.25
    assert len(build_reciprocal_space_snapshot(_nominal_geometry(), index_limit=5).nodes) == 1330
    scene, _initial_payload = _prepared_scene()
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True, "show_nodes": True, "show_ewald_sphere": True,
        "show_hkl_labels": False, "index_limit": 3,
    })
    payload = scene._prepare_reciprocal_scene(_nominal_geometry(), "dark")
    assert payload["node_actor"].GetMapper().GetScaleFactor() == pytest.approx(
        payload["node_glyph_radius_mm"]
    )
    sphere_actor = next(
        actor for actor in payload["actors"]
        if actor.GetMapper() is not None
        and actor.GetMapper().GetInputConnection(0, 0) is not None
        and actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetClassName() == "vtkSphereSource"
    )
    sphere_source = sphere_actor.GetMapper().GetInputConnection(0, 0).GetProducer()
    assert sphere_source.GetThetaResolution() == 12
    assert sphere_source.GetPhiResolution() == 8
    # No extra duplicated incident-vector / three-great-circle clutter.
    assert len(payload["actors"]) < 12


def test_reciprocal_picker_uses_vtk_point_picker_with_screen_scaled_tolerance():
    vtk = _vtk_modules()
    from vtkmodules.vtkRenderingCore import vtkRenderWindow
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
    glyph.SetRadius(0.01)
    mapper = vtk["vtkGlyph3DMapper"]()
    mapper.SetInputData(polydata)
    mapper.SetSourceConnection(glyph.GetOutputPort())
    mapper.SetScaleModeToNoDataScaling()
    actor = vtk["vtkActor"]()
    actor.SetMapper(mapper)
    actor.PickableOn()
    renderer.AddActor(actor)

    render_window = vtkRenderWindow()
    render_window.SetSize(500, 500)
    render_window.SetOffScreenRendering(1)
    render_window.AddRenderer(renderer)
    renderer.ResetCameraClippingRange()
    render_window.Render()

    picker = vtk["vtkPointPicker"]()
    picker.PickFromListOn()
    picker.InitializePickList()
    picker.AddPickList(actor)
    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._finalized = False
    scene._render_window = render_window
    scene._renderer = renderer
    scene._detail_renderer = None
    scene._reciprocal_actors = [actor]
    scene._reciprocal_node_actor = actor
    scene._reciprocal_node_point_picker = picker
    scene._reciprocal_nodes = (object(),)
    scene._reciprocal_node_positions_lab_mm = ((0.0, 0.0, 0.0),)
    scene._reciprocal_space_options = normalize_reciprocal_space_options({
        "visible": True, "show_nodes": True, "show_occluded_nodes": False,
    })
    scene._node_is_occluded_by_hardware = lambda _position: False
    renderer.SetWorldPoint(0.0, 0.0, 0.0, 1.0)
    renderer.WorldToDisplay()
    display = renderer.GetDisplayPoint()
    # A 9 px offset is outside the tiny glyph itself but inside the ROI-style
    # screen-space tolerance, demonstrating that hit testing is not world-sized.
    assert scene.pick_reciprocal_node_at_display(display[0] + 9.0, display[1]) == 0
    scene._node_is_occluded_by_hardware = lambda _position: True
    assert scene.pick_reciprocal_node_at_display(display[0], display[1]) is None
    scene._reciprocal_space_options["show_occluded_nodes"] = True
    assert scene.pick_reciprocal_node_at_display(display[0], display[1]) == 0
    assert picker.GetPickFromList() == 1
    render_window.Finalize()

def test_reciprocal_picker_uses_explicit_screen_hit_radius_and_optional_ghost_selection():
    dialog_source = (PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "reciprocal_space_dialog.py").read_text(
        encoding="utf-8"
    )
    assert "При включённом ghost-слое их можно выбрать" in dialog_source
    source = (PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "vtk_scene.py").read_text(
        encoding="utf-8"
    )
    workspace = (PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "workspace.py").read_text(
        encoding="utf-8"
    )
    assert "hit_radius_px: float = 16.0" in source
    assert 'self._reciprocal_node_point_picker = self._vtk["vtkPointPicker"]()' in source
    assert "self._reciprocal_node_point_picker.PickFromListOn()" in source
    assert "hit_radius_px=20.0" in workspace
    assert "additive: bool = False" in source
    assert "self._selected_reciprocal_hkls = tuple(selected)" in source


def test_workspace_routes_real_qt_left_click_after_qvtk_event_dispatch():
    source = (PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "workspace.py").read_text(
        encoding="utf-8"
    )
    mouse_press = source[source.index("def mousePressEvent(self, event):"):source.index("def mouseMoveEvent(self, event):")]
    assert "super().mousePressEvent(event)" in mouse_press
    assert "self._roc_reciprocal_click_callback" in mouse_press
    assert mouse_press.index("super().mousePressEvent(event)") < mouse_press.index("callback(event)")
    assert "event.button() == Qt.MouseButton.LeftButton" in mouse_press
    assert "canvas.set_reciprocal_click_callback(" in source
    assert "Qt.KeyboardModifier.ControlModifier" in source
    assert "def _on_reciprocal_node_click(self, panel" in source
    click_handler = source[source.index("def _on_reciprocal_node_click(self, panel"):source.index("def set_reciprocal_pose_preview_active")]
    assert "pick_reciprocal_node_at_display" in click_handler
    assert "additive=bool(control_pressed)" in click_handler
    assert "logger.exception" in click_handler


def test_reciprocal_display_projection_fallback_is_bounded_to_node_centres():
    vtk = _vtk_modules()
    from vtkmodules.vtkRenderingCore import vtkRenderWindow
    renderer = vtk["vtkRenderer"]()
    camera = renderer.GetActiveCamera()
    camera.SetPosition(0.0, 0.0, 10.0)
    camera.SetFocalPoint(0.0, 0.0, 0.0)
    camera.SetViewUp(0.0, 1.0, 0.0)
    camera.ParallelProjectionOn()
    camera.SetParallelScale(2.0)
    render_window = vtkRenderWindow()
    render_window.SetSize(500, 500)
    render_window.SetOffScreenRendering(1)
    render_window.AddRenderer(renderer)
    render_window.Render()
    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._render_window = render_window
    scene._renderer = renderer
    scene._reciprocal_node_positions_lab_mm = ((0.0, 0.0, 0.0),)
    renderer.SetWorldPoint(0.0, 0.0, 0.0, 1.0)
    renderer.WorldToDisplay()
    x, y, _z = renderer.GetDisplayPoint()
    assert scene._pick_reciprocal_node_by_display_projection(x + 15.0, y, radius_px=20.0) == 0
    assert scene._pick_reciprocal_node_by_display_projection(x + 21.0, y, radius_px=20.0) is None
    render_window.Finalize()


def test_previous_dense_reciprocal_preferences_migrate_once_and_preserve_visibility():
    source = (PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "window.py").read_text(
        encoding="utf-8"
    )
    assert 'preferences.get("reciprocal_space_options_version", 0)' in source
    assert 'if reciprocal_options_version < 4:' in source
    assert 'migrated_options = dict(DEFAULT_RECIPROCAL_SPACE_OPTIONS)' in source
    assert 'migrated_options.update(reciprocal_options)' in source
    assert 'migrated_options["index_limit"] = max(' in source
    assert 'preferences["reciprocal_space_options_version"] = 4' in source
