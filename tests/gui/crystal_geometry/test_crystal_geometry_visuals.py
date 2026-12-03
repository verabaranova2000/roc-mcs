from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.kinematics import (
    build_cell_geometry, build_surface_orientation, calculate_geometry,
)
from roc_mcs.gui.crystal_geometry.vtk_scene import CrystalGeometryScene, plane_box_intersection


def _polygon_area(points):
    p = np.asarray(points, dtype=float)
    center = p.mean(axis=0)
    return 0.5 * float(np.linalg.norm(np.sum(np.cross(p - center, np.roll(p - center, -1, axis=0)), axis=0)))


def _snapshot():
    cell = build_cell_geometry((5.0, 6.0, 7.0), (90.0, 90.0, 90.0))
    orientation, holder_basis = build_surface_orientation(
        cell, (0, 0, 1), (1, 0, 0), (-1, 0, 0), 0.0
    )
    geometry = calculate_geometry(cell, (1, 1, 1), 0.8)
    g_lab = orientation @ cell.reciprocal_vector((1, 1, 1))
    return {
        "cell": cell,
        "orientation": orientation,
        "sample_basis_crystal": holder_basis,
        "plate_size_mm": (5.0, 4.0, 0.6),
        "g_lab": g_lab,
        "q_lab": geometry.q_lab_Ainv,
        "incident_lab": geometry.incident_lab,
        "exit_lab": geometry.exit_lab,
        "surface_normal_lab": orientation @ holder_basis[:, 2],
        "hkl_text": "(111)",
        "mode": "reflection",
    }


def test_plane_box_intersection_is_exact_for_axis_aligned_midplane():
    polygon = plane_box_intersection((1, 0, 0), 0.0, np.eye(3), (2, 2, 2))
    assert polygon.shape == (4, 3)
    assert np.allclose(polygon[:, 0], 0.0, atol=1e-12)
    assert _polygon_area(polygon) == pytest.approx(4.0, rel=1e-12)
    assert np.all(np.abs(polygon[:, 1:]) <= 1.0 + 1e-12)


def test_plane_box_intersection_handles_tangent_and_non_intersecting_planes():
    tangent = plane_box_intersection((1, 0, 0), 1.0, np.eye(3), (2, 2, 2))
    missing = plane_box_intersection((1, 0, 0), 1.0001, np.eye(3), (2, 2, 2))
    assert tangent.shape == (4, 3)
    assert _polygon_area(tangent) == pytest.approx(4.0, rel=1e-12)
    assert missing.shape == (0, 3)


def test_plane_box_intersection_respects_rotated_parallelepiped_coordinates():
    angle = np.deg2rad(37.0)
    basis = np.array(((np.cos(angle), -np.sin(angle), 0.0),
                      (np.sin(angle), np.cos(angle), 0.0),
                      (0.0, 0.0, 1.0)))
    dimensions = np.array((4.0, 3.0, 2.0))
    normal = np.array((1.0, -2.0, 0.7))
    normal /= np.linalg.norm(normal)
    polygon = plane_box_intersection(normal, 0.15, basis, dimensions)
    assert len(polygon) >= 3
    assert np.max(np.abs(polygon @ normal - 0.15)) < 1e-10
    local = (basis.T @ polygon.T).T
    assert np.all(np.abs(local) <= dimensions * 0.5 + 1e-10)


def test_plane_box_intersection_rejects_degenerate_basis_and_invalid_dimensions():
    with pytest.raises(ValueError, match="вырожден"):
        plane_box_intersection((1, 0, 0), 0, np.zeros((3, 3)), (1, 1, 1))
    with pytest.raises(ValueError, match="положительных размера"):
        plane_box_intersection((1, 0, 0), 0, np.eye(3), (1, 0, 1))
    with pytest.raises(ValueError, match="Смещение плоскости"):
        plane_box_intersection((1, 0, 0), np.nan, np.eye(3), (1, 1, 1))
    with pytest.raises(ValueError, match="Допуск сечения"):
        plane_box_intersection((1, 0, 0), 0, np.eye(3), (1, 1, 1), -1.0)


def test_scene_toggle_removes_only_external_plane_continuations_and_keeps_section():
    vtk = pytest.importorskip("vtk")
    render_window = vtk.vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetSize(320, 240)
    scene = CrystalGeometryScene(render_window, interactor=None, theme="light")
    try:
        scene.update(_snapshot())
        extended_count = scene.renderer.GetActors().GetNumberOfItems()
        assert extended_count > 0
        scene.set_planes_extended(False)
        clipped_count = scene.renderer.GetActors().GetNumberOfItems()
        assert 0 < clipped_count < extended_count
        # All cross-section patches stay in clipped-only mode; only outer quads vanish.
        assert extended_count - clipped_count == 5
        scene.set_planes_extended(True)
        assert scene.renderer.GetActors().GetNumberOfItems() == extended_count
    finally:
        scene.close()
        render_window.Finalize()


def test_new_qvtk_adapter_uses_same_drag_rebase_contract_as_roi_explorer():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "window.py").read_text(encoding="utf-8")
    adapter = source[source.index("class _TrackedQVTK") : source.index("self._qvtk = _TrackedQVTK")]
    assert "def _setEventInformation(" in adapter
    assert "super()._setEventInformation(x, y, ctrl, shift, key, repeat, keysum)" in adapter
    assert "_rebase_vtk_mouse_move(" in adapter
    assert "self._roc_mouse_move_dispatch = True" in adapter
    assert "self._roc_drag_previous_vtk_position = None" in adapter


def test_toolbar_uses_roi_explorer_dropdowns_icons_theme_and_separate_coordinate_markers():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "tools_widget.py").read_text(encoding="utf-8")
    assert "from roc_mcs.gui.roi_explorer.map_tools_widget import SmartDropdownButton" in source
    for icon in ("zoom_out_map.svg", "vtk_camera_perspective.svg", "vtk_axes_info.svg",
                 "vtk_axes_triad_1.svg", "vtk_scene_objects_1.svg", "vtk_theta_plane_1.svg"):
        assert icon in source
    assert '(self.axes_button, "vtk_axes_info.svg", False)' in source
    assert "VTKCameraCommandStrip" in source and "VTKOrientationCommandStrip" in source
    assert "lab_axes_toggled" in source and "crystal_axes_toggled" in source
    assert "planes_extended_toggled" in source


def test_theme_toggle_matches_workbench_header_control_and_publishes_app_theme():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "window.py").read_text(encoding="utf-8")
    assert 'setObjectName("crystalGeometryThemeToggle")' in source
    assert 'self.theme_button.clicked.connect(self._toggle_theme)' in source
    assert '"theme_moon.svg" if self._theme == "light" else "theme_sun.svg"' in source
    assert 'app.setProperty("rocMcsTheme", self._theme)' in source
    assert 'self.tools_widget.apply_theme(self._theme)' in source
    assert 'self._scene.set_theme(self._theme)' in source


def test_scene_objects_flyout_is_icon_only_and_its_panel_has_no_label_column():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "tools_widget.py").read_text(encoding="utf-8")
    assert "QLabel" not in source
    assert 'self._scene_objects_panel.setFixedSize(29, 29)' in source
    assert 'button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)' in source
    assert 'action.setText("")' in source
    assert 'button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)' in source
    assert 'self.planes_extended_button.setToolTip(tooltip)' in source or 'setToolTip(tooltip)' in source


def test_caf2_lattice_override_row_is_model_specific_and_fully_hidden_for_other_models():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "window.py").read_text(encoding="utf-8")
    assert 'is_builtin_caf2 = model.model_id == CA_F2_FLUORITE.model_id' in source
    assert 'self.lattice_a_label.setVisible(is_builtin_caf2)' in source
    assert 'self.lattice_a.setVisible(is_builtin_caf2)' in source
    assert 'self._crystal_form.setRowVisible(self.lattice_a_label, is_builtin_caf2)' in source
    assert 'self._crystal_form.setRowVisible(self.lattice_a_label, False)' in source


def test_motor_table_labels_current_setting_not_zero_reference():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "window.py").read_text(encoding="utf-8")
    assert 'setHorizontalHeaderLabels(["М", "✓", "ось", "СК", "min", "max", "тек."])' in source
    assert "Решатель может изменить его в пределах min…max" in source


def test_crystallographic_orientation_marker_has_three_positive_axes_and_symmetric_bounds():
    vtk = pytest.importorskip("vtk")
    render_window = vtk.vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetSize(240, 240)
    interactor = vtk.vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    scene = CrystalGeometryScene(render_window, interactor=interactor, theme="light")
    try:
        cell = build_cell_geometry((4.9137, 4.9137, 5.4047), (90.0, 90.0, 120.0))
        orientation, holder_basis = build_surface_orientation(
            cell, (0, 0, 1), (1, 0, 0), (-1, 0, 0), 17.0
        )
        geometry = calculate_geometry(cell, (1, 1, 2), 0.7093)
        snapshot = {
            "cell": cell, "orientation": orientation, "sample_basis_crystal": holder_basis,
            "plate_size_mm": (5.0, 4.0, 0.6),
            "g_lab": orientation @ geometry.g_crystal_Ainv, "q_lab": geometry.q_lab_Ainv,
            "incident_lab": geometry.incident_lab, "exit_lab": geometry.exit_lab,
            "surface_normal_lab": orientation @ holder_basis[:, 2],
            "hkl_text": "(112)", "mode": "reflection",
        }
        scene.update(snapshot)
        assert len(scene._crystal_axis_transforms) == 3
        assert len(scene._crystal_axis_labels) == 3
        bounds = scene._crystal_axes_assembly.GetBounds()
        assert bounds == pytest.approx((-1.5, 1.5, -1.5, 1.5, -1.5, 1.5))
        direct_basis_lab = orientation @ cell.direct_basis_A
        for transform, index in scene._crystal_axis_transforms:
            matrix = transform.GetMatrix()
            arrow_direction = np.array([matrix.GetElement(i, 0) for i in range(3)])
            arrow_direction /= np.linalg.norm(arrow_direction)
            expected = direct_basis_lab[:, index] / np.linalg.norm(direct_basis_lab[:, index])
            assert np.dot(arrow_direction, expected) == pytest.approx(1.0, abs=1e-10)
        assert np.dot(direct_basis_lab[:, 0], direct_basis_lab[:, 1]) / (
            np.linalg.norm(direct_basis_lab[:, 0]) * np.linalg.norm(direct_basis_lab[:, 1])
        ) == pytest.approx(-0.5, abs=1e-10)
        scene.set_crystal_axes_visible(True)
        render_window.Render()
    finally:
        scene.close()
        interactor.SetRenderWindow(None)
        render_window.Finalize()


def test_planner_theme_uses_full_roi_explorer_theme_pipeline():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "window.py").read_text(encoding="utf-8")
    assert "apply_theme as apply_roi_theme" in source
    assert "self._theme = apply_roi_theme(self, requested)" in source
    assert "self.setStyleSheet(f\"{self.styleSheet()}\\n{local_qss}\".strip())" in source
    assert "self.tools_widget.apply_theme(self._theme)" in source
    assert "self._scene.set_theme(self._theme)" in source


def test_planner_theme_explicitly_covers_all_major_surfaces_and_controls():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "window.py").read_text(encoding="utf-8")
    for selector in (
        "QWidget#crystalGeometryRoot", "QWidget#geometryControls",
        "QWidget#geometryVisualizationPanel", "QScrollArea#geometryControlsScroll",
        "QGroupBox", "QPlainTextEdit", "QTableWidget", "QAbstractItemView",
        "QCheckBox", "QToolTip", "QScrollBar:vertical", "QSplitter::handle",
    ):
        assert selector in source
    assert "scroll.viewport().setAutoFillBackground(True)" in source
    assert "surface.setAutoFillBackground(True)" in source
    assert "WA_StyledBackground" in source


def test_scene_uses_perspective_by_default_and_supports_orthographic_toggle():
    vtk = pytest.importorskip("vtk")
    render_window = vtk.vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetSize(320, 240)
    scene = CrystalGeometryScene(render_window, interactor=None, theme="light")
    try:
        scene.update(_snapshot())
        camera = scene.renderer.GetActiveCamera()
        assert camera.GetParallelProjection() == 0
        assert camera.GetViewAngle() == pytest.approx(28.0)
        scene.set_orthographic_view()
        assert camera.GetParallelProjection() == 1
        scene.set_perspective_view()
        assert camera.GetParallelProjection() == 0
        assert camera.GetViewAngle() == pytest.approx(28.0)
        scene.fit_view()
        assert camera.GetParallelProjection() == 0
    finally:
        scene.close()
        render_window.Finalize()


def test_beam_scene_uses_physical_beer_lambert_path_metrics_when_mu_is_available():
    vtk = pytest.importorskip("vtk")
    render_window = vtk.vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetSize(320, 240)
    scene = CrystalGeometryScene(render_window, interactor=None, theme="light")
    try:
        snapshot = _snapshot()
        mu = 0.35
        snapshot["beam_attenuation"] = {
            "available": True,
            "linear_attenuation_mm_inv": mu,
        }
        scene.update(snapshot)
        metrics = scene._beam_path_metrics
        assert metrics["mu_mm_inv"] == pytest.approx(mu)
        assert metrics["incident_transmission"] == pytest.approx(
            np.exp(-mu * metrics["incident_path_mm"])
        )
        assert metrics["exit_transmission"] == pytest.approx(
            np.exp(-mu * metrics["exit_path_mm"])
        )
        assert metrics["combined_absorption_factor"] == pytest.approx(
            np.exp(-mu * (metrics["incident_path_mm"] + metrics["exit_path_mm"]))
        )
    finally:
        scene.close()
        render_window.Finalize()


def test_translucent_scene_requests_depth_peeling():
    vtk = pytest.importorskip("vtk")
    render_window = vtk.vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetAlphaBitPlanes(1)
    render_window.SetMultiSamples(0)
    render_window.SetSize(320, 240)
    scene = CrystalGeometryScene(render_window, interactor=None, theme="light")
    try:
        assert scene._depth_peeling_requested
        assert scene.renderer.GetUseDepthPeeling() == 1
    finally:
        scene.close()
        render_window.Finalize()


def test_qvtk_enables_alpha_depth_peeling_before_interactor_initialization():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "window.py").read_text(encoding="utf-8")
    alpha = source.index("render_window.SetAlphaBitPlanes(1)")
    samples = source.index("render_window.SetMultiSamples(0)")
    initialize = source.index("self._qvtk.Initialize()")
    assert alpha < initialize and samples < initialize
    assert "orthographic_view_requested.connect(self._scene.set_orthographic_view)" in source
    assert "self.tools_widget.set_projection_state(perspective=True)" in source


def test_projection_controls_are_mutually_exclusive_and_theme_aware():
    source = (Path(__file__).resolve().parents[3] / "src" / "roc_mcs" / "gui" /
              "crystal_geometry" / "tools_widget.py").read_text(encoding="utf-8")
    assert "self._projection_group.setExclusive(True)" in source
    assert 'self.orthographic_button = self._popup_button(' in source
    assert '"vtk_camera_orthographic.svg"' in source
    assert "orthographic_view_requested.emit()" in source
    assert "def set_projection_state(self, *, perspective):" in source
