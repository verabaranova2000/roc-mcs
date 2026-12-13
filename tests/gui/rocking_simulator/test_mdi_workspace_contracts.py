from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src" / "roc_mcs" / "gui"


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _class(path: Path, name: str) -> ast.ClassDef:
    return next(node for node in _tree(path).body if isinstance(node, ast.ClassDef) and node.name == name)


def _method(path: Path, class_name: str, method_name: str) -> ast.FunctionDef:
    cls = _class(path, class_name)
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)


def test_simulator_uses_shared_roi_explorer_mdi_and_three_independent_views():
    path = SRC / "rocking_simulator" / "window.py"
    source = path.read_text(encoding="utf-8")
    assert "from roc_mcs.gui.roi_explorer.plot_workspace_widget import" in source
    assert 'PlotMdiArea(panel, settings_scope="rocking_simulator")' in source
    for key in ('"map", "DETECTOR MAP', '"curve", "ROCKING CURVE', '"volume", "CRYSTAL GEOMETRY'):
        assert key in source
    for mode in ('"focus"', '"row"', '"column"', '"map3d-top"'):
        assert mode in source
    assert 'self.arrange_btn.setText("Выровнять")' in source
    assert "layout_choice_changed.connect(self._sync_layout_preview_selection)" in source
    mdi = (SRC / "roi_explorer" / "plot_workspace_widget.py").read_text(encoding="utf-8")
    assert "layout_choice_changed = pyqtSignal(str)" in mdi


def test_simulator_3d_pose_is_taken_from_exact_simulation_frame():
    path = SRC / "rocking_simulator" / "window.py"
    sync_pose = ast.unparse(_method(path, "RockingSimulatorWindow", "_sync_geometry_pose"))
    assert "self._result.orientations_crystal_to_lab[self._current_frame]" in sync_pose
    assert "sample_basis_crystal" in sync_pose
    assert "solve_motor_angles" not in sync_pose
    assert "calculate_geometry" not in sync_pose


def test_geometry_planner_exposes_embedded_widget_mode_without_replacing_scene():
    path = SRC / "crystal_geometry" / "window.py"
    constructor = ast.unparse(_method(path, "CrystalGeometryPlannerWindow", "__init__"))
    embedded = ast.unparse(_method(path, "CrystalGeometryPlannerWindow", "_configure_embedded_view"))
    transfer = ast.unparse(_method(path, "CrystalGeometryPlannerWindow", "take_embedded_widget"))
    constructor_node = _method(path, "CrystalGeometryPlannerWindow", "__init__")
    embedded_arg = next(arg for arg in constructor_node.args.kwonlyargs if arg.arg == "embedded")
    embedded_default = constructor_node.args.kw_defaults[constructor_node.args.kwonlyargs.index(embedded_arg)]
    assert isinstance(embedded_default, ast.Constant) and embedded_default.value is False
    assert "Qt.WindowType.Widget if self._embedded" in constructor
    assert "self._configure_embedded_view()" in constructor
    assert "self._controls_scroll.hide()" in embedded
    assert "self.tools_widget" not in embedded  # camera and axes tools remain available
    assert "self.takeCentralWidget()" in transfer
    assert "self.hide()" in transfer
    assert "self._apply_theme(self._theme)" in transfer
    assert "self._qvtk = _TrackedQVTK(right)" in path.read_text(encoding="utf-8")


def test_simulator_embeds_only_the_planner_content_widget_not_its_qmainwindow():
    path = SRC / "rocking_simulator" / "window.py"
    ensure = ast.unparse(_method(path, "RockingSimulatorWindow", "_ensure_geometry_view"))
    assert "CrystalGeometryPlannerWindow(" in ensure
    assert "embedded=True" in ensure
    assert "planner.take_embedded_widget(" in ensure
    assert "self.crystal_panel_layout.addWidget(self._geometry_view_widget, 1)" in ensure
    assert "self._geometry_view.show()" not in ensure


def test_sample_surface_controls_explain_geometry_and_thickness_model_limit():
    path = SRC / "rocking_simulator" / "window.py"
    source = path.read_text(encoding="utf-8")
    assert 'form.addRow("Поверхность (hₛkₛlₛ):", self._triple_row(self.surface_spins))' in source
    assert 'form.addRow("Направление [uvw]:", self._triple_row(self.uvw_spins))' in source
    assert 'form.addRow("Ширина образца, u:", self.sample_width)' in source
    assert 'form.addRow("Высота образца, v:", self.sample_height)' in source
    assert "hₛu + kₛv + lₛw = 0" in source
    assert 'form.addRow("Толщина образца, nₛ:", self.sample_thickness)' in source
    assert 'form.addRow(self.finite_thickness_enabled)' in source
    assert "volume scattering" not in source.lower()


def test_workspace_settings_are_namespaced_and_survive_roi_display_saves():
    path = SRC / "roi_explorer" / "plot_display_settings.py"
    save_plot = ast.unparse(_tree(path).body[next(
        i for i, node in enumerate(_tree(path).body)
        if isinstance(node, ast.FunctionDef) and node.name == "save_plot_display_settings"
    )])
    assert "if name not in current" in save_plot
    assert "deepcopy(section)" in save_plot
    helpers = path.read_text(encoding="utf-8")
    assert "def load_workspace_layout_settings(scope: str = \"workspace\")" in helpers
    assert "def save_workspace_layout_settings(scope: str, values: dict)" in helpers


def test_shared_contrast_popup_owns_display_scale_and_current_frame_autocontrast():
    tools = (SRC / "roi_explorer" / "map_tools_widget.py").read_text(encoding="utf-8")
    widget = (SRC / "roi_explorer" / "map_plot_widget.py").read_text(encoding="utf-8")
    explorer = (SRC / "roi_explorer" / "explorer_window.py").read_text(encoding="utf-8")
    simulator = (SRC / "rocking_simulator" / "window.py").read_text(encoding="utf-8")
    assert 'self.contrast_dialog.setWindowTitle("Контраст и цветовая карта")' in tools
    assert 'self.display_scale_combo.addItem("Линейная", "linear")' in tools
    assert 'self.display_scale_combo.addItem("log₁₀", "log")' in tools
    assert 'QCheckBox("Автоконтраст кадра", self.contrast_dialog)' in tools
    assert '"display_scale_combo", "auto_contrast_check"' in widget
    assert "setattr(self, name, getattr(self.tools, name))" in widget
    assert "self.map_widget.display_options_changed.connect(self.refresh_map)" in explorer
    assert "self.map_widget.display_options_changed.connect(self._refresh_map)" in simulator


def test_simulator_reuses_roi_theta_rail_and_has_no_second_frame_slider():
    simulator = (SRC / "rocking_simulator" / "window.py").read_text(encoding="utf-8")
    assert "self.frame_slider = self.map_widget.theta_slider" in simulator
    assert 'self.map_widget.set_theta_axis((), axis_label="ω", axis_unit="″")' in simulator
    assert "self.map_widget.set_theta_slice_mode(True)" in simulator
    assert "QSlider(" not in simulator
    assert "self.frame_slider = QSlider" not in simulator


def test_detector_pixel_calibration_is_loaded_from_roi_explorer_settings():
    simulator = (SRC / "rocking_simulator" / "window.py").read_text(encoding="utf-8")
    assert 'load_plot_display_settings()["map"]["pixel_size_um"]' in simulator
    assert "detector_pixel_um / 1000.0" in simulator
    assert "self.det_pitch = self._dspin(0.001, 5.0, detector_pixel_mm" in simulator


def test_simulator_2d_axes_are_pixel_indexed_and_scale_toggle_is_compact():
    simulator = (SRC / "rocking_simulator" / "window.py").read_text(encoding="utf-8")
    assert 'row.addWidget(self.scalebar_btn)' in simulator
    assert simulator.index('row.addWidget(self.scalebar_btn)') < simulator.index('row.addWidget(self.layout_btn)')
    refresh = ast.unparse(_method(SRC / "rocking_simulator" / "window.py", "RockingSimulatorWindow", "_refresh_map"))
    assert "self.map_widget.draw_map" in refresh
    assert "x_coords" not in refresh and "y_coords" not in refresh


def test_map_widget_does_not_add_the_same_widget_to_its_layout_twice():
    simulator = (SRC / "rocking_simulator" / "window.py").read_text(encoding="utf-8")
    assert simulator.count("map_layout.addWidget(self.map_widget, 1)") == 1


def test_roi_analysis_theta_fixed_contrast_uses_local_analysis_cube_not_curve_refresh_state():
    explorer = (SRC / "roi_explorer" / "explorer_window.py").read_text(encoding="utf-8")
    refresh = ast.unparse(_method(SRC / "roi_explorer" / "explorer_window.py", "RockingCurveExplorerWindow", "refresh_map")) if any(
        isinstance(node, ast.ClassDef) and node.name == "RockingCurveExplorerWindow"
        for node in _tree(SRC / "roi_explorer" / "explorer_window.py").body
    ) else explorer
    assert "level_source = np.asarray(state.data_yxt, dtype=float)" in refresh
    assert "analysis_valid_mask = state.valid_mask_yxt" in refresh
    assert "curve_data_yxt" not in refresh


def test_rocking_simulator_exposes_independent_gaussian_and_wide_rectangular_beam_modes():
    window = SRC / "rocking_simulator" / "window.py"
    source = window.read_text(encoding="utf-8")
    assert 'addItem("Гауссов пучок (прежняя модель)", "gaussian")' in source
    assert 'addItem("Широкий пучок · задаваемые профили H/V", "wide_rectangular")' in source
    for field in (
        "wide_width_mm", "wide_height_mm", "wide_half_divergence_h_mrad",
        "wide_half_divergence_v_mrad", "wide_profile_azimuth_deg",
        "wide_spatial_profile_h", "wide_spatial_profile_v",
        "wide_super_gaussian_order_h", "wide_super_gaussian_order_v",
    ):
        assert field in source
    assert "def _update_beam_model_controls" in source
    assert "widget.setVisible(is_gaussian)" in source
    assert "widget.setVisible(not is_gaussian)" in source
    assert 'self.wide_profile_h.setCurrentIndex(self.wide_profile_h.findData("gaussian"))' in source
    assert 'self.wide_profile_v.setCurrentIndex(self.wide_profile_v.findData("uniform"))' in source
    assert 'str(profile_combo.currentData()) == "super_gaussian"' in source
    assert 'beam_model=str(self.beam_model_combo.currentData())' in source
    domain = (ROOT / "src" / "roc_mcs" / "diffraction_geometry" / "ideal_beam_simulator.py").read_text(encoding="utf-8")
    assert "def _effective_beam_sampling" in domain
    assert "wide_half_divergence_h_mrad" in domain
    assert "wide_profile_azimuth_deg" in domain
