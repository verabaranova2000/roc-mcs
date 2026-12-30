from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GUI = ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics"
DOMAIN = ROOT / "src" / "roc_mcs" / "diffraction_geometry" / "instrument_kinematics.py"


def _module(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _class(path: Path, name: str) -> ast.ClassDef:
    return next(node for node in _module(path).body if isinstance(node, ast.ClassDef) and node.name == name)


def _method(path: Path, class_name: str, name: str) -> ast.FunctionDef:
    cls = _class(path, class_name)
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)


def test_gui_is_split_into_window_workspace_and_pure_plotting_layers():
    assert (GUI / "window.py").is_file()
    assert (GUI / "workspace.py").is_file()
    assert (GUI / "plotting.py").is_file()
    plotting = (GUI / "plotting.py").read_text(encoding="utf-8")
    assert "PyQt6" not in plotting
    assert "diffraction_geometry.instrument_kinematics" in plotting
    window = (GUI / "window.py").read_text(encoding="utf-8")
    assert "CollapsibleSection" in window
    assert "InstrumentWorkspaceWidget" in window
    assert "load_workspace_layout_settings(\"instrument_kinematics\")" in window


def test_workspace_has_five_independent_mdi_panels_and_scoped_persistence():
    source = (GUI / "workspace.py").read_text(encoding="utf-8")
    assert 'PANEL_ORDER = ("a", "b", "c", "d", "e")' in source
    assert 'settings_scope: str = "instrument_kinematics"' in source
    assert "class InstrumentMdiArea(QMdiArea)" in source
    assert "class InstrumentWorkspaceWidget(QWidget)" in source
    assert "NavigationToolbar2QT" not in source
    assert "InstrumentPlotToolsWidget" in source
    assert "InstrumentCanvasInteraction" in source
    assert "show_all" in source and "hide_all" in source
    assert "minimize_all" in source and "restore_all" in source
    assert "maximize_active" in source and "restore_active" in source and "cascade" in source


def test_reopening_hidden_subwindow_assigns_geometry_before_show():
    method = ast.unparse(_method(GUI / "workspace.py", "InstrumentMdiArea", "show_panel"))
    apply = ast.unparse(_method(GUI / "workspace.py", "InstrumentMdiArea", "_apply_layout"))
    assert method.index("_apply_layout") < method.index("window.show()")
    # An explicit target list must not be discarded merely because the MDI child
    # is still hidden. Only automatically collected windows are visibility-filtered.
    assert "if windows is None" in apply
    assert "not w.isHidden()" not in apply


def test_parameter_ui_persists_sidebar_splitter_and_collapsible_sections_separately():
    source = (GUI / "window.py").read_text(encoding="utf-8")
    assert "parameter_sections_expanded" in source
    assert "sidebar_width" in source
    assert "sidebar_visible" in source
    assert "main_window_geometry" in source
    assert 'save_workspace_layout_settings("instrument_kinematics", preferences)' in source
    assert 'self.setObjectName("InstrumentKinematicsMainWindow")' in source


def test_parameter_edits_and_file_load_are_transactional_against_last_rendered_geometry():
    method = ast.unparse(_method(GUI / "window.py", "InstrumentKinematicsWindow", "_refresh_views"))
    set_model = ast.unparse(_method(GUI / "window.py", "InstrumentKinematicsWindow", "_set_model"))
    assert "self._rendered_model" in method
    assert "self._sync_parameter_controls" in method
    assert "self.workspace.update_geometry(candidate)" in method
    assert "self.workspace.update_geometry(candidate)" in set_model


def test_geometry_domain_source_is_not_duplicated_or_reimplemented_by_gui():
    plot = (GUI / "plotting.py").read_text(encoding="utf-8")
    assert "from roc_mcs.diffraction_geometry.instrument_kinematics import" in plot
    assert "def rotation_matrix" not in plot
    assert "def transform_points" not in plot
    assert "def nominal_points" not in plot
    assert DOMAIN.is_file()


def test_existing_rocking_simulator_mdi_component_is_not_replaced_by_new_workspace():
    existing = ROOT / "src" / "roc_mcs" / "gui" / "roi_explorer" / "plot_workspace_widget.py"
    source = existing.read_text(encoding="utf-8")
    assert "class _PlotMdiArea(QMdiArea)" in source
    assert 'settings_scope="workspace"' in source or "settings_scope=\"workspace\"" in source
    assert "class InstrumentMdiArea" not in source


def test_launcher_keeps_headless_self_test_and_export_modes():
    launcher = (ROOT / "tools" / "launch_instrument_kinematics.py").read_text(encoding="utf-8")
    assert 'parser.add_argument("--self-test"' in launcher
    assert 'parser.add_argument("--export-png"' in launcher
    assert "from roc_mcs.gui.instrument_kinematics.window import run_window" in launcher


def test_geometry_refresh_is_transactional_for_three_matplotlib_views_and_vtk_scene():
    workspace = (GUI / "workspace.py").read_text(encoding="utf-8")
    prepare = ast.unparse(_method(GUI / "workspace.py", "InstrumentWorkspaceWidget", "_prepare_panel_figures"))
    update = ast.unparse(_method(GUI / "workspace.py", "InstrumentWorkspaceWidget", "update_geometry"))
    assert "for key in ('a', 'b', 'c')" in prepare
    assert "make_panel_figure(geometry, key, theme=theme)" in prepare
    assert "apply_panel_view_limits" in prepare
    assert "_prepare_panel_figures" in update
    assert "scene.prepare(geometry, self._theme)" in update
    assert "scene.commit(vtk_prepared, preserve_camera=True)" in update
    assert "_install_panel_figures" in update
    assert "SetAlphaBitPlanes(1)" in workspace
    assert "SetMultiSamples(0)" in workspace
    assert "vtkInteractorStyleTrackballCamera" in workspace
    assert "vtk_scene.finalize()" in workspace
    assert "NavigationToolbar2QT" not in workspace


def test_theme_toggle_uses_shared_icons_and_persists_global_settings():
    source = (GUI / "window.py").read_text(encoding="utf-8")
    assert "instrumentKinematicsThemeToggle" in source
    assert 'theme_moon.svg' in source and 'theme_sun.svg' in source
    assert "save_settings(settings)" in source
    assert 'settings["theme"] = requested' in source
    assert "self.workspace.apply_theme(requested)" in source
    assert 'app.setProperty("rocMcsIconSize", icon_size)' in source
    assert '"installation": "#bb9de6"' in source
    assert '"psi": "#62b7ed"' in source
    assert '"omega": "#f08078"' in source


def test_panel_toolbars_restore_roi_style_standard_orientation_flyout():
    source = (GUI / "workspace.py").read_text(encoding="utf-8")
    tools = (GUI / "tools_widget.py").read_text(encoding="utf-8")
    interaction = (GUI / "plot_interaction.py").read_text(encoding="utf-8")
    roi_tools = ROOT / "src" / "roc_mcs" / "gui" / "roi_explorer" / "vtk_backend" / "vtk_tools_widget.py"
    roi_source = roi_tools.read_text(encoding="utf-8")
    assert 'tools = InstrumentPlotToolsWidget(' in source
    assert 'include_orientation=(key == "d")' in source
    assert 'capture_enabled=(key == "d")' in source
    assert '"zoom_out_map.svg"' in tools
    assert '"Стандартные ракурсы 3D-сцены"' in tools
    assert "SmartDropdownButton" in tools and "QWidgetAction" in tools and "QMenu" in tools
    assert 'for axis in ("x", "y", "z")' in tools
    assert '"instrumentStandardViewsButton"' in tools
    assert '"SmartDropdownButton::menu-indicator { image: none; }"' in tools
    assert '"InstrumentStandardViewsMenu"' in tools
    assert '"instrumentCameraAxis_{axis}"' in tools
    assert '"vtk_camera_perspective.svg"' in tools
    assert "_queue_camera_axis_direction" in tools and "QTimer" in tools
    assert "setContentsMargins(1, 1, 1, 1)" in tools
    assert "_build_orientation_menu" in tools
    assert "projection_buttons" not in tools or "projection_buttons: dict" in tools
    assert "vtkOrientationMenuButton" in roi_source
    assert "_build_orientation_menu" in roi_source
    dropdown_style = (ROOT / "src" / "roc_mcs" / "gui" / "roi_explorer" / "plot_toolbar_style.py").read_text(encoding="utf-8")
    assert "SMART_DROPDOWN_INDICATOR_RGBA = (91, 153, 220, 225)" in dropdown_style
    assert "SMART_DROPDOWN_INDICATOR_SIZE = 7" in dropdown_style
    assert "projection_requested.connect" not in source
    assert 'mpl_connect("scroll_event"' in interaction
    assert 'mpl_connect("button_press_event"' in interaction
    assert "_pan_2d" in interaction and "_pan_3d" in interaction


def test_workspace_settings_load_failure_is_nonfatal():
    source = ast.unparse(_method(GUI / "workspace.py", "InstrumentMdiArea", "_layout_initial"))
    assert "except Exception" in source
    save_method = ast.unparse(_method(GUI / "workspace.py", "InstrumentMdiArea", "save_geometry"))
    assert "except Exception" in save_method


def test_workspace_mdi_area_is_created_before_toolbar_actions_bind_to_it():
    method = _method(GUI / "workspace.py", "InstrumentWorkspaceWidget", "__init__")
    mdi_assignment = next(
        node for node in ast.walk(method)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
            and target.attr == "mdi_area"
            for target in node.targets
        )
    )
    for node in ast.walk(method):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        if node.func.attr != "connect":
            continue
        if any(
            isinstance(child, ast.Attribute)
            and child.attr in {"maximize_active", "restore_active"}
            and isinstance(child.value, ast.Attribute)
            and child.value.attr == "mdi_area"
            for child in ast.walk(node)
        ):
            assert mdi_assignment.lineno < node.lineno


def test_splitter_child_collapsibility_is_configured_after_children_are_added():
    method = _method(GUI / "window.py", "InstrumentKinematicsWindow", "_build_ui")
    calls = [
        node for node in ast.walk(method)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    ]
    collapsible = next(node for node in calls if node.func.attr == "setCollapsible")
    add_workspace = next(
        node for node in calls
        if node.func.attr == "addWidget"
        and node.args
        and isinstance(node.args[0], ast.Attribute)
        and node.args[0].attr == "workspace"
    )
    # _build_parameter_sidebar() is invoked before workspace creation and
    # inserts the first child. The explicit workspace insertion is therefore
    # the point at which splitter index 0 and index 1 are both guaranteed.
    sidebar_builder_call = next(
        node for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_build_parameter_sidebar"
    )
    assert sidebar_builder_call.lineno < add_workspace.lineno
    assert add_workspace.lineno < collapsible.lineno


def test_launcher_does_not_report_missing_packages_for_every_runtime_error():
    # Some source bundles intentionally contain only Python modules/tests and
    # omit the repository-level Windows launcher. Validate it when supplied;
    # never fail a module-only snapshot because an external file is absent.
    launcher_path = ROOT / "launch_instrument_kinematics.bat"
    if not launcher_path.is_file():
        return
    launcher = launcher_path.read_text(encoding="ascii")
    assert "exited with code %RC%" in launcher
    assert "Required packages: numpy, matplotlib, PyQt6." not in launcher


def test_sidebar_collapsible_sections_have_explicit_light_and_dark_surface_rules():
    source = (GUI / "window.py").read_text(encoding="utf-8")
    assert "QWidget#collapsibleSection" in source
    assert "QWidget#collapsibleSectionBody" in source
    assert "QToolButton#collapsibleSectionHeader" in source
    assert "background:{colors['window']}" in source
    assert "background:{colors['hover']}" in source


def test_qt_canvas_routes_wheel_events_to_panel_interaction_before_mpl_fallback():
    workspace = (GUI / "workspace.py").read_text(encoding="utf-8")
    interaction = (GUI / "plot_interaction.py").read_text(encoding="utf-8")
    assert "class _InstrumentFigureCanvas(FigureCanvasQTAgg)" in workspace
    assert "def wheelEvent(self, event)" in workspace
    assert "interaction.handle_qt_wheel_event(event)" in workspace
    assert "def handle_qt_wheel_event(self, event) -> bool" in interaction
    assert 'getattr(self.canvas, "mouseEventCoords", None)' in interaction
    assert "pixel_y / 40.0" in interaction


def test_incident_beam_height_is_an_explicit_persistable_parameter_not_a_display_offset():
    domain = DOMAIN.read_text(encoding="utf-8")
    window = (GUI / "window.py").read_text(encoding="utf-8")
    plotting = (GUI / "plotting.py").read_text(encoding="utf-8")
    assert "incident_beam_height_above_omega_surface_mm: float = 145.0" in domain
    assert "def incident_beam_point(g: InstrumentGeometry)" in domain
    assert '"incident_beam"' in window
    assert '"Падающий пучок"' in window
    assert '"incident_beam_height_above_omega_surface_mm"' in window
    assert "incident_beam_point(self.geometry_model)" in window
    assert "incident_beam_point(g)" in plotting
    assert "beam_start" in plotting
    assert "не отображается в XY" in plotting


def test_optional_si_monochromator_is_separated_into_domain_gui_and_plotting_layers():
    domain = DOMAIN.read_text(encoding="utf-8")
    mono = (ROOT / "src" / "roc_mcs" / "diffraction_geometry" / "silicon_monochromator.py").read_text(encoding="utf-8")
    window = (GUI / "window.py").read_text(encoding="utf-8")
    plotting = (GUI / "plotting.py").read_text(encoding="utf-8")
    assert "monochromator_enabled: bool = False" in domain
    assert "trace_silicon_bragg_monochromator" in domain
    assert "QCheckBox" in window and "QComboBox" in window
    assert "setEditable(True)" in window
    assert "lineEdit().editingFinished" in window
    assert "МОНОХРОМАТОР Si" in window
    assert "_apply_parameter_change(key, value)" in window
    assert "_draw_silicon_monochromator_2d" in plotting
    assert "_draw_silicon_monochromator_3d" in plotting
    assert "PyQt6" not in mono and "matplotlib" not in mono.lower()
    assert "def trace_silicon_bragg_monochromator(" in mono
    assert "@dataclass(frozen=True)" in mono
    assert "SiliconBraggRayTrace" in mono


def test_detector_pose_stays_in_sidebar_while_construction_dimensions_move_to_settings():
    source = (GUI / "window.py").read_text(encoding="utf-8")
    # The enclosure selector and fixed passport-defined housing controls remain absent.
    assert "detector_enclosure_combo" not in source
    assert "MAGIC · переработанный корпус" not in source
    assert '"detector_body_height_mm"' not in source
    assert '"detector_matrix_size_mm"' not in source
    detector_sidebar = source.split("detector_specs = (", 1)[1].split("        )", 1)[0]
    for key in ("detector_angle_deg", "detector_distance_mm", "detector_vertical_offset_mm"):
        assert f'("{key}"' in detector_sidebar
    for key in ("detector_scale_gap_mm", "detector_scale_height_mm", "detector_matrix_recess_mm"):
        assert f'("{key}"' not in detector_sidebar
        assert f'"{key}"' in source
    assert 'key="detector_hardware"' in source
    # The one-shot align command remains in the left pose panel.
    assert "detector_auto_button.setCheckable(False)" in source
    assert "detector_auto_button.setAutoDefault(False)" in source
    assert "detector_auto_button.setDefault(False)" in source
    assert "detector_auto_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)" in source


def test_sample_placement_ui_exposes_only_planar_translation_and_vertical_axis_yaw():
    source = (GUI / "window.py").read_text(encoding="utf-8")
    assert '"specimen_placement"' in source
    for field in (
        "specimen_position_radius_mm",
        "specimen_position_azimuth_deg",
        "specimen_yaw_deg",
    ):
        assert source.count(field) >= 2
    assert "specimen_pitch_deg" not in source
    assert "specimen_roll_deg" not in source
    assert "нижняя грань остаётся в полном плоском контакте" in source.lower()
    assert "номинальной опорной точки столика" in source.lower()


def test_finite_beam_envelope_has_a_separate_domain_model_and_explicit_ui_controls():
    envelope_module = ROOT / "src" / "roc_mcs" / "diffraction_geometry" / "beam_envelope.py"
    assert envelope_module.is_file()
    domain_source = envelope_module.read_text(encoding="utf-8")
    assert "def build_beam_envelope" in domain_source
    assert "_ray_box_entry" in domain_source
    plotting = (GUI / "plotting.py").read_text(encoding="utf-8")
    assert "build_beam_envelope" in plotting
    window = (GUI / "window.py").read_text(encoding="utf-8")
    for field in (
        "beam_envelope_enabled",
        "beam_input_width_mm",
        "beam_input_height_mm",
        "beam_profile_azimuth_deg",
        "beam_meridional_half_divergence_mrad",
        "beam_sagittal_half_divergence_mrad",
        "beam_observed_detector_dx_px",
    ):
        assert field in window


def test_transverse_stage_is_a_linear_parameter_under_motor_pose_and_in_diagnostics():
    source = (GUI / "window.py").read_text(encoding="utf-8")
    assert '"Моторные углы"' in source
    assert '"carrier_transverse_offset_mm"' in source
    assert '"s⊥ · поперечный ход"' in source
    assert '"transverseSlide"' in source
    assert "поперечное направление" in source or "горизонтального направления" in source
    assert 'minimum_omega_stage_top_clearance_mm(self.geometry_model)' in source
    diagnostics = ast.unparse(
        _method(GUI / "window.py", "InstrumentKinematicsWindow", "_update_diagnostics")
    )
    assert "transverse_stage_axis_direction" in diagnostics
    assert "carrier_transverse_offset_mm" in diagnostics
    refresh = ast.unparse(
        _method(GUI / "window.py", "InstrumentKinematicsWindow", "_refresh_views")
    )
    assert "clearance_control.setMinimum" in refresh


def test_sample_autocenter_is_a_compact_action_bound_to_the_transverse_slide_field():
    source = (GUI / "window.py").read_text(encoding="utf-8")
    assert "auto_center_transverse_offset" in source
    assert 'instrumentAutoCenterSampleButton' in source
    assert 'QPushButton("Найти центр"' in source
    assert 'form.addRow("", action_host)' in source
    builder = ast.unparse(_method(GUI / "window.py", "InstrumentKinematicsWindow", "_build_parameter_sidebar"))
    assert "carrier_transverse_offset_mm" in builder
    assert "self._auto_center_sample_under_beam" in builder
    assert "setFixedSize(92, 22)" in builder


def test_autocenter_only_commits_a_successful_geometry_result_and_rolls_back_on_render_error():
    source = _module(GUI / "window.py")
    window = next(node for node in source.body if isinstance(node, ast.ClassDef)
                  and node.name == "InstrumentKinematicsWindow")
    methods = {node.name: ast.unparse(node) for node in window.body if isinstance(node, ast.FunctionDef)}
    auto_method = methods["_auto_center_sample_under_beam"]
    assert auto_method.index("if not result.success or result.offset_mm is None:") < auto_method.index(
        'control.setValue(selected)'
    )
    assert "_setting_auto_center" in auto_method
    assert "_pending_auto_center_feedback" in auto_method
    refresh = methods["_refresh_views"]
    assert "self._rendered_model" in refresh
    assert "Не применено" in refresh
    assert "прежнее значение поперечного хода восстановлено" in refresh
    apply = methods["_apply_parameter_change"]
    assert "candidate.validate()" in apply
    assert "return False" in apply


def test_loading_or_resetting_geometry_clears_stale_autocenter_feedback():
    setter = ast.unparse(
        _method(GUI / "window.py", "InstrumentKinematicsWindow", "_set_model")
    )
    assert "self._pending_auto_center_feedback = None" in setter
    assert "self._auto_center_feedback_label.clear()" in setter
    assert "self._auto_center_button.setEnabled(True)" in setter


def test_autocenter_button_stays_disabled_until_transactional_render_finishes():
    refresh = ast.unparse(
        _method(GUI / "window.py", "InstrumentKinematicsWindow", "_refresh_views")
    )
    assert "self._auto_center_button.setEnabled(True)" in refresh
    assert "self._auto_center_button.setEnabled(True)" in refresh
    auto = ast.unparse(
        _method(GUI / "window.py", "InstrumentKinematicsWindow", "_auto_center_sample_under_beam")
    )
    applied_branch = auto.split("if applied:", 1)[1].split("else:", 1)[0]
    assert "button.setEnabled(True)" not in applied_branch


def test_installed_mo_tube_parameters_are_in_the_dedicated_settings_page():
    source_model = (ROOT / "src" / "roc_mcs" / "diffraction_geometry" / "xray_tube_source.py").read_text(encoding="utf-8")
    source_physics = (ROOT / "src" / "roc_mcs" / "diffraction_geometry" / "source_model.py").read_text(encoding="utf-8")
    domain = DOMAIN.read_text(encoding="utf-8")
    window = (GUI / "window.py").read_text(encoding="utf-8")
    beam = (ROOT / "src" / "roc_mcs" / "diffraction_geometry" / "beam_envelope.py").read_text(encoding="utf-8")

    assert "OD 2275/20" in source_model
    assert "physical_focus_short_mm=0.4" in source_model
    assert "physical_focus_long_mm=12.0" in source_model
    assert 'installed_projection="line"' in source_model
    assert "tube_takeoff_angle_deg: float = 3.0" in domain
    assert "source_anode_takeoff_angle_deg: float = 6.0" in domain
    assert "source_focus_beta_deg: float = 90.0" in domain
    assert 'key="xray_tube"' in window
    assert '"source_anode_takeoff_angle_deg", "Угол выхода α к поверхности анода"' in window
    assert '"source_focus_beta_deg", "Ориентация фокуса β в плоскости анода"' in window
    assert '"monochromator_focus_azimuth_deg", "Монтажный азимут γ вокруг луча"' in window
    settings_page = window.split('key="xray_tube"', 1)[1].split('key="detector_hardware"', 1)[0]
    beta_field = settings_page.split('"source_focus_beta_deg"', 1)[1].split('SettingField(', 1)[0]
    gamma_field = settings_page.split('"monochromator_focus_azimuth_deg"', 1)[1].split('SettingField(', 1)[0]
    assert "0.0, 179.99" in beta_field
    assert "-180.0, 180.0" in gamma_field
    assert '"tube_takeoff_angle_deg", "Legacy-угол прежней огибающей (не α)"' in window
    assert "РЕНТГЕНОВСКАЯ ТРУБКА · Mo" not in window
    assert "instrumentParameter_tube_takeoff_angle_deg" not in window
    assert "_update_tube_projection_display" not in window
    assert "effective_focal_spot_dimensions_mm" not in window
    assert "projector = np.eye(3) - np.outer(f.beam_axis, f.beam_axis)" in source_physics
    assert "projected_spot" in source_physics
    settings_page = window.split('key="xray_tube"', 1)[1].split('key="detector_hardware"', 1)[0]
    assert '"monochromator_focus_short_mm"' in settings_page
    assert '"monochromator_focus_long_mm"' in settings_page
    assert '"monochromator_focus_azimuth_deg"' in settings_page
    assert "Физическое пятно" in settings_page
    assert "реальное выходное окно необходимо сверить" in settings_page
    # Tube geometry is maintained in the common domain model and diagnostics,
    # not reintroduced as a sidebar-specific editor or a fake Line/Point switch.
    assert "ProjectionModeCombo" not in window
    assert "source_anode_takeoff_angle_deg" in beam
    assert "source_focus_beta_deg" in beam
    assert "tube_takeoff_angle_deg" not in beam

def test_mo_spectrum_selector_names_oxford_table_and_xraylib_separately():
    source = (GUI / "window.py").read_text(encoding="utf-8")
    assert '"Oxford Xcalibur · табличные λ", "oxford_xcalibur"' in source
    assert '"Энергии линий Mo из xraylib", "xraylib"' in source
    assert "project_calibrated" in source  # documented legacy JSON alias
