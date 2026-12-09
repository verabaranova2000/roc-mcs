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


def test_workspace_has_four_independent_mdi_panels_and_scoped_persistence():
    source = (GUI / "workspace.py").read_text(encoding="utf-8")
    assert 'PANEL_ORDER = ("a", "b", "c", "d")' in source
    assert 'settings_scope: str = "instrument_kinematics"' in source
    assert "class InstrumentMdiArea(QMdiArea)" in source
    assert "class InstrumentWorkspaceWidget(QWidget)" in source
    assert "NavigationToolbar2QT" in source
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


def test_geometry_refresh_rebinds_toolbar_home_to_new_auto_view_then_saved_zoom():
    method = ast.unparse(_method(GUI / "workspace.py", "InstrumentWorkspaceWidget", "update_geometry"))
    assert method.index("panel.navigation_toolbar.update()") < method.index("panel.navigation_toolbar.push_current()")
    assert "apply_panel_view_limits" in method
    assert "if saved_view_limits is not None" in method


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
    launcher = (ROOT / "launch_instrument_kinematics.bat").read_text(encoding="ascii")
    assert "exited with code %RC%" in launcher
    assert "Required packages: numpy, matplotlib, PyQt6." not in launcher
