"""Regression contracts for adaptive MDI layout and 3D branch navigation."""
from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
GUI = ROOT / "src/roc_mcs/gui"
WORKSPACE = GUI / "roi_explorer/plot_workspace_widget.py"
BRANCH_MANAGER = GUI / "roi_explorer/branch_manager_widget.py"
EMBEDDED_VTK = GUI / "roi_explorer/vtk_backend/embedded_widget.py"
EXPLORER = GUI / "roi_explorer/explorer_window.py"
GROUPED_COMBO = GUI / "components/grouped_combo.py"


def _class_node(path: Path, class_name: str) -> ast.ClassDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    matches = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    assert len(matches) == 1, (path, class_name)
    return matches[0]


def _method(path: Path, class_name: str, method_name: str) -> ast.FunctionDef:
    cls = _class_node(path, class_name)
    matches = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name]
    assert len(matches) == 1, (path, class_name, method_name)
    return matches[0]


def _source(node: ast.AST) -> str:
    return ast.unparse(node)


def test_side_manager_changes_request_coalesced_mdi_layout_not_manual_resize_events():
    init = _source(_method(WORKSPACE, "_PlotMdiArea", "__init__"))
    request = _source(_method(WORKSPACE, "_PlotMdiArea", "request_workspace_layout"))
    apply_pending = _source(_method(WORKSPACE, "_PlotMdiArea", "_apply_pending_workspace_layout"))
    show_branch_manager = _source(_method(WORKSPACE, "PlotWorkspaceWidget", "set_branch_manager_visible"))
    expanded = _source(_method(WORKSPACE, "PlotWorkspaceWidget", "_on_manager_expanded"))
    assert "_workspace_layout_timer.setSingleShot(True)" in init
    assert "_workspace_layout_timer.setInterval(0)" in init
    assert "_workspace_layout_pending = True" in request
    assert "_current_maximized_key()" in apply_pending
    assert "_apply_layout(self._layout_choice)" in apply_pending
    assert "request_workspace_layout" in show_branch_manager
    assert "request_workspace_layout" in expanded
    # Ordinary MDI move/resize event filtering must keep save-only behavior.
    event_filter = _source(_method(WORKSPACE, "_PlotMdiArea", "eventFilter"))
    assert "_schedule_save" in event_filter
    assert "request_workspace_layout" not in event_filter


def test_pending_mdi_relayout_is_deferred_while_maximized_and_retried_on_restore():
    state = _source(_method(WORKSPACE, "_PlotMdiArea", "_on_window_state_changed"))
    restored = _source(_method(WORKSPACE, "_PlotMdiArea", "_notify_panel_restored"))
    apply_pending = _source(_method(WORKSPACE, "_PlotMdiArea", "_apply_pending_workspace_layout"))
    assert "WindowMaximized" in state
    assert "_workspace_layout_timer.start" in state
    assert "_workspace_layout_timer.start" in restored
    assert "return" in apply_pending and "_current_maximized_key()" in apply_pending


def test_map_popup_uses_compact_but_readable_rows_and_only_scales_popup_font():
    delegate = _class_node(GROUPED_COMBO, "GroupedComboBoxDelegate")
    constants = {
        node.targets[0].id: node.value.value
        for node in delegate.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Constant)
    }
    assert constants["HEADER_HEIGHT"] == 19
    assert constants["ITEM_MIN_HEIGHT"] == 21
    configure = GROUPED_COMBO.read_text(encoding="utf-8")
    assert "popup_font = QFont(view.font())" in configure
    assert "view.setFont(popup_font)" in configure
    assert "view.setSpacing(0)" in configure
    assert "combo.setFont" not in configure


def test_branch_lookup_is_constant_time_and_selection_uses_qt_scroll_to():
    model_init = _source(_method(BRANCH_MANAGER, "_BranchListModel", "__init__"))
    set_rows = _source(_method(BRANCH_MANAGER, "_BranchListModel", "set_rows"))
    lookup = _source(_method(BRANCH_MANAGER, "_BranchListModel", "index_for_branch_id"))
    select = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "select_branch"))
    assert "_row_by_branch_id" in model_init
    assert "enumerate(self._rows)" in set_rows
    assert "_row_by_branch_id.get(int(branch_id))" in lookup
    assert "ClearAndSelect" in select and "SelectionFlag.Rows" in select
    assert "ScrollHint.EnsureVisible" in select
    assert "setFocus" not in select  # selecting from 3D must not steal 3D keyboard focus


def test_vtk_double_click_uses_qvtk_repeat_flag_and_existing_scientific_picker():
    class_source = EMBEDDED_VTK.read_text(encoding="utf-8")
    widget_init = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "__init__"))
    observe = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "_initialize_vtk"))
    double_click = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "_on_peak_double_click"))
    release = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "release_vtk_scene"))
    assert "branch_double_clicked = QtCore.pyqtSignal(int)" in class_source
    assert "_peak_double_click_observer_id = None" in widget_init
    assert 'LeftButtonPressEvent' in observe and '_on_peak_double_click' in observe
    assert "GetRepeatCount()" in double_click and "!= 1" in double_click
    assert "pick_peak_at_display" in double_click
    assert "branch_double_clicked.emit" in double_click and "branch_id" in double_click
    assert "RemoveObserver(self._peak_double_click_observer_id)" in release
    assert "branch_double_clicked.connect(self.branch_manager.select_branch)" in EXPLORER.read_text(encoding="utf-8")
