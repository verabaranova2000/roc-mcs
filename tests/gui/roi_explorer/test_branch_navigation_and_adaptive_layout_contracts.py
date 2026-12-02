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
    assert constants["HEADER_HEIGHT"] == 21
    assert constants["ITEM_MIN_HEIGHT"] == 19
    configure = GROUPED_COMBO.read_text(encoding="utf-8")
    assert "popup_font = QFont(view.font())" in configure
    assert "view.setFont(popup_font)" in configure
    assert "view.setSpacing(0)" in configure
    assert "combo.setFont" not in configure


def test_branch_lookup_is_constant_time_and_selection_uses_qt_scroll_to():
    model_init = _source(_method(BRANCH_MANAGER, "_BranchListModel", "__init__"))
    set_rows = _source(_method(BRANCH_MANAGER, "_BranchListModel", "set_rows"))
    lookup = _source(_method(BRANCH_MANAGER, "_BranchListModel", "index_for_branch_id"))
    reveal = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "_reveal_branch"))
    select = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "select_branch"))
    toggle = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "toggle_branch_selection"))
    assert "_row_by_branch_id" in model_init
    assert "enumerate(self._rows)" in set_rows
    assert "_row_by_branch_id.get(int(branch_id))" in lookup
    assert "ClearAndSelect" in select and "SelectionFlag.Rows" in select
    assert "ScrollHint.EnsureVisible" in reveal
    assert "setFocus" not in select  # selecting from 3D must not steal 3D keyboard focus
    assert "SelectionFlag.Toggle" in toggle and "SelectionFlag.Rows" in toggle
    assert "if not was_selected" in toggle  # deselection never jumps the viewport


def test_branch_selection_never_reorders_the_size_ranked_catalogue():
    set_rows = _source(_method(BRANCH_MANAGER, "_BranchListModel", "set_rows"))
    on_selection_changed = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "_on_selection_changed"))
    toggle = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "toggle_branch_selection"))
    assert "accepted = sorted(" in set_rows and "excluded = sorted(" in set_rows
    assert "_selected_display_order" not in BRANCH_MANAGER.read_text(encoding="utf-8")
    assert "_selected_rank_by_branch_id" not in BRANCH_MANAGER.read_text(encoding="utf-8")
    assert "_original_row_by_branch_id" not in BRANCH_MANAGER.read_text(encoding="utf-8")
    assert "self.selection_changed.emit(self._selected_ids)" in on_selection_changed
    assert "_sort_model.sort" not in on_selection_changed
    assert "SelectionFlag.Toggle" in toggle
    assert "self._reveal_branch(branch_id)" in toggle


def test_excluded_disclosure_is_an_in_flow_keyboard_accessible_row():
    flags = _source(_method(BRANCH_MANAGER, "_BranchListModel", "flags"))
    view_init = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "__init__"))
    section_paint = _source(_method(BRANCH_MANAGER, "_BranchItemDelegate", "_paint_excluded_section"))
    assert "ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable" in flags
    assert "setUniformItemSizes(False)" in view_init
    assert "owner._show_excluded_branches else" in section_paint and "···" in section_paint
    assert "drawLine" in section_paint
    assert "excluded_toggle_button" not in BRANCH_MANAGER.read_text(encoding="utf-8")


def test_ctrl_double_click_is_a_distinct_toggle_route_and_preserves_legacy_signal():
    class_source = EMBEDDED_VTK.read_text(encoding="utf-8")
    double_click = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "_on_peak_double_click"))
    connections = EXPLORER.read_text(encoding="utf-8")
    assert "branch_double_clicked = QtCore.pyqtSignal(int)" in class_source
    assert "branch_ctrl_double_clicked = QtCore.pyqtSignal(int)" in class_source
    assert "GetControlKey()" in double_click
    assert "branch_ctrl_double_clicked.emit(branch_id)" in double_click
    assert "branch_double_clicked.emit(branch_id)" in double_click
    assert "branch_ctrl_double_clicked.connect" in connections
    assert "branch_manager.toggle_branch_selection" in connections


def test_vtk_selection_fast_path_does_not_rebuild_scene_when_focus_is_off():
    update = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "set_branch_display_state"))
    assert "colors_changed" in update
    assert "focus_changed" in update
    assert "self._branch_display_focus_selected and selection_changed" in update
    assert "scene_update_required" in update
    assert "if self._scene is not None and scene_update_required" in update


def test_double_click_reuses_exact_pixel_hover_hit_and_invalidates_it_on_scene_changes():
    cached = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "_cached_hover_peak_pick"))
    double_click = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "_on_peak_double_click"))
    invalidate = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "_invalidate_peak_pick_cache"))
    interaction = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "_on_vtk_interaction_finished"))
    assert "current != cached_position" in cached
    assert "time.monotonic()" in cached
    assert "_cached_hover_peak_pick(position)" in double_click
    assert "if info is None" in double_click
    assert "_last_hover_pick_info = None" in invalidate
    assert "_last_hover_pick_info = dict(info)" in _source(
        _method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "_on_peak_hover")
    )
    assert "_invalidate_peak_pick_cache" in interaction


def test_branch_selection_downstream_work_is_coalesced_after_the_list_paints():
    init = _source(_method(EXPLORER, "RockingCurveExplorerWindow", "__init__"))
    handler = _source(_method(EXPLORER, "RockingCurveExplorerWindow", "_on_branch_selection_changed"))
    flush = _source(_method(EXPLORER, "RockingCurveExplorerWindow", "_flush_pending_branch_selection_changed"))
    parameter_cache = _source(_method(EXPLORER, "RockingCurveExplorerWindow", "_branch_parameter_fields_for"))
    clear_context = _source(_method(EXPLORER, "RockingCurveExplorerWindow", "_clear_branch_context"))
    manager_selection = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "_on_selection_changed"))
    assert "_branch_selection_update_timer.setSingleShot(True)" in init
    assert "_branch_selection_update_timer.setInterval(16)" in init
    assert "self._branch_selection_update_timer.start()" in handler
    assert "_apply_branch_selection_changed(selected)" in flush
    assert "_branch_parameter_fields_cache" in parameter_cache
    assert "self._branch_parameter_fields_cache.clear()" in clear_context
    # Selection itself must not synchronously rebuild footprints/3D focus.
    assert "footprints_toggled.emit" not in manager_selection
    assert "focus_3d_toggled.emit" not in manager_selection
    assert "self.selection_changed.emit(self._selected_ids)" in manager_selection


def test_excluded_branch_visibility_invalidates_cached_hover_hit_before_scene_update():
    handler = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "set_excluded_branches_visible"))
    assert handler.index("_invalidate_peak_pick_cache()") < handler.index("set_excluded_branches_visible(visible, render=False)")


def test_branch_manager_uses_analysis_inclusion_and_size_order_without_legend_overlay():
    model = _source(_method(BRANCH_MANAGER, "_BranchListModel", "set_rows"))
    sort_key = _source(_method(BRANCH_MANAGER, "_BranchListModel", "_size_sort_key"))
    proxy = _source(_method(BRANCH_MANAGER, "_BranchSortFilterProxyModel", "filterAcceptsRow"))
    display_color = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "_branch_display_color"))
    paint_section = _source(_method(BRANCH_MANAGER, "_BranchItemDelegate", "_paint_excluded_section"))
    theme = _source(_method(BRANCH_MANAGER, "BranchManagerWidget", "apply_theme"))
    embedded = EMBEDDED_VTK.read_text(encoding="utf-8")

    assert "'analysis_included'" in model
    assert "accepted = sorted(" in model and "excluded = sorted(" in model
    assert "-count, int(row['branch_id'])" in sort_key
    assert "self.owner._show_excluded_branches" in proxy
    assert "self.owner._selected_ids" in proxy
    assert "ИСКЛЮЧЕНО ·" in paint_section
    assert "left_end" in paint_section and "right_start" in paint_section
    assert "QColor('#858B95')" in display_color
    assert "self._excluded_colors_enabled" in display_color
    assert "colors['highlight_text']" in theme
    assert "colors['highlighted_text']" not in theme
    assert 'title="BRANCH ID · ЦВЕТА"' not in embedded
    assert 'title="3D-КОРРЕЛЯЦИЯ · СООТВЕТСТВИЯ"' in embedded


def test_branch_manager_connects_excluded_group_to_3d_visibility():
    connections = EXPLORER.read_text(encoding="utf-8")
    setter = _source(_method(EMBEDDED_VTK, "EmbeddedVTKVolumeWidget", "set_excluded_branches_visible"))
    assert "excluded_branches_visibility_changed.connect" in connections
    assert "volume_widget.set_excluded_branches_visible" in connections
    assert "_invalidate_peak_pick_cache()" in setter
    assert "self._scene.set_excluded_branches_visible(visible, render=False)" in setter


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


def test_excluded_group_state_is_restored_for_same_branch_catalogue_in_downstream_previews():
    install = _source(_method(EXPLORER, "RockingCurveExplorerWindow", "_install_branch_context"))
    assert "previous_visibility_signature == visibility_signature" in install
    assert "preserve_excluded_visibility=preserve_excluded_visibility" in install
    assert "self.branch_manager.excluded_branches_expanded" in install
    assert "volume_widget.set_excluded_branches_visible" in install
