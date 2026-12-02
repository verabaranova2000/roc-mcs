"""Static checks for the grouped scientific Map/Mask selector contract."""
from __future__ import annotations

import ast
import copy
from pathlib import Path

import numpy as np


_REPO_ROOT = Path(__file__).parents[3]
_EXPLORER_SOURCE = _REPO_ROOT / "src/roc_mcs/gui/roi_explorer/explorer_window.py"
_COMBO_SOURCE = _REPO_ROOT / "src/roc_mcs/gui/components/grouped_combo.py"
_MAP_WIDGET_SOURCE = _REPO_ROOT / "src/roc_mcs/gui/roi_explorer/map_plot_widget.py"


def _class_method(source: str, class_name: str, method_name: str) -> ast.FunctionDef:
    tree = ast.parse(source)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    assert len(classes) == 1
    methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == method_name]
    assert len(methods) == 1
    return methods[0]


def test_source_hdf5_maps_are_grouped_without_changing_internal_keys():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "_populate_map_combo")
    segment = ast.get_source_segment(source, method)
    assert "BUILTIN_MAPS" in source
    assert 'groups.append(("Проекции"' in segment
    assert 'groups.append(("Дополнительные карты"' in segment
    assert '"__theta_slice__"' in segment
    assert "self._set_combo_grouped" in segment


def test_workflow_map_catalog_uses_scientific_sections_and_short_labels():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "_analysis_map_groups")
    segment = ast.get_source_segment(source, method)
    for heading in ("Проекции", "Параметры пиков", "Параметры подгонки", "Качество и метрики", "RCI-параметры"):
        assert heading in segment
    labels_method = _class_method(source, "RockingCurveExplorerWindow", "_analysis_map_combo_label")
    labels_segment = ast.get_source_segment(source, labels_method)
    for label in ("RMSE", "Приведённый χ²", "Проминентность пика · макс.", "|Остаток| · P95"):
        assert label in labels_segment


def test_group_headings_are_non_selectable_framed_rows_and_options_keep_native_delegate():
    source = _COMBO_SOURCE.read_text(encoding="utf-8")
    assert "class GroupedComboBoxDelegate(QStyledItemDelegate)" in source
    assert "GROUP_HEADER_ROLE" in source and "GROUP_ID_ROLE" in source
    assert "CE_ItemViewItem" in source
    assert "drawLine" in source
    explorer = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(explorer, "RockingCurveExplorerWindow", "_set_combo_grouped")
    segment = ast.get_source_segment(explorer, method)
    assert "GROUP_HEADER_ROLE" in segment
    assert "GROUP_ID_ROLE" in segment
    assert "NoItemFlags" in segment


def test_both_map_and_mask_selectors_install_the_same_group_delegate():
    source = _MAP_WIDGET_SOURCE.read_text(encoding="utf-8")
    assert source.count("configure_grouped_combo(") == 2
    assert 'popup_object_name="mapLayerPopupView"' in source
    assert 'popup_object_name="maskLayerPopupView"' in source
    assert 'default_collapsed_groups=("Качество и метрики",)' in source



def test_map_and_mask_popup_sections_are_collapsible_without_changing_model_keys():
    source = _COMBO_SOURCE.read_text(encoding="utf-8")
    assert "class GroupedComboBoxDelegate(QStyledItemDelegate)" in source
    assert "def set_group_collapsed(" in source
    assert "def toggle_group(" in source
    assert "return QSize(max(0, size.width()), 0)" in source
    assert "sizeHintChanged.emit(index)" in source
    assert "class _GroupHeaderToggleFilter(QObject)" in source
    assert "MouseButtonRelease" in source
    assert "GROUP_NAME_ROLE" in source
    assert "combo._grouped_combo_delegate = delegate" in source

    map_widget = _MAP_WIDGET_SOURCE.read_text(encoding="utf-8")
    assert 'default_collapsed_groups=("Качество и метрики",)' in map_widget
    assert "configure_grouped_combo(" in map_widget


def test_mask_labels_do_not_repeat_the_selector_name():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "_analysis_mask_combo_label")
    standalone = copy.deepcopy(method)
    standalone.decorator_list = []
    module = ast.Module(body=[standalone], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {}
    exec(compile(module, str(_EXPLORER_SOURCE), "exec"), namespace)
    label = namespace["_analysis_mask_combo_label"]
    from types import SimpleNamespace
    assert label(SimpleNamespace(key="spikes.mask", label="Маска спайков")) == "Спайки"
    assert label(SimpleNamespace(key="peaks.count", label="Маска числа пиков")) == "Число пиков"
    assert label(SimpleNamespace(key="future.layer", label="Маска неизвестного слоя")) == "Неизвестного слоя"


def test_map_and_mask_popup_scrollbars_are_compact_visible_and_theme_aware():
    combo = _COMBO_SOURCE.read_text(encoding="utf-8")
    assert "ScrollBarPolicy.ScrollBarAsNeeded" in combo
    assert "ScrollBarPolicy.ScrollBarAlwaysOff" in combo
    assert "ScrollMode.ScrollPerPixel" in combo
    theme = (_REPO_ROOT / "src/roc_mcs/gui/roi_explorer/theme.py").read_text(encoding="utf-8")
    assert "QListView#mapLayerPopupView QScrollBar:vertical" in theme
    assert "QListView#maskLayerPopupView QScrollBar:vertical" in theme
    assert "width:{extent}px" in theme
    assert "min-height:{minimum}px" in theme

def test_session_restore_uses_stable_map_key_not_display_label():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "load_session")
    segment = ast.get_source_segment(source, method)
    assert "map_combo.findData(selected_map)" in segment
    assert "map_combo.setCurrentIndex(map_index)" in segment
    assert "map_combo.findText(selected_map)" not in segment


def test_grouped_combo_popup_width_is_independent_from_compact_header_width():
    source = _COMBO_SOURCE.read_text(encoding="utf-8")
    assert "def fit_grouped_combo_popup(combo: QComboBox)" in source
    assert "view.setMinimumWidth" in source
    assert "combo.width()" in source
    assert "QFontMetrics(view.font())" in source


def test_returning_to_source_view_rebuilds_hdf5_map_selector_after_workflow_menu_clear():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "restore_analysis_preview")
    segment = ast.get_source_segment(source, method)

    clear_index = segment.index("self._sync_analysis_result_menus(None)")
    pool_enabled_index = segment.index("self.map_widget.set_pool_enabled(self.repo is not None)")
    repopulate_index = segment.index("self._populate_map_combo(refresh=False)")
    refresh_index = segment.index("self.refresh_all()")

    assert clear_index < pool_enabled_index < repopulate_index < refresh_index
    assert "self._analysis_view = None" in segment[:repopulate_index]


def test_source_map_population_can_skip_intermediate_redraw_on_preview_restore():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "_populate_map_combo")
    segment = ast.get_source_segment(source, method)

    assert "def _populate_map_combo(self, *, refresh: bool = True)" in segment
    assert "if refresh:" in segment
    refresh_block = segment.split("if refresh:", 1)[1]
    assert "self.refresh_map()" in refresh_block
    assert "self.refresh_curves()" in refresh_block


def test_workflow_map_catalog_keeps_theta_slice_as_a_separate_view_operation():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    available = _class_method(source, "RockingCurveExplorerWindow", "_analysis_theta_slice_available")
    available_segment = ast.get_source_segment(source, available)
    assert "data_yxt" in available_segment
    assert 'getattr(state, "theta"' in available_segment
    assert "shape[2] != theta.size" in available_segment
    assert "valid_mask_yxt" in available_segment

    groups = _class_method(source, "RockingCurveExplorerWindow", "_analysis_map_groups")
    groups_segment = ast.get_source_segment(source, groups)
    order_assignment = next(
        node for node in ast.walk(groups)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "order" for target in node.targets)
    )
    order = ast.literal_eval(order_assignment.value)
    assert order.index("Срезы") == order.index("Проекции") + 1
    assert '"Срезы"' in groups_segment
    assert '"__theta_slice__"' in groups_segment
    assert "self._analysis_theta_slice_available(state)" in groups_segment


def test_workflow_theta_slice_selection_activates_preview_cube_and_clears_incompatible_mask():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    activate = _class_method(source, "RockingCurveExplorerWindow", "_activate_theta_slice_view")
    activate_segment = ast.get_source_segment(source, activate)
    assert "self._analysis_theta_slice_available(self._analysis_view)" in activate_segment
    assert "self.set_analysis_mask_layer(None, refresh=False)" in activate_segment
    assert "self._set_theta_axis_for_current_scan()" in activate_segment
    assert "self._sync_theta_range_context()" in activate_segment

    handler = _class_method(source, "RockingCurveExplorerWindow", "_on_map_changed")
    handler_segment = ast.get_source_segment(source, handler)
    assert 'if value == "__theta_slice__"' in handler_segment
    assert "self._activate_theta_slice_view()" in handler_segment
    assert "self.refresh_map()" in handler_segment
    assert "if self._analysis_view is not None:" in handler_segment


def test_workflow_menu_preserves_theta_slice_selection_when_other_controls_resync():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "_sync_analysis_result_menus")
    segment = ast.get_source_segment(source, method)
    assert '"__theta_slice__"' in segment
    assert "self._theta_slice_mode" in segment
    assert "selected_map_key" in segment
    assert "self._set_combo_grouped(" in segment


def test_workflow_theta_slice_uses_preview_cube_not_previous_scalar_metric_semantics():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "refresh_map")
    segment = ast.get_source_segment(source, method)
    assert "state.data_yxt[:, :, idx]" in segment
    assert "not self._theta_slice_mode" in segment
    assert "is_hkl_residual" in segment


def test_programmatic_workflow_map_change_leaves_theta_slice_mode():
    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "set_analysis_map_layer")
    segment = ast.get_source_segment(source, method)
    assert "self._deactivate_theta_slice_view()" in segment

    deactivate = _class_method(source, "RockingCurveExplorerWindow", "_deactivate_theta_slice_view")
    deactivate_segment = ast.get_source_segment(source, deactivate)
    assert "self.map_widget.set_theta_slice_mode(False)" in deactivate_segment
    assert "self._sync_volume_theta_context()" in deactivate_segment


def test_workflow_theta_slice_availability_checks_cube_axis_and_optional_validity_mask():
    from types import SimpleNamespace

    source = _EXPLORER_SOURCE.read_text(encoding="utf-8")
    method = _class_method(source, "RockingCurveExplorerWindow", "_analysis_theta_slice_available")
    standalone = copy.deepcopy(method)
    standalone.decorator_list = []
    module = ast.Module(body=[standalone], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"np": np}
    exec(compile(module, str(_EXPLORER_SOURCE), "exec"), namespace)
    available = namespace["_analysis_theta_slice_available"]

    cube = np.zeros((4, 5, 6), dtype=np.float32)
    valid = np.ones_like(cube, dtype=bool)
    assert available(SimpleNamespace(data_yxt=cube, theta=np.arange(6.0), valid_mask_yxt=valid))
    assert available(SimpleNamespace(data_yxt=cube, theta=np.arange(5.0, -1.0, -1.0), valid_mask_yxt=None))
    assert not available(SimpleNamespace(data_yxt=cube, theta=np.arange(5.0), valid_mask_yxt=None))
    assert not available(SimpleNamespace(data_yxt=cube, theta=np.array([0, 1, np.nan, 3, 4, 5]), valid_mask_yxt=None))
    assert not available(SimpleNamespace(data_yxt=cube, theta=np.array([0, 2, 1, 3, 4, 5]), valid_mask_yxt=None))
    assert not available(SimpleNamespace(data_yxt=cube, theta=np.arange(6.0), valid_mask_yxt=np.ones((4, 5), dtype=bool)))
