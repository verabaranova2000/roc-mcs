"""Static checks for the grouped scientific Map/Mask selector contract."""
from __future__ import annotations

import ast
from pathlib import Path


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
    assert source.count("configure_grouped_combo(self.map_combo)") == 1
    assert source.count("configure_grouped_combo(self.mask_combo)") == 1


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
