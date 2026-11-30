from pathlib import Path
import ast

ROOT = Path(__file__).resolve().parents[3]
WORKBENCH = ROOT / "src/roc_mcs/gui/processing_workbench/workbench_widget.py"
FLOATING = ROOT / "src/roc_mcs/gui/components/floating_legend.py"
BRANCH_MANAGER = ROOT / "src/roc_mcs/gui/roi_explorer/branch_manager_widget.py"


def _method(path: Path, class_name: str, method_name: str):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    return next(node for node in cls.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method_name)


def test_bad_pixel_explanation_is_available_from_shared_quiet_info_button():
    source = WORKBENCH.read_text(encoding="utf-8")
    builder = ast.unparse(_method(WORKBENCH, "ProcessingWorkbenchWidget", "_build_detector_bad_pixel_form"))
    opener = ast.unparse(_method(WORKBENCH, "ProcessingWorkbenchWidget", "_open_stage_configuration"))
    assert "information_text" in builder and "ИСКЛЮЧАЕМЫХ ПИКСЕЛЕЙ" in builder
    assert "pixels=pixels, information_text=information_text" in builder
    assert "has_stage_info = is_hkl_stage or is_detector_bad_pixel_stage" in opener
    assert "processingStageInfoButton" in opener
    assert "info_circle_icon.svg" in opener
    assert "show_stage_help" in opener
    assert "highlight" not in source[source.find("QToolButton#processingStageInfoButton"):source.find("QToolButton#processingStageCloseButton")]


def test_bad_pixel_stage_popup_uses_compact_single_line_viewport():
    opener = ast.unparse(_method(WORKBENCH, "ProcessingWorkbenchWidget", "_open_stage_configuration"))
    assert "content_height = max(42, int(page.sizeHint().height()) + 6)" in opener
    assert "scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)" in opener
    assert "preprocess.detector_bad_pixels" in opener


def test_floating_legend_height_tracks_content_and_respects_manual_resize():
    source = FLOATING.read_text(encoding="utf-8")
    alpha_hint = ast.unparse(_method(FLOATING, "_AlphaGradientRows", "sizeHint"))
    fit = ast.unparse(_method(FLOATING, "FloatingLegendPanel", "_fit_to_content_if_automatic"))
    resize = ast.unparse(_method(FLOATING, "_ResizeGrip", "mouseMoveEvent"))
    assert "64 + len(self.rows) * 18" in alpha_hint
    assert "if self._user_resized or self._collapsed or self._content_widget is None" in fit
    assert "_user_resized = True" in resize
    assert "content_hint.height()" in fit


def test_selection_rows_do_not_reorder_when_selection_changes():
    manager = BRANCH_MANAGER.read_text(encoding="utf-8")
    on_selection = ast.unparse(_method(BRANCH_MANAGER, "BranchManagerWidget", "_on_selection_changed"))
    assert "_selected_display_order" not in manager
    assert "_selected_rank_by_branch_id" not in manager
    assert "_sort_model.sort" not in on_selection
    assert "excluded_branches_expanded" in manager
