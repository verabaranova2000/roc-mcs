from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
GUI = ROOT / "src" / "roc_mcs" / "gui" / "processing_workbench"
WORKBENCH = GUI / "workbench_widget.py"
STYLE = GUI / "stage_popup_style.py"


def test_stage_popup_style_uses_subtle_palette_surfaces_without_geometry_changes():
    workbench = WORKBENCH.read_text(encoding="utf-8")
    style = STYLE.read_text(encoding="utf-8")

    assert "from .stage_popup_style import apply_stage_popup_style" in workbench
    assert "apply_stage_popup_style(popup, compact_form=compact_form)" in workbench
    assert "apply_stage_popup_style(" in workbench[workbench.index("def _apply_theme"):]
    assert 'header_surface.setObjectName("processingStageHeader")' in workbench
    assert 'header_accent.setObjectName("processingStageHeaderAccent")' in workbench
    assert "header_accent.setFixedWidth(2)" in workbench

    # The presentation differentiates surfaces by theme palette roles, not by
    # a thicker frame, larger dialog, or hard-coded light/dark colors.
    assert "background: palette(base);" in style
    assert "background: palette(alternate-base);" in style
    assert "border: 1px solid palette(mid);" in style
    assert "border-top: 2px" not in style
    assert "setFixedWidth(popup_width)" in workbench
    assert "popup.resize(popup_width, desired_height)" in workbench
    assert "root.setContentsMargins(8, 5, 8, 6)" in workbench
    assert "root.setSpacing(4)" in workbench
    assert "background: #" not in style.lower()


def test_stage_popup_scrollbars_are_theme_consistent_and_scoped_to_stage_popup():
    style = STYLE.read_text(encoding="utf-8")

    assert "QFrame#processingStagePopup QScrollBar:vertical" in style
    assert "QFrame#processingStagePopup QScrollBar:horizontal" in style
    assert "QFrame#processingStagePopup QScrollBar::handle:hover" in style
    assert "QFrame#processingStagePopup QScrollBar::handle:pressed" in style
    assert "width: 7px;" in style
    assert "height: 7px;" in style
    assert "background: palette(mid);" in style
    assert "background: palette(placeholderText);" in style
    assert "background: palette(highlight);" in style
    assert "QFrame#processingStagePopup QScrollBar::add-page" in style


def test_hkl_info_uses_typeset_mathtext_and_keeps_calculation_out_of_gui():
    source = WORKBENCH.read_text(encoding="utf-8")
    dialog_source = (GUI / "hkl_method_help_dialog.py").read_text(encoding="utf-8")
    math_source = (GUI / "hkl_math_renderer.py").read_text(encoding="utf-8")

    assert "from .hkl_method_help_dialog import HklMethodHelpDialog" in source
    assert "help_dialog = HklMethodHelpDialog(" in source
    assert "help_dialog.exec()" in source
    assert "def _hkl_help_html" in dialog_source
    assert "QTextDocument.ResourceType.ImageResource" in dialog_source
    assert "QTextBrowser" in dialog_source
    assert "QTextBrowser QScrollBar:vertical" in dialog_source
    assert "width: 7px;" in dialog_source
    assert "ScrollBarAlwaysOff" in dialog_source
    assert "render_math_expression_png" in dialog_source
    assert "math_to_image(" in math_source
    assert '"savefig.transparent": True' in math_source

    for token in (
        r"\Delta\theta_{i,\mathrm{exp}}",
        r"\operatorname{median}",
        r"2d_{hkl}\sin\theta_B",
        r"\arcsin",
        r"\lambda_{\mathrm{K}\alpha_2}",
        r"\lambda_{\mathrm{K}\alpha_1}",
        r"\frac{180}{\pi}",
        r"\mathrm{arcsec}",
        r"d_{hkl} \geq",
        r"\varepsilon_{p,hkl}",
    ):
        assert token in math_source

    assert "не менее двух принятых назначений" in dialog_source
    assert "не вероятность, не интенсивность" in dialog_source

    # HKL implementation is deliberately untouched by this UI-only change.
    processing = ROOT / "src" / "roc_mcs" / "processing" / "kalpha_identification.py"
    assert processing.is_file()
    assert "delta_theta_abs_median_arcsec" in processing.read_text(encoding="utf-8")
