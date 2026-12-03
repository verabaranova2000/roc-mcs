from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image
import pytest

from roc_mcs.gui.processing_workbench.hkl_math_renderer import (
    HKL_HELP_EQUATION_NUMBERS,
    HKL_HELP_FORMULAS,
    HKL_MATH_DISPLAY_DPI,
    HKL_MATH_FONT_SIZE_PT,
    HKL_MATH_RENDER_DPI,
    render_math_expression_png,
)


@pytest.mark.parametrize("color", ("#30343b", "#e8edf5"))
@pytest.mark.parametrize(
    ("key", "expression", "accessible_description"),
    HKL_HELP_FORMULAS,
)
def test_hkl_method_formula_renders_as_nonempty_transparent_high_density_png(
    key: str, expression: str, accessible_description: str, color: str
) -> None:
    rendered = render_math_expression_png(expression, color)
    assert rendered.startswith(b"\x89PNG\r\n\x1a\n"), key
    image = Image.open(BytesIO(rendered)).convert("RGBA")
    assert image.width > 40 and image.height > 15, key
    assert image.getchannel("A").getbbox() is not None, key
    assert accessible_description

    # The source raster is 2x the logical QTextDocument dimensions. This is
    # the explicit size calibration that keeps equations aligned with 10-pt
    # help prose while retaining sharp edges on HiDPI screens.
    logical_width = round(image.width * HKL_MATH_DISPLAY_DPI / HKL_MATH_RENDER_DPI)
    assert logical_width > 20
    assert HKL_MATH_RENDER_DPI == 2 * HKL_MATH_DISPLAY_DPI


def test_hkl_equation_catalog_has_conventional_right_margin_numbers() -> None:
    expected_keys = {key for key, _expression, _description in HKL_HELP_FORMULAS}
    assert set(HKL_HELP_EQUATION_NUMBERS) == expected_keys
    assert sorted(HKL_HELP_EQUATION_NUMBERS.values()) == list(range(1, len(expected_keys) + 1))
    assert HKL_MATH_FONT_SIZE_PT == 10.0


def test_theoretical_equation_reuses_bragg_angle_definition() -> None:
    formulas = {key: expression for key, expression, _description in HKL_HELP_FORMULAS}
    theoretical = formulas["theoretical_delta"]
    assert r"\theta_B(\lambda_{\mathrm{K}\alpha_2})" in theoretical
    assert r"\theta_B(\lambda_{\mathrm{K}\alpha_1})" in theoretical
    assert r"\cdot\frac{180}{\pi}\cdot3600" in theoretical
    assert r"\arcsin" not in theoretical
    assert r"\theta_B(\lambda)" in formulas["bragg_law"]


def test_hkl_math_renderer_rejects_non_math_input() -> None:
    with pytest.raises(ValueError, match="enclosed in"):
        render_math_expression_png("delta theta", "#30343b")


def test_help_dialog_uses_display_equation_table_and_right_aligned_numbers() -> None:
    source_path = (
        Path(__file__).resolve().parents[3]
        / "src/roc_mcs/gui/processing_workbench/hkl_method_help_dialog.py"
    )
    source = source_path.read_text(encoding="utf-8")
    assert 'table class="equation"' in source
    assert 'class="equation-number"' in source
    assert 'align="right"' in source
    assert "HKL_MATH_DISPLAY_DPI / HKL_MATH_RENDER_DPI" in source
