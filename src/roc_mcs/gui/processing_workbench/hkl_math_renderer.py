"""Article-style mathematical rendering for the HKL method help.

MathText uses Matplotlib's bundled STIX math fonts.  Equations are rendered
at 2x logical display density and then sized by the Qt document in logical
pixels, producing crisp, serif mathematical typography without a system
LaTeX installation or Qt WebEngine.
"""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO

from matplotlib import rc_context
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image


# Render at high density, but display at the standard Qt/HTML logical DPI.
# This keeps the physical text size consistent with the 10 pt help prose.
HKL_MATH_RENDER_DPI = 192
HKL_MATH_DISPLAY_DPI = 96
HKL_MATH_FONT_SIZE_PT = 10.0

# Keep the equations in one presentation-only catalogue. Their semantics are
# documented in docs/20_SCIENCE_KALPHA_HKL_IDENTIFICATION_RU.md; the HKL
# calculation implementation remains the single computational source.
HKL_HELP_FORMULAS: tuple[tuple[str, str, str], ...] = (
    (
        "experimental_delta",
        r"$\Delta\theta_{i,\mathrm{exp}} = "
        r"\left|\theta_{i,2}^{\mathrm{raw}} - "
        r"\theta_{i,1}^{\mathrm{raw}}\right|$",
        "Экспериментальная разность исходных углов двух пиков",
    ),
    (
        "pair_median",
        r"$m_p = \operatorname{median}_{i}"
        r"\!\left(\Delta\theta_{i,\mathrm{exp}}\right)$",
        "Медиана экспериментальных разделений для пары ветвей",
    ),
    (
        "bragg_law",
        r"$2d_{hkl}\sin\theta_B = \lambda,\qquad"
        r"\theta_B(\lambda) = \arcsin\!\left("
        r"\frac{\lambda}{2d_{hkl}}\right)$",
        "Закон Брэгга и угол Брэгга",
    ),
    (
        "theoretical_delta",
        # Reuse theta_B defined in the preceding equation. This is exactly
        # the same nonlinear arcsin difference, but is shorter and easier to
        # read than repeating two nested arcsin fractions on one line.
        r"$\Delta\theta_{hkl,\mathrm{theory}} = "
        r"\left[\theta_B(\lambda_{\mathrm{K}\alpha_2}) - "
        r"\theta_B(\lambda_{\mathrm{K}\alpha_1})\right]"
        r"\cdot\frac{180}{\pi}\cdot3600\;\mathrm{arcsec}$",
        "Теоретическое разделение компонент Kα-дублета в угловых секундах",
    ),
    (
        "bragg_limit",
        r"$d_{hkl} \geq \frac{\lambda_{\mathrm{K}\alpha_2}}{2}$",
        "Условие допустимости рефлекса для более длинной волны Kα₂",
    ),
    (
        "ranking_error",
        r"$\varepsilon_{p,hkl} = "
        r"\left|\Delta\theta_{hkl,\mathrm{theory}} - m_p\right|$",
        "Абсолютное расхождение теории и экспериментальной медианы",
    ),
)

# Conventional equation numbers, aligned at the right edge of the text column.
HKL_HELP_EQUATION_NUMBERS: dict[str, int] = {
    "experimental_delta": 1,
    "pair_median": 2,
    "bragg_law": 3,
    "theoretical_delta": 4,
    "bragg_limit": 5,
    "ranking_error": 6,
}


@lru_cache(maxsize=64)
def render_math_expression_png(
    expression: str,
    color: str,
    *,
    font_size_pt: float = HKL_MATH_FONT_SIZE_PT,
    dpi: int = HKL_MATH_RENDER_DPI,
) -> bytes:
    """Render a display equation to a transparent, high-density PNG.

    STIX is a serif math typeface designed for technical and scientific
    publishing.  The returned pixel dimensions are intentionally larger than
    the logical dimensions used in QTextDocument; the dialog scales them by
    ``HKL_MATH_DISPLAY_DPI / HKL_MATH_RENDER_DPI`` for sharp display.

    This is a presentation-only helper. It does not evaluate or alter any
    scientific quantity.
    """
    if (
        not isinstance(expression, str)
        or not expression.startswith("$")
        or not expression.endswith("$")
    ):
        raise ValueError("MathText expression must be enclosed in '$' delimiters")
    if not isinstance(color, str) or not color.strip():
        raise ValueError("A valid foreground color is required")
    if font_size_pt <= 0 or dpi <= 0:
        raise ValueError("font_size_pt and dpi must be positive")

    buffer = BytesIO()
    font = FontProperties(family="STIXGeneral", size=float(font_size_pt))
    with rc_context(
        {
            "savefig.transparent": True,
            "mathtext.fontset": "stix",
            "mathtext.default": "it",
            "mathtext.fallback": "stix",
        }
    ):
        math_to_image(
            expression,
            buffer,
            prop=font,
            dpi=int(dpi),
            format="png",
            color=color,
        )
    rendered = buffer.getvalue()
    if not rendered.startswith(b"\x89PNG\r\n\x1a\n"):
        raise RuntimeError("Matplotlib MathText did not produce a valid PNG")
    return rendered
