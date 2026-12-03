"""Compact Qt help dialog for the theoretical Kα-doublet HKL method."""
from __future__ import annotations

from html import escape as html_escape

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QImage, QPalette, QTextDocument
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
)

from roc_mcs.gui.roi_explorer.theme import apply_popup_theme, apply_widget_palette

from .hkl_math_renderer import (
    HKL_HELP_EQUATION_NUMBERS,
    HKL_HELP_FORMULAS,
    HKL_MATH_DISPLAY_DPI,
    HKL_MATH_RENDER_DPI,
    render_math_expression_png,
)


_FORMULA_RESOURCE_BASE = "hklmath:/formula/"


def _additional_information_html(text: str) -> str:
    """Escape user-facing diagnostic prose while retaining paragraph breaks."""
    normalized = str(text or "").strip()
    if not normalized:
        return ""
    paragraphs = [part.strip() for part in normalized.split("\n\n") if part.strip()]
    rendered = []
    for paragraph in paragraphs:
        escaped = html_escape(paragraph).replace("\n", "<br>")
        rendered.append(f'<p class="additional">{escaped}</p>')
    return (
        '<hr><p class="section"><b>Дополнительная информация</b></p>'
        + "".join(rendered)
    )


def _formula_image_html(key: str, alt: str, width: int) -> str:
    """Build a journal-like display equation with a right-aligned number."""
    url = f"{_FORMULA_RESOURCE_BASE}{key}.png"
    safe_alt = html_escape(alt, quote=True)
    number = HKL_HELP_EQUATION_NUMBERS[key]
    return (
        '<table class="equation" width="100%" border="0" '
        'cellpadding="0" cellspacing="0">'
        '<tr>'
        '<td class="equation-gutter" width="34">&nbsp;</td>'
        '<td class="equation-body" align="center" valign="middle">'
        f'<img src="{url}" width="{max(1, int(width))}" alt="{safe_alt}">'
        '</td>'
        f'<td class="equation-number" width="34" align="right" valign="middle">({number})</td>'
        '</tr></table>'
    )


def _hkl_help_html(
    *,
    formula_widths: dict[str, int],
    additional_information: str,
    text_color: str,
) -> str:
    """Compose method prose around separately rendered mathematical images."""
    formulas = {
        key: _formula_image_html(key, alt, formula_widths[key])
        for key, _expression, alt in HKL_HELP_FORMULAS
    }
    details = _additional_information_html(additional_information)
    color = html_escape(text_color, quote=True)
    return f"""
        <html>
        <head>
          <meta charset="utf-8">
          <style>
            body {{ color: {color}; font-family: "Segoe UI", sans-serif; font-size: 10pt; }}
            p {{ margin: 3px 0 7px 0; }}
            p.section {{ margin-top: 10px; margin-bottom: 4px; }}
            table.equation {{
              width: 100%; border: 0; border-collapse: collapse;
              margin-top: 5px; margin-bottom: 8px;
            }}
            table.equation td {{ border: 0; padding: 0; }}
            td.equation-number {{
              color: {color}; font-family: "STIXGeneral", "Times New Roman", serif;
              font-size: 9pt; white-space: nowrap;
            }}
            p.additional {{ margin: 3px 0 7px 0; }}
            hr {{ border: 0; border-top: 1px solid {color}; opacity: 0.25; }}
          </style>
        </head>
        <body>
          <p><b>Дано.</b> Исходные θ двух пиков для каждого принятого назначения
          (пара связана по точным <tt>peak_id</tt>), модель кристалла/ячейки и
          длины волн Kα₁, Kα₂.</p>
          <p><b>Найти.</b> Допустимые (hkl), для которых теоретическое разделение
          Kα-дублета ближе всего к экспериментальному.</p>
          <hr>
          <p class="section"><b>1. Экспериментальное разделение</b><br>
          Используются исходные θ в угловых секундах, не остатки после совмещения ветвей:</p>
          {formulas['experimental_delta']}
          {formulas['pair_median']}
          <p>Для ранжирования требуется не менее двух принятых назначений для пары ветвей.</p>
          <hr>
          <p class="section"><b>2. Теоретическое разделение по Брэггу</b><br>
          Для межплоскостного расстояния d<sub>hkl</sub>:</p>
          {formulas['bragg_law']}
          <p>Точное нелинейное разделение через определённый выше угол Брэгга:</p>
          {formulas['theoretical_delta']}
          <p>Поскольку λ<sub>Kα₂</sub> &gt; λ<sub>Kα₁</sub>, допустимость обеих компонент
          проверяется по более строгому условию:</p>
          {formulas['bragg_limit']}
          <hr>
          <p class="section"><b>3. Ранжирование кандидатов</b><br>
          Абсолютное расхождение теории с экспериментальной медианой:</p>
          {formulas['ranking_error']}
          <p>Кандидаты сортируются по возрастанию ε. Первое место означает наименьшее
          геометрическое расхождение — это <b>не вероятность, не интенсивность и не
          самостоятельное доказательство индексации</b>.</p>
          {details}
        </body>
        </html>
    """.strip()


class HklMethodHelpDialog(QDialog):
    """Theme-aware HKL help with crisp, typeset display equations."""

    def __init__(
        self,
        parent,
        *,
        additional_information: str = "",
        theme: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Справка · теоретическая идентификация HKL")
        self.setModal(True)
        self.setMinimumSize(620, 380)
        self.resize(720, 590)

        apply_popup_theme(self, theme)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        intro = QLabel(
            "Метод сопоставляет экспериментальное разделение пиков "
            "с теоретическим разделением линий Kα₁/Kα₂.",
            self,
        )
        intro.setWordWrap(True)
        intro.setTextFormat(Qt.TextFormat.PlainText)
        intro.setStyleSheet("font-weight: 500; background: transparent;")
        root.addWidget(intro)

        self.browser = QTextBrowser(self)
        self.browser.setObjectName("hklMethodHelpBrowser")
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.browser.setReadOnly(True)
        self.browser.setFrameShape(QFrame.Shape.NoFrame)
        self.browser.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.browser.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.browser.setStyleSheet(
            "QTextBrowser { background: palette(base); color: palette(text); "
            "border: 0; selection-background-color: palette(highlight); "
            "selection-color: palette(highlighted-text); }"
            "QTextBrowser QScrollBar:vertical { background: transparent; border: 0; "
            "width: 7px; margin: 3px 1px; }"
            "QTextBrowser QScrollBar::handle:vertical { background: palette(mid); "
            "border: 0; border-radius: 3px; min-height: 30px; }"
            "QTextBrowser QScrollBar::handle:vertical:hover { "
            "background: palette(placeholderText); }"
            "QTextBrowser QScrollBar::handle:vertical:pressed { "
            "background: palette(highlight); }"
            "QTextBrowser QScrollBar::add-line:vertical, "
            "QTextBrowser QScrollBar::sub-line:vertical { height: 0; border: 0; }"
            "QTextBrowser QScrollBar::add-page:vertical, "
            "QTextBrowser QScrollBar::sub-page:vertical { background: transparent; }"
        )
        self.browser.document().setDocumentMargin(7)
        root.addWidget(self.browser, 1)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close_button = QPushButton("Закрыть", self)
        close_button.setDefault(True)
        close_button.setAutoDefault(False)
        close_button.setMinimumWidth(88)
        close_button.clicked.connect(self.accept)
        footer.addWidget(close_button)
        root.addLayout(footer)
        # Re-apply after child creation so every native control receives the
        # same active palette, including when a popup is opened independently.
        apply_widget_palette(self, theme)
        text_color = self.palette().color(QPalette.ColorRole.Text).name()
        self._install_formula_resources(text_color)
        html = _hkl_help_html(
            formula_widths=self._formula_widths,
            additional_information=additional_information,
            text_color=text_color,
        )
        self.browser.setHtml(html)

    def _install_formula_resources(self, text_color: str) -> None:
        document = self.browser.document()
        self._formula_widths: dict[str, int] = {}
        # MathText renders at 192 dpi for crisp edges. QTextDocument lays the
        # image out at its 96-dpi logical width, so 10-pt math remains aligned
        # with the 10-pt explanatory text instead of appearing oversized.
        max_display_width = 540
        for key, expression, _alt in HKL_HELP_FORMULAS:
            png = render_math_expression_png(expression, text_color)
            image = QImage.fromData(png, "PNG")
            if image.isNull():
                raise RuntimeError(f"Не удалось загрузить формулу HKL: {key}")
            resource_url = QUrl(f"{_FORMULA_RESOURCE_BASE}{key}.png")
            document.addResource(
                QTextDocument.ResourceType.ImageResource,
                resource_url,
                image.copy(),
            )
            logical_width = round(
                image.width() * HKL_MATH_DISPLAY_DPI / HKL_MATH_RENDER_DPI
            )
            self._formula_widths[key] = min(max(1, logical_width), max_display_width)
