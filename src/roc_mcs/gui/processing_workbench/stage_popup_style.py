"""Единое компактное оформление всплывающих редакторов этапов workflow.

Стили используют роли QPalette, чтобы один и тот же QSS корректно работал
в светлой/тёмной теме и при переключении темы во время открытого окна.
Геометрия контролов намеренно остаётся в workbench_widget.py.
"""
from __future__ import annotations


def stage_popup_stylesheet(*, compact_form: bool) -> str:
    """Вернуть QSS редактора этапа без изменения его геометрии.

    Визуальное отделение создаётся только сменой тонов поверхностей и
    тонким маркером заголовка; толщина внешней рамки остаётся 1 px.
    Полоса прокрутки повторяет используемый в ROI Explorer стиль instrument:
    7 px, прозрачный трек, скруглённый handle и тематические состояния.
    """
    spin_min_height = 18 if compact_form else 21
    spin_max_height = 21 if compact_form else 25
    edit_min_height = 18 if compact_form else 21
    edit_max_height = 21 if compact_form else 25

    return f"""
        QFrame#processingStagePopup {{
            background: palette(base);
            color: palette(text);
            border: 1px solid palette(mid);
            border-radius: 5px;
        }}
        QWidget#processingStageHeader {{
            background: palette(alternate-base);
        }}
        QFrame#processingStageHeaderAccent {{
            background: palette(highlight);
            border: 0;
        }}
        QWidget#processingStageHeader QLabel {{
            background: transparent;
            color: palette(text);
            font-size: 9px;
        }}
        QWidget#processingStageHeader QToolButton {{
            background: transparent;
            color: palette(text);
            border: 1px solid transparent;
            border-radius: 3px;
            padding: 0;
            margin: 0;
        }}
        QFrame#processingStagePopup QLabel {{
            background: transparent;
            color: palette(text);
            font-size: 9px;
        }}
        QFrame#processingStagePopup QLabel#hklStageStatus {{
            color: palette(placeholderText);
            font-size: 9px;
            padding: 3px 2px;
        }}
        QFrame#processingStagePopup QSpinBox,
        QFrame#processingStagePopup QDoubleSpinBox {{
            font-size: 10px;
            min-height: {spin_min_height}px;
            max-height: {spin_max_height}px;
            padding: 0 3px;
            background: palette(base);
            color: palette(text);
            border: 1px solid palette(mid);
            border-radius: 3px;
        }}
        QFrame#processingStagePopup QComboBox,
        QFrame#processingStagePopup QLineEdit {{
            font-size: 9px;
            min-height: {edit_min_height}px;
            max-height: {edit_max_height}px;
            padding: 1px 3px;
            background: palette(base);
            color: palette(text);
            border: 1px solid palette(mid);
            border-radius: 3px;
        }}
        QFrame#processingStagePopup QCheckBox {{
            font-size: 9px;
            spacing: 4px;
            color: palette(text);
        }}
        QFrame#processingStagePopup QPushButton {{
            font-size: 9px;
            padding: 3px 8px;
            background: palette(button);
            color: palette(button-text);
            border: 1px solid palette(mid);
            border-radius: 3px;
        }}
        QFrame#processingStagePopup QPushButton:hover,
        QFrame#processingStagePopup QToolButton:hover {{
            background: palette(midlight);
        }}
        QToolButton#processingStageCloseButton,
        QToolButton#processingStageRunButton {{
            min-width: 22px;
            max-width: 30px;
            min-height: 22px;
            max-height: 30px;
            padding: 0;
            margin: 0;
            border: 1px solid transparent;
            border-radius: 3px;
            background: transparent;
        }}
        QToolButton#processingStageInfoButton {{
            min-width: 20px;
            max-width: 20px;
            min-height: 20px;
            max-height: 20px;
            padding: 0;
            margin: 0;
            border: 1px solid transparent;
            border-radius: 4px;
            background: transparent;
        }}
        QFrame#processingStagePopup QToolButton#processingStageInfoButton:hover,
        QFrame#processingStagePopup QToolButton#processingStageInfoButton:pressed,
        QFrame#processingStagePopup QToolButton#processingStageInfoButton:focus {{
            background: transparent;
            border-color: transparent;
            outline: 0;
        }}
        QToolButton#processingStageCloseButton:hover,
        QToolButton#processingStageRunButton:hover {{
            background: palette(midlight);
            border-color: palette(mid);
        }}
        QScrollArea#processingStageFormScroll {{
            background: palette(base);
            border: 0;
        }}
        QScrollArea#processingStageFormScroll QWidget#qt_scrollarea_viewport {{
            background: palette(base);
            border: 0;
        }}
        QFrame#processingStagePopup QScrollBar:vertical {{
            background: transparent;
            border: 0;
            width: 7px;
            margin: 3px 1px;
        }}
        QFrame#processingStagePopup QScrollBar:horizontal {{
            background: transparent;
            border: 0;
            height: 7px;
            margin: 1px 3px;
        }}
        QFrame#processingStagePopup QScrollBar::handle:vertical {{
            background: palette(mid);
            border: 0;
            border-radius: 3px;
            min-height: 30px;
            min-width: 7px;
        }}
        QFrame#processingStagePopup QScrollBar::handle:horizontal {{
            background: palette(mid);
            border: 0;
            border-radius: 3px;
            min-width: 30px;
            min-height: 7px;
        }}
        QFrame#processingStagePopup QScrollBar::handle:hover {{
            background: palette(placeholderText);
        }}
        QFrame#processingStagePopup QScrollBar::handle:pressed {{
            background: palette(highlight);
        }}
        QFrame#processingStagePopup QScrollBar::add-line:vertical,
        QFrame#processingStagePopup QScrollBar::sub-line:vertical,
        QFrame#processingStagePopup QScrollBar::add-line:horizontal,
        QFrame#processingStagePopup QScrollBar::sub-line:horizontal {{
            width: 0;
            height: 0;
            border: 0;
            background: transparent;
        }}
        QFrame#processingStagePopup QScrollBar::add-page,
        QFrame#processingStagePopup QScrollBar::sub-page {{
            background: transparent;
            border: 0;
        }}
        QWidget#compactSpatialPoolingForm QLabel {{
            font-size: 9px;
        }}
        QLabel#poolingCompactNote {{
            color: palette(placeholderText);
            font-size: 8px;
        }}
    """.strip()


def apply_stage_popup_style(popup, *, compact_form: bool) -> None:
    """Применить единый стиль к одному открытому popup."""
    popup.setStyleSheet(stage_popup_stylesheet(compact_form=compact_form))
