"""Общий стиль компактных панелей инструментов графиков."""
from pathlib import Path

ICON_DIR = Path(__file__).resolve().parents[1] / "resources" / "icons"

# Единый цвет и размер треугольного индикатора SmartDropdownButton для Map/ROC/3D.
# RGBA: полупрозрачный синий; меняется в одном месте для всех панелей.
SMART_DROPDOWN_INDICATOR_RGBA = (91, 153, 220, 170)
SMART_DROPDOWN_INDICATOR_SIZE = 6
COMPACT_PLOT_TOOLBAR_STYLE = """
    QWidget#MapToolBar QToolButton, QWidget#CurveToolBar QToolButton,
    QWidget#VolumeToolBar QToolButton, QWidget#ProcessingGraphToolBar QToolButton {
        max-height: 20px; min-height: 20px; padding: 0px; margin: 0px;
        border: 1px solid transparent; border-radius: 2px; background: transparent; font-size: 13px;
        color: palette(button-text);
    }
    QWidget#MapToolBar QToolButton:hover, QWidget#CurveToolBar QToolButton:hover,
    QWidget#VolumeToolBar QToolButton:hover, QWidget#ProcessingGraphToolBar QToolButton:hover {
        background: palette(midlight); border: 1px solid palette(mid);
    }
    QWidget#MapToolBar QToolButton:checked, QWidget#CurveToolBar QToolButton:checked,
    QWidget#VolumeToolBar QToolButton:checked, QWidget#ProcessingGraphToolBar QToolButton:checked {
        background: palette(highlight); color: palette(highlighted-text); border: 1px solid palette(highlight); font-weight: bold;
    }
    QWidget#MapToolBar QDoubleSpinBox {
        max-height: 18px; min-height: 18px; font-size: 11px; padding: 0px;
        border: 1px solid palette(mid); border-radius: 2px; background: palette(base); color: palette(text);
    }
"""
