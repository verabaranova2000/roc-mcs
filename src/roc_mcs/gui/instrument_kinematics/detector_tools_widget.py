from __future__ import annotations

"""Compact icon-only action toolbar for the modelled detector panel."""

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QSizePolicy, QToolButton, QWidget

from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.components.qt_window_utils import point_sized_font
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, theme_colors, resolve_theme


class DetectorToolsWidget(QWidget):
    full_calculation_requested = pyqtSignal()
    scan_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ModelledDetectorToolsWidget")
        self.setFont(point_sized_font(parent if isinstance(parent, QWidget) else self, fallback=9.0))
        self._theme = resolve_theme(parent if parent is not None else self)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(30)
        self.setStyleSheet("""
            QWidget#ModelledDetectorToolsWidget QToolButton {
                min-width:26px; max-width:26px; min-height:26px; max-height:26px;
                padding:1px; margin:0; border:1px solid transparent;
                border-radius:3px; background:transparent; color:palette(button-text);
            }
            QWidget#ModelledDetectorToolsWidget QToolButton:hover {
                background:palette(midlight); border-color:palette(mid);
            }
            QWidget#ModelledDetectorToolsWidget QToolButton:disabled {
                color:palette(mid);
            }
        """)
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 1, 2, 1)
        row.setSpacing(2)

        self.full_calculation_button = self._button(
            "run_icon.svg",
            "Пересчитать модель первичного пучка на установленной матрице детектора",
            "modelledDetectorFullCalculation",
        )
        self.full_calculation_button.clicked.connect(self.full_calculation_requested.emit)
        row.addWidget(self.full_calculation_button)

        self.scan_button = self._button(
            "scan_capture.svg",
            "Задать и выполнить серию модельных расчётов; добавить всю серию в ленту Scans",
            "modelledDetectorScan",
        )
        self.scan_button.setEnabled(False)
        self.scan_button.clicked.connect(self.scan_requested.emit)
        row.addWidget(self.scan_button)
        row.addStretch(1)
        self.apply_theme(self._theme)

    def _button(self, icon_name: str, tooltip: str, object_name: str) -> QToolButton:
        button = QToolButton(self)
        button.setObjectName(object_name)
        button.setAutoRaise(True)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setIconSize(QSize(16, 16))
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setIcon(svg_icon(ICON_DIR / icon_name, widget=button))
        return button

    def set_busy(self, busy: bool) -> None:
        self.full_calculation_button.setEnabled(not bool(busy))
        self.scan_button.setEnabled(not bool(busy) and self.scan_button.property("hasResult") is True)

    def set_result_available(self, available: bool) -> None:
        self.scan_button.setProperty("hasResult", bool(available))
        self.scan_button.setEnabled(bool(available))

    def apply_theme(self, theme: str | None = None) -> None:
        self._theme = apply_widget_palette(self, theme or self._theme)
        foreground = theme_colors(self._theme)["text"]
        self.full_calculation_button.setIcon(svg_icon(
            ICON_DIR / "run_icon.svg", color=foreground, widget=self.full_calculation_button,
        ))
        self.scan_button.setIcon(svg_icon(
            ICON_DIR / "scan_capture.svg", color=foreground, widget=self.scan_button,
        ))


__all__ = ["DetectorToolsWidget"]
