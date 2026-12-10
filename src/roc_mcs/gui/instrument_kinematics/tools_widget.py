from __future__ import annotations

"""Compact, theme-aware controls for the instrument-kinematics plot panels."""

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QMenu, QToolButton, QWidget, QWidgetAction

from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.roi_explorer.map_tools_widget import SmartDropdownButton
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.roi_explorer.theme import (
    apply_popup_theme,
    apply_widget_palette,
    resolve_theme,
    theme_colors,
)


class _DirectionalAxisButton(QToolButton):
    """ЛКМ задаёт вид вдоль +оси LAB, ПКМ — вдоль −оси LAB."""

    direction_requested = pyqtSignal(str, int)

    def __init__(self, axis: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._axis = str(axis).lower()
        self._right_press_armed = False
        self.clicked.connect(
            lambda _checked=False: self.direction_requested.emit(self._axis, 1)
        )

    def mousePressEvent(self, event):  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.RightButton:
            self._right_press_armed = True
            self.setDown(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.RightButton and self._right_press_armed:
            self._right_press_armed = False
            released_inside = self.rect().contains(event.position().toPoint())
            self.setDown(False)
            if released_inside:
                self.direction_requested.emit(self._axis, -1)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def focusOutEvent(self, event):  # noqa: N802 - Qt override
        self._right_press_armed = False
        self.setDown(False)
        super().focusOutEvent(event)


class InstrumentPlotToolsWidget(QWidget):
    """One reset control per plot and the shared four-command 3D orientation menu."""

    reset_view_requested = pyqtSignal()
    camera_axis_direction_requested = pyqtSignal(str, int)
    perspective_view_requested = pyqtSignal()

    def __init__(self, *, include_orientation: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("InstrumentPlotToolsWidget")
        self._theme = resolve_theme(parent if parent is not None else self)
        self._include_orientation = bool(include_orientation)
        self._pending_camera_preset = None
        self._camera_preset_timer = QTimer(self)
        self._camera_preset_timer.setSingleShot(True)
        self._camera_preset_timer.timeout.connect(self._flush_camera_preset_request)

        self.setFixedHeight(32)
        self.setStyleSheet("""
            QWidget#InstrumentPlotToolsWidget QToolButton[toolbarControl="true"],
            QWidget#InstrumentOrientationCommandStrip QToolButton {
                min-width:27px; max-width:27px; min-height:27px; max-height:27px;
                padding:1px; margin:0; border:1px solid transparent;
                border-radius:3px; background:transparent; color:palette(button-text);
            }
            QWidget#InstrumentPlotToolsWidget QToolButton[toolbarControl="true"]:hover,
            QWidget#InstrumentOrientationCommandStrip QToolButton:hover {
                background:palette(midlight); border-color:palette(mid);
            }
            QWidget#InstrumentPlotToolsWidget QToolButton[toolbarControl="true"]:checked,
            QWidget#InstrumentOrientationCommandStrip QToolButton:checked {
                background:palette(highlight); border-color:palette(highlight);
                color:palette(highlighted-text);
            }
            QWidget#InstrumentPlotToolsWidget QToolButton::menu-indicator { image:none; }
            QMenu { padding:2px; }
        """)

        row = QHBoxLayout(self)
        row.setContentsMargins(5, 2, 5, 2)
        row.setSpacing(3)

        self.reset_view_button = self._button(
            "zoom_out_map.svg",
            "Сбросить вид: восстановить исходный масштаб и положение",
        )
        self.reset_view_button.clicked.connect(self.reset_view_requested.emit)
        row.addWidget(self.reset_view_button)

        self.orientation_button = None
        self.orientation_menu = None
        self.orientation_panel = None
        self.perspective_button = None
        self.camera_axis_buttons: dict[str, _DirectionalAxisButton] = {}
        if self._include_orientation:
            self._build_orientation_menu(row)

        row.addStretch(1)
        self.apply_theme(self._theme)

    @staticmethod
    def _icon_size() -> int:
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance()
        try:
            return max(12, min(20, int(app.property("rocMcsIconSize"))))
        except (TypeError, ValueError, OverflowError):
            return 16

    def _button(self, icon_name: str, tooltip: str) -> QToolButton:
        button = QToolButton(self)
        button.setAutoRaise(True)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setIconSize(QSize(self._icon_size(), self._icon_size()))
        button.setIcon(svg_icon(ICON_DIR / icon_name, widget=button))
        button.setProperty("toolbarControl", True)
        button.setFixedSize(27, 27)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        return button

    def _build_orientation_menu(self, row: QHBoxLayout) -> None:
        self.orientation_button = SmartDropdownButton(self)
        self.orientation_button.setObjectName("instrumentStandardViewsButton")
        self.orientation_button.setAutoRaise(True)
        self.orientation_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.orientation_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.orientation_button.setToolTip("Стандартные ракурсы 3D-сцены · LAB X/Y/Z")
        self.orientation_button.setAccessibleName("Стандартные ракурсы 3D-сцены")
        self.orientation_button.setIconSize(QSize(self._icon_size(), self._icon_size()))
        self.orientation_button.setProperty("toolbarControl", True)
        self.orientation_button.setFixedSize(27, 27)
        self.orientation_menu = QMenu(self.orientation_button)
        self.orientation_menu.setObjectName("InstrumentStandardViewsMenu")
        self.orientation_menu.setToolTipsVisible(True)

        self.orientation_panel = QWidget(self.orientation_menu)
        self.orientation_panel.setObjectName("InstrumentOrientationCommandStrip")
        panel_row = QHBoxLayout(self.orientation_panel)
        panel_row.setContentsMargins(1, 1, 1, 1)
        panel_row.setSpacing(1)

        # Exactly four commands, matching ROI Explorer's orientation flyout:
        # standard isometric + the three positive LAB axes. Right-click on an
        # axis command selects its negative direction.
        self.perspective_button = self._popup_button(
            self.orientation_panel,
            "vtk_camera_perspective.svg",
            "Стандартный перспективный изометрический ракурс",
        )
        self.perspective_button.clicked.connect(self._queue_perspective)
        panel_row.addWidget(self.perspective_button)

        for axis in ("x", "y", "z"):
            button = _DirectionalAxisButton(axis, self.orientation_panel)
            self._style_popup_button(
                button,
                f"vtk_camera_axis_{axis}.svg",
                f"Вид вдоль оси {axis.upper()} · ЛКМ: +{axis.upper()}, ПКМ: −{axis.upper()}",
            )
            button.direction_requested.connect(self._queue_axis)
            self.camera_axis_buttons[axis] = button
            panel_row.addWidget(button)

        action = QWidgetAction(self.orientation_menu)
        action.setDefaultWidget(self.orientation_panel)
        self.orientation_menu.addAction(action)
        self.orientation_button.setMenu(self.orientation_menu)
        row.addWidget(self.orientation_button)

    def _popup_button(self, parent: QWidget, icon_name: str, tooltip: str) -> QToolButton:
        button = QToolButton(parent)
        self._style_popup_button(button, icon_name, tooltip)
        return button

    def _style_popup_button(self, button: QToolButton, icon_name: str, tooltip: str) -> None:
        button.setAutoRaise(True)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setFixedSize(27, 27)
        size = max(10, self._icon_size() - 2)
        button.setIconSize(QSize(size, size))
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setIcon(svg_icon(ICON_DIR / icon_name, widget=button))

    def _queue_axis(self, axis: str, polarity: int) -> None:
        self._pending_camera_preset = ("axis", str(axis).lower(), int(polarity))
        self._camera_preset_timer.start(0)

    def _queue_perspective(self) -> None:
        self._pending_camera_preset = ("perspective",)
        self._camera_preset_timer.start(0)

    def _flush_camera_preset_request(self) -> None:
        request, self._pending_camera_preset = self._pending_camera_preset, None
        if not request:
            return
        if request[0] == "axis":
            self.camera_axis_direction_requested.emit(request[1], request[2])
        else:
            self.perspective_view_requested.emit()

    def apply_theme(self, theme: str | None = None) -> None:
        self._theme = apply_widget_palette(self, theme or self._theme)
        foreground = theme_colors(self._theme)["text"]
        self.reset_view_button.setIcon(
            svg_icon(ICON_DIR / "zoom_out_map.svg", color=foreground, widget=self.reset_view_button)
        )
        if self._include_orientation:
            assert self.orientation_button is not None
            assert self.orientation_menu is not None
            assert self.orientation_panel is not None
            assert self.perspective_button is not None
            self.orientation_button.setIcon(
                svg_icon(
                    ICON_DIR / "vtk_camera_perspective.svg",
                    color=foreground,
                    widget=self.orientation_button,
                )
            )
            self.perspective_button.setIcon(
                svg_icon(
                    ICON_DIR / "vtk_camera_perspective.svg",
                    color=foreground,
                    widget=self.perspective_button,
                )
            )
            for axis, button in self.camera_axis_buttons.items():
                button.setIcon(
                    svg_icon(
                        ICON_DIR / f"vtk_camera_axis_{axis}.svg",
                        color=foreground,
                        widget=button,
                    )
                )
            apply_popup_theme(self.orientation_menu, self._theme)
            apply_widget_palette(self.orientation_panel, self._theme)
