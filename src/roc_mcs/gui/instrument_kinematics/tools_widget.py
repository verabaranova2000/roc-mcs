from __future__ import annotations

"""Dense, DPI-aware navigation controls for instrument plot panels."""

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup, QFrame, QHBoxLayout, QLabel, QSizePolicy, QToolButton, QWidget,
)

from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors


class _DirectionalAxisButton(QToolButton):
    """Left click: view from +axis; right click: view from −axis."""

    direction_requested = pyqtSignal(str, int)

    def __init__(self, axis: str, parent: QWidget | None = None):
        super().__init__(parent)
        self._axis = str(axis).lower()
        self._right_press_armed = False
        self.clicked.connect(lambda _checked=False: self.direction_requested.emit(self._axis, 1))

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
    """Compact toolbar with direct camera commands and explicit mouse guidance."""

    reset_view_requested = pyqtSignal()
    camera_axis_direction_requested = pyqtSignal(str, int)
    perspective_view_requested = pyqtSignal()
    projection_requested = pyqtSignal(bool)

    _BUTTON_SIZE = 32
    _TOOLBAR_HEIGHT = 40

    def __init__(self, *, include_orientation: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("InstrumentPlotToolsWidget")
        self._theme = resolve_theme(parent if parent is not None else self)
        self._include_orientation = bool(include_orientation)
        self._scene_available = True
        self._buttons: dict[str, QToolButton] = {}
        self._axis_button_group = QButtonGroup(self)
        self._axis_button_group.setExclusive(False)
        self._projection_button_group = QButtonGroup(self)
        self._projection_button_group.setExclusive(True)

        self.setFixedHeight(self._TOOLBAR_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("""
            QWidget#InstrumentPlotToolsWidget QToolButton {
                min-width:32px; max-width:32px; min-height:32px; max-height:32px;
                padding:1px; margin:0; border:1px solid transparent;
                border-radius:4px; background:transparent; color:palette(button-text);
            }
            QWidget#InstrumentPlotToolsWidget QToolButton:hover {
                background:palette(midlight); border-color:palette(mid);
            }
            QWidget#InstrumentPlotToolsWidget QToolButton:checked {
                background:palette(button); border-color:palette(highlight);
            }
            QWidget#InstrumentPlotToolsWidget QLabel {
                color:palette(mid); font-size:9px; padding-left:3px;
            }
        """)

        row = QHBoxLayout(self)
        # This single horizontal layout is the canonical toolbar geometry.
        # See docs/INSTRUMENT_KINEMATICS_VTK_AND_LAYOUT.md before changing it.
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(3)

        self.reset_view_button = self._button(
            "zoom_out_map.svg", "Сбросить масштаб и положение вида",
            name="instrumentResetView",
        )
        self.reset_view_button.clicked.connect(self.reset_view_requested.emit)
        row.addWidget(self.reset_view_button)

        self._add_separator(row)
        self.orientation_button = None
        self.orientation_menu = None  # Kept as a compatibility attribute for callers.
        self.orientation_panel = None
        self.perspective_button = None
        self.camera_axis_buttons: dict[str, _DirectionalAxisButton] = {}
        self.projection_buttons: dict[str, QToolButton] = {}
        if self._include_orientation:
            self._build_orientation_controls(row)
        else:
            hint = QLabel("Колесо: масштаб  ·  средняя кнопка: панорамирование", self)
            hint.setObjectName("instrumentNavigationHint")
            hint.setToolTip("Масштабирование привязано к положению курсора; панорамирование — перетаскиванием средней кнопкой мыши.")
            row.addWidget(hint)
        row.addStretch(1)
        self.apply_theme(self._theme)

    @staticmethod
    def _icon_size() -> int:
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance()
        try:
            configured = int(app.property("rocMcsIconSize"))
        except (TypeError, ValueError, OverflowError):
            configured = 18
        return max(14, min(22, configured + 3))

    def _button(self, icon_name: str, tooltip: str, *, name: str | None = None) -> QToolButton:
        button = QToolButton(self)
        button.setAutoRaise(False)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setIconSize(QSize(self._icon_size(), self._icon_size()))
        button.setIcon(svg_icon(ICON_DIR / icon_name, widget=button))
        button.setFixedSize(self._BUTTON_SIZE, self._BUTTON_SIZE)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if name:
            button.setObjectName(name)
        self._buttons[name or tooltip] = button
        return button

    def _add_separator(self, row: QHBoxLayout) -> None:
        separator = QFrame(self)
        separator.setFrameShape(QFrame.Shape.VLine)
        separator.setFrameShadow(QFrame.Shadow.Plain)
        separator.setFixedSize(1, 18)
        separator.setObjectName("instrumentToolsSeparator")
        row.addWidget(separator)

    def _build_orientation_controls(self, row: QHBoxLayout) -> None:
        self.perspective_button = self._button(
            "vtk_axes_triad.svg", "Изометрический ракурс · восстановить исходное направление камеры",
            name="instrumentCameraIsometric",
        )
        self.perspective_button.clicked.connect(self.perspective_view_requested.emit)
        row.addWidget(self.perspective_button)

        for axis in ("x", "y", "z"):
            button = _DirectionalAxisButton(axis, self)
            self._style_axis_button(
                button, axis,
                f"Вид вдоль LAB {axis.upper()} · ЛКМ: +{axis.upper()}, ПКМ: −{axis.upper()}",
            )
            button.direction_requested.connect(self.camera_axis_direction_requested.emit)
            self.camera_axis_buttons[axis] = button
            self._axis_button_group.addButton(button)
            row.addWidget(button)

        self._add_separator(row)
        for key, icon, tooltip, perspective in (
            ("perspective", "vtk_camera_perspective.svg", "Перспективная проекция", True),
            ("orthographic", "vtk_camera_orthographic.svg", "Ортогональная проекция · без перспективного сокращения", False),
        ):
            button = self._button(icon, tooltip, name=f"instrumentProjection_{key}")
            button.setCheckable(True)
            button.clicked.connect(
                lambda checked=False, value=perspective: self.projection_requested.emit(value)
                if checked else None
            )
            self.projection_buttons[key] = button
            self._projection_button_group.addButton(button)
            row.addWidget(button)
        self.projection_buttons["perspective"].setChecked(True)

    def _style_axis_button(self, button: QToolButton, axis: str, tooltip: str) -> None:
        button.setAutoRaise(False)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setFixedSize(self._BUTTON_SIZE, self._BUTTON_SIZE)
        button.setIconSize(QSize(self._icon_size(), self._icon_size()))
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setIcon(svg_icon(ICON_DIR / f"vtk_camera_axis_{axis}.svg", widget=button))
        button.setObjectName(f"instrumentCameraAxis_{axis}")

    def set_scene_available(self, available: bool) -> None:
        self._scene_available = bool(available)
        if self._include_orientation:
            self.reset_view_button.setEnabled(self._scene_available)
        controls = [*self.camera_axis_buttons.values(), *self.projection_buttons.values()]
        if self.perspective_button is not None:
            controls.append(self.perspective_button)
        for button in controls:
            button.setEnabled(self._scene_available)
        if not self._scene_available:
            self.setToolTip("VTK недоступен: установите vtk в используемое Python-окружение.")
        else:
            self.setToolTip("")

    def set_projection_state(self, *, perspective: bool) -> None:
        key = "perspective" if perspective else "orthographic"
        button = self.projection_buttons.get(key)
        if button is not None:
            button.setChecked(True)

    def apply_theme(self, theme: str | None = None) -> None:
        self._theme = apply_widget_palette(self, theme or self._theme)
        foreground = theme_colors(self._theme)["text"]
        self.reset_view_button.setIcon(
            svg_icon(ICON_DIR / "zoom_out_map.svg", color=foreground, widget=self.reset_view_button)
        )
        if self._include_orientation:
            assert self.perspective_button is not None
            self.perspective_button.setIcon(
                svg_icon(ICON_DIR / "vtk_axes_triad.svg", color=foreground, widget=self.perspective_button)
            )
            for axis, button in self.camera_axis_buttons.items():
                button.setIcon(svg_icon(
                    ICON_DIR / f"vtk_camera_axis_{axis}.svg", color=foreground, widget=button,
                ))
            for key, button in self.projection_buttons.items():
                button.setIcon(svg_icon(
                    ICON_DIR / f"vtk_camera_{key}.svg", color=foreground, widget=button,
                ))
