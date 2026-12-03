"""Компактная VTK-панель геометрии, оформленная как ROI Explorer."""
from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QButtonGroup, QHBoxLayout, QMenu, QToolButton, QWidget, QWidgetAction

from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.roi_explorer.map_tools_widget import SmartDropdownButton
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.roi_explorer.theme import apply_popup_theme, apply_widget_palette, resolve_theme, theme_colors


class _DirectionalAxisButton(QToolButton):
    """ЛКМ задаёт вид вдоль +оси, ПКМ — вдоль −оси."""
    direction_requested = pyqtSignal(str, int)

    def __init__(self, axis, parent=None):
        super().__init__(parent)
        self._axis = str(axis).lower()
        self._right_press_armed = False
        self.clicked.connect(lambda _checked=False: self.direction_requested.emit(self._axis, 1))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self._right_press_armed = True
            self.setDown(True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton and self._right_press_armed:
            self._right_press_armed = False
            released_inside = self.rect().contains(event.position().toPoint())
            self.setDown(False)
            if released_inside:
                self.direction_requested.emit(self._axis, -1)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def focusOutEvent(self, event):
        self._right_press_armed = False
        self.setDown(False)
        super().focusOutEvent(event)


class CrystalGeometryToolsWidget(QWidget):
    reset_view_requested = pyqtSignal()
    camera_axis_direction_requested = pyqtSignal(str, int)
    perspective_view_requested = pyqtSignal()
    orthographic_view_requested = pyqtSignal()
    lab_axes_toggled = pyqtSignal(bool)
    crystal_axes_toggled = pyqtSignal(bool)
    planes_extended_toggled = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CrystalGeometryToolsWidget")
        self._theme = resolve_theme(parent if parent is not None else self)
        self._pending_camera_preset = None
        self._camera_preset_timer = QTimer(self)
        self._camera_preset_timer.setSingleShot(True)
        self._camera_preset_timer.timeout.connect(self._flush_camera_preset_request)
        self.setFixedHeight(32)
        self.setStyleSheet("""
            QWidget#CrystalGeometryToolsWidget QToolButton[toolbarControl="true"] {
                min-width:27px; max-width:27px; min-height:27px; max-height:27px;
                padding:1px; margin:0; border:1px solid transparent; border-radius:3px;
                background:transparent; color:palette(button-text);
            }
            QWidget#CrystalGeometryToolsWidget QToolButton[toolbarControl="true"]:hover {
                background:palette(midlight); border-color:palette(mid);
            }
            QWidget#CrystalGeometryToolsWidget QToolButton[toolbarControl="true"]:checked {
                background:palette(highlight); border-color:palette(highlight);
                color:palette(highlighted-text);
            }
            QWidget#CrystalGeometryToolsWidget QToolButton::menu-indicator { image:none; }
            QWidget#CrystalGeometryToolsWidget QMenu::indicator {
                background:palette(base); border:1px solid palette(mid);
            }
            QWidget#CrystalGeometryToolsWidget QMenu::indicator:checked { background:palette(highlight); }
            QMenu { padding:2px; }
            QWidget#VTKCameraCommandStrip QToolButton,
            QWidget#VTKOrientationCommandStrip QToolButton,
            QWidget#VTKOverlayIconRow QToolButton {
                min-width:27px; max-width:27px; min-height:27px; max-height:27px;
                padding:1px; margin:0; border:1px solid transparent;
                border-radius:3px; background:transparent; color:palette(button-text);
            }
            QWidget#VTKCameraCommandStrip QToolButton:hover,
            QWidget#VTKOrientationCommandStrip QToolButton:hover,
            QWidget#VTKOverlayIconRow QToolButton:hover {
                background:palette(midlight); border-color:palette(mid);
            }
            QWidget#VTKCameraCommandStrip QToolButton:checked,
            QWidget#VTKOrientationCommandStrip QToolButton:checked,
            QWidget#VTKOverlayIconRow QToolButton:checked {
                background:palette(highlight); color:palette(highlighted-text);
                border-color:palette(highlight);
            }
        """)
        row = QHBoxLayout(self)
        row.setContentsMargins(5, 2, 5, 2)
        row.setSpacing(3)

        self.fit_button = self._button("zoom_out_map.svg", "Вписать образец и все объекты сцены, сохранив направление камеры")
        self.fit_button.clicked.connect(self.reset_view_requested.emit)
        row.addWidget(self.fit_button)

        self.orientation_button = self._dropdown("vtkOrientationMenuButton", "Стандартные ракурсы 3D-сцены")
        self.orientation_menu = QMenu(self.orientation_button)
        self.orientation_menu.setObjectName("CrystalGeometryOrientationMenu")
        self.orientation_menu.setToolTipsVisible(True)
        self._orientation_panel = QWidget(self.orientation_menu)
        self._orientation_panel.setObjectName("VTKOrientationCommandStrip")
        orientation_row = QHBoxLayout(self._orientation_panel)
        orientation_row.setContentsMargins(1, 1, 1, 1)
        orientation_row.setSpacing(1)
        self._projection_group = QButtonGroup(self)
        self._projection_group.setExclusive(True)
        self.perspective_button = self._popup_button(
            self._orientation_panel, "vtk_camera_perspective.svg",
            "Перспективная проекция · стандартный изометрический ракурс", checkable=True,
        )
        self.perspective_button.setChecked(True)
        self._projection_group.addButton(self.perspective_button)
        self.perspective_button.clicked.connect(self._queue_perspective)
        orientation_row.addWidget(self.perspective_button)
        self.orthographic_button = self._popup_button(
            self._orientation_panel, "vtk_camera_orthographic.svg",
            "Ортографическая (параллельная) проекция · без перспективного уменьшения", checkable=True,
        )
        self._projection_group.addButton(self.orthographic_button)
        self.orthographic_button.clicked.connect(self._queue_orthographic)
        orientation_row.addWidget(self.orthographic_button)
        self.camera_axis_buttons = {}
        for axis in ("x", "y", "z"):
            button = _DirectionalAxisButton(axis, self._orientation_panel)
            self._style_popup_button(button, f"vtk_camera_axis_{axis}.svg", f"Вид вдоль оси {axis.upper()} · ЛКМ: +{axis.upper()}, ПКМ: −{axis.upper()}")
            button.direction_requested.connect(self._queue_axis)
            self.camera_axis_buttons[axis] = button
            orientation_row.addWidget(button)
        self._add_panel(self.orientation_menu, self._orientation_panel)
        self.orientation_button.setMenu(self.orientation_menu)
        row.addWidget(self.orientation_button)

        self.axes_button = self._dropdown("vtkCameraMenuButton", "Координатные оси")
        self.axes_menu = QMenu(self.axes_button)
        self.axes_menu.setObjectName("CrystalGeometryAxesMenu")
        self.axes_menu.setToolTipsVisible(True)
        self._axes_panel = QWidget(self.axes_menu)
        self._axes_panel.setObjectName("VTKCameraCommandStrip")
        axes_row = QHBoxLayout(self._axes_panel)
        axes_row.setContentsMargins(1, 1, 1, 1)
        axes_row.setSpacing(1)
        self.lab_axes_button = self._popup_button(
            self._axes_panel, "vtk_axes_info.svg",
            "Показывать/скрывать индикатор лабораторной системы координат X/Y/Z в левом нижнем углу",
            checkable=True,
        )
        self.lab_axes_button.setChecked(True)
        self.lab_axes_button.toggled.connect(self.lab_axes_toggled.emit)
        axes_row.addWidget(self.lab_axes_button)
        self.crystal_axes_button = self._popup_button(
            self._axes_panel, "vtk_axes_triad_1.svg",
            "Показывать/скрывать кристаллографический базис a/b/c в правом нижнем углу; "
            "углы между осями соответствуют выбранной ячейке",
            checkable=True,
        )
        self.crystal_axes_button.setChecked(False)
        self.crystal_axes_button.toggled.connect(self.crystal_axes_toggled.emit)
        axes_row.addWidget(self.crystal_axes_button)
        self._add_panel(self.axes_menu, self._axes_panel)
        self.axes_button.setMenu(self.axes_menu)
        row.addWidget(self.axes_button)

        self.scene_objects_button = self._dropdown("vtkSceneObjectsButton", "Дополнительные объекты 3D-сцены")
        self.scene_objects_menu = QMenu(self.scene_objects_button)
        self.scene_objects_menu.setObjectName("CrystalGeometrySceneObjectsMenu")
        self.scene_objects_menu.setToolTipsVisible(True)
        self._scene_objects_panel = QWidget(self.scene_objects_menu)
        self._scene_objects_panel.setObjectName("VTKOverlayIconRow")
        # Панель вмещает ровно одну 27 px кнопку и 1 px поля с каждой стороны.
        self._scene_objects_panel.setFixedSize(29, 29)
        objects_row = QHBoxLayout(self._scene_objects_panel)
        objects_row.setContentsMargins(1, 1, 1, 1)
        objects_row.setSpacing(1)
        self.planes_extended_button = self._popup_button(self._scene_objects_panel, "vtk_theta_plane_1.svg", "Показывать части семейств плоскостей, продолжающиеся за границы кристалла", checkable=True)
        self.planes_extended_button.setChecked(True)
        self.planes_extended_button.toggled.connect(self.planes_extended_toggled.emit)
        objects_row.addWidget(self.planes_extended_button)
        self._add_panel(self.scene_objects_menu, self._scene_objects_panel)
        self.scene_objects_button.setMenu(self.scene_objects_menu)
        row.addWidget(self.scene_objects_button)
        row.addStretch(1)
        self._set_icon_sizes()
        self.apply_theme(self._theme)
        self.set_scene_available(False)

    @staticmethod
    def _icon_size():
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance()
        try:
            return max(12, min(20, int(app.property("rocMcsIconSize"))))
        except (TypeError, ValueError, OverflowError):
            return 16

    def _button(self, icon_name, tooltip):
        button = QToolButton(self)
        button.setAutoRaise(True)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setIconSize(QSize(self._icon_size(), self._icon_size()))
        button.setIcon(svg_icon(ICON_DIR / icon_name, widget=button))
        button.setProperty("toolbarControl", True)
        button.setFixedSize(27, 27)
        return button

    def _dropdown(self, object_name, tooltip):
        button = SmartDropdownButton(self)
        button.setObjectName(object_name)
        button.setAutoRaise(True)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setIconSize(QSize(self._icon_size(), self._icon_size()))
        button.setProperty("toolbarControl", True)
        button.setFixedSize(27, 27)
        return button

    def _popup_button(self, parent, icon_name, tooltip, checkable=False):
        button = QToolButton(parent)
        self._style_popup_button(button, icon_name, tooltip, checkable)
        return button

    def _style_popup_button(self, button, icon_name, tooltip, checkable=False):
        button.setAutoRaise(True)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setFixedSize(27, 27)
        button.setIconSize(QSize(max(10, self._icon_size() - 2), max(10, self._icon_size() - 2)))
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setCheckable(bool(checkable))
        button.setIcon(svg_icon(ICON_DIR / icon_name, widget=button))

    @staticmethod
    def _add_panel(menu, panel):
        action = QWidgetAction(menu)
        action.setText("")
        action.setDefaultWidget(panel)
        menu.addAction(action)

    def _queue_axis(self, axis, polarity):
        self._pending_camera_preset = ("axis", str(axis), int(polarity))
        self._camera_preset_timer.start(0)

    def _queue_perspective(self):
        self._pending_camera_preset = ("perspective",)
        self._camera_preset_timer.start(0)

    def _flush_camera_preset_request(self):
        request, self._pending_camera_preset = self._pending_camera_preset, None
        if not request:
            return
        if request[0] == "axis":
            self.camera_axis_direction_requested.emit(request[1], request[2])
        elif request[0] == "orthographic":
            self.orthographic_view_requested.emit()
        else:
            self.perspective_view_requested.emit()

    def _queue_orthographic(self):
        self._pending_camera_preset = ("orthographic",)
        self._camera_preset_timer.start(0)

    def set_projection_state(self, *, perspective):
        self.perspective_button.blockSignals(True)
        self.orthographic_button.blockSignals(True)
        self.perspective_button.setChecked(bool(perspective))
        self.orthographic_button.setChecked(not bool(perspective))
        self.perspective_button.blockSignals(False)
        self.orthographic_button.blockSignals(False)

    def _set_icon_sizes(self):
        size = QSize(self._icon_size(), self._icon_size())
        for button in (self.fit_button, self.orientation_button, self.axes_button, self.scene_objects_button):
            button.setIconSize(size)
            button.setProperty("toolbarControl", True)
        for button in (self.perspective_button, self.orthographic_button, *self.camera_axis_buttons.values(), self.lab_axes_button, self.crystal_axes_button, self.planes_extended_button):
            button.setIconSize(QSize(max(10, size.width()-2), max(10, size.height()-2)))

    def apply_theme(self, theme=None):
        self._theme = apply_widget_palette(self, theme or self._theme)
        foreground = theme_colors(self._theme)["text"]
        icons = ((self.fit_button, "zoom_out_map.svg", False),
                 (self.orientation_button, "vtk_camera_perspective.svg", True),
                 (self.axes_button, "vtk_axes_info.svg", False),
                 (self.scene_objects_button, "vtk_scene_objects_1.svg", False),
                 (self.perspective_button, "vtk_camera_perspective.svg", True),
                 (self.orthographic_button, "vtk_camera_orthographic.svg", True),
                 (self.lab_axes_button, "vtk_axes_info.svg", False),
                 (self.crystal_axes_button, "vtk_axes_triad_1.svg", True),
                 (self.planes_extended_button, "vtk_theta_plane_1.svg", False))
        for button, name, monochrome in icons:
            button.setIcon(svg_icon(ICON_DIR / name, color=foreground, widget=button, monochrome=monochrome))
        for axis, button in self.camera_axis_buttons.items():
            button.setIcon(svg_icon(ICON_DIR / f"vtk_camera_axis_{axis}.svg", color=foreground, widget=button))
        for menu in (self.orientation_menu, self.axes_menu, self.scene_objects_menu):
            apply_popup_theme(menu, self._theme)
        for panel in (self._orientation_panel, self._axes_panel, self._scene_objects_panel):
            apply_widget_palette(panel, self._theme)
        self._set_icon_sizes()

    def set_axes_state(self, *, lab=None, crystal=None):
        if lab is not None:
            self.lab_axes_button.blockSignals(True)
            self.lab_axes_button.setChecked(bool(lab))
            self.lab_axes_button.blockSignals(False)
        if crystal is not None:
            self.crystal_axes_button.blockSignals(True)
            self.crystal_axes_button.setChecked(bool(crystal))
            self.crystal_axes_button.blockSignals(False)

    def set_planes_extended(self, enabled):
        self.planes_extended_button.blockSignals(True)
        self.planes_extended_button.setChecked(bool(enabled))
        self.planes_extended_button.blockSignals(False)

    def set_scene_available(self, available):
        enabled = bool(available)
        for button in (self.fit_button, self.orientation_button, self.axes_button, self.scene_objects_button):
            button.setEnabled(enabled)
        for button in (self.perspective_button, self.orthographic_button, *self.camera_axis_buttons.values(), self.lab_axes_button, self.crystal_axes_button, self.planes_extended_button):
            button.setEnabled(enabled)
