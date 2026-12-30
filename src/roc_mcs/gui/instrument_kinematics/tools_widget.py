from __future__ import annotations

"""Compact plot tools; the 3D orientation flyout follows ROI Explorer's VTK UI."""

from PyQt6.QtCore import QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QMenu, QSizePolicy, QToolButton, QWidget, QWidgetAction,
)

from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.roi_explorer.map_tools_widget import SmartDropdownButton
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.roi_explorer.theme import (
    apply_popup_theme, apply_widget_palette, resolve_theme, theme_colors,
)
from roc_mcs.gui.instrument_kinematics.beam_appearance import BeamAppearanceDialog
from roc_mcs.gui.instrument_kinematics.beam_appearance_model import (
    DEFAULT_BEAM_APPEARANCE, normalize_beam_appearance,
)
from roc_mcs.gui.instrument_kinematics.reciprocal_space_options import (
    DEFAULT_RECIPROCAL_SPACE_OPTIONS, normalize_reciprocal_space_options,
)
from roc_mcs.gui.instrument_kinematics.reciprocal_space_dialog import (
    ReciprocalSpaceSettingsDialog,
)


class _DirectionalAxisButton(QToolButton):
    """Left click selects +axis; right click selects −axis, as in ROI Explorer."""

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
            try:
                released_inside = self.rect().contains(event.position().toPoint())
            except (AttributeError, RuntimeError):
                released_inside = False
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
    """Small toolbar for A/B/C and an ROI-Explorer-style orientation popup for D."""

    reset_view_requested = pyqtSignal()
    camera_axis_direction_requested = pyqtSignal(str, int)
    perspective_view_requested = pyqtSignal()
    # Kept as a compatibility signal for callers from intermediate builds.
    # Projection switching is deliberately not exposed as four extra toolbar buttons.
    projection_requested = pyqtSignal(bool)
    scan_capture_requested = pyqtSignal()
    sample_visibility_changed = pyqtSignal(bool)
    beam_appearance_changed = pyqtSignal(dict)
    reciprocal_space_changed = pyqtSignal(dict)
    reciprocal_pose_apply_requested = pyqtSignal(dict)
    reciprocal_pose_restore_requested = pyqtSignal()

    _PLOT_BUTTON_SIZE = 32
    _VTK_BUTTON_SIZE = 27
    _PLOT_TOOLBAR_HEIGHT = 40
    _VTK_TOOLBAR_HEIGHT = 32

    def __init__(
        self, *, include_orientation: bool = False, capture_enabled: bool | None = None, parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("InstrumentPlotToolsWidget")
        self._theme = resolve_theme(parent if parent is not None else self)
        self._include_orientation = bool(include_orientation)
        self._capture_enabled = self._include_orientation if capture_enabled is None else bool(capture_enabled)
        self._scene_available = True
        self._beam_appearance = normalize_beam_appearance(DEFAULT_BEAM_APPEARANCE)
        self._beam_appearance_dialog: BeamAppearanceDialog | None = None
        self._reciprocal_space_options = normalize_reciprocal_space_options(
            DEFAULT_RECIPROCAL_SPACE_OPTIONS
        )
        self._reciprocal_space_dialog: ReciprocalSpaceSettingsDialog | None = None
        self._selected_reciprocal_node: dict | None = None
        self._reciprocal_pose_preview_active = False
        self._button_size = self._VTK_BUTTON_SIZE if self._include_orientation else self._PLOT_BUTTON_SIZE
        self._icon_px = self._icon_size()
        self._pending_camera_preset = None
        self._camera_preset_timer = QTimer(self)
        self._camera_preset_timer.setSingleShot(True)
        self._camera_preset_timer.timeout.connect(self._flush_camera_preset_request)

        self.setFixedHeight(self._VTK_TOOLBAR_HEIGHT if self._include_orientation else self._PLOT_TOOLBAR_HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("""
            QWidget#InstrumentPlotToolsWidget QToolButton {
                padding:1px; margin:0; border:1px solid transparent;
                border-radius:3px; background:transparent; color:palette(button-text);
            }
            QWidget#InstrumentPlotToolsWidget QToolButton:hover {
                background:palette(midlight); border-color:palette(mid);
            }
            QWidget#InstrumentPlotToolsWidget QToolButton:checked {
                background:palette(highlight); color:palette(highlighted-text);
                border-color:palette(highlight);
            }
            QWidget#InstrumentPlotToolsWidget QLabel {
                color:palette(mid); font-size:9px; padding-left:3px;
            }
            QWidget#InstrumentPlotToolsWidget QMenu { padding:2px; }
        """)

        row = QHBoxLayout(self)
        row.setContentsMargins(5, 2, 5, 2)
        row.setSpacing(3)

        self.reset_view_button = self._button(
            "zoom_out_map.svg", "Вписать сцену в окно, сохранив направление камеры",
            name="instrumentResetView",
        )
        self.reset_view_button.clicked.connect(self.reset_view_requested.emit)
        row.addWidget(self.reset_view_button)

        self.capture_scan_button = None
        if self._capture_enabled:
            self.capture_scan_button = self._button(
                "scan_capture.svg",
                "Сделать снимок детектора для текущей геометрии и добавить его в ленту Scans",
                name="instrumentCaptureDetectorScan",
            )
            self.capture_scan_button.clicked.connect(self.scan_capture_requested.emit)
            row.addWidget(self.capture_scan_button)

        self.sample_visibility_button = None
        if self._include_orientation:
            self.sample_visibility_button = self._button(
                "sample_show.svg",
                "Скрыть образец на столике (повторное нажатие покажет образец)",
                name="instrumentSampleVisibility",
            )
            self.sample_visibility_button.setCheckable(True)
            self.sample_visibility_button.setChecked(True)
            self.sample_visibility_button.toggled.connect(self._on_sample_visibility_toggled)
            row.addWidget(self.sample_visibility_button)

        self.scene_objects_button = None
        self.scene_objects_menu = None
        self.beam_appearance_action = None
        self.reciprocal_space_action = None
        self.reciprocal_space_settings_action = None
        self.reciprocal_pose_apply_action = None
        self.reciprocal_pose_restore_action = None
        self.orientation_button = None
        self.orientation_btn = None  # Name-compatible with ROI Explorer's VTK toolbar.
        self.orientation_menu = None
        self.orientation_panel = None
        self.perspective_button = None
        self.camera_axis_buttons: dict[str, _DirectionalAxisButton] = {}
        self.projection_buttons: dict[str, QToolButton] = {}
        if self._include_orientation:
            self._build_scene_objects_menu(row)
            self._build_orientation_menu(row)
        else:
            hint = QLabel("Колесо: масштаб  ·  средняя кнопка: панорамирование", self)
            hint.setObjectName("instrumentNavigationHint")
            hint.setToolTip(
                "Масштабирование привязано к положению курсора; "
                "панорамирование — перетаскиванием средней кнопкой мыши."
            )
            row.addWidget(hint)
        row.addStretch(1)
        self.apply_theme(self._theme)

    @staticmethod
    def _icon_size() -> int:
        from PyQt6.QtWidgets import QApplication

        app = QApplication.instance()
        raw = app.property("rocMcsIconSize") if app is not None else None
        try:
            return max(12, min(20, int(raw)))
        except (TypeError, ValueError, OverflowError):
            return 16

    def _on_sample_visibility_toggled(self, visible: bool) -> None:
        visible = bool(visible)
        button = self.sample_visibility_button
        if button is not None:
            label = "Скрыть образец" if visible else "Показать образец"
            button.setToolTip(f"{label} на столике")
            button.setAccessibleName(f"{label} на столике")
            button.setIcon(svg_icon(
                ICON_DIR / ("sample_show.svg" if visible else "sample_hide.svg"),
                widget=button,
            ))
        self.sample_visibility_changed.emit(visible)

    def set_sample_visibility(self, visible: bool, *, emit: bool = False) -> None:
        button = self.sample_visibility_button
        if button is None:
            return
        visible = bool(visible)
        button.blockSignals(True)
        button.setChecked(visible)
        button.blockSignals(False)
        self._on_sample_visibility_visual(visible)
        if emit:
            self.sample_visibility_changed.emit(visible)

    def _on_sample_visibility_visual(self, visible: bool) -> None:
        button = self.sample_visibility_button
        if button is None:
            return
        label = "Скрыть образец" if visible else "Показать образец"
        button.setToolTip(f"{label} на столике")
        button.setAccessibleName(f"{label} на столике")
        button.setIcon(svg_icon(
            ICON_DIR / ("sample_show.svg" if visible else "sample_hide.svg"),
            color=theme_colors(self._theme)["text"], widget=button,
        ))

    def _button(self, icon_name: str, tooltip: str, *, name: str | None = None) -> QToolButton:
        button = QToolButton(self)
        button.setAutoRaise(True)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setToolTip(tooltip)
        button.setAccessibleName(tooltip)
        button.setIconSize(QSize(self._icon_px, self._icon_px))
        button.setIcon(svg_icon(ICON_DIR / icon_name, widget=button))
        button.setFixedSize(self._button_size, self._button_size)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if name:
            button.setObjectName(name)
        return button

    @property
    def beam_appearance(self) -> dict:
        from copy import deepcopy
        return deepcopy(self._beam_appearance)

    def set_beam_appearance(self, values: dict | None, *, emit: bool = False) -> None:
        """Synchronise the persistent editor and current 3D style."""
        normalized = normalize_beam_appearance(values)
        changed = normalized != self._beam_appearance
        self._beam_appearance = normalized
        dialog = self._beam_appearance_dialog
        if dialog is not None:
            try:
                dialog.set_appearance(normalized, emit=False)
            except RuntimeError:
                self._beam_appearance_dialog = None
        if changed and emit:
            self.beam_appearance_changed.emit(self.beam_appearance)

    def _build_scene_objects_menu(self, row: QHBoxLayout) -> None:
        """Use the same SmartDropdownButton marker/icon convention as ROI Explorer."""
        button = SmartDropdownButton(self)
        button.setObjectName("vtkSceneObjectsButton")
        button.setAutoRaise(True)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        button.setStyleSheet("SmartDropdownButton::menu-indicator { image: none; }")
        button.setFixedSize(self._VTK_BUTTON_SIZE, self._VTK_BUTTON_SIZE)
        button.setIconSize(QSize(self._icon_px, self._icon_px))
        button.setToolTip("Дополнительные объекты 3D-сцены и оформление лучей")
        button.setAccessibleName("Дополнительные объекты 3D-сцены")

        menu = QMenu(button)
        menu.setObjectName("InstrumentSceneObjectsMenu")
        menu.setToolTipsVisible(True)
        action = QAction("Отображение и оформление лучей…", menu)
        action.setToolTip(
            "Настроить цвет, прозрачность и способ отображения затенённой части пучка"
        )
        action.triggered.connect(self.open_beam_appearance_dialog)
        menu.addAction(action)
        menu.addSeparator()
        reciprocal_action = QAction("Сфера Эвальда и обратная решётка", menu)
        reciprocal_action.setObjectName("instrumentReciprocalSpaceToggle")
        reciprocal_action.setCheckable(True)
        reciprocal_action.setChecked(self._reciprocal_space_options["visible"])
        reciprocal_action.setToolTip(
            "Показать вокруг образца в основной 3D-сцене сферу Эвальда и узлы "
            "обратной решётки, поворачивающиеся вместе с кристаллом"
        )
        reciprocal_action.toggled.connect(self._on_reciprocal_space_toggled)
        menu.addAction(reciprocal_action)
        reciprocal_settings_action = QAction("Параметры обратного пространства…", menu)
        reciprocal_settings_action.setObjectName("instrumentReciprocalSpaceSettings")
        reciprocal_settings_action.setToolTip(
            "Настроить диапазон hkl, сферу Эвальда и подписи узлов"
        )
        reciprocal_settings_action.triggered.connect(self.open_reciprocal_space_dialog)
        menu.addAction(reciprocal_settings_action)
        menu.addSeparator()
        apply_pose_action = QAction("Применить рассчитанную позу для выбранного hkl", menu)
        apply_pose_action.setObjectName("instrumentReciprocalApplyMotorPose")
        apply_pose_action.setEnabled(False)
        apply_pose_action.setToolTip(
            "Сначала выберите узел обратной решётки в основной 3D-сцене. Затем примените "
            "рассчитанные ψ/ω только к виртуальной геометрии; моторы не управляются."
        )
        apply_pose_action.triggered.connect(self._apply_selected_reciprocal_pose)
        menu.addAction(apply_pose_action)
        restore_pose_action = QAction("Вернуть позу до применения", menu)
        restore_pose_action.setObjectName("instrumentReciprocalRestoreMotorPose")
        restore_pose_action.setEnabled(False)
        restore_pose_action.setToolTip(
            "Вернуть предыдущие значения ψ/ω в виртуальной модели установки."
        )
        restore_pose_action.triggered.connect(self.reciprocal_pose_restore_requested.emit)
        menu.addAction(restore_pose_action)
        button.setMenu(menu)
        row.addWidget(button)

        self.scene_objects_button = button
        self.scene_objects_menu = menu
        self.beam_appearance_action = action
        self.reciprocal_space_action = reciprocal_action
        self.reciprocal_space_settings_action = reciprocal_settings_action
        self.reciprocal_pose_apply_action = apply_pose_action
        self.reciprocal_pose_restore_action = restore_pose_action

    def set_reciprocal_node_selection(
        self, info: dict | None, *, selected_count: int | None = None,
    ) -> None:
        """Update active HKL, multi-selection count and virtual-pose availability."""
        self._selected_reciprocal_node = dict(info) if info is not None else None
        self._selected_reciprocal_count = max(0, int(selected_count or (1 if info else 0)))
        guidance = self._selected_reciprocal_node.get("motor_guidance") if self._selected_reciprocal_node else None
        can_apply = bool(
            guidance is not None
            and getattr(guidance, "orientation_reachable", False)
            and getattr(guidance, "surface_path_compatible", False)
        )
        if self.reciprocal_pose_apply_action is not None:
            self.reciprocal_pose_apply_action.setEnabled(can_apply)
            if self._selected_reciprocal_node is None:
                self.reciprocal_pose_apply_action.setText("Применить рассчитанную позу выбранного hkl")
                self.reciprocal_pose_apply_action.setToolTip(
                    "Щёлкните по маркеру узла обратной решётки в основной 3D-сцене, чтобы выбрать рефлекс."
                )
            else:
                h, k, l = self._selected_reciprocal_node.get("hkl", (0, 0, 0))
                count_suffix = (
                    f" · выбрано {self._selected_reciprocal_count}"
                    if self._selected_reciprocal_count > 1 else ""
                )
                self.reciprocal_pose_apply_action.setText(
                    f"Применить ψ/ω для ({h} {k} {l}){count_suffix}"
                )
                if not can_apply:
                    self.reciprocal_pose_apply_action.setToolTip(
                        "Для выбранного узла нет точного достижимого решения ψ/ω "
                        "с совместимым путём через срез."
                    )
                else:
                    self.reciprocal_pose_apply_action.setToolTip(
                        f"Применить рассчитанные ψ/ω для активного рефлекса ({h} {k} {l}). "
                        "Ctrl+щелчок добавляет/снимает рефлексы в множественном выделении; "
                        "моторная поза рассчитывается для последнего выбранного рефлекса. "
                        "Моторы не управляются."
                    )

    def set_reciprocal_pose_preview_active(self, active: bool) -> None:
        self._reciprocal_pose_preview_active = bool(active)
        if self.reciprocal_pose_restore_action is not None:
            self.reciprocal_pose_restore_action.setEnabled(self._reciprocal_pose_preview_active)

    def _apply_selected_reciprocal_pose(self) -> None:
        info = self._selected_reciprocal_node
        if not info or info.get("motor_guidance") is None:
            return
        self.reciprocal_pose_apply_requested.emit({"hkl": tuple(info.get("hkl", ()))})

    @property
    def reciprocal_space_options(self) -> dict:
        from copy import deepcopy
        return deepcopy(self._reciprocal_space_options)

    def set_reciprocal_space_options(self, values: dict | None, *, emit: bool = False) -> None:
        normalized = normalize_reciprocal_space_options(values)
        changed = normalized != self._reciprocal_space_options
        self._reciprocal_space_options = normalized
        action = self.reciprocal_space_action
        if action is not None:
            action.blockSignals(True)
            action.setChecked(normalized["visible"])
            action.blockSignals(False)
        dialog = self._reciprocal_space_dialog
        if dialog is not None:
            try:
                dialog.set_options(normalized)
            except RuntimeError:
                self._reciprocal_space_dialog = None
        if changed and emit:
            self.reciprocal_space_changed.emit(self.reciprocal_space_options)

    def _on_reciprocal_space_toggled(self, checked: bool) -> None:
        candidate = self.reciprocal_space_options
        candidate["visible"] = bool(checked)
        self.set_reciprocal_space_options(candidate, emit=True)

    def open_reciprocal_space_dialog(self) -> None:
        dialog = self._reciprocal_space_dialog
        if dialog is not None:
            try:
                dialog.set_options(self._reciprocal_space_options)
                if dialog.isVisible():
                    dialog.raise_()
                    dialog.activateWindow()
                    return
            except RuntimeError:
                self._reciprocal_space_dialog = None
                dialog = None
        dialog = ReciprocalSpaceSettingsDialog(self._reciprocal_space_options, self.window())
        dialog.settings_changed.connect(
            lambda values: self.set_reciprocal_space_options(values, emit=True)
        )
        dialog.destroyed.connect(
            lambda _obj=None, current=dialog:
            setattr(self, "_reciprocal_space_dialog", None)
            if self._reciprocal_space_dialog is current else None
        )
        self._reciprocal_space_dialog = dialog
        dialog.apply_theme(self._theme)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def open_beam_appearance_dialog(self) -> None:
        """Show or raise one persistent non-modal editor; never recreate it per click."""
        dialog = self._beam_appearance_dialog
        if dialog is not None:
            try:
                dialog.set_appearance(self._beam_appearance, emit=False)
                if dialog.isVisible():
                    dialog.raise_()
                    dialog.activateWindow()
                    return
            except RuntimeError:
                self._beam_appearance_dialog = None
                dialog = None
        owner = self.window()
        dialog = BeamAppearanceDialog(self._beam_appearance, owner)
        dialog.setObjectName("instrumentBeamAppearanceDialog")
        dialog.appearance_changed.connect(self._on_beam_appearance_dialog_changed)
        dialog.destroyed.connect(
            lambda _obj=None, current=dialog:
            setattr(self, "_beam_appearance_dialog", None)
            if self._beam_appearance_dialog is current else None
        )
        self._beam_appearance_dialog = dialog
        dialog.apply_theme(self._theme)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_beam_appearance_dialog_changed(self, values: dict) -> None:
        try:
            normalized = normalize_beam_appearance(values)
        except (TypeError, ValueError):
            return
        if normalized == self._beam_appearance:
            return
        self._beam_appearance = normalized
        self.beam_appearance_changed.emit(self.beam_appearance)

    def _build_orientation_menu(self, row: QHBoxLayout) -> None:
        """Recreate ROI Explorer's single standard-view dropdown and command strip."""
        button = SmartDropdownButton(self)
        button.setObjectName("instrumentStandardViewsButton")
        button.setAutoRaise(True)
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        # Keep the ROI Explorer corner-marker convention: hide Qt's native
        # menu arrow so only SmartDropdownButton's lower-right triangle shows.
        button.setStyleSheet("SmartDropdownButton::menu-indicator { image: none; }")
        button.setFixedSize(self._VTK_BUTTON_SIZE, self._VTK_BUTTON_SIZE)
        button.setIconSize(QSize(self._icon_px, self._icon_px))
        button.setToolTip("Стандартные ракурсы 3D-сцены · LAB X/Y/Z")
        button.setAccessibleName("Стандартные ракурсы 3D-сцены")

        menu = QMenu(button)
        menu.setObjectName("InstrumentStandardViewsMenu")
        menu.setToolTipsVisible(True)
        menu.setStyleSheet("""
            QMenu { padding:2px; }
            QMenu::item { padding:4px 8px; }
        """)
        panel = QWidget(menu)
        panel.setObjectName("InstrumentOrientationCommandStrip")
        strip = QHBoxLayout(panel)
        strip.setContentsMargins(1, 1, 1, 1)
        strip.setSpacing(1)

        perspective = QToolButton(panel)
        perspective.setObjectName("instrumentCameraIsometric")
        perspective.setAutoRaise(True)
        perspective.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        perspective.setFixedSize(self._VTK_BUTTON_SIZE, self._VTK_BUTTON_SIZE)
        popup_icon_size = self._icon_px
        perspective.setIconSize(QSize(popup_icon_size, popup_icon_size))
        perspective.setCursor(Qt.CursorShape.PointingHandCursor)
        perspective.setToolTip("Стандартный перспективный изометрический ракурс")
        perspective.setAccessibleName("Установить стандартный перспективный изометрический ракурс")
        perspective.clicked.connect(self._queue_perspective_view_requested)
        strip.addWidget(perspective)

        for axis in ("x", "y", "z"):
            axis_button = _DirectionalAxisButton(axis, panel)
            axis_button.setObjectName(f"instrumentCameraAxis_{axis}")
            axis_button.setAutoRaise(True)
            axis_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            axis_button.setFixedSize(self._VTK_BUTTON_SIZE, self._VTK_BUTTON_SIZE)
            axis_button.setIconSize(QSize(popup_icon_size, popup_icon_size))
            axis_button.setCursor(Qt.CursorShape.PointingHandCursor)
            axis_button.setToolTip(
                f"Вид вдоль оси {axis.upper()} · ЛКМ: +{axis.upper()}, ПКМ: −{axis.upper()}"
            )
            axis_button.setAccessibleName(f"Вид вдоль оси {axis.upper()}")
            axis_button.direction_requested.connect(self._queue_camera_axis_direction)
            self.camera_axis_buttons[axis] = axis_button
            strip.addWidget(axis_button)

        action = QWidgetAction(menu)
        action.setDefaultWidget(panel)
        menu.addAction(action)
        button.setMenu(menu)
        row.addWidget(button)

        self.orientation_button = button
        self.orientation_btn = button
        self.orientation_menu = menu
        self.orientation_panel = panel
        self.perspective_button = perspective

    def _queue_camera_axis_direction(self, axis: str, polarity: int) -> None:
        """Defer the camera command until Qt has released the popup mouse grab."""
        axis = str(axis).lower()
        if axis not in {"x", "y", "z"}:
            return
        polarity = 1 if int(polarity) >= 0 else -1
        self._pending_camera_preset = ("axis", axis, polarity)
        self._camera_preset_timer.start(0)

    def _queue_perspective_view_requested(self) -> None:
        self._pending_camera_preset = ("perspective",)
        self._camera_preset_timer.start(0)

    def _flush_camera_preset_request(self) -> None:
        request, self._pending_camera_preset = self._pending_camera_preset, None
        if not request:
            return
        if request[0] == "axis":
            self.camera_axis_direction_requested.emit(request[1], request[2])
        elif request[0] == "perspective":
            self.perspective_view_requested.emit()

    def prepare_for_shutdown(self) -> None:
        """Cancel queued toolbar work before its VTK scene is released."""
        try:
            self._camera_preset_timer.stop()
        except RuntimeError:
            pass
        self._pending_camera_preset = None
        if self._beam_appearance_dialog is not None:
            try:
                self._beam_appearance_dialog.close()
            except RuntimeError:
                self._beam_appearance_dialog = None
        if self._reciprocal_space_dialog is not None:
            try:
                self._reciprocal_space_dialog.close()
            except RuntimeError:
                self._reciprocal_space_dialog = None

    def set_scene_available(self, available: bool) -> None:
        self._scene_available = bool(available)
        self.reset_view_button.setEnabled(self._scene_available)
        if self.orientation_button is not None:
            self.orientation_button.setEnabled(self._scene_available)
        if self.scene_objects_button is not None:
            self.scene_objects_button.setEnabled(self._scene_available)
        if self.sample_visibility_button is not None:
            self.sample_visibility_button.setEnabled(self._scene_available)
        if not self._scene_available:
            self.setToolTip("VTK недоступен: установите vtk в используемое Python-окружение.")
        else:
            self.setToolTip("")

    def set_projection_state(self, *, perspective: bool) -> None:
        # Compatibility no-op: projection is intentionally kept out of the
        # restored standard-orientation flyout, matching ROI Explorer's UI.
        self._projection_is_perspective = bool(perspective)

    def apply_theme(self, theme: str | None = None) -> None:
        self._theme = apply_widget_palette(self, theme or self._theme)
        foreground = theme_colors(self._theme)["text"]
        self.reset_view_button.setIcon(svg_icon(
            ICON_DIR / "zoom_out_map.svg", color=foreground, widget=self.reset_view_button,
        ))
        if self.capture_scan_button is not None:
            self.capture_scan_button.setIcon(svg_icon(
                ICON_DIR / "scan_capture.svg", color=foreground, widget=self.capture_scan_button,
            ))
        if self.sample_visibility_button is not None:
            self._on_sample_visibility_visual(self.sample_visibility_button.isChecked())
        if self.scene_objects_button is not None:
            self.scene_objects_button.setIcon(svg_icon(
                ICON_DIR / "vtk_scene_objects_1.svg", color=foreground,
                widget=self.scene_objects_button, monochrome=False,
            ))
            apply_popup_theme(self.scene_objects_menu, self._theme)
        if self._beam_appearance_dialog is not None:
            try:
                self._beam_appearance_dialog.apply_theme(self._theme)
            except RuntimeError:
                self._beam_appearance_dialog = None
        if self._reciprocal_space_dialog is not None:
            try:
                self._reciprocal_space_dialog.apply_theme(self._theme)
            except RuntimeError:
                self._reciprocal_space_dialog = None
        if self.orientation_button is not None:
            self.orientation_button.setIcon(svg_icon(
                ICON_DIR / "vtk_camera_perspective.svg", color=foreground,
                widget=self.orientation_button, monochrome=True,
            ))
            apply_popup_theme(self.orientation_menu, self._theme)
            if self.orientation_panel is not None:
                apply_widget_palette(self.orientation_panel, self._theme)
            for axis, button in self.camera_axis_buttons.items():
                button.setIcon(svg_icon(
                    ICON_DIR / f"vtk_camera_axis_{axis}.svg", color=foreground, widget=button,
                ))
            self.perspective_button.setIcon(svg_icon(
                ICON_DIR / "vtk_camera_perspective.svg", color=foreground,
                widget=self.perspective_button,
            ))
