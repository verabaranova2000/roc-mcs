"""Persistent MDI workspace with section A, live orientation C and 3-D results."""
from __future__ import annotations

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QMenu, QSizePolicy, QToolButton, QVBoxLayout,
    QWidget, QWidgetAction,
)

from roc_mcs.gui.instrument_kinematics.workspace import InstrumentMdiArea, LayoutPreviewButton
from roc_mcs.gui.instrument_kinematics.tools_widget import InstrumentPlotToolsWidget
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors


class FEMResultViewPanel(QWidget):
    """An independent VTK panel: 3-D scene or an X/Y/Z-normal section."""

    def __init__(self, view_kind: str, title: str, parent=None):
        super().__init__(parent)
        self.view_kind = str(view_kind)
        self.setObjectName(f"CrystalMechanicsView_{self.view_kind}")
        self.setMinimumSize(210, 160)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.scene = None
        self.canvas = None
        self.vtk_error = None
        self._theme = resolve_theme(parent if parent is not None else self)
        self._finalized = False
        root = QVBoxLayout(self)
        root.setContentsMargins(2, 2, 2, 2)
        root.setSpacing(2)
        self.object_manager = None
        if self.view_kind == "3d":
            tools = InstrumentPlotToolsWidget(include_orientation=True, parent=self)
            self.tools_widget = tools
            root.addWidget(tools)
        elif self.view_kind == "orientation":
            from .orientation_tools_widget import CrystalOrientationToolsWidget
            from .orientation_objects import OrientationObjectManager
            tools = CrystalOrientationToolsWidget(self)
            self.tools_widget = tools
            root.addWidget(tools)
            self.object_manager = OrientationObjectManager(self)
            self.object_manager.objects_changed.connect(self._on_objects_changed)
            tools.add_plane_requested.connect(self.object_manager.add_plane)
            tools.add_direction_requested.connect(self.object_manager.add_direction)
            tools.manage_objects_requested.connect(self.object_manager.show_manager)
        else:
            self.tools_widget = None
            label = QLabel(title, self)
            label.setObjectName(f"CrystalMechanicsSliceCaption_{self.view_kind}")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setFixedHeight(23)
            root.addWidget(label)
        self._create_canvas(root)

    def _create_canvas(self, root):
        try:
            import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
            import vtkmodules.vtkInteractionStyle  # noqa: F401
            from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
            import vtkmodules.qt as vtk_qt
            vtk_qt.PyQtImpl = "PyQt6"
            from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
            from .vtk_scene import CrystalMechanicsVTKScene
            if self.view_kind == "orientation":
                from .orientation_scene import SpecimenOrientationScene

            canvas = QVTKRenderWindowInteractor(self)
            canvas.setObjectName(f"CrystalMechanicsVTKCanvas_{self.view_kind}")
            canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            canvas.setMouseTracking(True)
            canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            canvas.setMinimumSize(0, 0)
            render_window = canvas.GetRenderWindow()
            render_window.SetAlphaBitPlanes(1)
            render_window.SetMultiSamples(0)
            canvas.Initialize()
            interactor = canvas._Iren
            interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
            if self.view_kind == "orientation":
                scene = SpecimenOrientationScene(render_window, interactor, theme=self._theme)
            else:
                scene = CrystalMechanicsVTKScene(
                    render_window, interactor, view_kind=self.view_kind, theme=self._theme,
                )
            self.canvas = canvas
            self.scene = scene
            root.addWidget(canvas, 1)
            if self.tools_widget is not None:
                self.tools_widget.set_scene_available(True)
                self.tools_widget.reset_view_requested.connect(scene.fit_view)
                self.tools_widget.camera_axis_direction_requested.connect(scene.set_camera_axis)
                self.tools_widget.perspective_view_requested.connect(scene.set_isometric_view)
            if self.view_kind == "orientation" and self.object_manager is not None:
                scene.set_objects(self.object_manager.objects())
        except Exception as exc:  # VTK is optional for the parameter editor.
            self.vtk_error = exc
            message = QLabel(
                "VTK-окно недоступно. Проверьте совместимую сборку VTK для Qt 6.\n\n"
                f"{type(exc).__name__}: {exc}", self,
            )
            message.setWordWrap(True)
            message.setAlignment(Qt.AlignmentFlag.AlignCenter)
            root.addWidget(message, 1)
            if self.tools_widget is not None:
                self.tools_widget.set_scene_available(False)

    def finalize(self):
        """Release panel scene resources once, before the Qt widgets are destroyed."""
        if self._finalized:
            return
        self._finalized = True
        if self.object_manager is not None:
            try:
                self.object_manager.hide()
            except RuntimeError:
                pass
        scene = self.scene
        self.scene = None
        if scene is not None:
            try:
                scene.finalize()
            except Exception:
                # VTK teardown must not unwind the main-window close event.
                pass

    def set_result(self, dataset, fields, field_name: str | None = None):
        if self.scene is not None and self.view_kind != "orientation":
            self.scene.set_dataset(dataset, fields, field_name=field_name)

    def set_orientation_preview(self, payload):
        if self.view_kind != "orientation":
            return
        if self.scene is not None:
            if payload is None:
                self.scene.clear_preview()
            else:
                self.scene.set_preview(payload)

    def set_orientation_objects(self, objects):
        if self.view_kind != "orientation":
            return
        if self.object_manager is not None:
            self.object_manager.set_objects(objects)
        if self.scene is not None:
            self.scene.set_objects(objects)

    def _on_objects_changed(self, objects):
        if self.scene is not None:
            self.scene.set_objects(objects)

    def set_field(self, name: str):
        if self.scene is not None and self.view_kind != "orientation":
            self.scene.set_field(name)

    def set_warp(self, enabled: bool, scale: float):
        if self.scene is not None and self.view_kind != "orientation":
            self.scene.set_warp(enabled, scale)

    def set_edges(self, enabled: bool):
        if self.scene is not None and self.view_kind != "orientation":
            self.scene.set_edges(enabled)

    def set_slice_position(self, value: float):
        if self.scene is not None and self.view_kind != "orientation":
            self.scene.set_slice_position(value)

    def set_theme(self, theme: str):
        self._theme = apply_widget_palette(self, theme)
        if self.scene is not None:
            self.scene.set_theme(self._theme)
        if self.tools_widget is not None:
            self.tools_widget.apply_theme(self._theme)


class CrystalMechanicsWorkspace(QWidget):
    """Three-panel MDI: one useful section, a fixed orientation preview and 3-D results."""

    PANEL_SPECS = (
        ("a", "x", "A · СЕЧЕНИЕ Y–Z · НОРМАЛЬ X"),
        ("c", "orientation", "C · ОБРАЗЕЦ · ОРИЕНТАЦИЯ"),
        ("d", "3d", "3D · ПОЛЕ В ОБЪЁМЕ"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self._finalized = False
        self.setObjectName("CrystalMechanicsWorkspace")
        self._theme = resolve_theme(self)
        self.mdi_area = InstrumentMdiArea(self, settings_scope="crystal_mechanics_orientation_preview_v2")
        self.panels: dict[str, FEMResultViewPanel] = {}
        self._window_buttons: dict[str, QToolButton] = {}
        self._layout_previews: dict[str, LayoutPreviewButton] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)
        toolbar = QWidget(self)
        toolbar.setObjectName("CrystalMechanicsWorkspaceToolbar")
        row = QHBoxLayout(toolbar)
        row.setContentsMargins(3, 1, 3, 1)
        row.setSpacing(3)
        for key, label, title in (
            ("a", "A", "Показать/скрыть сечение с нормалью X"),
            ("d", "3D", "Показать/скрыть объёмную FEM-сцену"),
        ):
            button = QToolButton(toolbar)
            button.setText(label)
            button.setCheckable(True)
            button.setChecked(True)
            button.setAutoRaise(True)
            button.setFixedHeight(25)
            button.setToolTip(title)
            button.toggled.connect(lambda visible, panel_key=key: self.mdi_area.show_panel(panel_key, visible))
            row.addWidget(button)
            self._window_buttons[key] = button
        orientation_label = QLabel("C · ОБРАЗЕЦ", toolbar)
        orientation_label.setObjectName("CrystalMechanicsOrientationPanelLabel")
        orientation_label.setToolTip("Постоянная панель текущей ориентации образца и направления давления")
        row.addWidget(orientation_label)

        self.layout_button = QToolButton(toolbar)
        self.layout_button.setText("Схема ▦")
        self.layout_button.setAutoRaise(True)
        self.layout_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.layout_button.setToolTip("Выбрать компоновку окон результатов")
        self.layout_menu = QMenu(self.layout_button)
        self.layout_button.setMenu(self.layout_menu)
        row.addWidget(self.layout_button)
        self.arrange_button = QToolButton(toolbar)
        self.arrange_button.setText("Выровнять")
        self.arrange_button.setAutoRaise(True)
        self.arrange_button.clicked.connect(self.mdi_area.arrange)
        row.addWidget(self.arrange_button)
        self.maximize_button = QToolButton(toolbar)
        self.maximize_button.setText("Макс.")
        self.maximize_button.setAutoRaise(True)
        self.maximize_button.clicked.connect(self.mdi_area.maximize_active)
        row.addWidget(self.maximize_button)
        self.restore_button = QToolButton(toolbar)
        self.restore_button.setText("Восст.")
        self.restore_button.setAutoRaise(True)
        self.restore_button.clicked.connect(self.mdi_area.restore_active)
        row.addWidget(self.restore_button)
        self.windows_button = QToolButton(toolbar)
        self.windows_button.setText("Окна ▾")
        self.windows_button.setAutoRaise(True)
        self.windows_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.windows_menu = QMenu(self.windows_button)
        self.windows_button.setMenu(self.windows_menu)
        row.addWidget(self.windows_button)
        row.addStretch(1)

        for mode, label in (
            ("grid", "A / C слева · 3D справа"),
            ("focus_3d", "3D крупно · A и C слева"),
            ("focus_a", "Сечение A крупно · C и 3D справа"),
            ("row", "Все окна в один ряд"),
            ("column", "Все окна в один столбец"),
        ):
            preview = LayoutPreviewButton(mode, label, self.layout_menu, panel_keys=("a", "c", "d"))
            action = QWidgetAction(self.layout_menu)
            action.setDefaultWidget(preview)
            self.layout_menu.addAction(action)
            preview.clicked.connect(lambda _checked=False, choice=mode: self.choose_layout(choice))
            self._layout_previews[mode] = preview

        root.addWidget(toolbar)
        root.addWidget(self.mdi_area, 1)
        for key, kind, title in self.PANEL_SPECS:
            panel = FEMResultViewPanel(kind, title, self.mdi_area)
            self.panels[key] = panel
            self.mdi_area.add_panel(
                key, panel, title=title, initial_visible=True,
                closable=(key != "c"),
            )
        self._create_windows_menu()
        self.mdi_area.panel_visibility_changed.connect(self._sync_window_button)
        self.mdi_area.layout_choice_changed.connect(self._sync_layout_previews)
        self._sync_layout_previews(self.mdi_area.layout_choice)

    def _create_windows_menu(self):
        self.windows_menu.clear()
        for label, slot in (
            ("Показать все окна", self.mdi_area.show_all),
            ("Скрыть все окна", self.mdi_area.hide_all),
            ("Свернуть все окна", self.mdi_area.minimize_all),
            ("Восстановить все окна и выровнять", self.mdi_area.restore_all),
            ("Развернуть активное окно", self.mdi_area.maximize_active),
            ("Восстановить активное окно", self.mdi_area.restore_active),
            ("Разложить каскадом", self.mdi_area.cascade),
        ):
            action = QAction(label, self.windows_menu)
            action.triggered.connect(lambda _checked=False, callback=slot: callback())
            self.windows_menu.addAction(action)

    def choose_layout(self, mode: str):
        self.mdi_area.set_layout_choice(mode)
        self._sync_layout_previews(mode)
        self.layout_menu.close()

    def _sync_layout_previews(self, mode: str):
        for key, button in self._layout_previews.items():
            button.set_selected(key == mode)

    def _sync_window_button(self, key: str, visible: bool):
        button = self._window_buttons.get(key)
        if button is not None:
            button.blockSignals(True)
            button.setChecked(bool(visible))
            button.blockSignals(False)

    def set_result(self, dataset, fields, field_name: str | None = None):
        for key in ("a", "d"):
            self.panels[key].set_result(dataset, fields, field_name)

    def set_field(self, name: str):
        for key in ("a", "d"):
            self.panels[key].set_field(name)

    def set_orientation_preview(self, payload):
        self.panels["c"].set_orientation_preview(payload)

    def set_orientation_objects(self, objects):
        self.panels["c"].set_orientation_objects(objects)

    def set_warp(self, enabled: bool, scale: float):
        self.panels["d"].set_warp(enabled, scale)
        self.panels["a"].set_warp(enabled, scale)

    def set_edges(self, enabled: bool):
        for key in ("a", "d"):
            self.panels[key].set_edges(enabled)

    def set_slice_position(self, axis: str, value: float):
        # Only A is retained as a result section; B was redundant with the 3-D view.
        if str(axis).lower() == "x":
            self.panels["a"].set_slice_position(value)

    def set_theme(self, theme: str):
        self._theme = apply_widget_palette(self, theme)
        for panel in self.panels.values():
            panel.set_theme(self._theme)

    def finalize(self):
        """Idempotently release all VTK scenes before the containing Qt window closes."""
        if self._finalized:
            return
        self._finalized = True
        for panel in self.panels.values():
            panel.finalize()
