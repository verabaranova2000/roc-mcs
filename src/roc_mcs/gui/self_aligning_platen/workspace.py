"""Standalone four-panel MDI workspace for spherical-seat platen mechanics."""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QMenu, QSizePolicy, QToolButton, QVBoxLayout,
    QWidget, QWidgetAction,
)

from roc_mcs.gui.instrument_kinematics.workspace import InstrumentMdiArea, LayoutPreviewButton
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors
from .tools_widget import SelfAligningPlatenToolsWidget


class ContactDiagnosticsWidget(QWidget):
    """Dependency-light diagnostic chart for the y=0 pressure cross-section."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("SelfAligningPlatenDiagnostics")
        self.setMinimumSize(250, 190)
        self._result = None
        self._error_message = None
        self._theme = resolve_theme(self)

    def set_result(self, result):
        self._result = result
        self._error_message = None
        self.update()

    def set_error(self, message: str):
        self._result = None
        self._error_message = str(message)
        self.update()

    def set_theme(self, theme):
        self._theme = apply_widget_palette(self, theme)
        self.update()

    def paintEvent(self, event):  # noqa: N802 - Qt override
        from PyQt6.QtGui import QPainter, QPen, QBrush, QColor, QFont, QPainterPath
        from PyQt6.QtCore import QPointF, QRectF

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        palette = self.palette()
        bg = palette.color(palette.ColorRole.Base)
        fg = palette.color(palette.ColorRole.Text)
        muted = palette.color(palette.ColorRole.Mid)
        painter.fillRect(self.rect(), bg)
        painter.setPen(fg)
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        painter.drawText(14, 23, "КОНТАКТНОЕ ДАВЛЕНИЕ ПО ЦЕНТРАЛЬНОМУ СЕЧЕНИЮ y = 0")
        result = self._result
        if result is None:
            painter.setPen(muted if not self._error_message else QColor(190, 75, 65))
            text = "Ожидание расчёта" if not self._error_message else self._error_message
            painter.drawText(self.rect().adjusted(16, 16, -16, -16),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, text)
            return

        left, top, width, height = 58.0, 52.0, max(80.0, self.width() - 88.0), max(75.0, self.height() - 132.0)
        chart = QRectF(left, top, width, height)
        painter.setPen(QPen(muted, 1.0))
        painter.drawRect(chart)
        p_row = result.pressure_MPa[result.pressure_MPa.shape[0] // 2, :]
        x = result.grid_x_mm
        pmax = max(float(p_row.max()), 1e-12)
        tick_count = 4
        for i in range(tick_count + 1):
            yy = chart.bottom() - chart.height() * i / tick_count
            painter.setPen(QPen(muted, 0.6, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(chart.left(), yy), QPointF(chart.right(), yy))
            painter.setPen(muted)
            painter.drawText(QRectF(2, yy - 8, 50, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f"{pmax * i / tick_count:.3g}")
        painter.setPen(fg)
        painter.drawText(QRectF(chart.left(), chart.bottom() + 4, chart.width(), 18),
                         Qt.AlignmentFlag.AlignCenter, "x, мм")
        path = QPainterPath()
        for i, (xx, pp) in enumerate(zip(x, p_row)):
            px = chart.left() + chart.width() * (float(xx) - float(x[0])) / max(float(x[-1] - x[0]), 1e-12)
            py = chart.bottom() - chart.height() * float(pp) / pmax
            if i == 0:
                path.moveTo(px, py)
            else:
                path.lineTo(px, py)
        painter.setPen(QPen(QColor(48, 155, 214), 2.2))
        painter.drawPath(path)

        y0 = int(chart.bottom() + 38)
        painter.setPen(fg)
        painter.setFont(QFont("Segoe UI", 9))
        lines = (
            f"Fₙ = {result.normal_load_N:.4g} N     p̄ = {result.mean_pressure_MPa:.5g} MPa     pmax = {result.max_pressure_MPa:.5g} MPa",
            f"Контакт = {100.0 * result.active_contact_fraction:.2f}%     Центр давления = ({result.centre_of_pressure_x_mm:.4g}; {result.centre_of_pressure_y_mm:.4g}) мм",
            f"Угол = ({result.final_tilt_x_deg:.5g}°; {result.final_tilt_y_deg:.5g}°)     |M| = {result.moment_residual_Nmm:.5g} Н·мм",
            f"Трение шарнира: {result.bearing_friction_used_Nmm:.5g} / {result.bearing_friction_limit_Nmm:.5g} Н·мм     {result.status}",
        )
        for i, line in enumerate(lines):
            painter.drawText(14, y0 + 17 * i, line)


class SelfAligningPlatenViewPanel(QWidget):
    """A/B/D VTK panel or C diagnostic panel, with explicit teardown."""

    def __init__(self, view_kind: str, title: str, parent=None):
        super().__init__(parent)
        self.view_kind = str(view_kind)
        self.setObjectName(f"SelfAligningPlatenPanel_{self.view_kind}")
        self.setMinimumSize(220, 170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._theme = resolve_theme(parent if parent is not None else self)
        self.scene = None
        self.canvas = None
        self.vtk_error = None
        self._finalized = False
        self.tools_widget = None
        root = QVBoxLayout(self)
        root.setContentsMargins(2, 2, 2, 2)
        root.setSpacing(2)

        if self.view_kind == "diagnostics":
            self.diagnostics = ContactDiagnosticsWidget(self)
            root.addWidget(self.diagnostics, 1)
            return

        self.diagnostics = None
        tools = SelfAligningPlatenToolsWidget(self)
        self.tools_widget = tools
        root.addWidget(tools)
        descriptions = {
            "section": (
                "Осевой разрез X–Z через центр GAC 30S. ЛЕВАЯ и ПРАВАЯ половины на рисунке — "
                "это сечение одного кольцевого подшипника, а не две отдельные детали. "
                "Золото — внутреннее подвижное кольцо и верхняя плита; серый — наружное кольцо/опора. "
                "Показывается итоговая поза после расчёта; начальные углы задаются слева."
            ),
            "pressure": (
                "Вид сверху на прямоугольную площадь кристалла. Цвет показывает нормальное контактное "
                "давление p(x,y) в МПа. Карта появляется только после успешного расчёта."
            ),
            "3d": (
                "Объёмная схема сборки, не производственный чертёж. Через меню «Состав» можно скрывать "
                "верхнюю плиту и осматривать внутреннюю сферическую пару GAC 30S. "
                "Показывается итоговая поза после расчёта."
            ),
        }
        description = QLabel(descriptions.get(self.view_kind, ""), self)
        description.setWordWrap(True)
        description.setObjectName("SelfAligningPlatenViewDescription")
        description.setStyleSheet("font-size:10px; padding:2px 6px; color: palette(text);")
        root.addWidget(description)
        self._create_canvas(root, title)

    def _create_canvas(self, root, title):
        try:
            import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
            import vtkmodules.vtkInteractionStyle  # noqa: F401
            from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
            import vtkmodules.qt as vtk_qt
            vtk_qt.PyQtImpl = "PyQt6"
            from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
            from .vtk_scene import SelfAligningPlatenVTKScene

            canvas = QVTKRenderWindowInteractor(self)
            canvas.setObjectName(f"SelfAligningPlatenVTK_{self.view_kind}")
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
            scene = SelfAligningPlatenVTKScene(
                render_window, interactor, view_kind=self.view_kind, theme=self._theme,
            )
            self.canvas = canvas
            self.scene = scene
            root.addWidget(canvas, 1)
            self.tools_widget.set_scene_available(True)
            self.tools_widget.set_visibility_state(scene.get_visibility_state())
            self.tools_widget.reset_view_requested.connect(scene.fit_view)
            self.tools_widget.camera_axis_direction_requested.connect(scene.set_camera_axis)
            self.tools_widget.perspective_view_requested.connect(scene.set_isometric_view)
            self.tools_widget.scene_visibility_changed.connect(scene.set_visibility)
        except Exception as exc:
            self.vtk_error = exc
            label = QLabel(
                f"VTK не удалось инициализировать для панели {title}.\n\n{type(exc).__name__}: {exc}\n\n"
                "Проверьте VTK/PyQt6 в используемом виртуальном окружении.", self,
            )
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setObjectName("SelfAligningPlatenVtkFallback")
            root.addWidget(label, 1)
            self.tools_widget.set_scene_available(False)

    def set_result(self, result):
        if self.scene is not None:
            self.scene.set_result(result)
        if self.diagnostics is not None:
            self.diagnostics.set_result(result)

    def set_error_state(self, message: str, parameters=None):
        for panel in self.panels.values():
            if panel.scene is not None:
                panel.scene.set_model_error(message, parameters=parameters)
            if panel.diagnostics is not None:
                panel.diagnostics.set_error(message)

    def set_theme(self, theme):
        self._theme = apply_widget_palette(self, theme)
        if self.scene is not None:
            self.scene.set_theme(self._theme)
        if self.tools_widget is not None:
            self.tools_widget.apply_theme(self._theme)
        if self.diagnostics is not None:
            self.diagnostics.set_theme(self._theme)

    def finalize(self):
        if self._finalized:
            return
        self._finalized = True
        scene = self.scene
        self.scene = None
        if scene is not None:
            try:
                scene.finalize()
            except Exception:
                pass


class SelfAligningPlatenWorkspace(QWidget):
    """Four persistent, independently movable MDI views."""

    PANEL_SPECS = (
        ("a", "section", "A · ВИД X–Z · СФЕРИЧЕСКАЯ ОПОРА"),
        ("b", "pressure", "B · КАРТА КОНТАКТНОГО ДАВЛЕНИЯ p(x,y)"),
        ("c", "diagnostics", "C · ДИАГНОСТИКА · РАВНОВЕСИЕ И ДАВЛЕНИЕ"),
        ("d", "3d", "D · 3D · СБОРКА GAC 30S И ШАЙБЫ"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("SelfAligningPlatenWorkspace")
        self._theme = resolve_theme(self)
        self._finalized = False
        self.mdi_area = InstrumentMdiArea(self, settings_scope="self_aligning_platen_mdi_v1")
        self.panels = {}
        self._buttons = {}
        self._previews = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)

        toolbar = QWidget(self)
        toolbar.setObjectName("SelfAligningPlatenWorkspaceToolbar")
        row = QHBoxLayout(toolbar)
        row.setContentsMargins(3, 1, 3, 1)
        row.setSpacing(3)
        for key, _, title in self.PANEL_SPECS:
            button = QToolButton(toolbar)
            button.setText(key.upper())
            button.setCheckable(True)
            button.setChecked(True)
            button.setAutoRaise(True)
            button.setFixedHeight(25)
            button.setToolTip(title)
            button.toggled.connect(lambda visible, k=key: self.mdi_area.show_panel(k, visible))
            row.addWidget(button)
            self._buttons[key] = button

        self.layout_button = QToolButton(toolbar)
        self.layout_button.setText("Схема ▦")
        self.layout_button.setAutoRaise(True)
        self.layout_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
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
            ("grid", "Четыре окна 2×2"),
            ("focus_3d", "3D крупно · остальные слева"),
            ("focus_a", "Вид A крупно · остальные справа"),
            ("row", "Все окна в один ряд"),
            ("column", "Все окна в один столбец"),
        ):
            preview = LayoutPreviewButton(mode, label, self.layout_menu, panel_keys=("a", "b", "c", "d"))
            action = QWidgetAction(self.layout_menu)
            action.setDefaultWidget(preview)
            self.layout_menu.addAction(action)
            preview.clicked.connect(lambda _checked=False, choice=mode: self.choose_layout(choice))
            self._previews[mode] = preview

        root.addWidget(toolbar)
        root.addWidget(self.mdi_area, 1)
        for key, kind, title in self.PANEL_SPECS:
            panel = SelfAligningPlatenViewPanel(kind, title, self.mdi_area)
            self.panels[key] = panel
            self.mdi_area.add_panel(key, panel, title=title, initial_visible=True, closable=True)
        self.mdi_area.panel_visibility_changed.connect(self._sync_button)
        self.mdi_area.layout_choice_changed.connect(self._sync_layout)
        self._build_windows_menu()
        self._sync_layout(self.mdi_area.layout_choice)

    def _build_windows_menu(self):
        self.windows_menu.clear()
        for key, _, title in self.PANEL_SPECS:
            action = QAction(title, self.windows_menu)
            action.triggered.connect(lambda _checked=False, k=key: self.mdi_area.show_panel(k, True))
            self.windows_menu.addAction(action)
        self.windows_menu.addSeparator()
        for label, callback in (
            ("Показать все", self.mdi_area.restore_all),
            ("Свернуть все", self.mdi_area.minimize_all),
            ("Разложить каскадом", self.mdi_area.cascade),
        ):
            action = QAction(label, self.windows_menu)
            action.triggered.connect(callback)
            self.windows_menu.addAction(action)

    def choose_layout(self, mode):
        self.mdi_area.set_layout_choice(mode)
        self._sync_layout(mode)
        self.layout_menu.close()

    def _sync_layout(self, mode):
        for key, widget in self._previews.items():
            widget.set_selected(key == mode)

    def _sync_button(self, key, visible):
        button = self._buttons.get(key)
        if button is not None:
            button.blockSignals(True)
            button.setChecked(bool(visible))
            button.blockSignals(False)

    def set_result(self, result):
        for panel in self.panels.values():
            panel.set_result(result)

    def set_theme(self, theme):
        self._theme = apply_widget_palette(self, theme)
        for panel in self.panels.values():
            panel.set_theme(self._theme)

    def finalize(self):
        if self._finalized:
            return
        self._finalized = True
        for panel in self.panels.values():
            panel.finalize()
