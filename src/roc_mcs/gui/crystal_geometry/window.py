"""Окно расчёта ориентации и 3D-визуализации условий дифракции."""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
from PyQt6 import QtWidgets
from PyQt6.QtCore import QEvent, QSize, Qt
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPushButton, QScrollArea, QSpinBox,
    QSplitter, QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget,
)

from roc_mcs.theory.crystals import available_crystal_models, get_crystal_model, CA_F2_FLUORITE
from roc_mcs.diffraction_geometry.kinematics import (
    MotorAxis, apply_motor_angles, assess_surface_path, build_cell_geometry,
    build_surface_orientation, calculate_geometry, solve_motor_angles,
)
from roc_mcs.diffraction_geometry.attenuation import (
    beam_attenuation_factors, calculate_material_attenuation,
)
from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.roi_explorer.theme import apply_theme as apply_roi_theme, resolve_theme, theme_colors
from .tools_widget import CrystalGeometryToolsWidget
from .vtk_scene import CrystalGeometryScene

_LOGGER = logging.getLogger(__name__)


def _rebase_vtk_mouse_move(interactor, previous_position):
    """Синхронизировать предыдущую точку drag до обработки движения камерой."""
    if interactor is None or previous_position is None:
        return None
    try:
        style = interactor.GetInteractorStyle()
        if style is None or int(style.GetState()) == 0:
            return None
        current = tuple(map(int, interactor.GetEventPosition()))
        interactor.SetLastEventPosition(*map(int, previous_position))
        return current
    except Exception:
        _LOGGER.debug("Не удалось синхронизировать позицию указателя VTK", exc_info=True)
        return None


class CrystalGeometryPlannerWindow(QMainWindow):
    """Планировщик использует только параметры ячейки и явно заданную кинематику."""

    def __init__(self, parent=None, model_id: str = "caf2_fluorite", lattice_a_A: float = 5.4635, wavelength_A: float = 0.7093000):
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._theme = resolve_theme(parent if parent is not None else self)
        self._applying_theme = False
        self.setProperty("rocMcsTheme", self._theme)
        self._scene = None
        self._qvtk = None
        self._last_export: dict | None = None
        self.setWindowTitle("Crystal Geometry Planner · ROC-MCS")
        self.resize(1380, 900)
        self.setMinimumSize(1080, 700)
        self._build_ui()
        self.set_context(model_id, lattice_a_A, wavelength_A)

    @staticmethod
    def _dspin(minimum, maximum, value, decimals=5, step=None, suffix="", width=88):
        widget = QDoubleSpinBox()
        widget.setRange(float(minimum), float(maximum))
        widget.setDecimals(int(decimals))
        widget.setValue(float(value))
        widget.setKeyboardTracking(False)
        widget.setAccelerated(True)
        widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
        widget.setFixedSize(int(width), 21)
        if step is not None:
            widget.setSingleStep(float(step))
        if suffix:
            widget.setSuffix(suffix)
        return widget

    @staticmethod
    def _ispin(minimum, maximum, value, width=44):
        widget = QSpinBox()
        widget.setRange(int(minimum), int(maximum))
        widget.setValue(int(value))
        widget.setKeyboardTracking(False)
        widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
        widget.setFixedSize(int(width), 21)
        return widget

    def _build_ui(self):
        root = QWidget(self)
        root.setObjectName("crystalGeometryRoot")
        root.setAutoFillBackground(True)
        root.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(5)

        splitter = QSplitter(Qt.Orientation.Horizontal, root)
        splitter.setObjectName("geometryMainSplitter")
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter, 1)

        scroll = QScrollArea(splitter)
        scroll.setObjectName("geometryControlsScroll")
        scroll.setAutoFillBackground(True)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(315)
        scroll.setMaximumWidth(350)
        controls = QWidget()
        controls.setObjectName("geometryControls")
        controls.setAutoFillBackground(True)
        controls.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        controls.setMaximumWidth(340)
        form_root = QVBoxLayout(controls)
        form_root.setContentsMargins(3, 3, 5, 3)
        form_root.setSpacing(4)
        scroll.setWidget(controls)
        scroll.viewport().setAutoFillBackground(True)
        scroll.viewport().setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._build_crystal_group(form_root)
        self._build_reflection_group(form_root)
        self._build_surface_group(form_root)
        self._build_goniometer_group(form_root)
        self._build_display_group(form_root)
        form_root.addStretch(1)

        right = QWidget(splitter)
        right.setObjectName("geometryVisualizationPanel")
        right.setAutoFillBackground(True)
        right.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(2, 2, 2, 2)
        right_layout.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(1, 0, 1, 0)
        top.setSpacing(6)
        self.status_label = QLabel("Готово к расчёту")
        self.status_label.setObjectName("geometryStatus")
        self.status_label.setWordWrap(True)
        top.addWidget(self.status_label, 1)
        self.calculate_button = QPushButton("Рассчитать и показать")
        self.calculate_button.setObjectName("geometryCalculateButton")
        self.calculate_button.clicked.connect(self.calculate)
        top.addWidget(self.calculate_button)
        self.export_button = QPushButton("Экспорт JSON…")
        self.export_button.clicked.connect(self.export_json)
        self.export_button.setEnabled(False)
        top.addWidget(self.export_button)
        self.theme_button = QToolButton(right)
        self.theme_button.setObjectName("crystalGeometryThemeToggle")
        self.theme_button.setAutoRaise(True)
        self.theme_button.setIconSize(QSize(16, 16))
        self.theme_button.setFixedSize(28, 28)
        self.theme_button.setToolTip("Переключить тему Crystal Geometry Planner")
        self.theme_button.setAccessibleName("Переключить тему Crystal Geometry Planner")
        self.theme_button.clicked.connect(self._toggle_theme)
        top.addWidget(self.theme_button)
        right_layout.addLayout(top)

        self.tools_widget = CrystalGeometryToolsWidget(right)
        right_layout.addWidget(self.tools_widget)
        self.tools_widget.set_scene_available(False)

        try:
            import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
            import vtkmodules.vtkInteractionStyle  # noqa: F401
            import vtkmodules.qt as vtk_qt
            vtk_qt.PyQtImpl = "PyQt6"
            from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

            class _TrackedQVTK(QVTKRenderWindowInteractor):
                """QVTK-адаптер с тем же управлением drag, что и ROI Explorer."""
                def __init__(self, parent=None):
                    super().__init__(parent)
                    self._roc_finalized = False
                    self._roc_mouse_move_dispatch = False
                    self._roc_drag_previous_vtk_position = None

                def _setEventInformation(self, x, y, ctrl, shift, key, repeat=0, keysum=None):
                    super()._setEventInformation(x, y, ctrl, shift, key, repeat, keysum)
                    if self._roc_mouse_move_dispatch:
                        self._roc_drag_previous_vtk_position = _rebase_vtk_mouse_move(
                            self._Iren, self._roc_drag_previous_vtk_position
                        )

                def mousePressEvent(self, event):
                    self._roc_drag_previous_vtk_position = None
                    style = None
                    try:
                        style = self._Iren.GetInteractorStyle()
                        if style is not None and int(style.GetState()) != 0:
                            style.StopState()
                            style.ReleaseFocus()
                    except Exception:
                        _LOGGER.debug("Не удалось восстановить состояние drag VTK", exc_info=True)
                    super().mousePressEvent(event)
                    try:
                        if style is not None and int(style.GetState()) != 0:
                            self._roc_drag_previous_vtk_position = tuple(
                                map(int, self._Iren.GetEventPosition())
                            )
                    except Exception:
                        self._roc_drag_previous_vtk_position = None
                        _LOGGER.debug("Не удалось зафиксировать начало drag VTK", exc_info=True)

                def mouseMoveEvent(self, event):
                    self._roc_mouse_move_dispatch = True
                    try:
                        super().mouseMoveEvent(event)
                    finally:
                        self._roc_mouse_move_dispatch = False

                def mouseReleaseEvent(self, event):
                    try:
                        super().mouseReleaseEvent(event)
                    finally:
                        self._roc_drag_previous_vtk_position = None

                def closeEvent(self, event):
                    if not self._roc_finalized:
                        self._roc_finalized = True
                        try:
                            timer = getattr(self, "_Timer", None)
                            if timer is not None:
                                timer.stop()
                        except RuntimeError:
                            pass
                        super().closeEvent(event)
                    event.accept()

            self._qvtk = _TrackedQVTK(right)
            self._qvtk.setObjectName("crystalGeometryVTKView")
            right_layout.addWidget(self._qvtk, 1)
            render_window = self._qvtk.GetRenderWindow()
            try:
                # Эти параметры должны быть заданы до создания OpenGL-контекста.
                render_window.SetAlphaBitPlanes(1)
                render_window.SetMultiSamples(0)
            except Exception:
                _LOGGER.debug("Depth peeling недоступен на данном render window", exc_info=True)
            self._qvtk.Initialize()
            self._scene = CrystalGeometryScene(
                render_window, self._qvtk._Iren, theme=self._theme
            )
            self.tools_widget.reset_view_requested.connect(self._scene.fit_view)
            self.tools_widget.camera_axis_direction_requested.connect(self._scene.set_camera_axis)
            self.tools_widget.perspective_view_requested.connect(self._scene.set_perspective_view)
            self.tools_widget.orthographic_view_requested.connect(self._scene.set_orthographic_view)
            self.tools_widget.lab_axes_toggled.connect(self._scene.set_lab_axes_visible)
            self.tools_widget.crystal_axes_toggled.connect(self._scene.set_crystal_axes_visible)
            self.tools_widget.planes_extended_toggled.connect(self._scene.set_planes_extended)
            self.tools_widget.set_axes_state(lab=True, crystal=False)
            self.tools_widget.set_projection_state(perspective=True)
            self.tools_widget.set_planes_extended(True)
            self.tools_widget.set_scene_available(True)
        except Exception as exc:
            self._qvtk = None
            self._scene = None
            placeholder = QLabel(f"Не удалось инициализировать VTK/Qt: {exc}")
            placeholder.setWordWrap(True)
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            right_layout.addWidget(placeholder, 1)

        self.result_text = QtWidgets.QPlainTextEdit(right)
        self.result_text.setObjectName("geometryResultText")
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumBlockCount(200)
        self.result_text.setMinimumHeight(92)
        self.result_text.setMaximumHeight(150)
        self.result_text.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        right_layout.addWidget(self.result_text)

        splitter.addWidget(scroll)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([325, 1000])
        self._apply_theme()

    def _toggle_theme(self):
        self._apply_theme("dark" if self._theme == "light" else "light")

    def _apply_theme(self, theme=None):
        """Применить тему ROI Explorer ко всему окну, включая все его поверхности."""
        if self._applying_theme:
            return
        self._applying_theme = True
        try:
            requested = str(theme or self._theme or "light").lower()
            if requested not in {"light", "dark"}:
                requested = "light"

            # Общая функция ROI Explorer задаёт полную Qt-палитру, типографику,
            # поля ввода, таблицы, меню, подсказки, кнопки и popup-виджеты.
            self._theme = apply_roi_theme(self, requested)
            app = QtWidgets.QApplication.instance()
            if app is not None:
                app.setProperty("rocMcsTheme", self._theme)

            colors = theme_colors(self._theme)
            icon_name = "theme_moon.svg" if self._theme == "light" else "theme_sun.svg"
            self.theme_button.setIcon(
                svg_icon(ICON_DIR / icon_name, color=colors["text"], widget=self.theme_button)
            )
            target = "тёмную" if self._theme == "light" else "светлую"
            self.theme_button.setToolTip(f"Переключить Crystal Geometry Planner на {target} тему")
            self.theme_button.setAccessibleName(self.theme_button.toolTip())

            # Локальные стили задают только компоновку и поверхности именно этого
            # окна. Базовый QSS ROI Explorer сохраняется и не заменяется частичной
            # таблицей стилей (из-за чего ранее часть панелей оставалась светлой).
            local_qss = f"""
                QMainWindow {{ background:{colors['window']}; color:{colors['text']}; }}
                QWidget#crystalGeometryRoot,
                QWidget#geometryControls,
                QWidget#geometryVisualizationPanel {{
                    background:{colors['window']}; color:{colors['text']};
                }}
                QSplitter#geometryMainSplitter {{ background:{colors['window']}; }}
                QScrollArea#geometryControlsScroll {{
                    background:{colors['window']}; border:0;
                }}
                QScrollArea#geometryControlsScroll QWidget#qt_scrollarea_viewport {{
                    background:{colors['window']}; border:0;
                }}
                QWidget#geometryControls QLabel {{ font-size:9px; color:{colors['text']}; }}
                QGroupBox {{ font-size:9px; font-weight:650; color:{colors['text']};
                    background:transparent; border:1px solid {colors['border']};
                    border-radius:4px; margin-top:7px; padding-top:5px; }}
                QGroupBox::title {{ subcontrol-origin:margin; left:7px; padding:0 3px; }}
                QLabel {{ color:{colors['text']}; background:transparent; }}
                QLabel#geometryHelp {{ color:{colors['muted']}; }}
                QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit,
                QTextEdit, QTableWidget, QTreeWidget, QListWidget {{
                    background:{colors['base']}; color:{colors['text']};
                    border:1px solid {colors['border']}; border-radius:3px;
                    selection-background-color:{colors['highlight']};
                    selection-color:{colors['highlight_text']};
                }}
                QComboBox QAbstractItemView, QAbstractItemView {{
                    background:{colors['base']}; color:{colors['text']};
                    border:1px solid {colors['border']}; outline:0;
                    selection-background-color:{colors['highlight']};
                    selection-color:{colors['highlight_text']};
                }}
                QHeaderView::section {{ padding:2px 4px; font-size:8px;
                    background:{colors['button']}; color:{colors['text']};
                    border:0; border-right:1px solid {colors['border']};
                    border-bottom:1px solid {colors['border']}; }}
                QTableWidget {{ font-size:8px; gridline-color:{colors['border']};
                    alternate-background-color:{colors['alternate']}; }}
                QTableWidget::item {{ color:{colors['text']}; }}
                QTableWidget::item:selected {{ background:{colors['highlight']};
                    color:{colors['highlight_text']}; }}
                QCheckBox, QRadioButton {{ color:{colors['text']}; background:transparent; }}
                QCheckBox::indicator, QRadioButton::indicator {{
                    width:12px; height:12px; background:{colors['base']};
                    border:1px solid {colors['border']}; border-radius:2px;
                }}
                QCheckBox::indicator:checked, QRadioButton::indicator:checked {{
                    background:{colors['highlight']}; border-color:{colors['highlight']};
                }}
                QPushButton {{ min-height:22px; max-height:24px; padding:1px 7px;
                    font-size:9px; background:{colors['button']};
                    color:{colors['button_text']}; border:1px solid {colors['border']};
                    border-radius:4px; }}
                QPushButton:hover {{ background:{colors['hover']}; }}
                QPushButton:disabled {{ color:{colors['muted']};
                    background:{colors['window']}; border-color:{colors['border']}; }}
                QLabel#geometryStatus {{ padding:4px 7px; border-radius:3px;
                    background:{colors['alternate']}; color:{colors['text']}; }}
                QToolButton#crystalGeometryThemeToggle {{
                    background:transparent; color:{colors['text']}; border:0; padding:2px;
                }}
                QToolButton#crystalGeometryThemeToggle:hover {{
                    background:{colors['hover']}; border-radius:4px;
                }}
                QToolTip {{ background:{colors['base']}; color:{colors['text']};
                    border:1px solid {colors['border']}; padding:3px; }}
                QSplitter::handle {{ background:{colors['border']}; }}
                QSplitter::handle:hover {{ background:{colors['highlight']}; }}
                QScrollBar:vertical {{ background:transparent; width:7px; margin:2px 1px; }}
                QScrollBar::handle:vertical {{ background:{colors['border']};
                    min-height:28px; border-radius:3px; }}
                QScrollBar::handle:vertical:hover {{ background:{colors['muted']}; }}
                QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                    height:0; background:transparent;
                }}
                QScrollBar:horizontal {{ background:transparent; height:7px; margin:1px 2px; }}
                QScrollBar::handle:horizontal {{ background:{colors['border']};
                    min-width:28px; border-radius:3px; }}
                QScrollBar::handle:horizontal:hover {{ background:{colors['muted']}; }}
                QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
                    width:0; background:transparent;
                }}
            """
            self.setStyleSheet(f"{self.styleSheet()}\n{local_qss}".strip())
            self.setAutoFillBackground(True)
            self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            for surface in (self.centralWidget(), self.findChild(QWidget, "geometryControls"),
                            self.findChild(QWidget, "geometryVisualizationPanel")):
                if surface is not None:
                    surface.setAutoFillBackground(True)
                    surface.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            self.tools_widget.apply_theme(self._theme)
            if self._scene is not None:
                self._scene.set_theme(self._theme)
        finally:
            self._applying_theme = False

    def changeEvent(self, event):
        super().changeEvent(event)
        if self._applying_theme or event.type() not in (
            QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange
        ):
            return
        app = QtWidgets.QApplication.instance()
        requested = app.property("rocMcsTheme") if app is not None else None
        if str(requested).lower() in {"light", "dark"} and str(requested).lower() != self._theme:
            self._apply_theme(str(requested).lower())

    def _group(self, layout, title):
        box = QGroupBox(title)
        layout.addWidget(box)
        form = QFormLayout(box)
        form.setContentsMargins(7, 5, 7, 6)
        form.setHorizontalSpacing(5)
        form.setVerticalSpacing(3)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        return box, form

    def _build_crystal_group(self, layout):
        box, form = self._group(layout, "КРИСТАЛЛИЧЕСКАЯ ЯЧЕЙКА")
        self.model_combo = QComboBox(box)
        self._crystal_form = form
        try: models = available_crystal_models()
        except Exception: models = ((CA_F2_FLUORITE.model_id, CA_F2_FLUORITE.display_name),)
        for model_id, name in models: self.model_combo.addItem(name, model_id)
        self.model_combo.setFixedHeight(22); self.model_combo.setMaximumWidth(205)
        form.addRow("Модель:", self.model_combo)
        self.cell_label = QLabel("—"); self.cell_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse); self.cell_label.setWordWrap(True); self.cell_label.setStyleSheet("font-size:8px;"); form.addRow("Ячейка:", self.cell_label)
        self.lattice_a = self._dspin(0.1, 100.0, 5.4635, 6, 0.0001, " Å", 88)
        self.lattice_a.setToolTip("Переопределение единственного параметра a кубической ячейки встроенной модели CaF₂.")
        self.lattice_a_label = QLabel("a (CaF₂):", box)
        self._lattice_a_row = form.rowCount()
        form.addRow(self.lattice_a_label, self.lattice_a)
        self.model_combo.currentIndexChanged.connect(self._update_cell_description)
        self.lattice_a.valueChanged.connect(self._update_cell_description)

    def _build_reflection_group(self, layout):
        box, form = self._group(layout, "РЕФЛЕКС И ДИФРАКЦИОННАЯ ГЕОМЕТРИЯ")
        hkl_row = QWidget(box); row = QHBoxLayout(hkl_row); row.setContentsMargins(0,0,0,0); self.h_spin = self._ispin(-30,30,2,40); self.k_spin = self._ispin(-30,30,2,40); self.l_spin = self._ispin(-30,30,0,40)
        for label, spin in (("h",self.h_spin),("k",self.k_spin),("l",self.l_spin)): row.addWidget(QLabel(label)); row.addWidget(spin)
        form.addRow("HKL:", hkl_row)
        self.wavelength = self._dspin(0.01, 100.0, 0.7093, 7, 0.00001, " Å", 88); form.addRow("λ:", self.wavelength)
        self.detector_azimuth = self._dspin(-180,180,0,4,0.1,"°", 80); self.detector_azimuth.setToolTip("Азимут выхода: kf=(cos 2θ, sin 2θ cos η, sin 2θ sin η), ki=(1,0,0). Лабораторный базис правый."); form.addRow("Азимут η:", self.detector_azimuth)
        self.auto_two_theta = QCheckBox("Авто · Брэгг")
        self.auto_two_theta.setChecked(True)
        self.auto_two_theta.setToolTip(
            "Для прогноза доступности рефлекса: 2θ рассчитывается из d(hkl). "
            "Это не независимая проверка измерения. Для проверки конкретного пика "
            "отключите режим и введите экспериментальный 2θ для выбранного пикселя детектора."
        )
        form.addRow("Угол детектора:", self.auto_two_theta)
        self.two_theta = self._dspin(0.001,180.0,20.0,6,0.001,"°", 80); self.two_theta.setEnabled(False); form.addRow("Заданный 2θ:", self.two_theta)
        self.auto_two_theta.toggled.connect(lambda checked: self.two_theta.setEnabled(not checked))

    def _build_surface_group(self, layout):
        box, form = self._group(layout, "СРЕЗ И НАЧАЛЬНАЯ ПОСАДКА")
        self.cut_spins = [self._ispin(-30,30,v,40) for v in (0,0,1)]; self.ref_spins = [self._ispin(-30,30,v,40) for v in (1,0,0)]
        form.addRow("Срез hₛkₛlₛ:", self._triple_widget(self.cut_spins)); form.addRow("[uvw] в срезе:", self._triple_widget(self.ref_spins))
        self.normal_spins = [self._dspin(-1,1,v,4,0.01,"",56) for v in (-1,0,0)]; form.addRow("n держателя · LAB:", self._triple_widget(self.normal_spins))
        self.surface_azimuth = self._dspin(-180,180,0,4,0.1,"°", 80); form.addRow("Азимут φ:", self.surface_azimuth)
        self.miscut_x = self._dspin(-45,45,0,4,0.01,"°",70); self.miscut_y = self._dspin(-45,45,0,4,0.01,"°",70)
        self.miscut_x.setToolTip("Положительный поворот кристалла вокруг Xₛ по правилу правой руки. Применяется первым."); self.miscut_y.setToolTip("Положительный поворот кристалла вокруг Yₛ по правилу правой руки. Применяется после Xₛ.")
        miscut_row = QWidget(); miscut_layout = QHBoxLayout(miscut_row); miscut_layout.setContentsMargins(0,0,0,0); miscut_layout.addWidget(QLabel("Xₛ:")); miscut_layout.addWidget(self.miscut_x); miscut_layout.addWidget(QLabel("Yₛ:")); miscut_layout.addWidget(self.miscut_y); miscut_layout.addStretch(1); form.addRow("Закос кристалла:", miscut_row)
        note = QLabel("[uvw] — направление прямой решётки в (hkl): hu+kv+lw=0. Нормаль вычисляется по A⁻ᵀh. LAB-нормаль — физическая нормаль держателя к падающему пучку; n·kᵢ<0. Закос задаётся наклонами кристалла относительно держателя."); note.setWordWrap(True); note.setObjectName("geometryHelp"); form.addRow(note)

    @staticmethod
    def _triple_widget(spins):
        widget = QWidget(); row = QHBoxLayout(widget); row.setContentsMargins(0,0,0,0); row.setSpacing(2)
        for spin in spins: row.addWidget(spin)
        return widget

    def _build_goniometer_group(self, layout):
        box = QGroupBox("КИНЕМАТИКА ГОНИОМЕТРА")
        layout.addWidget(box)
        outer = QVBoxLayout(box)
        outer.setContentsMargins(6, 5, 6, 5)
        outer.setSpacing(3)

        self.motor_table = QTableWidget(0, 7, box)
        self.motor_table.setHorizontalHeaderLabels(["М", "✓", "ось", "СК", "min", "max", "тек."])
        self.motor_table.setToolTip("Тек. — фактический угол перед сканированием и начальное приближение решателя; допустимое перемещение задаётся столбцами min/max.")
        self.motor_table.verticalHeader().setVisible(False)
        self.motor_table.verticalHeader().setDefaultSectionSize(24)
        self.motor_table.setAlternatingRowColors(True)
        self.motor_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.motor_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.motor_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.motor_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.motor_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.motor_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.motor_table.horizontalHeader().setStretchLastSection(False)
        for column, width in enumerate((28, 18, 54, 62, 40, 40, 40)):
            self.motor_table.setColumnWidth(column, width)
        self._motor_rows = []
        for default in (("ω", True, "0,0,1", "Лаб.", -180, 180, 0),
                        ("χ", True, "1,0,0", "Этап", -90, 90, 0),
                        ("φ", False, "0,0,1", "Этап", -180, 180, 0)):
            self._add_motor_row(*default)
        self.motor_table.setFixedHeight(100)
        outer.addWidget(self.motor_table)

        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(3)
        for label, tip, callback, width in (
            ("+", "Добавить ось вращения", lambda: self._add_motor_row(f"μ{len(self._motor_rows)+1}", True, "0,0,1", "Этап", -180, 180, 0), 25),
            ("−", "Удалить выбранную ось", self._remove_motor_row, 25),
            ("↑", "Переместить ось выше (раньше в последовательности)", lambda: self._move_motor_row(-1), 25),
            ("↓", "Переместить ось ниже (позже в последовательности)", lambda: self._move_motor_row(1), 25),
        ):
            button = QPushButton(label, box)
            button.setToolTip(tip)
            button.setFixedSize(width, 21)
            button.clicked.connect(callback)
            actions.addWidget(button)
        actions.addStretch(1)
        outer.addLayout(actions)

        note = QLabel(
            "Лаб. — фиксированная ось; Этап — ось подвижной ступени; "
            "Образец — локальная ось держателя. Порядок строк задаёт порядок вращений. "
            "Начальные оси и пределы — пример, замените их на паспортные данные прибора."
        )
        note.setWordWrap(True)
        note.setStyleSheet("font-size:8px;color:palette(placeholder-text);")
        outer.addWidget(note)

        tol_row = QWidget(box)
        row = QHBoxLayout(tol_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        self.angular_tolerance = self._dspin(1e-5, 5.0, 0.01, 5, 0.001, "°", 74)
        row.addWidget(QLabel("Допуск ориентации:"))
        row.addWidget(self.angular_tolerance)
        row.addStretch(1)
        outer.addWidget(tol_row)

    def _add_motor_row(self, name, enabled, axis, frame, lo, hi, current):
        index = len(self._motor_rows)
        self.motor_table.insertRow(index)
        name_edit = QLineEdit(str(name))
        name_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name_edit.setFixedWidth(28)
        self.motor_table.setCellWidget(index, 0, name_edit)
        check = QTableWidgetItem()
        check.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
        check.setCheckState(Qt.CheckState.Checked if enabled else Qt.CheckState.Unchecked)
        check.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        self.motor_table.setItem(index, 1, check)
        axis_edit = QLineEdit(str(axis))
        axis_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        axis_edit.setFixedWidth(54)
        self.motor_table.setCellWidget(index, 2, axis_edit)
        frame_combo = QComboBox()
        frame_combo.addItems(["Лаб.", "Этап", "Образец"])
        frame_combo.setCurrentIndex({"Лаб.": 0, "Этап": 1, "Образец": 2}.get(frame, 0))
        frame_combo.setFixedWidth(62)
        self.motor_table.setCellWidget(index, 3, frame_combo)
        lo_spin = self._dspin(-720, 720, lo, 1, 1, "", 38)
        hi_spin = self._dspin(-720, 720, hi, 1, 1, "", 38)
        cur_spin = self._dspin(-720, 720, current, 1, 1, "", 38)
        cur_spin.setToolTip("Текущий фактический угол / начальное приближение. Решатель может изменить его в пределах min…max.")
        for column, widget in ((4, lo_spin), (5, hi_spin), (6, cur_spin)):
            self.motor_table.setCellWidget(index, column, widget)
        self._motor_rows.append({"name": name_edit, "axis": axis_edit, "frame": frame_combo,
                                 "min": lo_spin, "max": hi_spin, "current": cur_spin})

    def _remove_motor_row(self):
        if not self._motor_rows:
            return
        index = self.motor_table.currentRow()
        index = index if index >= 0 else len(self._motor_rows) - 1
        self.motor_table.removeRow(index)
        self._motor_rows.pop(index)

    def _move_motor_row(self, offset: int):
        source = self.motor_table.currentRow()
        target = source + int(offset)
        if source < 0 or not 0 <= target < len(self._motor_rows):
            return
        values = []
        for i, row in enumerate(self._motor_rows):
            values.append((
                row["name"].text(),
                self.motor_table.item(i, 1).checkState() == Qt.CheckState.Checked,
                row["axis"].text(),
                ("Лаб.", "Этап", "Образец")[row["frame"].currentIndex()],
                row["min"].value(), row["max"].value(), row["current"].value(),
            ))
        moved = values.pop(source)
        values.insert(target, moved)
        self.motor_table.setRowCount(0)
        self._motor_rows = []
        for value in values:
            self._add_motor_row(*value)
        self.motor_table.selectRow(target)

    def _build_display_group(self, layout):
        box, form = self._group(layout, "ОБРАЗЕЦ И ВИЗУАЛИЗАЦИЯ")
        self.mode_combo = QComboBox(); self.mode_combo.addItem("Авто · определить по лучам", "auto"); self.mode_combo.addItem("Отражение", "reflection"); self.mode_combo.addItem("Прохождение", "transmission"); self.mode_combo.setFixedHeight(22); self.mode_combo.setMaximumWidth(205); form.addRow("Схема:", self.mode_combo)
        self.plate_width = self._dspin(0.1,100,5,2,0.1," mm", 88); self.plate_height = self._dspin(0.1,100,5,2,0.1," mm", 88); self.plate_thickness = self._dspin(0.01,20,0.5,2,0.01," mm", 88)
        form.addRow("Ширина:", self.plate_width); form.addRow("Высота:", self.plate_height); form.addRow("Толщина:", self.plate_thickness)

    def _update_cell_description(self, *_):
        try:
            model = get_crystal_model(str(self.model_combo.currentData() or "caf2_fluorite")); lengths = model.unit_cell_parameters_A; angles = model.unit_cell_angles_deg
            if model.model_id == CA_F2_FLUORITE.model_id: lengths = {"a":self.lattice_a.value(),"b":self.lattice_a.value(),"c":self.lattice_a.value()}; angles = {"alpha":90.0,"beta":90.0,"gamma":90.0}
            self.cell_label.setText(f"a={lengths['a']:.6g}, b={lengths['b']:.6g}, c={lengths['c']:.6g} Å\nα={angles['alpha']:.5g}°, β={angles['beta']:.5g}°, γ={angles['gamma']:.5g}°")
            is_builtin_caf2 = model.model_id == CA_F2_FLUORITE.model_id
            self.lattice_a_label.setVisible(is_builtin_caf2)
            self.lattice_a.setVisible(is_builtin_caf2)
            self.lattice_a.setEnabled(is_builtin_caf2)
            if hasattr(self._crystal_form, "setRowVisible"):
                self._crystal_form.setRowVisible(self.lattice_a_label, is_builtin_caf2)
        except Exception as exc:
            self.cell_label.setText(f"Ошибка модели: {exc}")
            self.lattice_a_label.setVisible(False)
            self.lattice_a.setVisible(False)
            if hasattr(self, "_crystal_form") and hasattr(self._crystal_form, "setRowVisible"):
                self._crystal_form.setRowVisible(self.lattice_a_label, False)

    def set_context(self, model_id: str, lattice_a_A: float = 5.4635, wavelength_A: float = 0.7093):
        index = self.model_combo.findData(str(model_id))
        if index < 0: raise ValueError(f"Модель кристалла {model_id!r} недоступна в текущем окружении")
        self.model_combo.setCurrentIndex(index)
        self.lattice_a.setValue(float(lattice_a_A)); self.wavelength.setValue(float(wavelength_A)); self._update_cell_description()

    def _read_motors(self) -> list[MotorAxis]:
        result = []
        for i, row in enumerate(self._motor_rows):
            item = self.motor_table.item(i,1); enabled = item.checkState() == Qt.CheckState.Checked
            try: axis = tuple(float(part.strip()) for part in row["axis"].text().replace(";",",").split(","))
            except ValueError as exc: raise ValueError(f"Мотор {row['name'].text()}: ось должна иметь вид x,y,z") from exc
            if len(axis) != 3: raise ValueError(f"Мотор {row['name'].text()}: ось должна иметь три компоненты")
            result.append(MotorAxis(row["name"].text().strip() or f"motor_{i+1}", axis, ("lab","stage","sample")[row["frame"].currentIndex()], row["min"].value(), row["max"].value(), row["current"].value(), enabled))
        return result

    def _get_cell(self):
        model_id = str(self.model_combo.currentData()); model = get_crystal_model(model_id); lengths = model.unit_cell_parameters_A; angles = model.unit_cell_angles_deg
        if model_id == CA_F2_FLUORITE.model_id: lengths = {"a":self.lattice_a.value(),"b":self.lattice_a.value(),"c":self.lattice_a.value()}; angles = {"alpha":90.0,"beta":90.0,"gamma":90.0}
        cell = build_cell_geometry(tuple(float(lengths[k]) for k in ("a","b","c")), tuple(float(angles[k]) for k in ("alpha","beta","gamma")))
        return model, cell

    def calculate(self):
        try:
            model, cell = self._get_cell(); hkl = (self.h_spin.value(),self.k_spin.value(),self.l_spin.value()); wavelength = self.wavelength.value(); eta = self.detector_azimuth.value(); manual = None if self.auto_two_theta.isChecked() else self.two_theta.value()
            geometry = calculate_geometry(cell, hkl, wavelength, eta, manual)
            surface_hkl = tuple(s.value() for s in self.cut_spins); uvw = tuple(s.value() for s in self.ref_spins); normal_lab = tuple(s.value() for s in self.normal_spins)
            R0, sample_basis = build_surface_orientation(cell, surface_hkl, uvw, normal_lab, self.surface_azimuth.value(), self.miscut_x.value(), self.miscut_y.value()); motors = self._read_motors()
            solution = solve_motor_angles(R0, geometry.g_crystal_Ainv, geometry.q_lab_Ainv, motors, self.angular_tolerance.value(), sample_basis)
            active = [m for m in motors if m.enabled]; R = apply_motor_angles(R0, active, solution.angles_deg, sample_basis); G_lab = R @ geometry.g_crystal_Ainv; q = geometry.q_lab_Ainv
            residual_angle = math.degrees(math.atan2(float(np.linalg.norm(np.cross(G_lab,q))), float(np.dot(G_lab,q)))); surface_n = R @ sample_basis[:,2]; surface_angle = math.degrees(math.acos(float(np.clip(abs(np.dot(G_lab/np.linalg.norm(G_lab),surface_n)), -1,1))))
            surface_path = assess_surface_path(geometry.incident_lab, geometry.exit_lab, surface_n, str(self.mode_combo.currentData()))
            width, height, thickness = self.plate_width.value(), self.plate_height.value(), self.plate_thickness.value()
            plate_dimensions = (width, height, thickness)
            plate_basis_lab = R @ sample_basis
            cell_volume_A3 = abs(float(np.linalg.det(cell.direct_basis_A)))
            attenuation = calculate_material_attenuation(model, cell_volume_A3, wavelength)
            attenuation_data = attenuation.to_dict()
            if attenuation.available:
                try:
                    attenuation_data.update(beam_attenuation_factors(
                        attenuation.linear_attenuation_mm_inv,
                        geometry.incident_lab, geometry.exit_lab,
                        plate_basis_lab, plate_dimensions,
                    ))
                except Exception as exc:
                    attenuation_data["available"] = False
                    attenuation_data["reason"] = f"Не удалось определить путь луча в образце: {exc}"
            snapshot = {
                "cell": cell, "hkl_text": str(hkl), "orientation": R,
                "sample_basis_crystal": sample_basis, "plate_size_mm": plate_dimensions,
                "g_lab": G_lab, "q_lab": q, "incident_lab": geometry.incident_lab,
                "exit_lab": geometry.exit_lab, "surface_normal_lab": surface_n,
                "mode": self.mode_combo.currentText(), "beam_attenuation": attenuation_data,
            }
            if self._scene is not None:
                self._scene.update(snapshot)
            if self.auto_two_theta.isChecked():
                ewald_status = "2θ рассчитан по Брэггу (совпадение |Q| и |G| задано расчётом, не независимая проверка)"
            else:
                ewald_status = "|Q| = |G|: условие Эвальда выполнено" if geometry.ewald_satisfied else "|Q| ≠ |G|: измеренная геометрия не совпадает с d(hkl)"
            status_parts = ["Ориентация достижима" if solution.orientation_reachable else "Ориентация недостижима в заданных диапазонах", ewald_status, surface_path.message]
            self.status_label.setText(" · ".join(status_parts))
            status_color = theme_colors(self._theme)["roi_hover"] if solution.orientation_reachable and geometry.ewald_satisfied and surface_path.compatible else theme_colors(self._theme)["muted"]
            self.status_label.setStyleSheet(f"color:{status_color};")
            motor_lines = [f"{m.name}: {angle:+.6f}°" for m, angle in zip(active, solution.angles_deg)] or ["Активные моторы отсутствуют"]
            multiplicity = "Решение может быть неединственным: число активных осей > 2." if len(active) > 2 else ""
            attenuation_lines = []
            if attenuation.available:
                attenuation_lines = [
                    "Ослабление пучка (XrayLib, узкопучковая оценка):",
                    f"E = {attenuation.energy_keV:.8g} keV; состав ячейки = {attenuation.formula_cell}; ρ = {attenuation.density_g_cm3:.8g} g/cm³",
                    f"μ/ρ = {attenuation.mass_attenuation_cm2_g:.8g} cm²/g; μ = {attenuation.linear_attenuation_mm_inv:.8g} mm⁻¹",
                    f"Входной путь = {attenuation_data['incident_path_mm']:.6g} mm; Tвх = {attenuation_data['incident_transmission']:.7g}",
                    f"Выходной путь = {attenuation_data['exit_path_mm']:.6g} mm; Tвых = {attenuation_data['exit_transmission']:.7g}",
                    f"Фактор поглощения для центральной точки рассеяния exp[-μ(sвх+sвых)] = {attenuation_data['combined_absorption_factor']:.7g}",
                    "Цветовой градиент контрастно усилен; приведённые T — точные экспоненциальные передачи.",
                    "Это только ослабление вдоль центральной траектории; структурный фактор, отражательная способность и динамическая дифракция не моделируются.",
                ]
            else:
                attenuation_lines = [f"Физическое ослабление не рассчитано: {attenuation.reason or 'нет необходимых данных'}."]
            result_lines = [
                f"Материал: {model.display_name}", f"Рефлекс: {hkl}    d = {geometry.d_A:.9g} Å",
                f"λ = {wavelength:.9g} Å    θB = {geometry.theta_bragg_deg:.8f}°    2θB = {geometry.two_theta_bragg_deg:.8f}°",
                f"2θ детектора = {geometry.two_theta_used_deg:.8f}°    η = {eta:.5f}°",
                f"|G| = {geometry.g_magnitude_Ainv:.10g} Å⁻¹    |Q| = {geometry.q_magnitude_Ainv:.10g} Å⁻¹",
                f"Относительное несовпадение модулей = {geometry.relative_magnitude_error:.6g}",
                f"Проверка |Q|=|G|: {'по построению (авто 2θ)' if self.auto_two_theta.isChecked() else ('пройдена' if geometry.ewald_satisfied else 'не пройдена по измеренному 2θ')}",
                f"Угловая невязка G_lab ↔ Q_lab = {residual_angle:.8f}° (допуск {self.angular_tolerance.value():g}°)",
                f"Угол между нормалью поверхности и G = {surface_angle:.5f}°",
                f"n·kᵢ = {surface_path.incident_normal_cosine:+.6f}; n·k_f = {surface_path.exit_normal_cosine:+.6f}",
                f"Путь луча: {surface_path.message}", "", *attenuation_lines,
                "", "Расчётные положения моторов:", *motor_lines, "", multiplicity,
                "Геометрическая достижимость не означает ненулевой структурный фактор или измеримую интенсивность.",
            ]
            self.result_text.setPlainText("\n".join(result_lines))
            self._last_export = {"model_id":model.model_id,"model_name":model.display_name,"cell_lengths_A":cell.cell_lengths_A,"cell_angles_deg":cell.cell_angles_deg,"direct_basis_A":cell.direct_basis_A.tolist(),"reciprocal_basis_Ainv":cell.reciprocal_basis_Ainv.tolist(),"hkl":hkl,"wavelength_A":wavelength,"d_A":geometry.d_A,"theta_bragg_deg":geometry.theta_bragg_deg,"surface_hkl":surface_hkl,"in_plane_uvw":uvw,"surface_normal_lab_input":normal_lab,"surface_azimuth_deg":self.surface_azimuth.value(),"miscut_x_deg":self.miscut_x.value(),"miscut_y_deg":self.miscut_y.value(),"detector_azimuth_deg":eta,"two_theta_bragg_deg":geometry.two_theta_bragg_deg,"two_theta_used_deg":geometry.two_theta_used_deg,"ewald_satisfied":geometry.ewald_satisfied,"q_magnitude_Ainv":geometry.q_magnitude_Ainv,"g_magnitude_Ainv":geometry.g_magnitude_Ainv,"relative_magnitude_error":geometry.relative_magnitude_error,"surface_path":{"mode":surface_path.mode,"incident_normal_cosine":surface_path.incident_normal_cosine,"exit_normal_cosine":surface_path.exit_normal_cosine,"compatible":surface_path.compatible,"message":surface_path.message},"motors":[{"name":m.name,"axis":m.axis,"frame":m.frame,"enabled":m.enabled,"limits_deg":[m.minimum_deg,m.maximum_deg],"start_deg":m.current_deg,"solution_deg":next((a for am,a in zip(active,solution.angles_deg) if am is m),None)} for m in motors],"orientation_error_deg":residual_angle,"angular_tolerance_deg":self.angular_tolerance.value(),"angle_surface_normal_to_G_deg":surface_angle,"orientation_reachable":solution.orientation_reachable,"orientation_matrix_zero_crystal_to_lab":R0.tolist(),"orientation_matrix_crystal_to_lab":R.tolist(),"sample_basis_crystal":sample_basis.tolist(),"incident_lab":geometry.incident_lab.tolist(),"exit_lab":geometry.exit_lab.tolist(),"g_lab_Ainv":G_lab.tolist(),"q_lab_Ainv":q.tolist(),"solver_evaluations":solution.evaluations,"solver_message":solution.message,"plate_size_mm":{"width":width,"height":height,"thickness":thickness},"attenuation":attenuation_data,"visualization_mode":str(self.mode_combo.currentData()),"conventions":{"incident_beam_lab":[1,0,0],"detector_exit_direction":"(cos(2theta), sin(2theta) cos(eta), sin(2theta) sin(eta))","reciprocal_basis":"2*pi*A^(-T)","motor_sequence":"table order; lab axes are fixed; stage axes follow previous stage rotations; sample axes use R C R_axis C^T"}}
            self.export_button.setEnabled(True)
        except Exception as exc:
            self.status_label.setText(f"Ошибка расчёта: {exc}")
            self.status_label.setStyleSheet(f"color:{theme_colors(self._theme)['text']};")
            self.result_text.setPlainText(str(exc))
            self.export_button.setEnabled(False)

    def export_json(self):
        if not self._last_export: return
        path, _ = QFileDialog.getSaveFileName(self,"Экспорт расчёта геометрии",str(Path.home()/"crystal_geometry.json"),"JSON (*.json)")
        if not path: return
        try: Path(path).write_text(json.dumps(self._last_export,ensure_ascii=False,indent=2),encoding="utf-8"); self.status_label.setText(f"Результат сохранён: {path}")
        except OSError as exc: QMessageBox.critical(self,"Ошибка экспорта",str(exc))


    def closeEvent(self, event):
        if self._scene is not None:
            self._scene.close()
            self._scene = None
        if self._qvtk is not None:
            self._qvtk.close()
            self._qvtk = None
        super().closeEvent(event)
