"""Interactive detector-map simulator for an ideal, undeformed single crystal.

The GUI deliberately separates the numerical ray-bundle model from Qt state.
The worker receives immutable parameter dataclasses and returns a complete
SimulationResult; all rendering and interaction stay on the GUI thread.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import logging
import math
from pathlib import Path
import re
import sys

import numpy as np
from PyQt6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QScrollArea, QSpinBox, QSplitter,
    QToolButton, QMenu, QWidgetAction, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from roc_mcs.diffraction_geometry.ideal_beam_simulator import (
    BeamParameters, DetectorParameters, GoniometerParameters, SampleParameters,
    SimulationParameters, SimulationResult, estimate_rotation_sensitivity,
    simulate_ideal_crystal_detector,
)
from roc_mcs.diffraction_geometry.kinematics import build_cell_geometry
from roc_mcs.gui.roi_explorer.map_plot_widget import MapPlotWidget
from roc_mcs.gui.roi_explorer.plot_workspace_widget import (
    LayoutPreviewButton, PlotMdiArea,
)
from roc_mcs.gui.roi_explorer.plot_display_settings import load_plot_display_settings
from roc_mcs.gui.roi_explorer.theme import (
    apply_theme as apply_roi_theme, resolve_theme, theme_colors,
)
from roc_mcs.theory.crystals import available_crystal_models, get_crystal_model

_LOGGER = logging.getLogger(__name__)


class _WorkerSignals(QObject):
    finished = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)


class _SimulationWorker(QRunnable):
    def __init__(self, generation: int, cell, parameters: SimulationParameters):
        super().__init__()
        self.generation = int(generation)
        self.cell = cell
        self.parameters = parameters
        self.signals = _WorkerSignals()

    def run(self) -> None:
        try:
            result = simulate_ideal_crystal_detector(self.cell, self.parameters)
        except Exception as exc:  # surfaced in the GUI, with traceback in log
            _LOGGER.exception("Ideal crystal detector simulation failed")
            self.signals.failed.emit(self.generation, f"{type(exc).__name__}: {exc}")
        else:
            self.signals.finished.emit(self.generation, result)


class RockingSimulatorWindow(QMainWindow):
    """Two-dimensional rocking-curve imaging simulator for an ideal crystal."""

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self._theme = resolve_theme(parent if parent is not None else self)
        self.setProperty("rocMcsTheme", self._theme)
        self.setWindowTitle("Rocking-Curve Imaging Simulator · ROC-MCS")
        self.resize(1540, 980)
        self.setMinimumSize(1180, 760)

        self._thread_pool = QThreadPool(self)
        self._thread_pool.setMaxThreadCount(1)
        self._active_worker: _SimulationWorker | None = None
        self._generation = 0
        self._result: SimulationResult | None = None
        self._cell = None
        self._parameters: SimulationParameters | None = None
        self._model_id = "alpha_quartz_metric"
        self._geometry_view = None
        self._geometry_view_widget = None
        self._curve_marker = None
        self._current_frame = 0
        self._last_config: dict | None = None

        self._build_ui()
        self._populate_crystal_models()
        self._apply_theme()
        QTimer.singleShot(250, self.simulate)

    # ------------------------------------------------------------------ UI
    @staticmethod
    def _dspin(minimum, maximum, value, decimals=4, step=None, suffix="", width=88):
        widget = QDoubleSpinBox()
        widget.setRange(float(minimum), float(maximum))
        widget.setDecimals(int(decimals))
        widget.setValue(float(value))
        widget.setKeyboardTracking(False)
        widget.setAccelerated(True)
        widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        widget.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        widget.setFixedWidth(int(width))
        if step is not None:
            widget.setSingleStep(float(step))
        if suffix:
            widget.setSuffix(suffix)
        return widget

    @staticmethod
    def _ispin(minimum, maximum, value, width=58):
        widget = QSpinBox()
        widget.setRange(int(minimum), int(maximum))
        widget.setValue(int(value))
        widget.setKeyboardTracking(False)
        widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        widget.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        widget.setFixedWidth(int(width))
        return widget

    @staticmethod
    def _axis_edit(value: str, width=88) -> QLineEdit:
        edit = QLineEdit(value)
        edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        edit.setFixedWidth(width)
        edit.setToolTip("Компоненты направления оси x,y,z в системе координат, выбранной в соседнем списке. Вращение положительное по правилу правой руки.")
        return edit

    @staticmethod
    def _group(title: str, parent) -> tuple[QGroupBox, QFormLayout]:
        box = QGroupBox(title, parent)
        form = QFormLayout(box)
        form.setContentsMargins(8, 8, 8, 7)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return box, form

    @staticmethod
    def _triple_row(widgets, labels=None) -> QWidget:
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        for i, widget in enumerate(widgets):
            if labels:
                layout.addWidget(QLabel(labels[i]))
            layout.addWidget(widget)
        layout.addStretch(1)
        return container

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("rockingSimulatorRoot")
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(7, 7, 7, 7)
        root_layout.setSpacing(6)

        top = QHBoxLayout()
        title = QLabel("IDEAL CRYSTAL · ROCKING-CURVE IMAGING")
        title.setStyleSheet("font-weight:700; letter-spacing:0.5px; font-size:12px;")
        top.addWidget(title)
        top.addStretch(1)
        self.status_label = QLabel("Подготовка модели…")
        self.status_label.setObjectName("simulationStatus")
        top.addWidget(self.status_label)
        root_layout.addLayout(top)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.main_splitter.setChildrenCollapsible(False)
        root_layout.addWidget(self.main_splitter, 1)

        self._build_controls()
        self._build_visualization()
        self.main_splitter.setSizes([365, 1120])

    def _build_controls(self) -> None:
        scroll = QScrollArea(self.main_splitter)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(330)
        scroll.setMaximumWidth(440)
        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(4, 3, 5, 5)
        body_layout.setSpacing(6)
        scroll.setWidget(body)

        # Crystal and reflection metric
        box, form = self._group("КРИСТАЛЛ И ОТРАЖЕНИЕ", body)
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(220)
        self.model_combo.setToolTip(
            "Выбор задаёт исходную метрику ячейки. В этой модели атомная база, "
            "структурные факторы и систематические погасания не рассчитываются."
        )
        form.addRow("Материал / метрика:", self.model_combo)
        self.cell_spins = [
            self._dspin(0.1, 100.0, 4.9137, 6, 0.0001, " Å", 94),
            self._dspin(0.1, 100.0, 4.9137, 6, 0.0001, " Å", 94),
            self._dspin(0.1, 100.0, 5.4047, 6, 0.0001, " Å", 94),
            self._dspin(1.0, 179.0, 90.0, 4, 0.01, "°", 94),
            self._dspin(1.0, 179.0, 90.0, 4, 0.01, "°", 94),
            self._dspin(1.0, 179.0, 120.0, 4, 0.01, "°", 94),
        ]
        form.addRow("a, b, c:", self._triple_row(self.cell_spins[:3]))
        form.addRow("α, β, γ:", self._triple_row(self.cell_spins[3:]))
        hkl_row = [self._ispin(-30, 30, v, 48) for v in (1, 0, 1)]
        self.hkl_spins = hkl_row
        form.addRow("Рефлекс hkl:", self._triple_row(hkl_row, ("h", "k", "l")))
        self.wavelength = self._dspin(0.01, 5.0, 0.7093, 7, 0.0001, " Å", 94)
        self.acceptance = self._dspin(0.05, 10000.0, 20.0, 3, 1.0, " arcsec", 108)
        form.addRow("Длина волны λ:", self.wavelength)
        form.addRow("Эффективный rocking FWHM:", self.acceptance)
        metric_note = QLabel(
            "Метрическая модель: G = B·h, B = 2πA⁻ᵀ. Это геометрия положения рефлекса; "
            "FWHM rocking-отклика — явный параметр модели, а не рассчитанная Darwin width."
        )
        metric_note.setWordWrap(True)
        metric_note.setObjectName("simulatorNote")
        form.addRow(metric_note)
        body_layout.addWidget(box)

        # Sample face and dimensions
        box, form = self._group("ПЛАСТИНА / СРЕЗ", body)
        self.surface_spins = [self._ispin(-30, 30, v, 48) for v in (0, 0, 1)]
        self.uvw_spins = [self._ispin(-30, 30, v, 48) for v in (1, 0, 0)]
        for spin in self.surface_spins:
            spin.setToolTip(
                "Индексы Миллера (hₛ kₛ lₛ) плоскости поверхности/среза. "
                "Нормаль к плоскости задаётся соответствующим вектором обратной решётки. "
                "Это не обязательно тот же HKL, что и моделируемый дифракционный рефлекс."
            )
        for spin in self.uvw_spins:
            spin.setToolTip(
                "Целочисленное направление прямой решётки [uvw], лежащее в плоскости "
                "(hₛkₛlₛ); обязательно hₛu + kₛv + lₛw = 0. Оно задаёт ось u образца."
            )
        form.addRow("Поверхность (hₛkₛlₛ):", self._triple_row(self.surface_spins))
        form.addRow("Направление [uvw]:", self._triple_row(self.uvw_spins))
        self.in_plane_rotation = self._dspin(-360.0, 360.0, 0.0, 4, 0.1, "°", 94)
        self.in_plane_rotation.setToolTip(
            "Азимут (twist) физической оси u относительно исходного кристаллографического "
            "направления [uvw]. Активный правый поворот вокруг номинальной +нормали "
            "поверхности: положительный угол переводит +u в сторону +v. Нормаль "
            "поверхности при этом не меняется. Например, для X-среза и [010] задайте 21°."
        )
        self.miscut_angle = self._dspin(0.0, 89.9, 0.0, 4, 0.01, "°", 94)
        self.miscut_angle.setToolTip(
            "Угол miscut α: наклон фактической поверхности относительно номинальной "
            "кристаллографической плоскости (hₛkₛlₛ). Это изменяет нормаль поверхности, "
            "в отличие от in-plane rotation. Диапазон 0° ≤ α < 90°."
        )
        self.miscut_azimuth = self._dspin(-180.0, 180.0, 0.0, 4, 0.1, "°", 94)
        self.miscut_azimuth.setToolTip(
            "Азимут направления наклона miscut ψ: отсчитывается от +u к +v после "
            "заданного поворота оси u в плоскости. При α=0° не влияет на геометрию."
        )
        form.addRow("Поворот оси u в плоскости φₛ:", self.in_plane_rotation)
        form.addRow("Угол miscut α:", self.miscut_angle)
        form.addRow("Азимут miscut ψ:", self.miscut_azimuth)
        self.sample_width = self._dspin(0.05, 200.0, 20.0, 3, 0.5, " mm", 94)
        self.sample_height = self._dspin(0.05, 200.0, 20.0, 3, 0.5, " mm", 94)
        self.sample_thickness = self._dspin(0.001, 50.0, 0.5, 4, 0.05, " mm", 94)
        self.finite_thickness_enabled = QCheckBox("Учитывать конечную толщину в расчёте")
        self.finite_thickness_enabled.setChecked(False)
        self.finite_thickness_enabled.setToolTip(
            "Включает пересечение лучей с трёхмерным объёмом образца и распределение "
            "локальных вкладов по длине пути внутри него. Это геометрическая "
            "некогерентная модель, не динамическая теория дифракции."
        )
        self.mount_roll = self._dspin(-360.0, 360.0, 0.0, 4, 0.1, "°", 94)
        self.sample_width.setToolTip(
            "Полный размер прямоугольной области образца вдоль оси u, мм. "
            "В расчёте луч принимается, если |u| ≤ размер_u/2."
        )
        self.sample_height.setToolTip(
            "Полный размер прямоугольной области образца вдоль второй оси v в плоскости "
            "поверхности (v = n × u), мм. В расчёте используется |v| ≤ размер_v/2."
        )
        self.sample_thickness.setToolTip(
            "Полная толщина параллелепипеда вдоль нормали к поверхности (hₛkₛlₛ), мм. "
            "Объём задаётся как −t ≤ nₛ ≤ 0 относительно освещаемой поверхности."
        )
        self.mount_roll.setToolTip(
            "Дополнительный правый поворот образца вокруг номинального вектора "
            "дифракции G (Q ∥ G при точном условии Брэгга). Это ось вращения, "
            "а не обязательно нормаль поверхности."
        )
        form.addRow("Ширина образца, u:", self.sample_width)
        form.addRow("Высота образца, v:", self.sample_height)
        form.addRow("Толщина образца, nₛ:", self.sample_thickness)
        form.addRow(self.finite_thickness_enabled)
        form.addRow("Ролл монтажа вокруг G:", self.mount_roll)
        sample_note = QLabel(
            "φₛ поворачивает прямоугольную ось u в плоскости без наклона нормали; "
            "miscut α/ψ наклоняет саму нормаль. Это независимые от ролла вокруг G параметры. "
            "При выключенном учёте толщины сохраняется прежняя модель пересечения "
            "луча с прямоугольной поверхностью. При включении рассчитывается объёмный "
            "путь луча и распределённые геометрические вклады по глубине; поглощение, "
            "преломление, когерентность и динамическая экстинкция не моделируются."
        )
        sample_note.setWordWrap(True)
        sample_note.setObjectName("simulatorNote")
        form.addRow(sample_note)
        body_layout.addWidget(box)

        # Incident beam phase space
        box, form = self._group("ПАДАЮЩИЙ ПУЧОК · ФАЗОВОЕ ПРОСТРАНСТВО", body)
        self.beam_model_combo = QComboBox()
        self.beam_model_combo.addItem("Гауссов пучок (прежняя модель)", "gaussian")
        self.beam_model_combo.addItem("Широкий пучок · задаваемые профили H/V", "wide_rectangular")
        self.beam_model_combo.setToolTip(
            "Гауссов режим сохраняет прежнюю модель и её FWHM/корреляции. "
            "Широкий режим задаёт независимые пространственные профили по осям H и V "
            "в общей входной плоскости x=−L; угловые распределения остаются независимыми "
            "равномерными диапазонами ±Δα."
        )
        form.addRow("Модель пучка:", self.beam_model_combo)

        # Legacy Gaussian controls. They remain instantiated and keep their
        # values while hidden, so switching modes is lossless.
        self.div_h = self._dspin(0.0, 20000.0, 30.0, 2, 5.0, " arcsec", 108)
        self.div_v = self._dspin(0.0, 20000.0, 30.0, 2, 5.0, " arcsec", 108)
        self.beam_width = self._dspin(0.0, 200.0, 8.0, 3, 0.5, " mm", 94)
        self.beam_height = self._dspin(0.0, 200.0, 8.0, 3, 0.5, " mm", 94)
        form.addRow("Расходимость H FWHM:", self.div_h)
        form.addRow("Расходимость V FWHM:", self.div_v)
        form.addRow("Ширина в плоскости x=−L:", self.beam_width)
        form.addRow("Высота в плоскости x=−L:", self.beam_height)
        self.angular_profile = QComboBox()
        self.angular_profile.addItem("Гауссов профиль", "gaussian")
        self.angular_profile.addItem("Равномерный профиль", "uniform")
        self.spatial_profile = QComboBox()
        self.spatial_profile.addItem("Гауссов профиль", "gaussian")
        self.spatial_profile.addItem("Равномерный профиль", "uniform")
        form.addRow("Угловой профиль:", self.angular_profile)
        form.addRow("Пространственный профиль:", self.spatial_profile)
        self.rho_y_alpha_h = self._dspin(-1.0, 1.0, 0.0, 3, 0.05, "", 94)
        self.rho_z_alpha_v = self._dspin(-1.0, 1.0, 0.0, 3, 0.05, "", 94)
        self.rho_y_alpha_h.setToolTip(
            "Коэффициент корреляции corr(y₀, αH) в опорной плоскости x=−L. "
            "+1: лучи с большим y₀ имеют больший αH; −1: противоположная корреляция. "
            "Определён только для совместно Gaussian пространственного и углового профилей."
        )
        self.rho_z_alpha_v.setToolTip(
            "Коэффициент корреляции corr(z₀, αV) в опорной плоскости x=−L. "
            "+1: лучи с большим z₀ имеют больший αV; −1: противоположная корреляция. "
            "Определён только для совместно Gaussian пространственного и углового профилей."
        )
        form.addRow("Корреляция ρ(y₀, αH):", self.rho_y_alpha_h)
        form.addRow("Корреляция ρ(z₀, αV):", self.rho_z_alpha_v)
        self._gaussian_beam_fields = (
            self.div_h, self.div_v, self.beam_width, self.beam_height,
            self.angular_profile, self.spatial_profile,
            self.rho_y_alpha_h, self.rho_z_alpha_v,
        )

        # Wide-beam spatial controls. H and V profiles are independently
        # selectable because horizontal detector cuts do not determine the
        # vertical intensity envelope.
        self.wide_width = self._dspin(0.01, 200.0, 8.25, 3, 0.25, " mm", 94)
        self.wide_height = self._dspin(0.01, 200.0, 14.08, 3, 0.25, " mm", 94)
        self.wide_profile_h = QComboBox()
        self.wide_profile_v = QComboBox()
        profile_options = (
            ("Gaussian", "gaussian"),
            ("Super-Gaussian", "super_gaussian"),
            ("Равномерный (top-hat)", "uniform"),
        )
        for combo in (self.wide_profile_h, self.wide_profile_v):
            for label, value in profile_options:
                combo.addItem(label, value)
            combo.setMinimumWidth(150)
        self.wide_profile_h.setCurrentIndex(self.wide_profile_h.findData("gaussian"))
        self.wide_profile_v.setCurrentIndex(self.wide_profile_v.findData("uniform"))
        self.wide_order_h = self._dspin(2.0, 16.0, 4.0, 1, 0.5, "", 70)
        self.wide_order_v = self._dspin(2.0, 16.0, 4.0, 1, 0.5, "", 70)
        self.wide_div_h_half = self._dspin(0.0, 1000.0, 0.0, 4, 0.05, " mrad", 94)
        self.wide_div_v_half = self._dspin(0.0, 1000.0, 0.0, 4, 0.05, " mrad", 94)
        self.wide_profile_azimuth = self._dspin(-180.0, 180.0, 0.0, 3, 0.5, "°", 94)
        self.wide_width.setToolTip(
            "Ширина пространственного профиля в локальной поперечной оси H. "
            "Задаётся в опорной плоскости x=−L. Для Gaussian и Super-Gaussian это FWHM интенсивности; "
            "для top-hat — полная ширина носителя."
        )
        self.wide_height.setToolTip(
            "Высота пространственного профиля в локальной поперечной оси V. "
            "Задаётся в опорной плоскости x=−L. Для Gaussian и Super-Gaussian это FWHM интенсивности; "
            "для top-hat — полная высота носителя."
        )
        self.wide_profile_h.setToolTip("Профиль интенсивности вдоль горизонтальной локальной оси H.")
        self.wide_profile_v.setToolTip("Профиль интенсивности вдоль вертикальной локальной оси V.")
        self.wide_order_h.setToolTip(
            "Показатель p в I(H)=I₀·exp[−ln(2)·(2|H|/FWHM)^p]. "
            "p=2 — Gaussian; p>2 — более плоская вершина и более крутые края."
        )
        self.wide_order_v.setToolTip(
            "Показатель p в I(V)=I₀·exp[−ln(2)·(2|V|/FWHM)^p]. "
            "p=2 — Gaussian; p>2 — более плоская вершина и более крутые края."
        )
        self.wide_div_h_half.setToolTip("Односторонняя граница горизонтального угла: −ΔαH…+ΔαH, mrad.")
        self.wide_div_v_half.setToolTip("Односторонняя граница вертикального угла: −ΔαV…+ΔαV, mrad.")
        self.wide_profile_azimuth.setToolTip(
            "Правый поворот поперечного прямоугольного фазового базиса вокруг падающего направления +X. "
            "Одинаково поворачивает пространственные и угловые оси; не изменяет геометрию кристалла."
        )
        form.addRow("Ширина профиля H:", self.wide_width)
        form.addRow("Пространственный профиль H:", self.wide_profile_h)
        form.addRow("Порядок Super-Gaussian H:", self.wide_order_h)
        form.addRow("Высота профиля V:", self.wide_height)
        form.addRow("Пространственный профиль V:", self.wide_profile_v)
        form.addRow("Порядок Super-Gaussian V:", self.wide_order_v)
        form.addRow("Полурасходимость H:", self.wide_div_h_half)
        form.addRow("Полурасходимость V:", self.wide_div_v_half)
        form.addRow("Азимут профиля:", self.wide_profile_azimuth)
        self._wide_beam_fields = (
            self.wide_width, self.wide_height, self.wide_profile_h,
            self.wide_profile_v, self.wide_div_h_half, self.wide_div_v_half,
            self.wide_profile_azimuth,
        )
        self.wide_beam_note = QLabel(
            "Пространственная интенсивность разделяется: I(H,V)=I₀·fH(H)·fV(V). "
            "Gaussian/Super-Gaussian: ширина — FWHM; top-hat: полный размер носителя. "
            "Для Super-Gaussian p=2 совпадает с Gaussian, p>2 уплощает вершину. "
            "Начальная комбинация H=Gaussian, V=top-hat отражает наблюдаемую Gaussian-форму "
            "горизонтальных сечений; равномерность по V — пока проверяемое предположение, "
            "а не вывод из этих сечений. Начальные размеры унаследованы от прежней грубой оценки "
            "и не являются экспериментально подогнанными FWHM. Полурасходимости остаются "
            "независимыми равномерными угловыми диапазонами ±Δα. Азимут поворачивает координаты "
            "и углы вместе."
        )
        self.wide_beam_note.setWordWrap(True)
        self.wide_beam_note.setObjectName("simulatorNote")
        form.addRow(self.wide_beam_note)

        self.source_distance = self._dspin(1.0, 10000.0, 250.0, 1, 10.0, " mm", 94)
        form.addRow("Входная плоскость L:", self.source_distance)
        self.sampling_method = QComboBox()
        self.sampling_method.addItem("Sobol QMC · карта (рекомендуется)", "sobol_qmc")
        self.sampling_method.addItem("Тензорная квадратура Гаусса", "tensor_gauss")
        self.sampling_method.setToolTip(
            "Sobol QMC равномерно покрывает 4D фазовое пространство и обычно лучше разрешает узкие "
            "слои Брэгга на детекторной карте. Тензорная квадратура полезна для проверки сходимости "
            "интегралов, но при узкой acceptance возможен grid aliasing. Сравнивайте оба метода."
        )
        form.addRow("Метод интегрирования:", self.sampling_method)
        self.angular_order = QComboBox()
        self.spatial_order = QComboBox()
        for combo in (self.angular_order, self.spatial_order):
            for order in (3, 5, 7, 9, 11, 15, 21, 31, 41, 51, 61, 81, 101):
                combo.addItem(str(order), order)
            combo.setCurrentText("31" if combo is self.angular_order else "21")
        form.addRow("Порядок угл. квадратуры:", self.angular_order)
        form.addRow("Порядок простр. квадратуры:", self.spatial_order)
        self.qmc_power = QComboBox()
        for power in (15, 16, 17, 18, 19, 20):
            self.qmc_power.addItem(f"2^{power} · {2 ** power:,}".replace(",", " "), power)
        self.qmc_power.setCurrentIndex(self.qmc_power.findData(19))
        self.qmc_seed = self._ispin(0, 2147483647, 1731, 92)
        form.addRow("Число лучей Sobol:", self.qmc_power)
        form.addRow("Seed Sobol:", self.qmc_seed)
        self.gaussian_beam_note = QLabel(
            "Профиль задаётся в фиксированной входной плоскости x=−L. В гауссовом режиме ρ задаёт "
            "корреляцию поперечная координата–угол. В широком режиме используется независимый "
            "равномерный top-hat. Оба метода интегрирования применяются к выбранному распределению."
        )
        self.gaussian_beam_note.setWordWrap(True)
        self.gaussian_beam_note.setObjectName("simulatorNote")
        form.addRow(self.gaussian_beam_note)
        self._beam_form = form
        self.sampling_method.currentIndexChanged.connect(self._update_sampling_controls)
        self.beam_model_combo.currentIndexChanged.connect(self._update_beam_model_controls)
        self.wide_profile_h.currentIndexChanged.connect(self._update_beam_model_controls)
        self.wide_profile_v.currentIndexChanged.connect(self._update_beam_model_controls)
        self._update_sampling_controls()
        self._update_beam_model_controls()
        body_layout.addWidget(box)

        # Goniometer
        box, form = self._group("ГОНИОМЕТР · ОСИ И СКАН", body)
        self.omega_axis = self._axis_edit("0,0,1")
        self.azimuth_axis = self._axis_edit("1,0,0")
        self.omega_frame = QComboBox()
        self.azimuth_frame = QComboBox()
        for combo in (self.omega_frame, self.azimuth_frame):
            combo.addItem("LAB · неподвижная", "lab")
            combo.addItem("STAGE · предыдущая ступень", "stage")
            combo.addItem("SAMPLE · держатель", "sample")
            combo.setMinimumWidth(132)
        form.addRow("Ось ω (x,y,z):", self._triple_row([self.omega_axis, self.omega_frame]))
        form.addRow("Ось ψ (x,y,z):", self._triple_row([self.azimuth_axis, self.azimuth_frame]))
        self.azimuth = self._dspin(-360.0, 360.0, 0.0, 5, 0.1, "°", 94)
        self.omega_zero = self._dspin(-648000.0, 648000.0, 0.0, 2, 1.0, " arcsec", 108)
        self.omega_zero.setToolTip(
            "Физический поворот центра скана относительно номинальной ориентации R₀, "
            "для которой центральный луч удовлетворяет условию Брэгга при ψ=0. "
            "Не является сырым показанием энкодера, если его ноль не откалиброван относительно R₀."
        )
        self.omega_start = self._dspin(-180000.0, 180000.0, -50.0, 2, 1.0, " arcsec", 108)
        self.omega_stop = self._dspin(-180000.0, 180000.0, 50.0, 2, 1.0, " arcsec", 108)
        self.omega_step = self._dspin(0.1, 10000.0, 5.0, 2, 0.5, " arcsec", 108)
        self.rotation_order = QComboBox()
        self.rotation_order.addItem("Сначала ψ, затем ω", "omega_outer")
        self.rotation_order.addItem("Сначала ω, затем ψ", "azimuth_outer")
        form.addRow("Азимут ψ:", self.azimuth)
        form.addRow("Смещение центра ω₀:", self.omega_zero)
        form.addRow("Начало скана Δω:", self.omega_start)
        form.addRow("Конец скана Δω:", self.omega_stop)
        form.addRow("Шаг Δω:", self.omega_step)
        form.addRow("Порядок осей:", self.rotation_order)
        order_note = QLabel(
            "Компоненты каждой оси выражены в системе координат, выбранной рядом (LAB/STAGE/SAMPLE). "
            "Порядок задаёт последовательность применения моторов; при STAGE/SAMPLE эффективное "
            "матричное произведение зависит от выбранных систем осей. ψ постоянно в скане. ω₀ — физическое "
            "смещение центра от номинальной ориентации R₀, а не raw encoder readback без калибровки нуля."
        )
        order_note.setWordWrap(True)
        order_note.setObjectName("simulatorNote")
        form.addRow(order_note)
        body_layout.addWidget(box)

        # Detector
        box, form = self._group("2D-ДЕТЕКТОР", body)
        self.det_distance = self._dspin(1.0, 10000.0, 500.0, 2, 10.0, " mm", 94)
        self.det_nx = self._ispin(16, 2048, 256, 64)
        self.det_ny = self._ispin(16, 2048, 256, 64)
        detector_pixel_um = float(load_plot_display_settings()["map"]["pixel_size_um"])
        detector_pixel_mm = detector_pixel_um / 1000.0
        self.det_pitch = self._dspin(0.001, 5.0, detector_pixel_mm, 4, 0.005, " mm", 94)
        self.det_pitch.setToolTip(
            f"Начальное значение берётся из ROI Explorer → Размер пикселя детектора: "
            f"{detector_pixel_um:.3f} µm/пиксель. Внутренние единицы симулятора — мм/пиксель."
        )
        self.det_auto_2theta = QCheckBox("Центрировать на точном 2θ Брэгга")
        self.det_auto_2theta.setChecked(True)
        self.det_two_theta = self._dspin(0.001, 179.999, 12.0, 5, 0.01, "°", 94)
        self.det_two_theta.setEnabled(False)
        self.det_auto_2theta.toggled.connect(self.det_two_theta.setDisabled)
        self.det_eta = self._dspin(-180.0, 180.0, 0.0, 4, 0.1, "°", 94)
        self.det_psf = self._dspin(0.0, 20.0, 0.55, 3, 0.1, " px", 94)
        form.addRow("Расстояние D:", self.det_distance)
        form.addRow("Размер матрицы:", self._triple_row([self.det_nx, self.det_ny], ("Nx", "Ny")))
        form.addRow("Размер пикселя:", self.det_pitch)
        form.addRow(self.det_auto_2theta)
        form.addRow("Ручной 2θ:", self.det_two_theta)
        form.addRow("Азимут η:", self.det_eta)
        form.addRow("PSF σ:", self.det_psf)
        body_layout.addWidget(box)

        # Action row
        actions = QHBoxLayout()
        self.simulate_btn = QPushButton("▶  Рассчитать")
        self.simulate_btn.setObjectName("primaryAction")
        self.simulate_btn.clicked.connect(self.simulate)
        self.geometry_btn = QPushButton("Показать 3D")
        self.geometry_btn.setToolTip(
            "Показать встроенную VTK-сцену кристалла, среза и дифракционных лучей "
            "в общей рабочей области"
        )
        self.geometry_btn.clicked.connect(self.open_geometry_companion)
        actions.addWidget(self.simulate_btn, 1)
        actions.addWidget(self.geometry_btn)
        body_layout.addLayout(actions)
        export_row = QHBoxLayout()
        self.export_npz_btn = QPushButton("Экспорт NPZ")
        self.export_json_btn = QPushButton("Конфигурация JSON")
        self.export_npz_btn.clicked.connect(self.export_npz)
        self.export_json_btn.clicked.connect(self.export_config)
        self.export_npz_btn.setEnabled(False)
        self.export_json_btn.setEnabled(False)
        export_row.addWidget(self.export_npz_btn)
        export_row.addWidget(self.export_json_btn)
        body_layout.addLayout(export_row)

        body_layout.addStretch(1)
        note = QLabel(
            "Модель I: идеальный однородный кристалл. Нет деформации, мозаичности, "
            "изгиба и интерференции; абсолютная интенсивность не предсказывается. "
            "Начальные численные параметры демонстрационные — замените их измеренными данными прибора."
        )
        note.setWordWrap(True)
        note.setObjectName("simulatorWarning")
        body_layout.addWidget(note)

        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        scroll.setWidget(body)
        self.main_splitter.addWidget(scroll)

    def _build_visualization(self) -> None:
        """Build independent, ROI-Explorer-style MDI windows for every view."""
        panel = QWidget(self.main_splitter)
        panel.setObjectName("rockingVisualizationPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(4)

        # Workspace toolbar: visibility, shared layout presets and explicit align.
        toolbar = QWidget(panel)
        toolbar.setObjectName("RockingWorkspaceToolbar")
        self.workspace_toolbar = toolbar
        row = QHBoxLayout(toolbar)
        row.setContentsMargins(2, 0, 2, 0)
        row.setSpacing(4)
        self._workspace_buttons = {}
        for key, label, tooltip in (
            ("map", "Карта", "Показать или скрыть детекторную карту"),
            ("curve", "Rocking-кривая", "Показать или скрыть интегральную rocking-кривую"),
            ("volume", "3D-геометрия", "Показать или скрыть VTK-сцену кристалла и лучей"),
        ):
            button = QToolButton(toolbar)
            button.setText(label)
            button.setCheckable(True)
            button.setChecked(True)
            button.setToolTip(tooltip)
            button.setAccessibleName(tooltip)
            button.setAutoRaise(True)
            button.setFixedHeight(25)
            row.addWidget(button)
            self._workspace_buttons[key] = button

        self.layout_btn = QToolButton(toolbar)
        self.layout_btn.setText("Раскладка ▦")
        self.layout_btn.setToolTip("Выбрать схему расположения независимых окон")
        self.layout_btn.setAccessibleName("Выбрать схему расположения окон")
        self.layout_btn.setAutoRaise(True)
        self.layout_btn.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.layout_menu = QMenu(self.layout_btn)
        self.layout_btn.setMenu(self.layout_menu)
        self._layout_preview_buttons = {}
        self.arrange_btn = QToolButton(toolbar)
        self.arrange_btn.setText("Выровнять")
        self.arrange_btn.setToolTip("Выровнять видимые окна по выбранной схеме")
        self.arrange_btn.setAccessibleName("Выровнять видимые окна")
        self.arrange_btn.setAutoRaise(True)
        self.arrange_btn.setFixedHeight(25)
        self.scalebar_btn = QToolButton(toolbar)
        self.scalebar_btn.setObjectName("RockingMapScalebarButton")
        self.scalebar_btn.setText("Масштаб")
        self.scalebar_btn.setCheckable(True)
        self.scalebar_btn.setAutoRaise(True)
        self.scalebar_btn.setFixedHeight(25)
        self.scalebar_btn.setToolTip(
            "Показать или скрыть масштабный отрезок на 2D-карте; калибровка "
            "пикселя синхронизирована с настройкой ROI Explorer."
        )
        row.addStretch(1)
        row.addWidget(self.scalebar_btn)
        row.addWidget(self.layout_btn)
        row.addWidget(self.arrange_btn)
        layout.addWidget(toolbar)

        self.mdi_area = PlotMdiArea(panel, settings_scope="rocking_simulator")
        self.mdi_area.setObjectName("rockingSimulatorMdiArea")
        layout.addWidget(self.mdi_area, 1)

        # Detector map: preserve the original ROI Explorer map widget and controls.
        self.map_widget = MapPlotWidget()
        self.map_widget.scan_combo.clear()
        self.map_widget.scan_combo.addItem("Ideal-crystal simulation")
        self.map_widget.scan_combo.setEnabled(False)
        self.map_widget.map_combo.clear()
        self.map_widget.map_combo.addItem("Кадр при текущем ω", "frame")
        self.map_widget.map_combo.addItem("Максимум по ω", "max")
        self.map_widget.map_combo.addItem("Сумма по ω", "sum")
        self.map_widget.map_combo.addItem("Среднее по ω", "mean")
        self.map_widget.mask_combo.hide()
        for header_label in self.map_widget.header_widget.findChildren(QLabel):
            if header_label.text().strip().lower() == "mask":
                header_label.hide()
        self.map_mode = self.map_widget.map_combo
        self.map_mode.currentIndexChanged.connect(self._on_map_mode_changed)

        map_panel = QWidget(panel)
        map_layout = QVBoxLayout(map_panel)
        map_layout.setContentsMargins(2, 2, 2, 2)
        map_layout.setSpacing(0)

        # The compact in-canvas rail is the same MapPlotWidget control used by
        # ROI Explorer for θ slices; here it represents ω in arcseconds.
        self.frame_slider = self.map_widget.theta_slider  # compatibility alias
        self.frame_label = self.map_widget.theta_value_label
        self.map_widget.set_theta_axis((), axis_label="ω", axis_unit="″")
        self.map_widget.set_theta_slice_mode(False)
        self.scale_combo = self.map_widget.display_scale_combo
        self.per_frame_scale = self.map_widget.auto_contrast_check
        self.per_frame_scale.setText("Автоконтраст кадра")
        self.per_frame_scale.setChecked(False)
        self.map_widget.set_pixel_size_um(self.det_pitch.value() * 1000.0)
        self.det_pitch.valueChanged.connect(
            lambda mm: self.map_widget.set_pixel_size_um(float(mm) * 1000.0)
        )
        self.map_widget.display_options_changed.connect(self._refresh_map)
        self.map_widget.low_pct.valueChanged.connect(self._refresh_map)
        self.map_widget.high_pct.valueChanged.connect(self._refresh_map)
        self.map_widget.theta_index_changed.connect(self._on_frame_changed)
        self.scalebar_btn.setChecked(self.map_widget.scalebar_visible)
        self.scalebar_btn.toggled.connect(self.map_widget.set_scalebar_visible)

        for attr in ("pool_btn", "theta_range_btn", "results_btn"):
            widget = getattr(self.map_widget, attr, None)
            if widget is not None:
                widget.hide()
        apply_roi_theme(self.map_widget, self._theme)
        map_layout.addWidget(self.map_widget, 1)
        map_panel.setMinimumSize(250, 190)

        # Integral rocking curve remains a separate Matplotlib canvas.
        self.curve_figure = Figure(figsize=(7, 3.2), tight_layout=False)
        self.curve_canvas = FigureCanvasQTAgg(self.curve_figure)
        self.curve_ax = self.curve_figure.add_subplot(111)
        self.curve_figure.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.20)
        self.curve_canvas.mpl_connect("button_press_event", self._on_curve_click)
        curve_panel = QWidget(panel)
        curve_panel.setMinimumSize(250, 190)
        curve_layout = QVBoxLayout(curve_panel)
        curve_layout.setContentsMargins(5, 4, 5, 5)
        curve_layout.setSpacing(3)
        curve_title = QLabel("ИНТЕГРАЛЬНАЯ ROCKING-КРИВАЯ · СУММА ПО ПИКСЕЛЯМ ДЕТЕКТОРА")
        curve_title.setObjectName("rockingCurvePanelTitle")
        curve_title.setStyleSheet("font-size:9px;font-weight:700;letter-spacing:0.3px;")
        curve_layout.addWidget(curve_title)
        curve_layout.addWidget(self.curve_canvas, 1)

        # The planner is created lazily after a result exists. Its placeholder is
        # still a first-class MDI window and participates in the same layout.
        self.crystal_panel = QWidget(panel)
        self.crystal_panel.setMinimumSize(250, 190)
        self.crystal_panel_layout = QVBoxLayout(self.crystal_panel)
        self.crystal_panel_layout.setContentsMargins(0, 0, 0, 0)
        self.crystal_panel_layout.setSpacing(0)
        self.geometry_placeholder = QLabel(
            "3D-геометрия появится после завершения расчёта\n\n"
            "Сцена будет синхронизирована с точной ориентацией выбранного кадра: "
            "кристалл, входящий и дифрагированный лучи, G(hkl), Q и сечения плоскостей."
        )
        self.geometry_placeholder.setObjectName("simulatorGeometryPlaceholder")
        self.geometry_placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.geometry_placeholder.setWordWrap(True)
        self.crystal_panel_layout.addWidget(self.geometry_placeholder, 1)

        self.map_subwindow = self.mdi_area.add_plot(
            "map", "DETECTOR MAP · 2D", map_panel, initial_visible=True
        )
        self.curve_subwindow = self.mdi_area.add_plot(
            "curve", "ROCKING CURVE · INTEGRATED", curve_panel, initial_visible=True
        )
        self.crystal_subwindow = self.mdi_area.add_plot(
            "volume", "CRYSTAL GEOMETRY · DIFFRACTION", self.crystal_panel,
            initial_visible=True,
        )

        for mode, label in (
            ("focus", "Карта слева · кривая и 3D справа"),
            ("row", "Три окна в ряд"),
            ("column", "Три окна вертикально"),
            ("map3d-top", "Карта и 3D сверху · кривая снизу"),
        ):
            preview = LayoutPreviewButton(mode, label, self.layout_menu)
            action = QWidgetAction(self.layout_menu)
            action.setDefaultWidget(preview)
            self.layout_menu.addAction(action)
            preview.clicked.connect(lambda _checked=False, choice=mode: self._choose_workspace_layout(choice))
            self._layout_preview_buttons[mode] = preview

        for key, button in self._workspace_buttons.items():
            button.toggled.connect(
                lambda visible, panel_key=key: self._on_workspace_panel_toggled(panel_key, visible)
            )
        self.arrange_btn.clicked.connect(
            lambda: self.mdi_area.set_layout_choice(self.mdi_area._layout_choice)
        )
        self.mdi_area.panel_visibility_changed.connect(self._sync_workspace_buttons)
        self.mdi_area.layout_choice_changed.connect(self._sync_layout_preview_selection)
        self._style_workspace_toolbar()
        for key, preview in self._layout_preview_buttons.items():
            preview.set_selected(key == self.mdi_area._layout_choice)

        self.diagnostics_label = QLabel("Ожидание расчёта.")
        self.diagnostics_label.setWordWrap(True)
        self.diagnostics_label.setObjectName("simulatorDiagnostics")
        layout.addWidget(self.diagnostics_label)
        self.main_splitter.addWidget(panel)

    def _choose_workspace_layout(self, mode: str) -> None:
        self.mdi_area.set_layout_choice(mode)
        self.layout_menu.close()

    def _sync_layout_preview_selection(self, mode: str) -> None:
        for key, preview in self._layout_preview_buttons.items():
            preview.set_selected(key == mode)

    def _sync_workspace_buttons(self, key: str, visible: bool) -> None:
        button = self._workspace_buttons.get(key)
        if button is not None:
            button.blockSignals(True)
            button.setChecked(bool(visible))
            button.blockSignals(False)

    def _on_workspace_panel_toggled(self, key: str, visible: bool) -> None:
        if key == "volume" and visible and self._result is not None:
            try:
                self._sync_geometry_companion(update_pose=True)
            except Exception as exc:
                _LOGGER.exception("Cannot prepare embedded crystal geometry view")
                self.status_label.setText(f"3D-просмотр недоступен: {type(exc).__name__}: {exc}")
        self.mdi_area.show_panel(key, bool(visible))

    def _style_workspace_toolbar(self) -> None:
        """Apply an idempotent, theme-aware style to the dedicated toolbar."""
        colors = theme_colors(self._theme)
        self.workspace_toolbar.setStyleSheet(
            f"QWidget#RockingWorkspaceToolbar QToolButton{{color:{colors['text']};"
            f"background:transparent;border:1px solid transparent;border-radius:3px;"
            f"padding:2px 7px;font-size:10px;}}"
            f"QWidget#RockingWorkspaceToolbar QToolButton:hover{{background:{colors['hover']};"
            f"border-color:{colors['border']};}}"
            f"QWidget#RockingWorkspaceToolbar QToolButton:checked{{background:{colors['button']};"
            f"border-color:{colors['border']};}}"
        )

    # ---------------------------------------------------------- model state
    def _update_sampling_controls(self, *_args) -> None:
        use_qmc = str(self.sampling_method.currentData()) == "sobol_qmc"
        for widget in (self.angular_order, self.spatial_order):
            widget.setEnabled(not use_qmc)
        self.qmc_power.setEnabled(use_qmc)
        self.qmc_seed.setEnabled(use_qmc)

    def _update_beam_model_controls(self, *_args) -> None:
        """Show only the controls belonging to the selected beam distribution."""
        is_gaussian = str(self.beam_model_combo.currentData()) == "gaussian"
        for widget in self._gaussian_beam_fields:
            widget.setVisible(is_gaussian)
            label = self._beam_form.labelForField(widget)
            if label is not None:
                label.setVisible(is_gaussian)
        for widget in self._wide_beam_fields:
            widget.setVisible(not is_gaussian)
            label = self._beam_form.labelForField(widget)
            if label is not None:
                label.setVisible(not is_gaussian)
        self.wide_beam_note.setVisible(not is_gaussian)
        self.gaussian_beam_note.setVisible(is_gaussian)
        for widget, profile_combo in (
            (self.wide_order_h, self.wide_profile_h),
            (self.wide_order_v, self.wide_profile_v),
        ):
            show_order = (
                not is_gaussian
                and str(profile_combo.currentData()) == "super_gaussian"
            )
            widget.setVisible(show_order)
            label = self._beam_form.labelForField(widget)
            if label is not None:
                label.setVisible(show_order)

    def _populate_crystal_models(self) -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        try:
            models = available_crystal_models()
        except Exception:
            _LOGGER.exception("Could not enumerate crystal models")
            models = (("alpha_quartz_metric", "α-кварц SiO₂ · метрическая модель"),)
        for model_id, display_name in models:
            self.model_combo.addItem(display_name, model_id)
        index = self.model_combo.findData("alpha_quartz_metric")
        if index < 0 and self.model_combo.count():
            index = 0
        self.model_combo.setCurrentIndex(max(0, index))
        self.model_combo.blockSignals(False)
        self._load_model_metric(str(self.model_combo.currentData()))

    def _load_model_metric(self, model_id: str) -> None:
        model = get_crystal_model(model_id)
        lengths = model.unit_cell_parameters_A
        angles = model.unit_cell_angles_deg
        values = [lengths[k] for k in ("a", "b", "c")] + [angles[k] for k in ("alpha", "beta", "gamma")]
        for widget, value in zip(self.cell_spins, values):
            widget.setValue(float(value))
        is_metric_only = bool(getattr(model, "metric_only", False))
        self.model_combo.setToolTip(
            f"{model.display_name}\nПространственная группа: {model.space_group}\n"
            + ("Метрическая модель: без атомного базиса/структурных факторов." if is_metric_only else "В этой симуляции используется только метрика ячейки; структура-фактор не вычисляется.")
        )

    def _on_model_changed(self, _index: int) -> None:
        model_id = str(self.model_combo.currentData() or "")
        if not model_id:
            return
        try:
            self._load_model_metric(model_id)
        except Exception as exc:
            QMessageBox.warning(self, "Модель кристалла", str(exc))

    @staticmethod
    def _parse_axis(text: str, name: str) -> tuple[float, float, float]:
        parts = [part for part in re.split(r"[,;\s]+", str(text).strip()) if part]
        try:
            values = tuple(float(part) for part in parts)
        except ValueError as exc:
            raise ValueError(f"Ось {name}: ожидается три числа x,y,z") from exc
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"Ось {name}: ожидается три конечных числа x,y,z")
        if float(np.linalg.norm(values)) <= 1e-12:
            raise ValueError(f"Ось {name} не может быть нулевой")
        return values

    def _build_request(self):
        lengths = tuple(widget.value() for widget in self.cell_spins[:3])
        angles = tuple(widget.value() for widget in self.cell_spins[3:])
        cell = build_cell_geometry(lengths, angles)
        hkl = tuple(widget.value() for widget in self.hkl_spins)
        surface_hkl = tuple(widget.value() for widget in self.surface_spins)
        uvw = tuple(widget.value() for widget in self.uvw_spins)

        beam = BeamParameters(
            divergence_h_fwhm_arcsec=self.div_h.value(),
            divergence_v_fwhm_arcsec=self.div_v.value(),
            width_fwhm_mm=self.beam_width.value(),
            height_fwhm_mm=self.beam_height.value(),
            angular_profile=str(self.angular_profile.currentData()),
            spatial_profile=str(self.spatial_profile.currentData()),
            sampling_method=str(self.sampling_method.currentData()),
            angular_order=int(self.angular_order.currentData()),
            spatial_order=int(self.spatial_order.currentData()),
            qmc_power=int(self.qmc_power.currentData()),
            qmc_seed=int(self.qmc_seed.value()),
            source_distance_mm=self.source_distance.value(),
            rho_y_alpha_h=self.rho_y_alpha_h.value(),
            rho_z_alpha_v=self.rho_z_alpha_v.value(),
            beam_model=str(self.beam_model_combo.currentData()),
            wide_width_mm=self.wide_width.value(),
            wide_height_mm=self.wide_height.value(),
            wide_half_divergence_h_mrad=self.wide_div_h_half.value(),
            wide_half_divergence_v_mrad=self.wide_div_v_half.value(),
            wide_profile_azimuth_deg=self.wide_profile_azimuth.value(),
            wide_spatial_profile_h=str(self.wide_profile_h.currentData()),
            wide_spatial_profile_v=str(self.wide_profile_v.currentData()),
            wide_super_gaussian_order_h=self.wide_order_h.value(),
            wide_super_gaussian_order_v=self.wide_order_v.value(),
        )
        detector = DetectorParameters(
            distance_mm=self.det_distance.value(),
            pixels_x=self.det_nx.value(),
            pixels_y=self.det_ny.value(),
            pixel_size_mm=self.det_pitch.value(),
            two_theta_deg=None if self.det_auto_2theta.isChecked() else self.det_two_theta.value(),
            azimuth_deg=self.det_eta.value(),
            psf_sigma_pixels=self.det_psf.value(),
        )
        goniometer = GoniometerParameters(
            omega_axis=self._parse_axis(self.omega_axis.text(), "ω"),
            azimuth_axis=self._parse_axis(self.azimuth_axis.text(), "азимута"),
            omega_axis_frame=str(self.omega_frame.currentData()),
            azimuth_axis_frame=str(self.azimuth_frame.currentData()),
            azimuth_deg=self.azimuth.value(),
            omega_zero_arcsec=self.omega_zero.value(),
            omega_start_arcsec=self.omega_start.value(),
            omega_stop_arcsec=self.omega_stop.value(),
            omega_step_arcsec=self.omega_step.value(),
            rotation_order=str(self.rotation_order.currentData()),
        )
        sample = SampleParameters(
            surface_hkl=surface_hkl,
            in_plane_uvw=uvw,
            width_mm=self.sample_width.value(),
            height_mm=self.sample_height.value(),
            thickness_mm=self.sample_thickness.value(),
            finite_thickness_enabled=self.finite_thickness_enabled.isChecked(),
            mount_roll_about_G_deg=self.mount_roll.value(),
            in_plane_rotation_deg=self.in_plane_rotation.value(),
            miscut_angle_deg=self.miscut_angle.value(),
            miscut_azimuth_deg=self.miscut_azimuth.value(),
        )
        parameters = SimulationParameters(
            wavelength_A=self.wavelength.value(),
            hkl=hkl,
            acceptance_fwhm_arcsec=self.acceptance.value(),
            beam=beam,
            detector=detector,
            goniometer=goniometer,
            sample=sample,
        )
        parameters.validate(cell)
        return str(self.model_combo.currentData()), cell, parameters

    # --------------------------------------------------------------- compute
    def simulate(self) -> None:
        if self._active_worker is not None:
            return
        try:
            model_id, cell, parameters = self._build_request()
        except Exception as exc:
            QMessageBox.warning(self, "Параметры симуляции", str(exc))
            return
        self._generation += 1
        generation = self._generation
        self._model_id = model_id
        self._cell = cell
        self._parameters = parameters
        worker = _SimulationWorker(generation, cell, parameters)
        worker.signals.finished.connect(self._on_simulation_finished)
        worker.signals.failed.connect(self._on_simulation_failed)
        self._active_worker = worker
        self.simulate_btn.setEnabled(False)
        self.status_label.setText("Расчёт лучевого пакета…")
        rays_per_frame = (
            2 ** int(parameters.beam.qmc_power)
            if parameters.beam.sampling_method == "sobol_qmc"
            else int(parameters.beam.angular_order) ** 2 * int(parameters.beam.spatial_order) ** 2
        )
        sampling_label = "Sobol QMC" if parameters.beam.sampling_method == "sobol_qmc" else "тензорная квадратура"
        depth_nodes = 7 if parameters.sample.finite_thickness_enabled else 1
        ray_work_label = (
            f"{rays_per_frame:,} лучей × {depth_nodes} узлов глубины"
            if parameters.sample.finite_thickness_enabled
            else f"{rays_per_frame:,} лучей на кадр"
        )
        self.diagnostics_label.setText(
            f"{ray_work_label} · {sampling_label} · "
            f"{len(parameters.goniometer.omega_values_arcsec())} кадров · расчёт выполняется в рабочем потоке"
        )
        self._thread_pool.start(worker)

    def _on_simulation_finished(self, generation: int, result: SimulationResult) -> None:
        if generation != self._generation:
            return
        self._active_worker = None
        self.simulate_btn.setEnabled(True)
        self._result = result
        self._current_frame = int(np.argmax(result.integrated_intensity))
        self.map_widget.set_theta_axis(
            result.omega_arcsec, self._current_frame, axis_label="ω", axis_unit="″"
        )
        self.map_widget.set_theta_slice_mode(
            str(self.map_mode.currentData()) == "frame"
        )
        self._update_curve()
        self._refresh_map()
        try:
            j = estimate_rotation_sensitivity(self._cell, self._parameters)
        except Exception:
            j = float("nan")
        d_A = float(result.metadata["d_A"])
        theta = float(result.diagnostics.bragg_theta_deg)
        max_i = float(np.max(result.intensity)) if result.intensity.size else 0.0
        detector_fraction = float(np.max(result.diagnostics.detector_hit_fraction))
        sample_fraction = float(np.max(result.diagnostics.sample_hit_fraction))
        self.diagnostics_label.setText(
            f"dₕₖₗ = {d_A:.7g} Å   ·   θB = {theta:.7f}°   ·   2θдет = {result.diagnostics.detector_two_theta_deg:.7f}°   ·   "
            f"Jω→θ(ω₀) = {j:.6g}   ·   {self._parameters.beam.sampling_method} · "
            f"лучей/кадр = {result.diagnostics.incident_rays_per_frame:,}   ·   "
            f"макс. доля лучей на образце = {sample_fraction:.3g}   ·   макс. доля веса на детекторе = {detector_fraction:.3g}   ·   "
            f"Imax = {max_i:.4g} (отн. ед.)."
        )
        self.status_label.setText("Расчёт завершён · идеальный однородный кристалл")
        self.export_npz_btn.setEnabled(True)
        self.export_json_btn.setEnabled(True)
        if self.mdi_area.is_panel_visible("volume"):
            try:
                self._sync_geometry_companion(update_pose=True)
            except Exception as exc:
                # A renderer/driver failure must never invalidate a completed
                # numerical result or block export of its arrays.
                _LOGGER.exception("Embedded VTK view could not be refreshed")
                self.status_label.setText(
                    "Расчёт завершён; 3D-просмотр недоступен: "
                    f"{type(exc).__name__}: {exc}"
                )

    def _on_simulation_failed(self, generation: int, message: str) -> None:
        if generation != self._generation:
            return
        self._active_worker = None
        self.simulate_btn.setEnabled(True)
        self.status_label.setText("Ошибка расчёта")
        self.diagnostics_label.setText(message)
        QMessageBox.critical(self, "Ошибка симуляции", message)

    # --------------------------------------------------------- image display
    def _on_frame_changed(self, index: int) -> None:
        self._current_frame = max(0, int(index))
        self._refresh_map()
        if self._result is not None:
            self._update_curve_marker()
        if self._geometry_view is not None and self.mdi_area.is_panel_visible("volume"):
            self._sync_geometry_pose()

    def _on_curve_click(self, event) -> None:
        if self._result is None or event.inaxes is not self.curve_ax or event.xdata is None:
            return
        index = int(np.argmin(np.abs(self._result.omega_arcsec - float(event.xdata))))
        self.map_widget.set_theta_index(index, emit=True)

    def _update_curve(self) -> None:
        if self._result is None:
            return
        result = self._result
        self.curve_ax.clear()
        self.curve_ax.plot(result.omega_arcsec, result.integrated_intensity, lw=1.5, label="Σ пикселей")
        self.curve_ax.set_xlabel("Моторная координата ω [arcsec]")
        self.curve_ax.set_ylabel("Интегральный вес [отн. ед.]")
        self.curve_ax.grid(True, alpha=0.22)
        self.curve_ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        self.curve_ax.set_title("Интеграл по активной области детектора", fontsize=9, loc="left")
        self._curve_marker = self.curve_ax.axvline(
            float(result.omega_arcsec[self._current_frame]), color="tab:red", lw=1.0, ls="--"
        )
        self.curve_canvas.draw_idle()

    def _update_curve_marker(self) -> None:
        if self._result is None:
            return
        if self._curve_marker is None:
            self._update_curve()
            return
        self._curve_marker.set_xdata([self._result.omega_arcsec[self._current_frame]] * 2)
        self.curve_canvas.draw_idle()

    def _refresh_map(self, *_args) -> None:
        if self._result is None:
            self.map_widget.set_theta_slice_mode(False)
            self.frame_slider.setEnabled(False)
            return
        result = self._result
        mode = str(self.map_mode.currentData())
        if mode == "frame":
            raw = result.intensity[self._current_frame]
            title = f"ω = {result.omega_arcsec[self._current_frame]:.3f} arcsec"
            self.map_widget.set_theta_slice_mode(True)
            self.frame_slider.setEnabled(len(result.omega_arcsec) > 1)
        elif mode == "max":
            raw = np.max(result.intensity, axis=0)
            title = "Максимум по диапазону ω"
            self.map_widget.set_theta_slice_mode(False)
        elif mode == "sum":
            raw = np.sum(result.intensity, axis=0)
            title = "Сумма по диапазону ω"
            self.map_widget.set_theta_slice_mode(False)
        else:
            raw = np.mean(result.intensity, axis=0)
            title = "Среднее по диапазону ω"
            self.map_widget.set_theta_slice_mode(False)

        raw = np.asarray(raw, dtype=np.float64)
        global_max = float(np.max(result.intensity)) if result.intensity.size else 0.0
        # The fixed scale compares frames quantitatively. Sum mode may accumulate
        # at most N times the maximum single-frame intensity.
        vmax = global_max * (len(result.omega_arcsec) if mode == "sum" else 1.0)
        if not np.isfinite(vmax) or vmax <= 0.0:
            vmax = 1.0
        self.map_widget.draw_map(
            raw, title, self.map_widget.current_cmap, 0.0, vmax,
            # No physical-mm axes here: the map is indexed in detector pixels,
            # as in ROI Explorer. Millimetres remain in the geometry model.
        )
        if self.map_widget.cbar is not None:
            unit = str(result.metadata["sample_volume_model"]["event_weight_unit"])
            log_prefix = (
                "log₁₀(" if self.map_widget.display_scale_combo.currentData() == "log"
                else ""
            )
            log_suffix = ")" if log_prefix else ""
            self.map_widget.cbar.set_label(f"{log_prefix}I [{unit}]{log_suffix}", labelpad=3)

    def _on_map_mode_changed(self, *_args) -> None:
        self.map_widget.set_theta_slice_mode(
            str(self.map_mode.currentData()) == "frame"
        )
        self._refresh_map()

    # --------------------------------------------------------- embedded 3D view
    def _ensure_geometry_view(self) -> None:
        """Create the existing VTK planner once and embed its plain content widget."""
        if self._geometry_view is not None:
            return
        if self._result is None:
            raise RuntimeError("Для 3D-сцены сначала выполните расчёт детекторной карты")
        from roc_mcs.gui.crystal_geometry.window import CrystalGeometryPlannerWindow

        lengths = self._result.metadata["cell_lengths_A"]
        planner = CrystalGeometryPlannerWindow(
            parent=self.crystal_panel,
            model_id=self._model_id,
            lattice_a_A=float(lengths[0]),
            wavelength_A=float(self._result.metadata["wavelength_A"]),
            embedded=True,
        )
        planner.setObjectName("embeddedCrystalGeometryController")
        try:
            geometry_widget = planner.take_embedded_widget(self.crystal_panel)
        except Exception:
            # Roll back a partially transferred widget/controller before the
            # next attempt. Numerical results remain available and exportable.
            embedded_root = getattr(planner, "_embedded_root", None)
            if embedded_root is not None:
                embedded_root.deleteLater()
            try:
                planner.close()
            except Exception:
                _LOGGER.debug(
                    "Cannot clean up failed embedded geometry planner", exc_info=True
                )
            planner.deleteLater()
            raise

        # Commit only after the transfer succeeds: planner is a hidden scene
        # controller, while its ordinary QWidget is the visible MDI content.
        self._geometry_view = planner
        self._geometry_view_widget = geometry_widget
        self.geometry_placeholder.hide()
        self.crystal_panel_layout.removeWidget(self.geometry_placeholder)
        self.crystal_panel_layout.addWidget(self._geometry_view_widget, 1)
        self._geometry_view_widget.show()

    def open_geometry_companion(self) -> None:
        """Reveal the embedded 3D MDI view (keep the historic action name)."""
        if self._result is None:
            QMessageBox.information(
                self, "3D-геометрия", "Сначала выполните расчёт детекторной карты."
            )
            return
        try:
            self._sync_geometry_companion(update_pose=True)
            self.mdi_area.show_panel("volume", True)
            self._sync_workspace_buttons("volume", True)
        except Exception as exc:
            _LOGGER.exception("Cannot open embedded crystal geometry view")
            QMessageBox.critical(self, "Ошибка 3D-геометрии", str(exc))

    def _sync_geometry_companion(self, *, update_pose: bool = True) -> None:
        if self._result is None or self._parameters is None:
            return
        self._ensure_geometry_view()
        result = self._result
        metadata = result.metadata
        detector_two_theta = (
            None if self._parameters.detector.two_theta_deg is None
            else self._parameters.detector.two_theta_deg
        )
        self._geometry_view.set_simulator_context(
            model_id=self._model_id,
            cell_lengths_A=metadata["cell_lengths_A"],
            cell_angles_deg=metadata["cell_angles_deg"],
            wavelength_A=float(metadata["wavelength_A"]),
            hkl=metadata["hkl"],
            surface_hkl=self._parameters.sample.surface_hkl,
            in_plane_uvw=self._parameters.sample.in_plane_uvw,
            initial_surface_normal_lab=metadata["initial_surface_normal_lab"],
            initial_surface_u_lab=metadata["initial_surface_u_lab"],
            omega_axis=self._parameters.goniometer.omega_axis,
            azimuth_axis=self._parameters.goniometer.azimuth_axis,
            omega_axis_frame=self._parameters.goniometer.omega_axis_frame,
            azimuth_axis_frame=self._parameters.goniometer.azimuth_axis_frame,
            azimuth_deg=self._parameters.goniometer.azimuth_deg,
            omega_zero_arcsec=self._parameters.goniometer.omega_zero_arcsec,
            omega_current_arcsec=float(result.omega_arcsec[self._current_frame]),
            rotation_order=self._parameters.goniometer.rotation_order,
            detector_azimuth_deg=self._parameters.detector.azimuth_deg,
            detector_two_theta_deg=detector_two_theta,
            sample_width_mm=self._parameters.sample.width_mm,
            sample_height_mm=self._parameters.sample.height_mm,
            sample_thickness_mm=self._parameters.sample.thickness_mm,
        )
        if update_pose:
            self._sync_geometry_pose()

    def _sync_geometry_pose(self) -> None:
        if self._geometry_view is None or self._result is None or self._parameters is None:
            return
        self._geometry_view.set_simulator_pose(
            orientation_crystal_to_lab=self._result.orientations_crystal_to_lab[self._current_frame],
            sample_basis_crystal=self._result.metadata["sample_basis_crystal"],
            hkl=self._result.metadata["hkl"],
            wavelength_A=float(self._result.metadata["wavelength_A"]),
            surface_width_mm=self._parameters.sample.width_mm,
            surface_height_mm=self._parameters.sample.height_mm,
            surface_thickness_mm=self._parameters.sample.thickness_mm,
            finite_thickness_enabled=self._parameters.sample.finite_thickness_enabled,
            omega_current_arcsec=float(self._result.omega_arcsec[self._current_frame]),
            label=f"ω={self._result.omega_arcsec[self._current_frame]:.3f} arcsec",
        )

    # --------------------------------------------------------------- exports
    def _config_payload(self) -> dict:
        if self._result is None or self._parameters is None:
            raise RuntimeError("Нет рассчитанного результата")
        return {
            "schema": "roc_mcs.ideal_rocking_simulation.v1",
            "crystal_model_id": self._model_id,
            "cell_lengths_A": self._result.metadata["cell_lengths_A"],
            "cell_angles_deg": self._result.metadata["cell_angles_deg"],
            "parameters": asdict(self._parameters),
            "metadata": self._result.metadata,
            "diagnostics": asdict(self._result.diagnostics),
            "note": "Ray-bundle geometric simulation; intensities are relative weights, not absolute reflectivity.",
        }

    def export_config(self) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить конфигурацию симуляции", "rocking_simulation.json", "JSON (*.json)")
        if not path:
            return
        try:
            payload = self._config_payload()
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            QMessageBox.critical(self, "Экспорт JSON", str(exc))
            return
        self.status_label.setText(f"JSON сохранён: {Path(path).name}")

    def export_npz(self) -> None:
        if self._result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Сохранить стек детекторных кадров", "rocking_detector_stack.npz", "NumPy archive (*.npz)")
        if not path:
            return
        if not path.lower().endswith(".npz"):
            path += ".npz"
        try:
            np.savez_compressed(
                path,
                intensity=self._result.intensity,
                omega_arcsec=self._result.omega_arcsec,
                detector_u_mm=self._result.detector_u_mm,
                detector_v_mm=self._result.detector_v_mm,
                integrated_intensity=self._result.integrated_intensity,
                orientations_crystal_to_lab=self._result.orientations_crystal_to_lab,
                metadata_json=json.dumps(self._config_payload(), ensure_ascii=False),
            )
        except Exception as exc:
            QMessageBox.critical(self, "Экспорт NPZ", str(exc))
            return
        self.status_label.setText(f"NPZ сохранён: {Path(path).name}")

    # ------------------------------------------------------------ appearance
    def _apply_theme(self) -> None:
        apply_roi_theme(self, self._theme)
        apply_roi_theme(self.map_widget, self._theme)
        self._style_workspace_toolbar()
        mdi_colors = theme_colors(self._theme)
        self.mdi_area.setBackground(self.palette().window())
        for subwindow in (self.map_subwindow, self.curve_subwindow, self.crystal_subwindow):
            subwindow.setPalette(self.palette())
            subwindow.setStyleSheet(
                f"QMdiSubWindow{{background:{mdi_colors['window']};border:2px solid "
                f"{mdi_colors['border']};border-radius:2px;}} "
                f"QMdiSubWindow:hover{{border-color:{mdi_colors['highlight']};}}"
            )
        if self._geometry_view is not None:
            self._geometry_view._apply_theme(self._theme)
        colors = {
            "dark": ("#d7e0ed", "#9eafc3", "#283546"),
            "light": ("#263445", "#64748b", "#cbd5e1"),
        }[self._theme]
        text, muted, grid = colors
        self.curve_ax.set_facecolor("none")
        self.curve_ax.tick_params(colors=muted, labelsize=8)
        self.curve_ax.xaxis.label.set_color(text)
        self.curve_ax.yaxis.label.set_color(text)
        self.curve_ax.title.set_color(text)
        for spine in self.curve_ax.spines.values():
            spine.set_color(grid)
        self.curve_canvas.draw_idle()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._generation += 1
        if self._geometry_view is not None:
            try:
                self._geometry_view.close()
            except Exception:
                _LOGGER.debug("Geometry companion close failed", exc_info=True)
        super().closeEvent(event)


__all__ = ["RockingSimulatorWindow"]
