from __future__ import annotations

"""Standalone MDI workbench for the exact kinematic relation θgeom(ωencoder)."""

import csv
import json
import math
from pathlib import Path

import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QApplication,
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMdiArea,
    QMdiSubWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry, geometry_from_mapping
from roc_mcs.gui.components.collapsible_section import CollapsibleSection
from roc_mcs.diffraction_geometry.profile_distortion import (
    ProfileDistortionResult,
    calculate_profile_distortion,
)
from roc_mcs.diffraction_geometry.spectral_separation import (
    SEPARATION_PARAMETERS,
    SpectralSeparationSweepResult,
    calculate_spectral_separation_sweep,
)
from roc_mcs.diffraction_geometry.theta_omega import (
    ThetaOmegaAnalysis,
    calculate_theta_omega,
    pair_spectral_bragg_roots,
    theta_omega_summary,
)
from .plotting import (
    make_profile_distortion_figure,
    make_spectral_separation_figure,
    make_theta_omega_figures,
)

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = ROOT / "config" / "instrument_kinematics_nominal.json"

_HKL_PRESETS = (
    ("Из конфигурации", None),
    ("(100) · гипотеза scan 529", (1, 0, 0)),
    ("(101) · гипотеза scan 529", (1, 0, 1)),
    ("(110) · гипотеза scan 529", (1, 1, 0)),
    ("(102) · гипотеза scan 529", (1, 0, 2)),
    ("(111) · гипотеза scan 529", (1, 1, 1)),
    ("(200) · гипотеза scan 529", (2, 0, 0)),
    ("(201) · гипотеза scan 529", (2, 0, 1)),
)


class _FigureSubWindow(QMdiSubWindow):
    def __init__(self, key: str, title: str, figure, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        self.key = key
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.canvas = FigureCanvasQTAgg(figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setWidget(self.canvas)
        self.resize(820, 660) if key == "separation" else self.resize(650, 430)

    def set_figure(self, figure) -> None:
        old = self.canvas.figure
        self.canvas.figure = figure
        figure.set_canvas(self.canvas)
        self.canvas.draw_idle()
        if old is not figure:
            old.clear()


class ThetaOmegaAnalysisWindow(QMainWindow):
    """Independent research application; no changes are applied to instrument state."""

    def __init__(self, config_path: str | Path | None = None):
        super().__init__()
        self.setWindowTitle("ROC-MCS · Исследование преобразования θ ↔ ω")
        self.resize(1550, 940)
        self.setMinimumSize(1080, 680)
        self.geometry_model: InstrumentGeometry | None = None
        self.config_path = Path(config_path or DEFAULT_CONFIG).expanduser().resolve()
        self.analysis: ThetaOmegaAnalysis | None = None
        self.profile_result: ProfileDistortionResult | None = None
        self.spectral_separation_result: SpectralSeparationSweepResult | None = None
        self._separation_dirty = False
        self._subwindows: dict[str, _FigureSubWindow] = {}
        self._build_ui()
        self._build_menu()
        self.statusBar().showMessage("Исследовательская модель · команды моторам не отправляются")
        self._load_config_path(self.config_path, initial=True)

    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(5)

        self.controls_panel = QWidget(splitter)
        self.controls_panel.setMinimumWidth(300)
        self.controls_panel.setMaximumWidth(420)
        controls_layout = QVBoxLayout(self.controls_panel)
        controls_layout.setContentsMargins(6, 6, 6, 6)
        controls_layout.setSpacing(5)

        title = QLabel("Исследование геометрии сканирования")
        title.setWordWrap(True)
        title.setStyleSheet("font-size: 13px; font-weight: 600; padding: 2px 1px;")
        controls_layout.addWidget(title)

        self.control_tabs = QTabWidget(self.controls_panel)
        self.control_tabs.setDocumentMode(True)
        self.control_tabs.setTabPosition(QTabWidget.TabPosition.North)
        controls_layout.addWidget(self.control_tabs, 1)

        # Sidebar sections deliberately reuse the compact collapsible control
        # pattern from the main Instrument Kinematics application.
        def make_form(section: CollapsibleSection) -> QFormLayout:
            host = QWidget(section.body)
            form = QFormLayout(host)
            form.setContentsMargins(5, 3, 5, 5)
            form.setHorizontalSpacing(7)
            form.setVerticalSpacing(4)
            form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            section.content_layout.addWidget(host)
            return form

        # --- Geometry tab -------------------------------------------------
        geometry_content = QWidget()
        geometry_layout = QVBoxLayout(geometry_content)
        geometry_layout.setContentsMargins(4, 4, 4, 4)
        geometry_layout.setSpacing(3)

        config_group = CollapsibleSection("Конфигурация установки", expanded=True)
        config_layout = config_group.content_layout
        self.config_path_label = QLabel("Конфигурация не загружена")
        self.config_path_label.setWordWrap(True)
        self.config_path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.config_path_label.setMaximumHeight(42)
        config_layout.addWidget(self.config_path_label)
        self.open_config_button = QPushButton("Открыть JSON…")
        self.open_config_button.setMinimumHeight(27)
        self.open_config_button.clicked.connect(self._open_config_dialog)
        config_layout.addWidget(self.open_config_button)
        geometry_layout.addWidget(config_group)

        hkl_group = CollapsibleSection("Исследуемый рефлекс", expanded=True)
        hkl_layout = make_form(hkl_group)
        self.hkl_preset = QComboBox()
        for label, _hkl in _HKL_PRESETS:
            self.hkl_preset.addItem(label)
        self.hkl_preset.setMinimumContentsLength(18)
        self.hkl_preset.currentIndexChanged.connect(self._apply_hkl_preset)
        hkl_layout.addRow("Набор индексов", self.hkl_preset)
        hkl_row = QHBoxLayout()
        hkl_row.setSpacing(4)
        self.h_spin = self._make_index_spin()
        self.k_spin = self._make_index_spin()
        self.l_spin = self._make_index_spin()
        for axis_label, spin in (("h", self.h_spin), ("k", self.k_spin), ("l", self.l_spin)):
            hkl_row.addWidget(QLabel(axis_label))
            hkl_row.addWidget(spin)
        hkl_layout.addRow("Индексы hkl", hkl_row)
        self.d_label = QLabel("d = —")
        hkl_layout.addRow("Метрическая модель", self.d_label)
        geometry_layout.addWidget(hkl_group)

        scan_group = CollapsibleSection("Диапазон сканирования ω", expanded=True)
        scan_layout = make_form(scan_group)
        self.omega_start = self._make_angle_spin()
        self.omega_stop = self._make_angle_spin()
        self.sample_count = QSpinBox()
        self.sample_count.setRange(101, 100001)
        self.sample_count.setSingleStep(100)
        self.sample_count.setValue(1001)
        self.sample_count.setKeyboardTracking(False)
        self.sample_count.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.sample_count.setFixedWidth(116)
        scan_layout.addRow("Начало, °", self.omega_start)
        scan_layout.addRow("Конец, °", self.omega_stop)
        scan_layout.addRow("Число точек", self.sample_count)
        geometry_layout.addWidget(scan_group)

        motor_group = CollapsibleSection("Координата энкодера ω", expanded=False)
        motor_layout = make_form(motor_group)
        self.encoder_zero = self._make_angle_spin()
        self.encoder_zero.setRange(-360.0, 360.0)
        self.encoder_zero.setValue(0.0)
        self.encoder_sign = QComboBox()
        self.encoder_sign.addItem("+1 · прямой знак", 1)
        self.encoder_sign.addItem("−1 · обратный знак", -1)
        motor_layout.addRow("Ноль ω₀, °", self.encoder_zero)
        motor_layout.addRow("Знак энкодера", self.encoder_sign)
        zero_note = QLabel(
            "Энкодер считывает угол привода; ось ω — физическая линия вращения. "
            "Модель: ω = sign·(ωreadout−ω₀). Ноль и знак требуют калибровки."
        )
        zero_note.setWordWrap(True)
        zero_note.setStyleSheet("color: palette(mid); font-size: 10px;")
        motor_layout.addRow(zero_note)
        geometry_layout.addWidget(motor_group)
        geometry_layout.addStretch(1)

        geometry_scroll = QScrollArea()
        geometry_scroll.setWidgetResizable(True)
        geometry_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        geometry_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        geometry_scroll.setWidget(geometry_content)
        self.control_tabs.addTab(geometry_scroll, "Геометрия")

        # --- Profile-distortion tab -------------------------------------
        profile_content = QWidget()
        profile_layout = QVBoxLayout(profile_content)
        profile_layout.setContentsMargins(4, 4, 4, 4)
        profile_layout.setSpacing(3)

        branch_group = CollapsibleSection("Спектральная компонента", expanded=True)
        branch_form = make_form(branch_group)
        self.profile_branch_combo = QComboBox()
        self.profile_branch_combo.addItem("Mo Kα₁", 0)
        branch_form.addRow("Падающий компонент", self.profile_branch_combo)
        profile_layout.addWidget(branch_group)

        shape_group = CollapsibleSection("Исходный профиль P(Δθ)", expanded=True)
        shape_form = make_form(shape_group)
        self.profile_fwhm = QDoubleSpinBox()
        self.profile_fwhm.setRange(1.0, 20000.0)
        self.profile_fwhm.setDecimals(1)
        self.profile_fwhm.setSingleStep(10.0)
        self.profile_fwhm.setValue(120.0)
        self.profile_fwhm.setSuffix("″")
        self.profile_eta = QDoubleSpinBox()
        self.profile_eta.setRange(0.0, 1.0)
        self.profile_eta.setDecimals(2)
        self.profile_eta.setSingleStep(0.05)
        self.profile_eta.setValue(0.35)
        for spin in (self.profile_fwhm, self.profile_eta):
            spin.setKeyboardTracking(False)
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setFixedWidth(116)
        shape_form.addRow("FWHM по истинной θ", self.profile_fwhm)
        shape_form.addRow("Доля Лоренца η", self.profile_eta)
        profile_layout.addWidget(shape_group)

        deviation_group = CollapsibleSection("Отклонения геометрии", expanded=True)
        deviation_form = make_form(deviation_group)
        self.profile_normal_tilt = self._make_angle_spin()
        self.profile_normal_tilt.setRange(-10.0, 10.0)
        self.profile_normal_tilt.setSingleStep(0.1)
        self.profile_beam_tilt = self._make_angle_spin()
        self.profile_beam_tilt.setRange(-10.0, 10.0)
        self.profile_beam_tilt.setSingleStep(0.1)
        self.profile_axis_tilt_x = self._make_angle_spin()
        self.profile_axis_tilt_x.setRange(-5.0, 5.0)
        self.profile_axis_tilt_x.setSingleStep(0.1)
        self.profile_axis_tilt_y = self._make_angle_spin()
        self.profile_axis_tilt_y.setRange(-5.0, 5.0)
        self.profile_axis_tilt_y.setSingleStep(0.1)
        deviation_form.addRow("Добавка к εn, °", self.profile_normal_tilt)
        deviation_form.addRow("Добавка к εb, °", self.profile_beam_tilt)
        deviation_form.addRow("Добавка оси ω вокруг LAB X", self.profile_axis_tilt_x)
        deviation_form.addRow("Добавка оси ω вокруг LAB Y", self.profile_axis_tilt_y)
        deviation_note = QLabel(
            "Поля задают дополнительные поправки к исходной конфигурации: нормаль и "
            "луч наклоняются относительно плоскости ⟂ оси ω, ось наклоняется отдельно. "
            "В сводке показываются итоговые εn и εb. Это сценарии чувствительности, "
            "а не измеренные ошибки установки."
        )
        deviation_note.setWordWrap(True)
        deviation_note.setStyleSheet("color: palette(mid); font-size: 10px;")
        deviation_form.addRow(deviation_note)
        profile_layout.addWidget(deviation_group)
        self.profile_ideal_button = QPushButton("Задать сценарий идеальной симметрии")
        self.profile_ideal_button.setToolTip(
            "Только для синтетической модели: компенсирует компоненты нормали (hkl) "
            "и падающего луча вдоль оси ω. Конфигурацию установки не изменяет."
        )
        self.profile_ideal_button.clicked.connect(self._apply_ideal_symmetry_scenario)
        profile_layout.addWidget(self.profile_ideal_button)

        encoder_group = CollapsibleSection("Калибровка масштаба энкодера", expanded=False)
        encoder_form = make_form(encoder_group)
        self.profile_encoder_scale_ppm = QDoubleSpinBox()
        self.profile_encoder_scale_ppm.setRange(-500000.0, 500000.0)
        self.profile_encoder_scale_ppm.setDecimals(1)
        self.profile_encoder_scale_ppm.setSingleStep(10.0)
        self.profile_encoder_scale_ppm.setSuffix(" ppm")
        self.profile_encoder_scale_ppm.setKeyboardTracking(False)
        self.profile_encoder_scale_ppm.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.profile_encoder_scale_ppm.setFixedWidth(116)
        encoder_form.addRow("Ошибка масштаба", self.profile_encoder_scale_ppm)
        scale_note = QLabel(
            "+100 ppm означает, что модельный угол на 0,01% больше приращения показания. "
            "Это отдельный эффект датчика, не наклон оси и не нулевое смещение."
        )
        scale_note.setWordWrap(True)
        scale_note.setStyleSheet("color: palette(mid); font-size: 10px;")
        encoder_form.addRow(scale_note)
        profile_layout.addWidget(encoder_group)

        model_note = QLabel(
            "Синтетический опыт: заданный псевдо-Фойгт P(Δθ) отображается через "
            "рассчитанную θgeom(ω). Это изолирует ошибку координаты; не является "
            "моделью динамической дифракции или измеренной КДО."
        )
        model_note.setWordWrap(True)
        model_note.setStyleSheet(
            "QLabel { background: palette(alternate-base); padding: 6px; border-radius: 4px; }"
        )
        profile_layout.addWidget(model_note)
        self.profile_metrics_label = QLabel(
            "Профиль ещё не рассчитан. FWHM — демонстрационный параметр, а не измеренное значение."
        )
        self.profile_metrics_label.setWordWrap(True)
        self.profile_metrics_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.profile_metrics_label.setStyleSheet(
            "QLabel { background: palette(alternate-base); padding: 7px; border-radius: 4px; }"
        )
        profile_layout.addWidget(self.profile_metrics_label)
        self.profile_calculate_button = QPushButton("Построить / обновить профиль")
        self.profile_calculate_button.setMinimumHeight(29)
        self.profile_calculate_button.clicked.connect(lambda: self._recalculate_profile(show=True))
        profile_layout.addWidget(self.profile_calculate_button)
        self.profile_export_button = QPushButton("Экспорт профиля CSV…")
        self.profile_export_button.setMinimumHeight(27)
        self.profile_export_button.setEnabled(False)
        self.profile_export_button.clicked.connect(self._export_profile_csv)
        profile_layout.addWidget(self.profile_export_button)
        profile_layout.addStretch(1)

        profile_scroll = QScrollArea()
        profile_scroll.setWidgetResizable(True)
        profile_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        profile_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        profile_scroll.setWidget(profile_content)
        self.control_tabs.addTab(profile_scroll, "Профиль КДО")

        # --- Kα doublet separation sensitivity tab ----------------------
        separation_content = QWidget()
        separation_layout = QVBoxLayout(separation_content)
        separation_layout.setContentsMargins(4, 4, 4, 4)
        separation_layout.setSpacing(3)

        separation_parameter_group = CollapsibleSection(
            "Параметр ошибки настройки", expanded=True,
        )
        separation_form = make_form(separation_parameter_group)
        self.separation_parameter_combo = QComboBox()
        for parameter in SEPARATION_PARAMETERS:
            self.separation_parameter_combo.addItem(
                f"{parameter.label} ({parameter.unit})", parameter.key,
            )
        self.separation_parameter_combo.setMinimumContentsLength(22)
        separation_form.addRow("Исследовать", self.separation_parameter_combo)

        self.separation_min_spin = QDoubleSpinBox()
        self.separation_max_spin = QDoubleSpinBox()
        for spin in (self.separation_min_spin, self.separation_max_spin):
            spin.setKeyboardTracking(False)
            spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
            spin.setFixedWidth(116)
        separation_range_row = QHBoxLayout()
        separation_range_row.setSpacing(4)
        separation_range_row.addWidget(QLabel("от"))
        separation_range_row.addWidget(self.separation_min_spin)
        separation_range_row.addWidget(QLabel("до"))
        separation_range_row.addWidget(self.separation_max_spin)
        separation_form.addRow("Диапазон ошибки", separation_range_row)

        self.separation_sample_count = QSpinBox()
        self.separation_sample_count.setRange(11, 2001)
        self.separation_sample_count.setValue(121)
        self.separation_sample_count.setSingleStep(20)
        self.separation_sample_count.setKeyboardTracking(False)
        self.separation_sample_count.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.separation_sample_count.setFixedWidth(116)
        separation_form.addRow("Число точек", self.separation_sample_count)
        separation_layout.addWidget(separation_parameter_group)

        separation_note = QLabel(
            "Однофакторный анализ: меняется только выбранная ошибка, остальные равны нулю. "
            "Для каждой точки независимо решаются два условия Брэгга — Kα₁ и Kα₂. "
            "Пунктир показывает продолжение вне диапазона скана. Диапазоны — исследовательские "
            "сценарии, а не заявленные допуски вашей установки."
        )
        separation_note.setWordWrap(True)
        separation_note.setStyleSheet(
            "QLabel { background: palette(alternate-base); padding: 6px; border-radius: 4px; "
            "color: palette(text); font-size: 10px; }"
        )
        separation_layout.addWidget(separation_note)

        separation_metrics_group = CollapsibleSection(
            "Результат разделения Kα₁–Kα₂", expanded=True,
        )
        self.separation_metrics_label = QLabel(
            "Расчёт не выполнен. Требуются две спектральные компоненты и оба корня "
            "в выбранном диапазоне ω."
        )
        self.separation_metrics_label.setWordWrap(True)
        self.separation_metrics_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse,
        )
        self.separation_metrics_label.setStyleSheet(
            "QLabel { background: palette(alternate-base); padding: 7px; border-radius: 4px; }"
        )
        separation_metrics_group.content_layout.addWidget(self.separation_metrics_label)
        separation_layout.addWidget(separation_metrics_group)

        separation_actions = QHBoxLayout()
        self.separation_calculate_button = QPushButton("Рассчитать разделение")
        self.separation_calculate_button.setMinimumHeight(29)
        self.separation_calculate_button.clicked.connect(
            lambda: self._recalculate_spectral_separation(show=True),
        )
        separation_actions.addWidget(self.separation_calculate_button, 1)
        self.separation_export_button = QPushButton("CSV…")
        self.separation_export_button.setMinimumHeight(27)
        self.separation_export_button.setEnabled(False)
        self.separation_export_button.clicked.connect(self._export_spectral_separation_csv)
        separation_actions.addWidget(self.separation_export_button)
        separation_layout.addLayout(separation_actions)
        separation_layout.addStretch(1)

        separation_scroll = QScrollArea()
        separation_scroll.setWidgetResizable(True)
        separation_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        separation_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        separation_scroll.setWidget(separation_content)
        self.control_tabs.addTab(separation_scroll, "Kα-разделение")
        self.separation_parameter_combo.currentIndexChanged.connect(
            self._on_separation_parameter_changed,
        )
        self.separation_min_spin.valueChanged.connect(self._mark_separation_dirty)
        self.separation_max_spin.valueChanged.connect(self._mark_separation_dirty)
        self.separation_sample_count.valueChanged.connect(self._mark_separation_dirty)
        self._on_separation_parameter_changed(self.separation_parameter_combo.currentIndex())

        # --- Diagnostic/summary tab -------------------------------------
        summary_page = QWidget()
        summary_layout = QVBoxLayout(summary_page)
        summary_layout.setContentsMargins(7, 7, 7, 7)
        summary_layout.setSpacing(6)
        summary_title = QLabel("Результаты расчёта")
        summary_title.setStyleSheet("font-weight: 600;")
        summary_layout.addWidget(summary_title)
        summary_scroll = QScrollArea()
        summary_scroll.setWidgetResizable(True)
        summary_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        summary_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        summary_content = QWidget()
        summary_content_layout = QVBoxLayout(summary_content)
        summary_content_layout.setContentsMargins(0, 0, 0, 0)
        self.summary_label = QLabel("Загрузите конфигурацию и выполните расчёт.")
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary_label.setStyleSheet(
            "QLabel { background: palette(alternate-base); padding: 8px; border-radius: 4px; }"
        )
        summary_content_layout.addWidget(self.summary_label)
        summary_content_layout.addStretch(1)
        summary_scroll.setWidget(summary_content)
        summary_layout.addWidget(summary_scroll, 1)
        self.control_tabs.addTab(summary_page, "Сводка")

        actions = QHBoxLayout()
        self.calculate_button = QPushButton("Пересчитать геометрию")
        self.calculate_button.setDefault(True)
        self.calculate_button.setMinimumHeight(29)
        self.calculate_button.clicked.connect(self.recalculate)
        actions.addWidget(self.calculate_button, 1)
        self.export_button = QPushButton("CSV геометрии…")
        self.export_button.setMinimumHeight(29)
        self.export_button.clicked.connect(self._export_csv)
        self.export_button.setEnabled(False)
        actions.addWidget(self.export_button)
        controls_layout.addLayout(actions)

        self.mdi_area = QMdiArea(self)
        self.mdi_area.setViewMode(QMdiArea.ViewMode.SubWindowView)
        self.mdi_area.setDocumentMode(True)
        self.mdi_area.setTabsClosable(False)
        self.mdi_area.setTabsMovable(True)

        splitter.addWidget(self.controls_panel)
        splitter.addWidget(self.mdi_area)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([360, 1190])
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar(self))

    @staticmethod
    def _make_index_spin() -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(-30, 30)
        spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        spin.setMinimumWidth(42)
        spin.setMaximumWidth(58)
        spin.setKeyboardTracking(False)
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        return spin

    @staticmethod
    def _make_angle_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(4)
        spin.setRange(-360.0, 360.0)
        spin.setSingleStep(0.1)
        spin.setSuffix("°")
        spin.setFixedWidth(116)
        spin.setKeyboardTracking(False)
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        return spin

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("Файл")
        open_action = QAction("Открыть конфигурацию…", self)
        open_action.triggered.connect(self._open_config_dialog)
        file_menu.addAction(open_action)
        export_action = QAction("Экспорт CSV…", self)
        export_action.triggered.connect(self._export_csv)
        export_action.setEnabled(False)
        self._export_action = export_action
        file_menu.addAction(export_action)
        file_menu.addSeparator()
        quit_action = QAction("Выход", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        view_menu = self.menuBar().addMenu("Окна графиков")
        self._view_actions: dict[str, QAction] = {}
        for key, title in (
            ("theta", "θgeom(ω)"),
            ("detuning", "Отклонение от Брэгга"),
            ("sensitivity", "Чувствительность и обратная производная"),
            ("profile", "Искажение профиля КДО"),
            ("separation", "Разделение Kα₁–Kα₂ при ошибках настройки"),
        ):
            action = QAction(title, self)
            action.setCheckable(True)
            action.setChecked(False)
            action.triggered.connect(lambda checked, panel_key=key: self._show_plot_window(panel_key, checked))
            view_menu.addAction(action)
            self._view_actions[key] = action

    def _load_config_path(self, path: Path, *, initial: bool = False) -> None:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            geometry, notices = geometry_from_mapping(data)
            self.geometry_model = geometry
            self.config_path = path.resolve()
            self.config_path_label.setText(str(self.config_path))
            self.config_path_label.setToolTip(str(self.config_path))
            self.h_spin.setValue(int(geometry.diffraction_h))
            self.k_spin.setValue(int(geometry.diffraction_k))
            self.l_spin.setValue(int(geometry.diffraction_l))
            self.hkl_preset.setCurrentIndex(0)
            current_omega = float(geometry.omega_deg)
            self.omega_start.setValue(current_omega - 5.0)
            self.omega_stop.setValue(current_omega + 5.0)
            summary = [
                f"Загружено: {path.name}",
                f"Текущая конфигурация ω = {current_omega:+.5f}°; ψ = {geometry.psi_deg:+.5f}°.",
                "Si-монохроматор включён: расчёт будет отдельно учитывать направления и λ обеих линий Mo Kα."
                if geometry.monochromator_enabled else
                f"Монохроматор выключен: используется один луч LAB +X, λ={geometry.diffraction_wavelength_A:.7f} Å.",
            ]
            if notices:
                summary.append("Замечания миграции: " + "; ".join(notices))
            self.summary_label.setText("\n".join(summary))
            self.statusBar().showMessage(f"Конфигурация загружена: {path.name}", 5000)
            self.recalculate()
        except Exception as exc:
            self.geometry_model = None
            message = f"{type(exc).__name__}: {exc}"
            self.summary_label.setText("Не удалось загрузить конфигурацию:\n" + message)
            self.statusBar().showMessage("Ошибка загрузки конфигурации")
            if not initial:
                QMessageBox.critical(self, "Ошибка конфигурации установки", message)

    def _open_config_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть конфигурацию кинематики", str(self.config_path.parent),
            "JSON (*.json);;Все файлы (*.*)",
        )
        if path:
            self._load_config_path(Path(path))

    def _apply_hkl_preset(self, index: int) -> None:
        if index <= 0 or index >= len(_HKL_PRESETS):
            return
        value = _HKL_PRESETS[index][1]
        if value is not None:
            self.h_spin.setValue(value[0])
            self.k_spin.setValue(value[1])
            self.l_spin.setValue(value[2])

    def recalculate(self) -> None:
        geometry = self.geometry_model
        if geometry is None:
            self.statusBar().showMessage("Сначала загрузите корректную конфигурацию")
            return
        hkl = (self.h_spin.value(), self.k_spin.value(), self.l_spin.value())
        try:
            if hkl == (0, 0, 0):
                raise ValueError("(000) не является допустимым рефлексом")
            analysis = calculate_theta_omega(
                geometry,
                hkl=hkl,
                omega_start_deg=self.omega_start.value(),
                omega_stop_deg=self.omega_stop.value(),
                sample_count=self.sample_count.value(),
                omega_zero_readout_deg=self.encoder_zero.value(),
                encoder_sign=int(self.encoder_sign.currentData()),
            )
            figures = make_theta_omega_figures(analysis)
            titles = {
                "theta": f"θgeom(ω) · hkl={analysis.hkl}",
                "detuning": "Отклонение от условия Брэгга",
                "sensitivity": "Локальная чувствительность преобразования",
            }
            for key, figure in figures.items():
                if key not in self._subwindows:
                    subwindow = _FigureSubWindow(key, titles[key], figure, self.mdi_area)
                    self.mdi_area.addSubWindow(subwindow)
                    self._subwindows[key] = subwindow
                    subwindow.show()
                    self._view_actions[key].setChecked(True)
                else:
                    self._subwindows[key].setWindowTitle(titles[key])
                    self._subwindows[key].set_figure(figure)
                    self._subwindows[key].show()
                    self._view_actions[key].setChecked(True)
            self.analysis = analysis
            self.export_button.setEnabled(True)
            self._export_action.setEnabled(True)
            self.d_label.setText(f"d({analysis.hkl}) = {analysis.d_spacing_A:.8f} Å")
            self.summary_label.setText(self._format_summary(analysis))
            self._sync_profile_branches(analysis)
            if "profile" in self._subwindows:
                was_visible = self._subwindows["profile"].isVisible()
                self._recalculate_profile(show=was_visible, report_errors=False)
            if self.spectral_separation_result is not None and not self._separation_dirty:
                was_visible = (
                    "separation" in self._subwindows
                    and self._subwindows["separation"].isVisible()
                )
                self._recalculate_spectral_separation(
                    show=was_visible, report_errors=False,
                )
            self.mdi_area.tileSubWindows()
            self.statusBar().showMessage(
                f"Расчёт обновлён · hkl={analysis.hkl} · {len(analysis.branches)} спектральных компонент",
                5000,
            )
        except Exception as exc:
            self.statusBar().showMessage("Ошибка расчёта θ(ω)")
            self.summary_label.setText(f"Не удалось построить модель:\n{type(exc).__name__}: {exc}")
            QMessageBox.warning(self, "Расчёт θ(ω) не выполнен", f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _format_summary(analysis: ThetaOmegaAnalysis) -> str:
        lines = [
            f"hkl = {analysis.hkl}; d = {analysis.d_spacing_A:.8f} Å",
            f"Ось ω в LAB: ({analysis.omega_axis_lab[0]:+.5f}, {analysis.omega_axis_lab[1]:+.5f}, {analysis.omega_axis_lab[2]:+.5f})",
            f"Нормаль (hkl) в LAB при модельном ω=0: ({analysis.normal_lab_at_model_zero[0]:+.5f}, {analysis.normal_lab_at_model_zero[1]:+.5f}, {analysis.normal_lab_at_model_zero[2]:+.5f})",
            "",
        ]
        for branch in analysis.branches:
            hit_text = (
                "нет данных" if branch.sample_intercept_lab_mm is None
                else "(" + ", ".join(f"{v:+.5f}" for v in branch.sample_intercept_lab_mm) + ") мм"
            )
            lines.append(
                f"{branch.name}: λ={branch.wavelength_A:.9f} Å; "
                f"k̂i(LAB)=({branch.direction_lab[0]:+.7f}, "
                f"{branch.direction_lab[1]:+.7f}, {branch.direction_lab[2]:+.7f}); "
                f"пересечение луча с плоскостью образца={hit_text}"
            )
            if branch.theta_bragg_deg is None:
                lines.append("  θB: недостижим при первом порядке (λ > 2d)")
            else:
                lines.append(
                    f"  θB={branch.theta_bragg_deg:.7f}°; A={branch.projection_offset_A:+.6g}; "
                    f"C={branch.harmonic_amplitude_C:.8f}; "
                    f"Γω={branch.phase_gamma_model_deg if branch.phase_gamma_model_deg is not None else float('nan'):+.6f}°"
                )
                if abs(branch.projection_offset_A) < 1.0e-8:
                    lines.append("  Частный случай A≈0: u(ω)=C·cos(ω+Γω).")
                else:
                    lines.append("  Общий случай A≠0: u(ω)=A+C·cos(ω+Γω); чистый фазовый сдвиг недостаточен.")
                lines.append(f"  Корней θgeom=θB в диапазоне: {len(branch.roots)}")
                for root in branch.roots:
                    sign_label = "Эвальд для +G(hkl)" if root.signed_ewald_for_positive_hkl else "ветвь −G(hkl)"
                    lines.append(f"    ω={root.omega_readout_deg:+.7f}° · {sign_label}")
            if branch.theta_bragg_deg is not None:
                if analysis.omega_readout_deg[0] <= analysis.current_omega_readout_deg <= analysis.omega_readout_deg[-1]:
                    current_idx = int(abs(analysis.omega_readout_deg - analysis.current_omega_readout_deg).argmin())
                    current_theta = float(branch.theta_geom_deg[current_idx])
                    current_detuning = float(branch.detuning_arcsec[current_idx])
                    lines.append(
                        f"  Вблизи ω конфигурации {analysis.current_omega_readout_deg:+.4f}°: "
                        f"θgeom≈{current_theta:.7f}°; Δθ≈{current_detuning:+.2f}\"."
                    )
                else:
                    lines.append("  Текущая ω конфигурации находится вне заданного диапазона сканирования.")
        intercepts = [branch.sample_intercept_lab_mm for branch in analysis.branches]
        if len(intercepts) >= 2 and intercepts[0] is not None and intercepts[1] is not None:
            import numpy as np
            delta = np.asarray(intercepts[1], dtype=float) - np.asarray(intercepts[0], dtype=float)
            lines.append(
                "Смещение центральных точек попадания Kα₂ − Kα₁ в плоскости образца: "
                f"({delta[0]:+.5f}, {delta[1]:+.5f}, {delta[2]:+.5f}) мм; "
                f"|Δr|={float(np.linalg.norm(delta)):.5f} мм."
            )
        root_pairs = pair_spectral_bragg_roots(analysis)
        if root_pairs:
            lines.append("Расчётное разделение моторных положений корней Kα-дублета:")
            for pair in root_pairs:
                sign_label = "+G(hkl)" if pair.signed_ewald_for_positive_hkl else "−G(hkl)"
                lines.append(
                    f"  {pair.second_branch_name} − {pair.first_branch_name}, {sign_label}: "
                    f"Δω={pair.delta_omega_second_minus_first_arcsec:+.3f} arcsec; "
                    f"ω₁={pair.omega_first_readout_deg:+.7f}°, "
                    f"ω₂={pair.omega_second_readout_deg:+.7f}°"
                )
        lines.extend(("", "Условие θgeom=θB — только угол падения; попадание на детектор требует отдельной проверки векторного условия и активной области.", "Геометрическая модель центральных лучей; интенсивность/динамическая дифракция не моделируются."))
        return "\n".join(lines)

    def _show_plot_window(self, key: str, checked: bool) -> None:
        if key == "profile" and checked and key not in self._subwindows:
            self._recalculate_profile(show=True)
            return
        if key == "separation" and checked and (
            key not in self._subwindows or self._separation_dirty
        ):
            self._recalculate_spectral_separation(show=True)
            return
        window = self._subwindows.get(key)
        if window is None:
            if checked:
                self.recalculate()
            return
        if checked:
            window.show()
            window.raise_()
        else:
            window.hide()

    def _sync_profile_branches(self, analysis: ThetaOmegaAnalysis) -> None:
        current = int(self.profile_branch_combo.currentData() or 0)
        self.profile_branch_combo.blockSignals(True)
        self.profile_branch_combo.clear()
        for index, branch in enumerate(analysis.branches):
            self.profile_branch_combo.addItem(
                f"{branch.name} · λ={branch.wavelength_A:.7f} Å",
                index,
            )
        if analysis.branches:
            target = min(current, len(analysis.branches) - 1)
            self.profile_branch_combo.setCurrentIndex(target)
        self.profile_branch_combo.blockSignals(False)

    def _recalculate_profile(self, *, show: bool = True, report_errors: bool = True) -> None:
        analysis = self.analysis
        if analysis is None:
            self.statusBar().showMessage("Сначала пересчитайте геометрию")
            return
        branch_index = int(self.profile_branch_combo.currentData() or 0)
        try:
            common_profile = {
                "branch_index": branch_index,
                "fwhm_true_arcsec": self.profile_fwhm.value(),
                "lorentz_fraction": self.profile_eta.value(),
            }
            reference_result = calculate_profile_distortion(
                analysis, **common_profile,
            )
            result = calculate_profile_distortion(
                analysis,
                **common_profile,
                normal_out_of_plane_delta_deg=self.profile_normal_tilt.value(),
                beam_out_of_plane_delta_deg=self.profile_beam_tilt.value(),
                omega_axis_tilt_x_deg=self.profile_axis_tilt_x.value(),
                omega_axis_tilt_y_deg=self.profile_axis_tilt_y.value(),
                encoder_scale_error_ppm=self.profile_encoder_scale_ppm.value(),
            )
            figure = make_profile_distortion_figure(result, reference_result)
            title = f"Профиль КДО · {result.branch_name} · hkl={result.hkl}"
            if "profile" not in self._subwindows:
                subwindow = _FigureSubWindow("profile", title, figure, self.mdi_area)
                self.mdi_area.addSubWindow(subwindow)
                self._subwindows["profile"] = subwindow
            else:
                subwindow = self._subwindows["profile"]
                subwindow.setWindowTitle(title)
                subwindow.set_figure(figure)
            self.profile_result = result
            self.profile_export_button.setEnabled(True)
            width_error_pct = 100.0 * (result.width_ratio_naive_to_true - 1.0)
            center_shift_arcsec = (
                result.omega_bragg_readout_deg - reference_result.omega_bragg_readout_deg
            ) * 3600.0
            reference_width_error = 100.0 * (
                reference_result.width_ratio_naive_to_true - 1.0
            )
            self.profile_metrics_label.setText(
                f"ωBragg = {result.omega_bragg_readout_deg:+.7f}°; "
                f"сдвиг центра к JSON = {center_shift_arcsec:+.2f}\"\n"
                f"dθ/dω = {result.dtheta_domega_at_peak:+.8f}; "
                f"d²θ/dω² = {result.d2theta_domega2_at_peak_per_deg:+.3e} °⁻¹\n"
                f"FWHM истинная = {result.fwhm_true_arcsec:.3f}\"; "
                f"по ω (1:1) = {result.fwhm_naive_arcsec:.3f}\" "
                f"({width_error_pct:+.5f}%); асимметрия = {result.asymmetry_percent:+.5f}%\n"
                f"База JSON: ошибка ширины {reference_width_error:+.5f}%; "
                f"асимметрия {reference_result.asymmetry_percent:+.5f}%\n"
                f"εn = {result.epsilon_normal_deg:+.4f}°; εb = {result.epsilon_beam_deg:+.4f}°; "
                f"A = {result.projection_offset_A:+.3e}; C = {result.harmonic_amplitude_C:.8f}; "
                f"масштаб энкодера = {result.encoder_scale_factor:.8f}"
            )
            self._view_actions["profile"].setChecked(bool(show or subwindow.isVisible()))
            if show:
                self.control_tabs.setCurrentIndex(1)
                subwindow.show()
                subwindow.raise_()
                self.mdi_area.tileSubWindows()
            self.statusBar().showMessage(
                f"Модель профиля обновлена · {result.branch_name} · "
                f"изменение FWHM {width_error_pct:+.5f}%",
                7000,
            )
        except Exception as exc:
            self.profile_result = None
            self.profile_export_button.setEnabled(False)
            self._view_actions["profile"].setChecked(False)
            self.profile_metrics_label.setText(
                f"Не удалось построить профиль:\\n{type(exc).__name__}: {exc}"
            )
            self.statusBar().showMessage("Модель профиля не рассчитана")
            if report_errors:
                QMessageBox.warning(
                    self, "Модель профиля КДО не построена",
                    f"{type(exc).__name__}: {exc}",
                )

    def _apply_ideal_symmetry_scenario(self) -> None:
        """Set profile-only perturbations that make beam and plane normal ⟂ ω axis."""
        analysis = self.analysis
        if analysis is None or not analysis.branches:
            self.statusBar().showMessage("Сначала пересчитайте геометрию")
            return
        branch_index = int(self.profile_branch_combo.currentData() or 0)
        branch = analysis.branches[branch_index]
        axis = analysis.omega_axis_lab

        def axis_component_angle(vector) -> float:
            projection = sum(float(v) * float(a) for v, a in zip(vector, axis))
            return math.degrees(math.asin(max(-1.0, min(1.0, projection))))

        epsilon_normal = axis_component_angle(analysis.normal_lab_at_model_zero)
        epsilon_beam = axis_component_angle(branch.direction_lab)
        self.profile_normal_tilt.setValue(-epsilon_normal)
        self.profile_beam_tilt.setValue(-epsilon_beam)
        self.profile_axis_tilt_x.setValue(0.0)
        self.profile_axis_tilt_y.setValue(0.0)
        self.profile_encoder_scale_ppm.setValue(0.0)
        self._recalculate_profile(show=True)

    def _on_separation_parameter_changed(self, index: int) -> None:
        had_result = self.spectral_separation_result is not None
        was_visible = (
            "separation" in self._subwindows
            and self._subwindows["separation"].isVisible()
        )
        key = self.separation_parameter_combo.itemData(index)
        parameter = next((item for item in SEPARATION_PARAMETERS if item.key == key), None)
        if parameter is None:
            return
        decimals = 1 if parameter.unit == "ppm" else (2 if parameter.unit == "″" else 4)
        for spin, value in zip(
            (self.separation_min_spin, self.separation_max_spin),
            (parameter.minimum, parameter.maximum),
        ):
            spin.blockSignals(True)
            spin.setDecimals(decimals)
            spin.setRange(parameter.minimum, parameter.maximum)
            spin.setSingleStep(parameter.step)
            spin.setSuffix(f" {parameter.unit}")
            spin.setValue(value)
            spin.blockSignals(False)
        self.spectral_separation_result = None
        self._separation_dirty = False
        self.separation_export_button.setEnabled(False)
        self.separation_metrics_label.setText(
            f"Однофакторный анализ: {parameter.label}. Все остальные добавочные ошибки равны нулю. "
            "Нажмите «Рассчитать разделение»."
        )
        if had_result and self.analysis is not None:
            self._recalculate_spectral_separation(
                show=was_visible, report_errors=False,
            )

    def _mark_separation_dirty(self, *_args) -> None:
        if self.spectral_separation_result is None:
            return
        self._separation_dirty = True
        self.separation_export_button.setEnabled(False)
        self.separation_metrics_label.setText(
            "Параметры sweep изменены. Предыдущий график пока оставлен для сравнения; "
            "нажмите «Рассчитать разделение», чтобы обновить его и разрешить экспорт."
        )

    def _recalculate_spectral_separation(
        self, *, show: bool = True, report_errors: bool = True,
    ) -> None:
        analysis = self.analysis
        if analysis is None:
            self.statusBar().showMessage("Сначала пересчитайте геометрию θ(ω)")
            return
        key = self.separation_parameter_combo.currentData()
        try:
            result = calculate_spectral_separation_sweep(
                analysis,
                parameter_key=str(key),
                minimum=self.separation_min_spin.value(),
                maximum=self.separation_max_spin.value(),
                sample_count=self.separation_sample_count.value(),
            )
            figure = make_spectral_separation_figure(result)
            title = f"Разделение Kα₁–Kα₂ · hkl={result.hkl} · {result.parameter.label}"
            if "separation" not in self._subwindows:
                subwindow = _FigureSubWindow(
                    "separation", title, figure, self.mdi_area,
                )
                self.mdi_area.addSubWindow(subwindow)
                self._subwindows["separation"] = subwindow
            else:
                subwindow = self._subwindows["separation"]
                subwindow.setWindowTitle(title)
                subwindow.set_figure(figure)

            self.spectral_separation_result = result
            self._separation_dirty = False
            summary_lines = [
                f"hkl={result.hkl}; {result.first_branch_name}: λ={result.first_wavelength_A:.9f} Å; "
                f"{result.second_branch_name}: λ={result.second_wavelength_A:.9f} Å.",
                f"Пара корней относится к {result.series[0].label}.",
                f"Номинальные корни: ω(Kα₁)={result.nominal_root_pairs[0].omega_first_readout_deg:+.7f}°; "
                f"ω(Kα₂)={result.nominal_root_pairs[0].omega_second_readout_deg:+.7f}°; "
                f"Δω={result.nominal_root_pairs[0].delta_omega_signed_arcsec:+.4f}″.",
                f"Диапазон скана: {result.sample_scan_start_deg:+.6f}…{result.sample_scan_stop_deg:+.6f}°.",
            ]
            for series in result.series:
                finite = np.isfinite(series.separation_arcsec)
                if not np.any(finite):
                    summary_lines.append(f"{series.label}: корни не удалось рассчитать во всём диапазоне ошибок.")
                    continue
                values = np.asarray(series.separation_arcsec)[finite]
                changes = np.asarray(series.change_from_nominal_arcsec)[finite]
                inside = (
                    np.asarray(series.first_root_in_scan, dtype=bool)
                    & np.asarray(series.second_root_in_scan, dtype=bool)
                    & finite
                )
                summary_lines.append(
                    f"Номинальное |Δω|={series.nominal_separation_arcsec:.4f}″; "
                    f"при sweep: {np.min(values):.4f}…{np.max(values):.4f}″; "
                    f"max |изменение|={np.max(np.abs(changes)):.4f}″."
                )
                summary_lines.append(
                    f"Локальная чувствительность при нуле: "
                    f"{series.sensitivity_at_zero_arcsec_per_unit:+.6g}″/{result.parameter.unit}; "
                    f"оба корня внутри скана в {int(np.count_nonzero(inside))}/{len(inside)} точках."
                )
                if result.parameter.key == "encoder_zero":
                    summary_lines.append(
                        "Контроль: ошибка нуля переносит оба корня совместно и не меняет их расстояние."
                    )
                elif result.parameter.key == "encoder_scale":
                    summary_lines.append(
                        "Ошибка масштаба энкодера изменяет измеряемое расстояние между показаниями ω."
                    )
            self.separation_metrics_label.setText("\n".join(summary_lines))
            self.separation_export_button.setEnabled(True)
            self._view_actions["separation"].setChecked(bool(show or subwindow.isVisible()))
            if show:
                self.control_tabs.setCurrentIndex(2)
                subwindow.show()
                subwindow.raise_()
                self.mdi_area.tileSubWindows()
            self.statusBar().showMessage(
                f"Разделение Kα рассчитано · {result.parameter.label} · "
                f"номинал {result.series[0].nominal_separation_arcsec:.3f}″",
                7000,
            )
        except Exception as exc:
            self.separation_export_button.setEnabled(False)
            self.separation_metrics_label.setText(
                f"Не удалось рассчитать разделение Kα₁–Kα₂:\n{type(exc).__name__}: {exc}"
            )
            self.statusBar().showMessage("Разделение Kα₁–Kα₂ не рассчитано")
            if report_errors:
                QMessageBox.warning(
                    self, "Расчёт разделения Kα₁–Kα₂ не выполнен",
                    f"{type(exc).__name__}: {exc}",
                )

    def _export_spectral_separation_csv(self) -> None:
        result = self.spectral_separation_result
        if result is None:
            return
        default_name = (
            f"kalpha_separation_hkl_{result.hkl[0]}_{result.hkl[1]}_{result.hkl[2]}_"
            f"{result.parameter.key}.csv"
        )
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить чувствительность разделения Kα₁–Kα₂",
            str(self.config_path.parent / default_name), "CSV (*.csv)",
        )
        if not path:
            return
        try:
            with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
                handle.write("# CENTRAL-RAY KINEMATIC MODEL; NOT EXPERIMENTAL DATA\n")
                handle.write(
                    f"# hkl={result.hkl}; first={result.first_branch_name}; "
                    f"lambda1_A={result.first_wavelength_A:.12g}; "
                    f"second={result.second_branch_name}; lambda2_A={result.second_wavelength_A:.12g}\n"
                )
                handle.write(
                    f"# parameter={result.parameter.key}; unit={result.parameter.unit}; "
                    f"scan_deg=[{result.sample_scan_start_deg:.12g},{result.sample_scan_stop_deg:.12g}]; "
                    f"monochromator_trace_used={result.monochromator_trace_used}\n"
                )
                for pair in result.nominal_root_pairs:
                    handle.write(
                        f"# nominal_pair={pair.reciprocal_vector_label}; "
                        f"omega_Kalpha1_deg={pair.omega_first_readout_deg:.12g}; "
                        f"omega_Kalpha2_deg={pair.omega_second_readout_deg:.12g}; "
                        f"delta_omega_arcsec={pair.delta_omega_signed_arcsec:.12g}\n"
                    )
                writer = csv.writer(handle, delimiter=";")
                writer.writerow((
                    "parameter_value", "parameter_unit", "projection_family",
                    "omega_Kalpha1_readout_deg", "omega_Kalpha2_readout_deg",
                    "delta_omega_signed_arcsec", "separation_abs_arcsec",
                    "change_from_nominal_arcsec", "Kalpha1_root_in_scan", "Kalpha2_root_in_scan",
                    "nominal_separation_arcsec",
                ))
                for series in result.series:
                    for index, value in enumerate(result.parameter_values):
                        writer.writerow((
                            float(value), result.parameter.unit, series.label,
                            float(series.omega_first_readout_deg[index]),
                            float(series.omega_second_readout_deg[index]),
                            float(series.delta_omega_signed_arcsec[index]),
                            float(series.separation_arcsec[index]),
                            float(series.change_from_nominal_arcsec[index]),
                            bool(series.first_root_in_scan[index]),
                            bool(series.second_root_in_scan[index]),
                            series.nominal_separation_arcsec,
                        ))
            self.statusBar().showMessage(f"CSV разделения Kα сохранён: {path}", 6000)
        except Exception as exc:
            QMessageBox.critical(
                self, "Ошибка экспорта разделения Kα", f"{type(exc).__name__}: {exc}",
            )

    def _export_profile_csv(self) -> None:
        result = self.profile_result
        if result is None:
            return
        default_name = f"profile_distortion_hkl_{result.hkl[0]}_{result.hkl[1]}_{result.hkl[2]}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить синтетический профиль",
            str(self.config_path.parent / default_name),
            "CSV (*.csv)",
        )
        if not path:
            return
        try:
            with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
                handle.write("# SYNTHETIC MODEL; NOT EXPERIMENTAL DATA\n")
                handle.write(f"# hkl={result.hkl}; branch={result.branch_name}; lambda_A={result.wavelength_A:.12g}\n")
                handle.write(f"# thetaB_deg={result.theta_bragg_deg:.12g}; omegaBragg_readout_deg={result.omega_bragg_readout_deg:.12g}\n")
                handle.write(f"# true_FWHM_arcsec={result.fwhm_true_arcsec:.12g}; lorentz_fraction={result.lorentz_fraction:.12g}\n")
                handle.write(
                    f"# epsilon_normal_deg={result.epsilon_normal_deg:.12g}; "
                    f"epsilon_beam_deg={result.epsilon_beam_deg:.12g}; "
                    f"epsilon_axis_x_deg={result.epsilon_axis_x_deg:.12g}; "
                    f"epsilon_axis_y_deg={result.epsilon_axis_y_deg:.12g}\n"
                )
                handle.write(
                    f"# encoder_scale_factor={result.encoder_scale_factor:.12g}; "
                    f"A={result.projection_offset_A:.12g}; "
                    f"C={result.harmonic_amplitude_C:.12g}; "
                    f"Gamma_omega_deg={result.phase_gamma_deg:.12g}\n"
                )
                handle.write(
                    f"# dtheta_domega={result.dtheta_domega_at_peak:.12g}; "
                    f"d2theta_domega2_per_deg={result.d2theta_domega2_at_peak_per_deg:.12g}; "
                    f"width_ratio_naive_to_true={result.width_ratio_naive_to_true:.12g}; "
                    f"FWHM_naive_arcsec={result.fwhm_naive_arcsec:.12g}; "
                    f"asymmetry_percent={result.asymmetry_percent:.12g}\n"
                )
                writer = csv.writer(handle, delimiter=";")
                writer.writerow((
                    "omega_readout_deg",
                    "true_theta_detuning_arcsec",
                    "naive_theta_detuning_arcsec",
                    "intensity",
                    "ideal_theta_offset_arcsec",
                    "ideal_intensity",
                ))
                writer.writerows(zip(
                    result.omega_readout_deg,
                    result.true_theta_detuning_arcsec,
                    result.naive_theta_detuning_arcsec,
                    result.intensity,
                    result.ideal_theta_arcsec,
                    result.ideal_intensity,
                ))
            self.statusBar().showMessage(f"Синтетический профиль сохранён: {path}", 6000)
        except Exception as exc:
            QMessageBox.critical(
                self, "Ошибка экспорта профиля", f"{type(exc).__name__}: {exc}",
            )

    def _export_csv(self) -> None:
        if self.analysis is None:
            return
        default_name = f"theta_omega_hkl_{self.analysis.hkl[0]}_{self.analysis.hkl[1]}_{self.analysis.hkl[2]}.csv"
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить расчёт θ(ω)", str(self.config_path.parent / default_name),
            "CSV (*.csv)",
        )
        if not path:
            return
        analysis = self.analysis
        columns = ["omega_readout_deg", "omega_model_deg"]
        arrays = [analysis.omega_readout_deg, analysis.omega_model_deg]
        for index, branch in enumerate(analysis.branches, start=1):
            prefix = f"line{index}_{branch.name.replace(' ', '_')}"
            columns.extend((
                f"{prefix}_theta_geom_deg",
                f"{prefix}_theta_bragg_deg",
                f"{prefix}_detuning_arcsec",
                f"{prefix}_dtheta_domega",
                f"{prefix}_domega_dtheta",
                f"{prefix}_signed_projection",
            ))
            theta_b = (
                [branch.theta_bragg_deg] * len(analysis.omega_readout_deg)
                if branch.theta_bragg_deg is not None
                else [float("nan")] * len(analysis.omega_readout_deg)
            )
            arrays.extend((
                branch.theta_geom_deg,
                theta_b,
                branch.detuning_arcsec,
                branch.dtheta_domega,
                branch.domega_dtheta,
                branch.signed_projection,
            ))
        try:
            with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
                handle.write(f"# hkl={analysis.hkl}; d_A={analysis.d_spacing_A:.12g}\n")
                handle.write(f"# omega_zero_readout_deg={analysis.omega_zero_readout_deg}; encoder_sign={analysis.encoder_sign}\n")
                for index, branch in enumerate(analysis.branches, start=1):
                    handle.write(
                        f"# line{index}={branch.name}; lambda_A={branch.wavelength_A:.12g}; "
                        f"thetaB_deg={branch.theta_bragg_deg}; direction_LAB={branch.direction_lab}; "
                        f"A={branch.projection_offset_A:.12g}; "
                        f"B={branch.projection_cos_coefficient_B:.12g}; "
                        f"D={branch.projection_sin_coefficient_D:.12g}; "
                        f"C={branch.harmonic_amplitude_C:.12g}; "
                        f"Gamma_omega_deg={branch.phase_gamma_model_deg}; "
                        f"sample_intercept_LAB_mm={branch.sample_intercept_lab_mm}\n"
                    )
                for pair in pair_spectral_bragg_roots(analysis):
                    handle.write(
                        f"# doublet_root_pair: sign={pair.projection_sign}; "
                        f"first={pair.first_branch_name}@{pair.omega_first_readout_deg:.12g}deg; "
                        f"second={pair.second_branch_name}@{pair.omega_second_readout_deg:.12g}deg; "
                        f"delta_second_minus_first_arcsec={pair.delta_omega_second_minus_first_arcsec:.12g}\n"
                    )
                writer = csv.writer(handle, delimiter=";")
                writer.writerow(columns)
                writer.writerows(zip(*arrays))
            self.statusBar().showMessage(f"CSV сохранён: {path}", 6000)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка экспорта CSV", f"{type(exc).__name__}: {exc}")


def run_window(config_path: str | Path | None = None) -> int:
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("ROC-MCS Theta-Omega Analysis")
    window = ThetaOmegaAnalysisWindow(config_path)
    window.show()
    return int(app.exec())
