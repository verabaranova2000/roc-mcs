from __future__ import annotations

"""Standalone PyQt6/VTK workbench for the monochromator head and exit rays."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import (
    QApplication, QAbstractSpinBox, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSizePolicy, QSpinBox, QSplitter, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from roc_mcs.monochromator_optics.model import (
    MonochromatorOpticsConfig,
    MonochromatorOpticsResult,
    calculate_optics,
    config_from_mapping,
    config_from_installation_mappings,
    config_to_mapping,
)
from roc_mcs.monochromator_optics.plotting import make_panel_figure
from roc_mcs.monochromator_optics.detector import (
    DetectorGeometry, decompose_direct_beam, load_pixet_ascii,
    project_finite_beam_to_detector,
)
from roc_mcs.monochromator_optics.detector_plotting import make_detector_figure


ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG = ROOT / "config" / "monochromator_optics_nominal.json"
INSTALLATION_CONFIG = ROOT / "config" / "instrument_kinematics_nominal.json"


def load_consistent_config(path: Path) -> MonochromatorOpticsConfig:
    """Load an optics JSON with fixed source geometry from installation settings."""
    optics_values = json.loads(path.expanduser().read_text(encoding="utf-8-sig"))
    if not isinstance(optics_values, dict):
        raise ValueError("Файл конфигурации монохроматора должен содержать JSON-объект")
    installation_values = json.loads(INSTALLATION_CONFIG.read_text(encoding="utf-8-sig"))
    if not isinstance(installation_values, dict):
        raise ValueError("Файл фиксированной геометрии должен содержать JSON-объект")
    return config_from_installation_mappings(optics_values, installation_values)


class _PlotPanel(QWidget):
    def __init__(self, key: str, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from roc_mcs.gui.instrument_kinematics.tools_widget import InstrumentPlotToolsWidget

        self.key = key
        self.setObjectName(f"monochromatorOpticsPanel_{key}")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        self.tools_widget = InstrumentPlotToolsWidget(
            include_orientation=False, capture_enabled=False, parent=self,
        )
        layout.addWidget(self.tools_widget, 0)
        self.figure = Figure(figsize=(7, 5), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.canvas, 1)
        self.result: MonochromatorOpticsResult | None = None
        self.tools_widget.reset_view_requested.connect(self.reset_view)

    def set_result(self, result: MonochromatorOpticsResult):
        new_figure = make_panel_figure(result, self.key)
        old_figure = self.figure
        self.canvas.figure = new_figure
        new_figure.set_canvas(self.canvas)
        self.figure = new_figure
        self.result = result
        self.canvas.draw_idle()
        old_figure.clear()

    def reset_view(self):
        for ax in self.figure.axes:
            ax.relim()
            ax.autoscale_view()
        self.canvas.draw_idle()


class _DetectorPanel(QWidget):
    """Measured detector image, constrained two-line reconstruction and ideal ray map."""

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from roc_mcs.gui.instrument_kinematics.tools_widget import InstrumentPlotToolsWidget

        self.setObjectName("monochromatorOpticsDetectorPanel")
        self._result: MonochromatorOpticsResult | None = None
        self._measurement = None
        self._decomposition = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(2)
        controls = QHBoxLayout()
        self.load_button = QPushButton("Открыть кадр Event/iToT…", self)
        self.load_button.clicked.connect(self._load_measurement_dialog)
        controls.addWidget(self.load_button)
        self.measurement_label = QLabel("Измерение не загружено", self)
        self.measurement_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        controls.addWidget(self.measurement_label, 1)
        layout.addLayout(controls)
        self.tools_widget = InstrumentPlotToolsWidget(
            include_orientation=False, capture_enabled=False, parent=self,
        )
        layout.addWidget(self.tools_widget, 0)
        self.figure = Figure(figsize=(12, 8), dpi=100, constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.canvas, 1)
        self.info_label = QLabel("F: измерение и модель детекторной плоскости", self)
        self.info_label.setWordWrap(True)
        self.info_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.info_label, 0)
        self.tools_widget.reset_view_requested.connect(self.reset_view)
        default_measurement = (
            ROOT / "data" / "monochromator_optics" / "direct_beam_440" / "пучок1_Event.txt"
        )
        if default_measurement.is_file():
            try:
                self._measurement = load_pixet_ascii(default_measurement)
                self.measurement_label.setText(
                    f"{self._measurement.path.name} · {self._measurement.frame_name} · "
                    f"{self._measurement.counts.shape[1]}×{self._measurement.counts.shape[0]}"
                )
            except Exception as exc:
                self.measurement_label.setText(f"Не удалось загрузить исходный кадр: {exc}")

    def _load_measurement_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть кадр детектора Pixet", str(ROOT / "data" / "monochromator_optics"),
            "Pixet ASCII (*.txt);;Все файлы (*.*)",
        )
        if not path:
            return
        try:
            self._measurement = load_pixet_ascii(path)
            self.measurement_label.setText(
                f"{self._measurement.path.name} · {self._measurement.frame_name} · "
                f"{self._measurement.counts.shape[1]}×{self._measurement.counts.shape[0]}"
            )
            if self._result is not None:
                self.set_result(self._result)
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка чтения кадра детектора", f"{type(exc).__name__}: {exc}")

    def set_result(self, result: MonochromatorOpticsResult):
        self._result = result
        if self._measurement is None:
            self.info_label.setText("F: загрузите Pixet Event/iToT кадр для построения карты на детекторе.")
            return
        cfg = result.config
        geometry = DetectorGeometry(
            distance_from_crystal_mm=cfg.detector_distance_mm,
            pixel_pitch_mm=cfg.detector_pixel_pitch_mm,
            pixels_x=cfg.detector_pixels_x,
            pixels_y=cfg.detector_pixels_y,
            detector_roll_deg=cfg.detector_roll_deg,
            apply_collimator=cfg.detector_apply_collimator,
            apply_slit=False,
            column_sign=cfg.detector_column_sign,
        )
        try:
            decomposition = decompose_direct_beam(
                self._measurement, trace=result.bragg_trace, geometry=geometry,
            )
            geometric_maps = None
            geometric_status = "конечный пучок отключён"
            if result.finite_beam is not None:
                geometric_maps = project_finite_beam_to_detector(
                    result.finite_beam,
                    geometry=geometry,
                    center_column_px=decomposition.fit.center_column_px,
                    center_row_px=decomposition.fit.center_row_px,
                    kalpha2_to_kalpha1_ratio=decomposition.fit.kalpha2_to_kalpha1_area_ratio,
                )[:2]
                geometric_status = "геометрический лучевой расчёт; без эмпирического detector PSF"
            decomposition = replace(
                decomposition,
                geometric_ray_maps=geometric_maps,
                geometric_ray_map_status=geometric_status,
            )
            figure = make_detector_figure(decomposition, geometric_maps=geometric_maps)
            old = self.figure
            self.canvas.figure = figure
            figure.set_canvas(self.canvas)
            self.figure = figure
            self._decomposition = decomposition
            self.canvas.draw_idle()
            old.clear()
            fit = decomposition.fit
            analysis = decomposition.analysis
            delta = fit.line_separation_column_px
            self.info_label.setText(
                f"Измерение: {analysis.total_counts:,.0f} событий; центр "
                f"({analysis.centroid_column_px:.2f}; {analysis.centroid_row_px:.2f}) px; "
                f"наклон {analysis.detector_roll_deg:.3f}°. Поперечная FWHM суммарной "
                f"полосы {analysis.horizontal_fwhm_px:.2f} px ({analysis.horizontal_fwhm_mm:.3f} мм). "
                f"Геометрический разнос Kα₂−Kα₁: {delta:.2f} px / "
                f"{delta * geometry.pixel_pitch_mm:.3f} мм при L={geometry.distance_from_crystal_mm:.1f} мм. "
                f"Подогнанная FWHM каждой компоненты {fit.kalpha1_fwhm_px:.2f} px; "
                f"отношение площадей Kα₂/Kα₁={fit.kalpha2_to_kalpha1_area_ratio:.3f}; "
                f"перекрытие слабейшей компоненты={fit.overlap_fraction_of_weaker_line:.1%}; "
                f"R²={fit.profile_r2:.4f}, RMSE/peak={fit.profile_rmse_relative_to_peak:.2%}. "
                f"Вертикальный 5–95%-интервал {analysis.vertical_90_width_px:.1f} px "
                f"({analysis.vertical_90_width_mm:.2f} мм); доля сигнала в верхней/нижней "
                f"краевой полосе 8% матрицы={analysis.vertical_edge_fraction:.1%}. "
                f"Fit — эмпирическая декомпозиция: разнос зафиксирован геометрией с учётом "
                f"разных точек отражения, а не независимо измерен из интегрального Event."
            )
        except Exception as exc:
            self.info_label.setText(f"Ошибка детекторного расчёта: {type(exc).__name__}: {exc}")
            self.canvas.draw_idle()

    def reset_view(self):
        for ax in self.figure.axes:
            ax.relim()
            ax.autoscale_view()
        self.canvas.draw_idle()

    def shutdown(self):
        self.tools_widget.prepare_for_shutdown()


class _TabbedProjectionPanel(QWidget):
    """C, E and detector-plane F views inside the established MDI C window."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget(self)
        self.projection = _PlotPanel("c", self.tabs)
        self.diagnostics = _PlotPanel("e", self.tabs)
        self.detector = _DetectorPanel(self.tabs)
        self.tabs.addTab(self.projection, "C · Вид сверху")
        self.tabs.addTab(self.diagnostics, "E · Фокус и Darwin")
        self.tabs.addTab(self.detector, "F · Детектор")
        layout.addWidget(self.tabs, 1)

    def set_result(self, result):
        self.projection.set_result(result)
        self.diagnostics.set_result(result)
        self.detector.set_result(result)

    def shutdown(self):
        for panel in (self.projection, self.diagnostics):
            panel.tools_widget.prepare_for_shutdown()
        self.detector.shutdown()


class _TrackedVTKWidget:
    """Factory namespace so QVTK import remains optional until the D panel."""

    @staticmethod
    def create(parent):
        import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
        import vtkmodules.vtkInteractionStyle  # noqa: F401
        import vtkmodules.qt as vtk_qt
        vtk_qt.PyQtImpl = "PyQt6"
        from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
        from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
        from roc_mcs.gui.monochromator_optics.vtk_scene import MonochromatorVTKScene

        class TrackedQVTK(QVTKRenderWindowInteractor):
            def __init__(self, widget_parent=None):
                super().__init__(widget_parent)
                self._roc_finalized = False
                self._roc_resources_finalized = False

            def paintEvent(self, event):  # noqa: N802
                if self._roc_finalized or self._roc_resources_finalized:
                    event.accept()
                    return
                super().paintEvent(event)

            def resizeEvent(self, event):  # noqa: N802
                if self._roc_finalized or self._roc_resources_finalized:
                    event.accept()
                    return
                super().resizeEvent(event)

            def TimerEvent(self):  # noqa: N802
                if not self._roc_finalized and not self._roc_resources_finalized:
                    super().TimerEvent()

            def prepare_for_shutdown(self):
                if self._roc_finalized:
                    return
                self._roc_finalized = True
                try:
                    timer = getattr(self, "_Timer", None)
                    if timer is not None:
                        timer.stop()
                except RuntimeError:
                    pass
                try:
                    self.setUpdatesEnabled(False)
                except RuntimeError:
                    pass

            def finalize_vtk_resources(self):
                if self._roc_resources_finalized:
                    return
                self._roc_resources_finalized = True
                self.prepare_for_shutdown()
                try:
                    if self._Iren is not None:
                        style = self._Iren.GetInteractorStyle()
                        if style is not None:
                            try:
                                style.StopState()
                                style.ReleaseFocus()
                            except Exception:
                                pass
                        self._Iren.Disable()
                        self._Iren.TerminateApp()
                except Exception:
                    pass
                try:
                    render_window = self.GetRenderWindow()
                    if render_window is not None:
                        render_window.Finalize()
                except Exception:
                    pass

            def closeEvent(self, event):  # noqa: N802
                # The MDI subwindow hides this reusable canvas; the owning main
                # window performs the one and only native VTK teardown.
                event.accept()

        canvas = TrackedQVTK(parent)
        canvas.setObjectName("monochromatorOpticsVTKCanvas")
        canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        canvas.setMouseTracking(True)
        canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        canvas.GetRenderWindow().SetAlphaBitPlanes(1)
        canvas.GetRenderWindow().SetMultiSamples(0)
        canvas.Initialize()
        interactor = canvas._Iren
        interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
        scene = MonochromatorVTKScene(canvas.GetRenderWindow(), interactor)
        return canvas, scene


class _VTKPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        from roc_mcs.gui.instrument_kinematics.tools_widget import InstrumentPlotToolsWidget

        self.setObjectName("monochromatorOpticsPanel_d")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.setSpacing(0)
        self.tools_widget = InstrumentPlotToolsWidget(
            include_orientation=True, capture_enabled=False, parent=self,
        )
        layout.addWidget(self.tools_widget, 0)
        self.canvas = None
        self.scene = None
        self.vtk_error = None
        try:
            self.canvas, self.scene = _TrackedVTKWidget.create(self)
            layout.addWidget(self.canvas, 1)
            self.tools_widget.reset_view_requested.connect(self.scene.fit_view)
            self.tools_widget.camera_axis_direction_requested.connect(self.scene.set_camera_axis)
            self.tools_widget.perspective_view_requested.connect(self.scene.set_isometric_view)
            self.tools_widget.beam_appearance_changed.connect(self.scene.set_beam_appearance)
            appearance = self.tools_widget.beam_appearance
            # The shared toolbar was designed for volumetric beams (low opacity).
            # A central-ray scene uses visible line trajectories, so initialise
            # those controls with line-appropriate opacity while retaining the
            # same validated colour/visibility editor.
            appearance.update({
                "kalpha1_color": "#D1495B", "kalpha2_color": "#277DA1",
                "kalpha1_opacity": 0.95, "kalpha2_opacity": 0.95,
            })
            self.tools_widget.set_beam_appearance(appearance, emit=False)
            self.scene.set_beam_appearance(appearance)
            self.tools_widget.set_scene_available(True)
        except Exception as exc:
            self.vtk_error = exc
            fallback = QLabel(
                "3D-сцена недоступна в этом Python-окружении.\n"
                "Проверьте установку совместимых VTK и PyQt6.\n\n"
                f"{type(exc).__name__}: {exc}", self,
            )
            fallback.setWordWrap(True)
            fallback.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fallback.setObjectName("monochromatorVTKUnavailable")
            layout.addWidget(fallback, 1)
            self.tools_widget.set_scene_available(False)
        self.result: MonochromatorOpticsResult | None = None

    def set_result(self, result):
        self.result = result
        if self.scene is not None:
            self.scene.set_result(result)

    def shutdown(self):
        self.tools_widget.prepare_for_shutdown()
        if self.scene is not None:
            self.scene.close()
        if self.canvas is not None:
            self.canvas.finalize_vtk_resources()


class MonochromatorOpticsWindow(QMainWindow):
    def __init__(self, initial_config: MonochromatorOpticsConfig | None = None, parent=None):
        super().__init__(parent)
        from roc_mcs.gui.instrument_kinematics.workspace import InstrumentMdiArea

        self.setWindowTitle("ROC-MCS · Монохроматор, щель и выходной коллиматор")
        self.setMinimumSize(1180, 760)
        self._config = initial_config or load_consistent_config(DEFAULT_CONFIG)
        self._result: MonochromatorOpticsResult | None = None
        self._mdi = InstrumentMdiArea(self, settings_scope="monochromator_optics")
        self._panels: dict[str, QWidget] = {}
        self._fields: dict[str, Any] = {}
        self._shutdown_done = False

        central = QWidget(self)
        root = QVBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)
        root.addWidget(self._build_toolbar(), 0)
        splitter = QSplitter(Qt.Orientation.Horizontal, central)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self._build_parameter_sidebar())
        splitter.addWidget(self._mdi)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([365, 1080])
        root.addWidget(splitter, 1)
        self.setCentralWidget(central)
        self._build_mdi_panels()
        self._set_controls(self._config)
        self._recalculate(show_message=False)
        self._install_menu()

    def _build_toolbar(self):
        bar = QWidget(self)
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)
        for key, title in (("a", "A"), ("b", "B"), ("c", "C/E/F"), ("d", "3D")):
            button = QToolButton(bar)
            button.setText(title)
            button.setCheckable(True)
            button.setChecked(True)
            button.setToolTip(f"Показать или скрыть окно {title}")
            button.toggled.connect(lambda visible, panel_key=key: self._mdi.show_panel(panel_key, visible))
            row.addWidget(button)
        row.addSpacing(8)
        row.addWidget(QLabel("Компоновка:", bar))
        self.layout_combo = QComboBox(bar)
        self.layout_combo.addItem("Сетка 2×2", "grid")
        self.layout_combo.addItem("В ряд", "row")
        self.layout_combo.addItem("В столбец", "column")
        self.layout_combo.addItem("Фокус 3D", "focus_3d")
        self.layout_combo.addItem("Фокус A", "focus_a")
        self.layout_combo.currentIndexChanged.connect(self._layout_changed)
        self.layout_combo.setMinimumWidth(130)
        row.addWidget(self.layout_combo)
        arrange = QPushButton("Выровнять", bar)
        arrange.clicked.connect(self._mdi.arrange)
        row.addWidget(arrange)
        maximize = QPushButton("Макс. окно", bar)
        maximize.clicked.connect(self._mdi.maximize_active)
        row.addWidget(maximize)
        restore = QPushButton("Восстановить", bar)
        restore.clicked.connect(self._mdi.restore_active)
        row.addWidget(restore)
        row.addStretch(1)
        self.status_label = QLabel("Конечный фокус · Darwin · апертуры", bar)
        row.addWidget(self.status_label)
        return bar

    def _build_parameter_sidebar(self):
        from PyQt6.QtWidgets import QScrollArea

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(325)
        scroll.setMaximumWidth(440)
        body = QWidget(scroll)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(4, 4, 8, 4)
        layout.setSpacing(8)
        header = QLabel("ПАРАМЕТРЫ ОПТИЧЕСКОЙ СИСТЕМЫ", body)
        header.setStyleSheet("font-weight:700; font-size:12px;")
        layout.addWidget(header)

        self._add_group(layout, "Кристалл и геометрия Брэгга", (
            ("hkl", "Рефлекс Si (hkl)", "text", "440", None),
            ("asymmetry_deg", "Асимметрия α · знаковая", "float", -20.713270835304993, "°"),
            ("roll_deg", "Roll ρ", "float", 90.0, "°"),
            ("source_to_crystal_mm", "Источник → кристалл", "float", 80.0, "мм"),
            ("crystal_to_reference_mm", "Кристалл → опорная плоскость", "float", 250.0, "мм"),
            ("crystal_length_mm", "Длина кристалла", "float", 36.0, "мм"),
            ("crystal_thickness_mm", "Толщина кристалла", "float", 3.0, "мм"),
            ("crystal_width_mm", "Ширина кристалла", "float", 20.0, "мм"),
            ("wavelength_source", "Таблица λ Mo Kα", "choice",
             "oxford_xcalibur", (("Oxford Xcalibur", "oxford_xcalibur"), ("xraylib", "xraylib"))),
            ("cell_source", "Параметр решётки Si", "choice",
             "nist_codata_2018", (("NIST CODATA 2018", "nist_codata_2018"), ("xraylib database", "xraylib_database"))),
        ))
        self._add_group(layout, "Источник рентгеновского излучения · анод и ориентация", (
            ("takeoff_angle_deg", "Угол выхода α к поверхности анода", "readonly_float", 6.0, "°",
             "Физический α считывается из config/instrument_kinematics_nominal.json. 6° — опубликованный аналог PW2275/20, ещё не подтверждённый для вашей трубки."),
            ("source_focus_view", "Ориентация пятна", "readonly_choice", "line",
             (("Line focus · β=90°", "line"), ("Point focus · β=0°", "point"),
              ("Custom β", "custom")),
             "β считывается из фиксированной геометрии: 0° point, 90° line, промежуточное значение custom."),
            ("source_view_azimuth_deg", "Угол β в плоскости анода", "readonly_float", 90.0, "°",
             "Физическая ориентация пятна в плоскости анода. Это не угол α и не монтажный азимут γ."),
            ("source_focus_azimuth_deg", "Монтажный азимут γ вокруг луча", "readonly_float", 0.0, "°",
             "γ считывается из настроек фиксированной геометрии установки. Не путать с β."),
        ))
        self._add_group(layout, "Плотность источника · пространственный и угловой закон", (
            ("source_long_profile_kind", "Профиль длинной оси", "choice", "uniform",
             (("Равномерный", "uniform"), ("Gaussian", "gaussian"), ("Super-Gaussian", "super_gaussian"))),
            ("source_short_profile_kind", "Профиль короткой оси", "choice", "uniform",
             (("Равномерный", "uniform"), ("Gaussian", "gaussian"), ("Super-Gaussian", "super_gaussian"))),
            ("source_long_profile_fwhm_mm", "FWHM длинной оси", "float", 0.0, "мм",
             "Ширина на половине максимума интенсивности в координате НА РЕАЛЬНОЙ поверхности анода. Для Gaussian/Super-Gaussian обязательна; должна быть >0 и не обязана равняться полной ширине анода."),
            ("source_short_profile_fwhm_mm", "FWHM короткой оси", "float", 0.0, "мм",
             "FWHM в физических координатах анода, а не в проекции. Для Gaussian/Super-Gaussian обязательна; должна быть >0."),
            ("source_long_profile_exponent", "Показатель super-Gaussian · long", "float", 4.0, None),
            ("source_short_profile_exponent", "Показатель super-Gaussian · short", "float", 4.0, None),
            ("source_angular_law", "Угловой закон", "choice", "isotropic_per_sr",
             (("Изотропно на стерадиан", "isotropic_per_sr"), ("cosⁿ(θ) на полусфере", "cosine_power")),
             "Модель относительной яркости в телесном угле. Изотропный закон — базовая гипотеза, не измеренная характеристика этой трубки."),
            ("source_angular_power", "Показатель n углового закона", "float", 1.0, None),
            ("source_self_absorption_tau", "Параметр самопоглощения τ", "float", 0.0, None,
             "Безразмерный параметр в законе cosθ/(cosθ+τ). τ=0 отключает самопоглощение. Для физической калибровки нужен μ(E) и средняя глубина генерации в мишени."),
        ))
        self._add_group(layout, "Конечный пучок и идеальное Darwin-приближение", (
            ("finite_beam_enabled", "Рассчитывать конечный фокус", "bool", True, None),
            ("phase_space_power", "Sobol: степень 2^m", "int", 14, None),
            ("phase_space_replicates", "Независимые повторы", "int", 16, None),
            ("phase_space_seed", "Seed (воспроизводимость)", "int", 20261223, None),
            ("darwin_span", "Масштаб локального углового окна N", "float", 12.0, "N"),
            ("polarization", "Поляризация", "choice", "unpolarized",
             (("Неполяризованный пучок", "unpolarized"), ("σ", "sigma"), ("π", "pi"))),
        ))
        self._add_group(layout, "Детекторная плоскость · параметры калибровки", (
            ("detector_distance_mm", "Кристалл → детектор · оценка", "float", 450.0, "мм"),
            ("detector_pixel_pitch_mm", "Шаг пикселя Timepix3", "float", 0.055, "мм"),
            ("detector_roll_deg", "Поворот осей детектора · по Event", "float", 2.897327, "°"),
            ("detector_pixels_x", "Число колонок", "int", 256, None),
            ("detector_pixels_y", "Число строк", "int", 256, None),
            ("detector_column_sign", "Знак LAB +Y на колонках", "choice", 1,
             (("+1 · вправо", 1), ("−1 · влево", -1))),
            ("detector_apply_collimator", "Учитывать выходной канал Ø18", "bool", True, None),
        ))
        self._add_group(layout, "Корпус и выходной коллиматор · чертёж", (
            ("housing_outer_diameter_mm", "Наружный Ø корпуса (чертёж)*", "float", 103.0, "мм"),
            ("housing_height_mm", "Высота корпуса (чертёж)*", "float", 71.5, "мм"),
            ("housing_cover_width_mm", "Габарит 62 мм · справочный*", "float", 62.0, "мм"),
            ("collimator_start_x_mm", "Начало круглой трубы X · расчётное", "float", 96.0, "мм"),
            ("collimator_length_mm", "Длина круглой трубы · по масштабу чертежа", "float", 255.0, "мм"),
            ("collimator_bore_diameter_mm", "Проходное отверстие Ø", "float", 18.0, "мм"),
            ("collimator_outer_diameter_mm", "Наружный Ø трубки", "float", 24.0, "мм"),
        ))
        self._add_group(layout, "Переходный адаптер · окно по финишному чертежу", (
            ("slit_position_x_mm", "Центральная плоскость окна X", "float", 95.0, "мм"),
            ("slit_opening_y_mm", "Ширина капсульного окна Y", "float", 10.0, "мм"),
            ("slit_opening_z_mm", "Полная высота капсульного окна Z", "float", 27.0, "мм"),
            ("slit_center_y_mm", "Центр щели Y", "float", 0.0, "мм"),
            ("slit_center_z_mm", "Центр щели Z", "float", 0.0, "мм"),
        ))
        self._add_group(layout, "Привязка оптики к корпусу · допущение", (
            ("crystal_offset_x_mm", "Смещение оптики X относительно корпуса", "float", 0.0, "мм"),
            ("crystal_offset_y_mm", "Смещение оптики Y относительно корпуса", "float", 0.0, "мм"),
            ("crystal_offset_z_mm", "Смещение оптики Z относительно корпуса", "float", 0.0, "мм"),
        ))
        detector_note = QLabel(
            "Детектор: матрица Timepix3 256×256, шаг 55 мкм из паспорта семейства. "
            "450 мм — начальная оценка из существующей геометрии 250+200 мм, не размер, "
            "снятый с чертежа; угол 2,897° получен регрессией оси полосы кадра Event. "
            "Щель в детекторной проекции отключена, поскольку её проём не подтверждён. "
            "F показывает измерение и эмпирическую двухкомпонентную реконструкцию с разносом, "
            "заданным расчётом Брэгга; отдельная карта Sobol/Darwin остаётся идеальной и не "
            "содержит эмпирического уширения/PSF детектора.", body,
        )
        detector_note.setWordWrap(True)
        detector_note.setStyleSheet("color:#254d69; background:#e9f4fb; padding:7px; border-radius:4px;")
        layout.addWidget(detector_note)

        note = QLabel(
            "Знаковая асимметрия α в отдельной конфигурации установлена −20,713° как "
            "рабочая ветвь, согласующаяся с кадром прямого пучка при текущих 80 мм "
            "источник→кристалл и 450 мм кристалл→детектор: она даёт около 19,8 px. "
            "Положительный знак при тех же базовых расстояниях даёт около 142 px. "
            "Это сильный эмпирический аргумент в пользу отрицательной ветви, но не "
            "замена чертежу ориентации среза или проверке фактического расстояния. "
            "Существующая конфигурация основного приложения не изменяется.\n"
            "Коллиматор в roc-mcs исправлен по финишному сборочному чертежу и фотографиям. "
            "Короткий переходный адаптер имеет габарит 27×63 мм и вертикальное капсульное "
            "окно 10×27 мм (R5 на концах); эти размеры относятся только к адаптеру, а не "
            "к длинной трубе. Порт расположен на радиальной привязке R95* (X≈95 мм). "
            "Двухмиллиметровая глубина адаптера — явно обозначенное допущение; при центрировании "
            "на X=95 задняя плоскость получается X=96 мм, откуда начинается круглая труба.\n"
            "Длинная труба имеет наружный диаметр Ø24 и проход Ø18. Её длина около 255 мм "
            "восстановлена по масштабу чертежа и имеет ориентировочную неопределённость ±3 мм; "
            "размеры 146 и 180 мм имеют отдельные базы и не складываются в длину трубы. "
            "Поэтому конец трубы в этой системе координат около X=351 мм.\n"
            "В оптическом расчёте переходное окно проверяется по точной капсульной геометрии, "
            "затем луч проверяется на прохождение прямого круглого канала Ø18. Длинный корпус "
            "не моделируется как прямоугольник 27×63 и отсутствует фиктивная расточка Ø24: "
            "Ø24 — внешний диаметр самой трубы. Положение оси адаптера/трубы принято "
            "соосным с +X и центром Y=Z=0; поперечные смещения, наклон, фаски и внутренние "
            "ступени не заданы чертежом и требуют проверки на реальном узле.\n"
            "3D-сцена строит круглую полую трубу, соединённую с коротким прямоугольным "
            "переходным адаптером. Неуказанные толщины и посадки остаются оценочными.\n"
            "Фокус 0,4×12 мм взят из номинального профиля Long Fine Focus OD 2275/20. "
            "Физическая проекция вычисляется из трёхмерной геометрии анода по α и β; "
            "угол α=6° — опубликованный аналог, не подтверждённый на этой трубке. "
            "Legacy 3° не участвует в физической проекции. Режим Line focus сохранён из текущего профиля, "
            "но окно также требует проверки. Тип распределения (равномерный/гауссовский) не задан паспортом "
            "и выбирается как модельное допущение. Darwin-расчёт — идеальный толстый "
            "совершенный кристалл без поглощения/рефракционного сдвига.", body,
        )
        note.setWordWrap(True)
        note.setStyleSheet("color:#73551a; background:#fff6dd; padding:7px; border-radius:4px;")
        layout.addWidget(note)

        buttons = QHBoxLayout()
        self.calculate_button = QPushButton("Пересчитать", body)
        self.calculate_button.setDefault(True)
        self.calculate_button.clicked.connect(lambda _checked=False: self._recalculate())
        buttons.addWidget(self.calculate_button)
        self.defaults_button = QPushButton("Сброс", body)
        self.defaults_button.clicked.connect(self._reset_controls)
        buttons.addWidget(self.defaults_button)
        layout.addLayout(buttons)
        self.save_button = QPushButton("Сохранить параметры…", body)
        self.save_button.clicked.connect(self._save_config_dialog)
        layout.addWidget(self.save_button)
        self.load_button = QPushButton("Загрузить параметры…", body)
        self.load_button.clicked.connect(self._load_config_dialog)
        layout.addWidget(self.load_button)

        summary_group = QGroupBox("Результаты текущего расчёта", body)
        summary_layout = QVBoxLayout(summary_group)
        self.summary_label = QLabel("Расчёт ещё не выполнен.", summary_group)
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_layout.addWidget(self.summary_label)
        layout.addWidget(summary_group)
        layout.addStretch(1)
        scroll.setWidget(body)
        return scroll

    def _add_group(self, parent_layout, title, rows):
        group = QGroupBox(title, self)
        form = QFormLayout(group)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)
        for row_spec in rows:
            name, label, kind, default, unit = row_spec[:5]
            tooltip = row_spec[5] if len(row_spec) > 5 else ""
            if kind == "text":
                widget = QLineEdit(str(default), group)
            elif kind == "bool":
                widget = QCheckBox(group)
                widget.setChecked(bool(default))
            elif kind == "int":
                widget = QSpinBox(group)
                if name == "phase_space_power":
                    widget.setRange(8, 15)
                elif name == "phase_space_replicates":
                    widget.setRange(2, 16)
                elif name == "phase_space_seed":
                    widget.setRange(0, 2**31 - 1)
                elif name in {"detector_pixels_x", "detector_pixels_y"}:
                    widget.setRange(1, 8192)
                else:
                    widget.setRange(1, 31)
                widget.setValue(int(default))
            elif kind in {"choice", "readonly_choice"}:
                widget = QComboBox(group)
                for display, value in unit:
                    widget.addItem(display, value)
                widget.setCurrentIndex(max(0, widget.findData(default)))
                if kind == "readonly_choice":
                    widget.setEnabled(False)
            else:
                widget = QDoubleSpinBox(group)
                widget.setDecimals(6 if unit == "°" else 4)
                widget.setRange(-10000.0, 10000.0)
                widget.setSingleStep(0.1 if unit == "°" else 0.5)
                widget.setValue(float(default))
                widget.setKeyboardTracking(False)
                if kind == "readonly_float":
                    widget.setReadOnly(True)
                    widget.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
                if unit:
                    widget.setSuffix(f" {unit}")
            widget.setObjectName(f"monoOptics_{name}")
            if tooltip:
                widget.setToolTip(str(tooltip))
            if kind == "bool":
                form.addRow(widget)
            else:
                form.addRow(label, widget)
        parent_layout.addWidget(group)

    def _build_mdi_panels(self):
        specs = (
            ("a", "A · ВИД СБОКУ · X–Z", _PlotPanel("a", self._mdi)),
            ("b", "B · СЕЧЕНИЕ ЩЕЛИ · Y–Z", _PlotPanel("b", self._mdi)),
            ("c", "C/E/F · ВИД СВЕРХУ, ФОКУС И ДЕТЕКТОР", _TabbedProjectionPanel(self._mdi)),
            ("d", "D · 3D · МОДЕЛЬ УЗЛА И КОНЕЧНЫХ ЛУЧЕЙ", _VTKPanel(self._mdi)),
        )
        for key, title, panel in specs:
            self._panels[key] = panel
            self._mdi.add_panel(key, panel, title=title, initial_visible=True)

    def _install_menu(self):
        file_menu = self.menuBar().addMenu("Файл")
        for title, callback in (
            ("Открыть конфигурацию…", self._load_config_dialog),
            ("Сохранить конфигурацию…", self._save_config_dialog),
            ("Пересчитать", self._recalculate),
            ("Открыть кадр детектора…", self._panels["c"].detector._load_measurement_dialog),
        ):
            action = QAction(title, self)
            action.triggered.connect(lambda _checked=False, cb=callback: cb())
            file_menu.addAction(action)
        file_menu.addSeparator()
        quit_action = QAction("Выход", self)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

    def _layout_changed(self, index: int):
        choice = self.layout_combo.itemData(index)
        if choice:
            self._mdi.set_layout_choice(str(choice))
            self._mdi.arrange()

    def _read_controls(self) -> MonochromatorOpticsConfig:
        values = config_to_mapping(self._config)
        for name, widget in self._fields.items():
            if isinstance(widget, QLineEdit):
                values[name] = widget.text().strip()
            elif isinstance(widget, QComboBox):
                values[name] = widget.currentData()
            elif isinstance(widget, QCheckBox):
                values[name] = bool(widget.isChecked())
            elif isinstance(widget, QSpinBox):
                values[name] = int(widget.value())
            else:
                values[name] = float(widget.value())
        return config_from_mapping(values)

    def _set_controls(self, config: MonochromatorOpticsConfig):
        mapping = config_to_mapping(config)
        for name, widget in self._fields.items():
            value = mapping[name]
            if isinstance(widget, QLineEdit):
                widget.setText(str(value))
            elif isinstance(widget, QComboBox):
                index = widget.findData(value)
                if index < 0:
                    raise ValueError(f"Неизвестный вариант для {name}: {value!r}")
                widget.setCurrentIndex(index)
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(value))
            else:
                widget.setValue(float(value))
        self._config = config

    def _reset_controls(self):
        self._set_controls(load_consistent_config(DEFAULT_CONFIG))
        self._recalculate()

    def _recalculate(self, *, show_message: bool = True):
        try:
            config = self._read_controls()
            result = calculate_optics(config)
        except Exception as exc:
            self.status_label.setText(f"Ошибка расчёта: {type(exc).__name__}")
            self.summary_label.setText(
                f"Расчёт недоступен. Проверьте параметры и зависимости.\n"
                f"{type(exc).__name__}: {exc}"
            )
            if show_message:
                QMessageBox.critical(self, "Не удалось рассчитать оптику",
                                     f"{type(exc).__name__}: {exc}")
            return False
        self._config = config
        self._result = result
        for key in ("a", "b", "c"):
            self._panels[key].set_result(result)
        self._panels["d"].set_result(result)
        self._update_summary(result)
        self.status_label.setText("Расчёт выполнен · конечный фокус · Darwin · апертуры")
        return True

    def _update_summary(self, result: MonochromatorOpticsResult):
        t = result.bragg_trace
        lines = [
            result.source_description,
            f"Si({t.hkl[0]} {t.hkl[1]} {t.hkl[2]}) · d = {t.d_spacing_angstrom:.9f} Å",
            f"θБ(Kα₁) = {t.theta_kalpha1_deg:.8f}°; θБ(Kα₂) = {t.theta_kalpha2_deg:.8f}°",
            f"α (знаковая) = {t.asymmetry_deg:+.6f}°; b(Kα₁) = {t.asymmetry_factor_magnitude:.7f}; "
            f"roll = {t.roll_deg:.4f}°",
            f"Сдвиг точки отражения Kα₂ вдоль поверхности = {t.surface_offset_kalpha2_mm:.5f} мм",
            f"Δугла Kα₂−Kα₁ = {result.angular_separation_arcsec:.3f}″",
            f"ΔY, ΔZ на опорной плоскости = {result.sample_plane_separation_mm[1]:.5f}; "
            f"{result.sample_plane_separation_mm[2]:.5f} мм",
            (
                "Пятно на аноде: "
                f"{result.config.source_model_config().focal_short_mm:.3f} × "
                f"{result.config.source_model_config().focal_long_mm:.3f} мм "
                "(физические размеры активной области; маркировку/версию проверить)"
            ),
            f"Проекция граней пятна на плоскость ⟂ лучу: {result.focal_spot_short_mm:.5f} × {result.focal_spot_long_mm:.3f} мм",
            f"Ориентация фокуса: {result.config.source_focus_view}; "
            f"α={result.config.takeoff_angle_deg:.3f}°; "
            f"β={result.config.source_view_azimuth_deg:.3f}°; "
            f"γ={result.config.source_focus_azimuth_deg:+.3f}°.",
            f"Профили анода: long={result.config.source_long_profile_kind} "
            f"(FWHM={result.config.source_long_profile_fwhm_mm:.4g} мм), "
            f"short={result.config.source_short_profile_kind} "
            f"(FWHM={result.config.source_short_profile_fwhm_mm:.4g} мм).",
            f"Угловой закон: {result.config.source_angular_law}; n={result.config.source_angular_power:.3g}; "
            f"самопоглощение τ={result.config.source_self_absorption_tau:.4g}.",
            "",
        ]
        for ray in result.rays:
            lines.append(
                f"{ray.name}: смещение на щели (Y,Z)=({ray.slit_y_offset_mm:.4f}; "
                f"{ray.slit_z_offset_mm:.4f}) мм; зазор в трубе={ray.tube_clearance_mm:.4f} мм; "
                f"щель={'да' if ray.passes_slit else 'НЕТ'}, "
                f"трубка={'да' if ray.passes_collimator else 'НЕТ'}"
            )
        if result.finite_beam is not None:
            fb = result.finite_beam
            lines.extend((
                "",
                f"Конечный источник: {fb.source_profile}; координаты="
                f"{'на аноде' if fb.source_coordinates_are_anode_physical else 'legacy-проекция'}; "
                f"азимут={fb.source_focus_azimuth_deg:.3f}°; "
                f"Sobol: 2^{fb.phase_space_power} × {fb.phase_space_replicates} повт. "
                f"({fb.phase_space_sample_count_per_replicate * fb.phase_space_replicates:,} точек/линию).",
                f"Поляризация: {fb.polarization}; угловое окно: мерид. ±{fb.meridional_window_halfwidth_arcsec:.2f}″, "
                f"сагитт. ±{fb.sagittal_window_halfwidth_arcsec:.1f}″.",
            ))
            for bundle in fb.bundles:
                lines.append(
                    f"{bundle.name}: Darwin σ/π = {bundle.darwin_sigma_halfwidth_arcsec:.3f}/"
                    f"{bundle.darwin_pi_halfwidth_arcsec:.3f}″; попадание на кристалл="
                    f"{bundle.crystal_interception_fraction:.2%}; среднее R на пластине="
                    f"{bundle.mean_reflectivity_on_finite_crystal:.2%}; "
                    f"после щели={bundle.fraction_of_reflected_after_slit:.2%} "
                    f"±{bundle.fraction_of_reflected_after_slit_standard_error:.2%}; "
                    f"после системы={bundle.fraction_of_reflected_after_system:.2%} "
                    f"±{bundle.fraction_of_reflected_after_system_standard_error:.2%}."
                )
            lines.append("Потоки нормированы к заданному локальному угловому окну; это не абсолютные фотоны/с и не полный спектр трубки.")
        else:
            lines.append("Конечный фокус отключён; показаны только центральные геометрические лучи.")
        lines.append("Darwin: идеальная двухволновая модель толстого совершенного кристалла; поглощение, рефракционный сдвиг, strain/mosaic и Takagi–Taupin-поле не включены.")
        self.summary_label.setText("\n".join(lines))

    def _save_config_dialog(self):
        if not self._recalculate(show_message=False):
            QMessageBox.warning(self, "Параметры не сохранены", "Сначала исправьте параметры и выполните расчёт.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить конфигурацию монохроматора", str(DEFAULT_CONFIG), "JSON (*.json)",
        )
        if not path:
            return
        try:
            Path(path).write_text(json.dumps(config_to_mapping(self._config), ensure_ascii=False,
                                             indent=2) + "\n", encoding="utf-8")
            self.status_label.setText(f"Параметры сохранены: {Path(path).name}")
        except OSError as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))

    def _load_config_dialog(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Загрузить конфигурацию монохроматора", str(DEFAULT_CONFIG), "JSON (*.json)",
        )
        if not path:
            return
        try:
            config = load_consistent_config(Path(path))
            self._set_controls(config)
            self._recalculate()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка конфигурации", f"{type(exc).__name__}: {exc}")

    def load_config_path(self, path: Path):
        config = load_consistent_config(path)
        self._set_controls(config)

    def closeEvent(self, event):  # noqa: N802
        if not self._shutdown_done:
            self._shutdown_done = True
            for panel in self._panels.values():
                if isinstance(panel, _VTKPanel):
                    panel.shutdown()
                elif hasattr(panel, "shutdown"):
                    panel.shutdown()
                elif hasattr(panel, "tools_widget"):
                    panel.tools_widget.prepare_for_shutdown()
        event.accept()


def run_window(config: MonochromatorOpticsConfig | None = None) -> int:
    app = QApplication.instance() or QApplication([])
    window = MonochromatorOpticsWindow(initial_config=config)
    window.show()
    return app.exec()
