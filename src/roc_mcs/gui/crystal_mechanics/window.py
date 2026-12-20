"""Professional Qt workbench for parameterizing and inspecting crystal FEM runs."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from PyQt6.QtCore import Qt, QProcess, QTimer, QUrl
from PyQt6.QtGui import QAction, QKeySequence, QDesktopServices
from PyQt6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSpinBox, QCheckBox,
    QSplitter, QStackedWidget, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from roc_mcs.diffraction_geometry.kinematics import (
    build_cell_geometry, build_sample_orientation, build_surface_orientation,
)
from roc_mcs.diffraction_geometry.instrument_diffraction import (
    instrument_sample_frame_from_mapping,
)
from roc_mcs.gui.components.collapsible_section import CollapsibleSection
from roc_mcs.gui.components.paste_aware_spinbox import (
    PasteAwareDoubleSpinBox, PasteAwareIntSpinBox,
)
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors
from roc_mcs.mechanics.linear_elasticity import (
    alpha_quartz_stiffness_aip2006_MPa,
    body_to_crystal_from_lab_load_face_normal,
    body_to_crystal_from_load_face_normal,
    body_to_crystal_from_sample_orientation,
    validate_stiffness_matrix,
)
from roc_mcs.mechanics.vtk_results import read_vtk_dataset, summarize_result_field
from .orientation_angle_diagram import CutOrientationAnglesWidget
from .workspace import CrystalMechanicsWorkspace


class CrystalMechanicsWindow(QMainWindow):
    """Independent GUI; no existing diffraction/mechanics launcher is modified."""

    def __init__(self, project_root: str | Path, parent=None):
        super().__init__(parent)
        self.project_root = Path(project_root).resolve()
        self.src_root = self.project_root / "src"
        self._process: QProcess | None = None
        self._result_dataset = None
        self._result_fields = ()
        self._result_path: Path | None = None
        self._custom_stiffness_path: Path | None = None
        self._theme = resolve_theme(self)
        self._updating = False
        self._last_config: dict | None = None
        self._instrument_frame = None
        self._instrument_config_path: Path | None = None
        self._orientation_objects: list[dict] = []
        self.setObjectName("CrystalMechanicsMainWindow")
        self.setWindowTitle("ROC-MCS · Crystal Mechanics FEM Workbench")
        self.setMinimumSize(1180, 760)
        self.resize(1600, 980)
        self._build_ui()
        # Workspace is created near the end of _build_ui(); connect its controls
        # only after the complete UI (including the workspace) exists.
        self._connect_workspace_signals()
        self._build_actions()
        self._connect_model_signals()
        self._update_orientation_preview()
        self._set_running(False)
        self._apply_theme(self._theme)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget(self)
        central.setObjectName("CrystalMechanicsCentral")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(7, 6, 7, 7)
        root.setSpacing(5)

        header = QHBoxLayout()
        title = QLabel("CRYSTAL MECHANICS · ANISOTROPIC ELASTICITY WORKBENCH", central)
        title.setObjectName("crystalMechanicsTitle")
        title.setStyleSheet("font-weight:700; letter-spacing:0.45px; font-size:11px;")
        header.addWidget(title)
        header.addStretch(1)
        self.status_label = QLabel("Модель не рассчитана", central)
        self.status_label.setObjectName("crystalMechanicsStatus")
        header.addWidget(self.status_label)
        self.theme_button = QToolButton(central)
        self.theme_button.setText("◐")
        self.theme_button.setToolTip("Переключить тему приложения")
        self.theme_button.setFixedSize(28, 28)
        self.theme_button.clicked.connect(self._toggle_theme)
        header.addWidget(self.theme_button)
        root.addLayout(header)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.main_splitter.setObjectName("crystalMechanicsMainSplitter")
        self.main_splitter.setChildrenCollapsible(False)
        root.addWidget(self.main_splitter, 1)

        self.sidebar_scroll = QScrollArea(self.main_splitter)
        self.sidebar_scroll.setObjectName("crystalMechanicsSidebarScroll")
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar_scroll.setMinimumWidth(330)
        self.sidebar_scroll.setMaximumWidth(520)
        sidebar = QWidget(self.sidebar_scroll)
        sidebar.setObjectName("crystalMechanicsSidebar")
        self.sidebar_layout = QVBoxLayout(sidebar)
        self.sidebar_layout.setContentsMargins(5, 4, 6, 6)
        self.sidebar_layout.setSpacing(6)
        self.sidebar_scroll.setWidget(sidebar)

        self._build_geometry_section()
        self._build_material_section()
        self._build_orientation_section()
        self._build_solver_section()
        self._build_results_section()
        self.sidebar_layout.addStretch(1)

        right = QWidget(self.main_splitter)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        self.workspace = CrystalMechanicsWorkspace(right)
        right_layout.addWidget(self.workspace, 1)
        self.log_box = QPlainTextEdit(right)
        self.log_box.setObjectName("crystalMechanicsRunLog")
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(3000)
        self.log_box.setMinimumHeight(105)
        self.log_box.setPlaceholderText("Журнал расчёта SfePy и загрузки результатов…")
        right_layout.addWidget(self.log_box, 0)
        self.main_splitter.addWidget(right)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([410, 1160])

        footer = QHBoxLayout()
        self.run_button = QPushButton("▶  Рассчитать FEM", central)
        self.run_button.setObjectName("crystalMechanicsRunButton")
        self.run_button.setDefault(True)
        self.run_button.clicked.connect(self.run_calculation)
        footer.addWidget(self.run_button)
        self.cancel_button = QPushButton("Остановить", central)
        self.cancel_button.clicked.connect(self.cancel_calculation)
        footer.addWidget(self.cancel_button)
        self.open_vtk_button = QPushButton("Открыть VTK…", central)
        self.open_vtk_button.clicked.connect(self.open_vtk_dialog)
        footer.addWidget(self.open_vtk_button)
        self.load_config_button = QPushButton("Загрузить модель…", central)
        self.load_config_button.clicked.connect(self.load_config_dialog)
        footer.addWidget(self.load_config_button)
        self.save_config_button = QPushButton("Сохранить модель…", central)
        self.save_config_button.clicked.connect(self.save_config_dialog)
        footer.addWidget(self.save_config_button)
        footer.addStretch(1)
        root.addLayout(footer)

        self._build_statusbar()

    def _connect_workspace_signals(self):
        """Connect result-view controls after the workspace has been constructed.

        The results controls are created before the right-hand workspace in
        ``_build_ui``. Connecting them inside ``_build_results_section`` would
        therefore dereference ``self.workspace`` before it exists.
        """
        self.edges_check.toggled.connect(self.workspace.set_edges)
        manager = self.workspace.panels["c"].object_manager
        if manager is not None:
            manager.objects_changed.connect(self._on_orientation_objects_changed)
            manager.set_objects(self._orientation_objects)
        for axis, spin in self.slice_spins.items():
            spin.valueChanged.connect(
                lambda value, axis_name=axis: self.workspace.set_slice_position(axis_name, value)
            )

    def _on_orientation_objects_changed(self, objects):
        self._orientation_objects = [dict(item) for item in objects]

    def _section(self, title: str, expanded=True, info: str | None = None):
        section = CollapsibleSection(title, expanded=expanded, parent=self.sidebar_scroll.widget())
        if info:
            section.set_info(title, info)
        self.sidebar_layout.addWidget(section)
        return section

    @staticmethod
    def _double_spin(parent, value, low=-1e9, high=1e9, decimals=5, step=0.1, suffix=""):
        widget = PasteAwareDoubleSpinBox(parent)
        widget.setRange(float(low), float(high))
        widget.setDecimals(int(decimals))
        widget.setSingleStep(float(step))
        widget.setKeyboardTracking(False)
        widget.setAccelerated(True)
        widget.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        widget.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        widget.setFixedWidth(112)
        widget.setSuffix(suffix)
        widget.setValue(float(value))
        return widget

    @staticmethod
    def _int_spin(parent, value, low=2, high=500):
        widget = PasteAwareIntSpinBox(parent)
        widget.setRange(int(low), int(high))
        widget.setKeyboardTracking(False)
        widget.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        widget.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        widget.setFixedWidth(112)
        widget.setValue(int(value))
        return widget

    def _build_geometry_section(self):
        section = self._section("ГЕОМЕТРИЯ И СЕТКА", True,
            "Размеры заданы вдоль локальных ортогональных осей расчётного тела Xbody/Ybody/Zbody. "
            "Выбранная нагружаемая грань может быть любой из x±, y±, z±; её нормаль задаётся "
            "ориентацией тела относительно кристалла/LAB. Размеры — мм; числа сетки — узлы по осям.")
        form = QFormLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(4)
        self.dimension_spins = [
            self._double_spin(section.body, val, 1e-4, 1e5, 4, 0.1, " мм")
            for val in (1.5, 9.0, 15.0)
        ]
        self.mesh_spins = [self._int_spin(section.body, val, 2, 400) for val in (7, 19, 31)]
        # Mounting convention shared with Instrument Kinematics:
        # +n -> +Xbody (thickness), +u -> +Ybody (width), +v -> +Zbody (height).
        form.addRow("Xbody · толщина", self.dimension_spins[0])
        form.addRow("Ybody · ширина", self.dimension_spins[1])
        form.addRow("Zbody · высота", self.dimension_spins[2])
        form.addRow("Узлов по X", self.mesh_spins[0])
        form.addRow("Узлов по Y", self.mesh_spins[1])
        form.addRow("Узлов по Z", self.mesh_spins[2])
        section.content_layout.addLayout(form)
        self.mesh_estimate_label = QLabel("Элементов гексаэдральной сетки: —", section.body)
        self.mesh_estimate_label.setWordWrap(True)
        section.content_layout.addWidget(self.mesh_estimate_label)
        for spin in self.mesh_spins:
            spin.valueChanged.connect(self._update_mesh_estimate)
        self._update_mesh_estimate()

    def _build_material_section(self):
        section = self._section("УПРУГИЙ МАТЕРИАЛ", True,
            "Используется полная анизотропная матрица жёсткости 6×6 в кристаллической "
            "декартовой системе и её поворот в Body. Alpha-quartz AIP2006 — C^E при 30 °C; "
            "чисто механическая постановка соответствует E=0, а не open-circuit piezoelectric coupling.")
        form = QFormLayout()
        self.material_combo = QComboBox(section.body)
        self.material_combo.addItem("α-кварц · AIP 2006 · 30 °C · Cᴱ", "alpha_quartz_AIP2006_30C")
        self.material_combo.addItem("α-кварц · прежний ноутбук (legacy)", "alpha_quartz_legacy_notebook")
        self.material_combo.addItem("Пользовательская матрица Cᴱ (JSON)", "custom")
        form.addRow("Набор констант", self.material_combo)
        section.content_layout.addLayout(form)
        path_row = QHBoxLayout()
        self.custom_material_edit = QLineEdit(section.body)
        self.custom_material_edit.setPlaceholderText("JSON с stiffness_crystal_MPa")
        self.custom_material_edit.setReadOnly(True)
        path_row.addWidget(self.custom_material_edit, 1)
        browse = QPushButton("Выбрать…", section.body)
        browse.clicked.connect(self._choose_custom_material)
        path_row.addWidget(browse)
        section.content_layout.addLayout(path_row)
        self.material_info_label = QLabel("C^E · α-кварц · постоянное электрическое поле", section.body)
        self.material_info_label.setWordWrap(True)
        section.content_layout.addWidget(self.material_info_label)
        self.material_combo.currentIndexChanged.connect(self._on_material_changed)

    def _build_orientation_section(self):
        section = self._section("ОРИЕНТАЦИЯ КРИСТАЛЛА И НАПРАВЛЕНИЕ ПРЕССА", True,
            "Давление p — скалярная положительная величина, действующая по внутренней нормали "
            "к плоской нагружаемой грани. Произвольное направление относительно кристалла задаётся "
            "ориентацией тела: нормаль выбранной локальной грани и направление в её плоскости. "
            "Для касательной составляющей тяги нужна отдельная модель traction/контакта с трением.")
        form = QFormLayout()
        self.pressure_spin = self._double_spin(section.body, 10.0, 0.0, 1e6, 5, 0.1, " MPa")
        form.addRow("Давление p", self.pressure_spin)
        self.load_face_combo = QComboBox(section.body)
        for face, title in (("x+", "Xbody+"), ("x-", "Xbody−"), ("y+", "Ybody+"),
                            ("y-", "Ybody−"), ("z+", "Zbody+"), ("z-", "Zbody−")):
            self.load_face_combo.addItem(title, face)
        self.load_face_combo.setCurrentIndex(self.load_face_combo.findData("z+"))
        form.addRow("Нагружаемая грань", self.load_face_combo)
        self.load_face_combo.currentIndexChanged.connect(self._update_orientation_preview)
        self.orientation_mode = QComboBox(section.body)
        self.orientation_mode.addItem("Векторы в кристаллографической декартовой системе", "crystal")
        self.orientation_mode.addItem("Векторы в LAB + матрица crystal→LAB", "lab")
        self.orientation_mode.addItem("Срез (hkl), [uvw], twist и miscut в системе кристалла", "cut")
        self.orientation_mode.addItem("Срез + нормаль/азимут держателя в LAB (геометрия дифракции)", "surface_lab")
        self.orientation_mode.addItem("Из конфига Instrument Kinematics (полная поза образца)", "instrument_config")
        form.addRow("Источник ориентации", self.orientation_mode)
        section.content_layout.addLayout(form)
        self.orientation_stack = QStackedWidget(section.body)
        self.orientation_stack.addWidget(self._build_manual_orientation_page(section.body, lab=False))
        self.orientation_stack.addWidget(self._build_manual_orientation_page(section.body, lab=True))
        self.orientation_stack.addWidget(self._build_cut_orientation_page(section.body))
        self.orientation_stack.addWidget(self._build_surface_lab_orientation_page(section.body))
        self.orientation_stack.addWidget(self._build_instrument_config_orientation_page(section.body))
        self.orientation_stack.setCurrentIndex(self.orientation_mode.currentIndex())
        section.content_layout.addWidget(self.orientation_stack)
        self.orientation_mode.currentIndexChanged.connect(self._on_orientation_mode_changed)
        self.orientation_preview = QLabel(section.body)
        self.orientation_preview.setObjectName("crystalMechanicsOrientationPreview")
        self.orientation_preview.setWordWrap(True)
        self.orientation_preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        section.content_layout.addWidget(self.orientation_preview)
        # Prefer the experiment's saved orientation when it is available.
        # The imported geometry is then visible in panel C from the first frame.
        default_config = self.project_root / "config" / "instrument_kinematics_nominal.json"
        if default_config.is_file():
            try:
                self._load_instrument_config(
                    default_config, switch_mode=True, update_preview=False,
                    apply_specimen_geometry=True,
                )
            except Exception as exc:
                self.instrument_config_status_label.setText(
                    f"Не удалось загрузить конфигурацию по умолчанию: {exc}"
                )
                self.instrument_config_status_label.setStyleSheet("color:#b44b45;")
        self._on_orientation_mode_changed(self.orientation_mode.currentIndex())

    def _on_orientation_mode_changed(self, index: int):
        """Keep the orientation editor and load-face control physically consistent."""
        if hasattr(self, "orientation_stack"):
            self.orientation_stack.setCurrentIndex(int(index))
        instrument_mode = self.orientation_mode.currentData() == "instrument_config"
        if hasattr(self, "load_face_combo"):
            # In the imported instrument frame Body +Z is the tabletop normal;
            # the pressure normal is therefore fixed to the top face Zbody+.
            self.load_face_combo.setEnabled(not instrument_mode)
            if instrument_mode:
                top_index = self.load_face_combo.findData("z+")
                if top_index >= 0 and self.load_face_combo.currentIndex() != top_index:
                    self.load_face_combo.setCurrentIndex(top_index)
        self._update_orientation_preview()

    def _build_instrument_config_orientation_page(self, parent):
        """Select and import a saved Instrument Kinematics geometry snapshot."""
        page = QWidget(parent)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(5)

        self.instrument_config_path_edit = QLineEdit(
            str(self.project_root / "config" / "instrument_kinematics_nominal.json"), page
        )
        self.instrument_config_path_edit.setObjectName("crystalMechanicsInstrumentConfigPath")
        self.instrument_config_path_edit.setReadOnly(True)
        path_row = QHBoxLayout()
        path_row.addWidget(self.instrument_config_path_edit, 1)
        browse = QToolButton(page)
        browse.setText("…")
        browse.setToolTip("Выбрать JSON-конфигурацию Instrument Kinematics")
        browse.setFixedWidth(30)
        browse.clicked.connect(self._browse_instrument_config)
        path_row.addWidget(browse)
        layout.addLayout(path_row)

        buttons = QHBoxLayout()
        self.import_instrument_config_button = QPushButton("Импортировать ориентацию", page)
        self.import_instrument_config_button.clicked.connect(self._import_instrument_config_from_ui)
        buttons.addWidget(self.import_instrument_config_button)
        open_source = QPushButton("Открыть конфиг", page)
        open_source.clicked.connect(self._open_instrument_config)
        buttons.addWidget(open_source)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self.instrument_cut_angle_diagram = CutOrientationAnglesWidget(page)
        layout.addWidget(self.instrument_cut_angle_diagram)
        self.instrument_config_status_label = QLabel(
            "Источник не загружен. Выберите конфигурацию Instrument Kinematics.", page
        )
        self.instrument_config_status_label.setWordWrap(True)
        self.instrument_config_status_label.setObjectName("crystalMechanicsInstrumentConfigStatus")
        layout.addWidget(self.instrument_config_status_label)
        note = QLabel(
            "Используется монтажный контракт Instrument Kinematics: +n среза → +Xbody "
            "(толщина), +u → +Ybody (ширина), +v → +Zbody (высота). Давление действует "
            "по −Zbody, перпендикулярно столику. Азимут дифрагированного луча не является "
            "дополнительным углом поворота образца.", page,
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return page

    def _update_cut_angle_diagram(self, *_):
        if not hasattr(self, "cut_angle_diagram"):
            return
        self.cut_angle_diagram.set_angles(
            self.twist_spin.value(), self.miscut_spin.value(), self.miscut_azimuth_spin.value()
        )

    def _load_instrument_config(self, path, *, switch_mode=True, update_preview=True,
                                apply_specimen_geometry=True):
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Не найдена конфигурация Instrument Kinematics: {path}")
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        frame = instrument_sample_frame_from_mapping(payload)
        self._instrument_frame = frame
        self._instrument_config_path = path
        self.instrument_config_path_edit.setText(str(path))

        if apply_specimen_geometry:
            geometry = frame.geometry
            dimensions = (geometry.specimen_x_mm, geometry.specimen_y_mm, geometry.specimen_z_mm)
            for spin, value in zip(self.dimension_spins, dimensions):
                spin.setValue(float(value))
            top_index = self.load_face_combo.findData("z+")
            if top_index >= 0:
                self.load_face_combo.setCurrentIndex(top_index)

        orientation = frame.sample_orientation
        if hasattr(self, "instrument_cut_angle_diagram"):
            self.instrument_cut_angle_diagram.set_angles(
                orientation.in_plane_rotation_deg,
                orientation.miscut_angle_deg,
                orientation.miscut_azimuth_deg,
            )
        cut = "(" + "".join(str(v) for v in orientation.surface_hkl_nominal) + ")"
        uvw = "[" + "".join(str(v) for v in orientation.in_plane_uvw_reference) + "]"
        self.instrument_config_status_label.setText(
            f"Загружено: {path.name} · срез {cut} · репер {uvw} · "
            f"ω={frame.geometry.omega_deg:g}° · ψ={frame.geometry.psi_deg:g}°. "
            "Body +Z направлена по нормали столика; давление — по −Zbody."
        )
        self.instrument_config_status_label.setStyleSheet("color:palette(text);")

        if switch_mode:
            index = self.orientation_mode.findData("instrument_config")
            if index >= 0 and self.orientation_mode.currentIndex() != index:
                self.orientation_mode.setCurrentIndex(index)
        if update_preview and hasattr(self, "orientation_preview"):
            self._update_orientation_preview()
        return frame

    def _browse_instrument_config(self):
        start = self.instrument_config_path_edit.text().strip() or str(self.project_root / "config")
        path, _ = QFileDialog.getOpenFileName(
            self, "Выбрать конфигурацию Instrument Kinematics", start, "JSON (*.json)"
        )
        if path:
            self.instrument_config_path_edit.setText(path)

    def _import_instrument_config_from_ui(self):
        try:
            self._load_instrument_config(self.instrument_config_path_edit.text(),
                                         switch_mode=True, update_preview=True,
                                         apply_specimen_geometry=True)
            self.log(f"Ориентация импортирована из: {self._instrument_config_path}")
        except Exception as exc:
            self.instrument_config_status_label.setText(str(exc))
            self.instrument_config_status_label.setStyleSheet("color:#b44b45;")
            QMessageBox.critical(self, "Ошибка импорта ориентации", str(exc))

    def _open_instrument_config(self):
        path = Path(self.instrument_config_path_edit.text()).expanduser()
        if path.is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))

    def _vector_editor(self, parent, title: str, values):
        host = QWidget(parent)
        row = QHBoxLayout(host)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        spins = [self._double_spin(host, value, -1e6, 1e6, 6, 0.05) for value in values]
        for axis, spin in zip("xyz", spins):
            spin.setToolTip(f"Компонента {axis.upper()} в выбранной системе координат")
            row.addWidget(spin)
            spin.valueChanged.connect(self._update_orientation_preview)
        setattr(self, title, spins)
        return host

    def _matrix_editor(self, parent, attr_name: str, *, identity=True):
        host = QWidget(parent)
        grid = QGridLayout(host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(3)
        values = np.eye(3) if identity else np.zeros((3, 3))
        spins = []
        for i in range(3):
            row = []
            for j in range(3):
                spin = self._double_spin(host, values[i, j], -1.0, 1.0, 6, 0.05)
                spin.setFixedWidth(80)
                spin.valueChanged.connect(self._update_orientation_preview)
                grid.addWidget(spin, i, j)
                row.append(spin)
            spins.append(row)
        setattr(self, attr_name, spins)
        return host

    def _build_manual_orientation_page(self, parent, *, lab: bool):
        page = QWidget(parent)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(4)
        frame = "LAB" if lab else "кристалл"
        norm_attr = "normal_lab_spins" if lab else "normal_crystal_spins"
        ref_attr = "reference_lab_spins" if lab else "reference_crystal_spins"
        form = QFormLayout()
        form.addRow(f"Внешняя нормаль n ({frame})", self._vector_editor(page, norm_attr, (0, 0, 1)))
        form.addRow(f"Ось в плоскости r ({frame})", self._vector_editor(page, ref_attr, (1, 0, 0)))
        layout.addLayout(form)
        if lab:
            label = QLabel("Матрица crystal→LAB (строки — компоненты LAB, столбцы — оси кристалла)", page)
            label.setWordWrap(True)
            layout.addWidget(label)
            layout.addWidget(self._matrix_editor(page, "crystal_to_lab_spins", identity=True))
        return page

    def _build_cut_orientation_page(self, parent):
        page = QWidget(parent)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(4)
        self.cut_angle_diagram = CutOrientationAnglesWidget(page)
        layout.addWidget(self.cut_angle_diagram)
        form = QFormLayout()
        self.cell_length_spins = [self._double_spin(page, v, 1e-5, 1e5, 6, 0.01, " Å") for v in (4.913, 4.913, 5.405)]
        self.cell_angle_spins = [self._double_spin(page, v, 0.001, 179.999, 5, 0.1, "°") for v in (90.0, 90.0, 120.0)]
        self.hkl_spins = [self._int_spin(page, v, -999, 999) for v in (0, 0, 1)]
        self.uvw_spins = [self._int_spin(page, v, -999, 999) for v in (1, 0, 0)]
        self.twist_spin = self._double_spin(page, 0.0, -360.0, 360.0, 5, 0.1, "°")
        self.miscut_spin = self._double_spin(page, 0.0, 0.0, 89.999, 5, 0.1, "°")
        self.miscut_azimuth_spin = self._double_spin(page, 0.0, -360.0, 360.0, 5, 0.1, "°")
        for row, name, spins in (
            ("Параметры ячейки a,b,c", "cell", self.cell_length_spins),
            ("Углы ячейки α,β,γ", "angles", self.cell_angle_spins),
            ("Срез (hkl)", "hkl", self.hkl_spins),
            ("В плоскости [uvw]", "uvw", self.uvw_spins),
        ):
            host = QWidget(page); h = QHBoxLayout(host); h.setContentsMargins(0,0,0,0); h.setSpacing(4)
            for spin in spins: h.addWidget(spin)
            form.addRow(row, host)
        form.addRow("Twist", self.twist_spin)
        form.addRow("Miscut", self.miscut_spin)
        form.addRow("Азимут miscut", self.miscut_azimuth_spin)
        layout.addLayout(form)
        note = QLabel("Ось выбранной нагружаемой грани совмещается с фактической нормалью среза; в плоскости задаётся [uvw].", page)
        note.setWordWrap(True)
        layout.addWidget(note)
        for group in (self.cell_length_spins, self.cell_angle_spins, self.hkl_spins, self.uvw_spins,
                      [self.twist_spin, self.miscut_spin, self.miscut_azimuth_spin]):
            for spin in group:
                spin.valueChanged.connect(self._update_orientation_preview)
        for spin in (self.twist_spin, self.miscut_spin, self.miscut_azimuth_spin):
            spin.valueChanged.connect(self._update_cut_angle_diagram)
        self._update_cut_angle_diagram()
        return page

    def _build_surface_lab_orientation_page(self, parent):
        """Use the project's existing crystal/surface/holder→LAB transform."""
        page = QWidget(parent)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(4)
        form = QFormLayout()
        self.surface_lab_cell_length_spins = [
            self._double_spin(page, v, 1e-5, 1e5, 6, 0.01, " Å")
            for v in (4.913, 4.913, 5.405)
        ]
        self.surface_lab_cell_angle_spins = [
            self._double_spin(page, v, 0.001, 179.999, 5, 0.1, "°")
            for v in (90.0, 90.0, 120.0)
        ]
        self.surface_lab_hkl_spins = [self._int_spin(page, v, -999, 999) for v in (0, 0, 1)]
        self.surface_lab_uvw_spins = [self._int_spin(page, v, -999, 999) for v in (1, 0, 0)]
        surface_lab_normal_widget = self._vector_editor(page, "surface_lab_normal_spins", (0, 0, 1))
        self.surface_lab_azimuth_spin = self._double_spin(page, 0.0, -360.0, 360.0, 5, 0.1, "°")
        self.surface_lab_miscut_x_spin = self._double_spin(page, 0.0, -89.9, 89.9, 5, 0.1, "°")
        self.surface_lab_miscut_y_spin = self._double_spin(page, 0.0, -89.9, 89.9, 5, 0.1, "°")

        for label, spins in (
            ("Параметры ячейки a,b,c", self.surface_lab_cell_length_spins),
            ("Углы ячейки α,β,γ", self.surface_lab_cell_angle_spins),
            ("Срез (hkl)", self.surface_lab_hkl_spins),
            ("В плоскости [uvw]", self.surface_lab_uvw_spins),
        ):
            host = QWidget(page)
            row = QHBoxLayout(host)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            for spin in spins:
                row.addWidget(spin)
            form.addRow(label, host)
        form.addRow("Нормаль поверхности в LAB", surface_lab_normal_widget)
        form.addRow("Азимут держателя в LAB", self.surface_lab_azimuth_spin)
        form.addRow("Miscut держателя X", self.surface_lab_miscut_x_spin)
        form.addRow("Miscut держателя Y", self.surface_lab_miscut_y_spin)
        layout.addLayout(form)
        note = QLabel(
            "Используется существующая build_surface_orientation(): она согласует (hkl), [uvw], "
            "нормаль/азимут держателя в LAB и miscut держателя. Возвращаемая матрица "
            "crystal→LAB сохраняется в provenance модели.", page,
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        for group in (
            self.surface_lab_cell_length_spins, self.surface_lab_cell_angle_spins,
            self.surface_lab_hkl_spins, self.surface_lab_uvw_spins,
            self.surface_lab_normal_spins,
            [self.surface_lab_azimuth_spin, self.surface_lab_miscut_x_spin, self.surface_lab_miscut_y_spin],
        ):
            for spin in group:
                spin.valueChanged.connect(self._update_orientation_preview)
        return page

    def _build_solver_section(self):
        section = self._section("ГРАНИЧНЫЕ УСЛОВИЯ И ВЫЧИСЛЕНИЕ", False,
            "Давление равномерно распределяется по всей выбранной грани (x±, y± или z±); "
            "противоположная грань используется как опора. Боковые грани свободны. "
            "Минимальные точечные ограничения удаляют оставшиеся жёсткие моды. "
            "Это не unilateral contact и не модель пуансона/трения.")
        self.support_mode_combo = QComboBox(section.body)
        self.support_mode_combo.addItem("Гладкая опора · только нормальное закрепление", "frictionless")
        self.support_mode_combo.addItem("Жёсткая заделка · все компоненты перемещения = 0", "clamped")
        self.linear_solver_combo = QComboBox(section.body)
        self.linear_solver_combo.addItem("SciPy SuperLU · рекомендуемый", "ls.scipy_superlu")
        self.linear_solver_combo.addItem("SfePy auto-direct · перебор optional solvers", "ls.auto_direct")
        self.linear_solver_combo.addItem("UMFPACK · если установлен", "ls.scipy_umfpack")
        self.linear_solver_combo.addItem("MUMPS · если установлен", "ls.mumps")
        solver_form = QFormLayout()
        solver_form.addRow("Модель опоры", self.support_mode_combo)
        solver_form.addRow("Прямой решатель", self.linear_solver_combo)
        section.content_layout.addLayout(solver_form)
        info = QLabel(
            "Давление равномерно распределено по всей выбранной плоской грани и направлено "
            "по её внутренней нормали. Опорная грань — противоположная. В режиме 'гладкая опора' "
            "запрещено только перемещение по нормали; боковое скольжение разрешено, жёсткие моды "
            "удаляются минимальными точечными ограничениями. 'Жёсткая заделка' запрещает все "
            "компоненты перемещения на опорной грани. Это другая физическая постановка; "
            "ни один режим не моделирует односторонний контакт, реальный пуансон или трение.",
            section.body,
        )
        info.setWordWrap(True)
        section.content_layout.addWidget(info)
        out_row = QHBoxLayout()
        self.output_dir_edit = QLineEdit(str(self.project_root / "results" / "crystal_mechanics"), section.body)
        self.output_dir_edit.setObjectName("crystalMechanicsOutputDirectory")
        out_row.addWidget(self.output_dir_edit, 1)
        browse = QPushButton("Папка…", section.body)
        browse.clicked.connect(self._choose_output_dir)
        out_row.addWidget(browse)
        section.content_layout.addLayout(out_row)

    def _build_results_section(self):
        section = self._section("ИНТЕРАКТИВНЫЙ ПРОСМОТР РЕЗУЛЬТАТОВ", True,
            "Поля напряжений/деформаций — cell data, перемещения — point data. "
            "Warp By Vector умножает отображаемые перемещения на визуальный Scale Factor; "
            "значения полей при этом не меняются. Сечения строятся через vtkCutter по телу/деформированной сетке.")
        form = QFormLayout()
        self.field_combo = QComboBox(section.body)
        self.field_combo.addItem("(результат ещё не загружен)", None)
        self.field_combo.currentIndexChanged.connect(self._on_field_changed)
        form.addRow("Скалярное поле", self.field_combo)
        self.warp_check = QCheckBox("Показывать деформированную геометрию", section.body)
        self.warp_check.toggled.connect(self._on_warp_changed)
        form.addRow(self.warp_check)
        self.warp_scale_spin = self._double_spin(section.body, 1000.0, 0.0, 1e9, 2, 100.0)
        self.warp_scale_spin.valueChanged.connect(self._on_warp_changed)
        form.addRow("Масштаб Warp By Vector", self.warp_scale_spin)
        self.edges_check = QCheckBox("Показывать рёбра сетки", section.body)
        form.addRow(self.edges_check)
        section.content_layout.addLayout(form)
        self.slice_spins = {}
        spin = self._double_spin(section.body, 0.0, -1e6, 1e6, 4, 0.1, " мм")
        self.slice_spins["x"] = spin
        form.addRow("Положение сечения X", spin)
        self.result_info = QLabel("Доступны компоненты, главные значения, объёмная и девиаторная деформации, энергия и перемещения.", section.body)
        self.result_info.setWordWrap(True)
        section.content_layout.addWidget(self.result_info)
        self.field_statistics = QLabel("Статистика выбранного поля появится после загрузки результата.", section.body)
        self.field_statistics.setObjectName("crystalMechanicsFieldStatistics")
        self.field_statistics.setWordWrap(True)
        self.field_statistics.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        section.content_layout.addWidget(self.field_statistics)
        open_folder = QPushButton("Открыть папку результатов", section.body)
        open_folder.clicked.connect(self._open_output_folder)
        section.content_layout.addWidget(open_folder)

    def _build_statusbar(self):
        from PyQt6.QtWidgets import QStatusBar
        bar = QStatusBar(self)
        self.setStatusBar(bar)
        bar.showMessage("Давление — нормальная нагрузка; произвольное направление задаётся ориентацией тела относительно кристалла/LAB.")

    def _build_actions(self):
        save_action = QAction("Сохранить конфигурацию", self)
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self.save_config_dialog)
        open_action = QAction("Открыть результат VTK", self)
        open_action.setShortcut(QKeySequence("Ctrl+O"))
        open_action.triggered.connect(self.open_vtk_dialog)
        run_action = QAction("Запустить расчёт", self)
        run_action.setShortcut(QKeySequence("F5"))
        run_action.triggered.connect(self.run_calculation)
        self.addAction(save_action); self.addAction(open_action); self.addAction(run_action)

    # ------------------------------------------------------- config and input
    def _spin_values(self, spins):
        return [float(item.value()) for item in spins]

    def _matrix_values(self, spins):
        return np.asarray([[float(spin.value()) for spin in row] for row in spins], dtype=float)

    def _orientation_matrix(self):
        mode = self.orientation_mode.currentData()
        load_face = str(self.load_face_combo.currentData() or "z+")
        if mode == "crystal":
            return body_to_crystal_from_load_face_normal(
                self._spin_values(self.normal_crystal_spins),
                self._spin_values(self.reference_crystal_spins),
                load_face,
            )
        if mode == "lab":
            return body_to_crystal_from_lab_load_face_normal(
                self._matrix_values(self.crystal_to_lab_spins),
                self._spin_values(self.normal_lab_spins),
                self._spin_values(self.reference_lab_spins),
                load_face,
            )
        if mode == "cut":
            cell = build_cell_geometry(
                self._spin_values(self.cell_length_spins),
                self._spin_values(self.cell_angle_spins),
            )
            orientation = build_sample_orientation(
                cell,
                [int(spin.value()) for spin in self.hkl_spins],
                [int(spin.value()) for spin in self.uvw_spins],
                float(self.twist_spin.value()),
                float(self.miscut_spin.value()),
                float(self.miscut_azimuth_spin.value()),
            )
            from_cut = body_to_crystal_from_sample_orientation(orientation)
            return body_to_crystal_from_load_face_normal(
                from_cut[:, 2], from_cut[:, 0], load_face,
            )
        if mode == "surface_lab":
            _, holder_basis_crystal = self._surface_lab_orientation_data()
            return body_to_crystal_from_load_face_normal(
                holder_basis_crystal[:, 2], holder_basis_crystal[:, 0], load_face,
            )
        if mode == "instrument_config":
            if self._instrument_frame is None:
                raise ValueError("Сначала импортируйте конфигурацию Instrument Kinematics")
            return np.asarray(self._instrument_frame.body_to_crystal, dtype=float)
        raise ValueError(f"Неизвестный источник ориентации: {mode!r}")

    def _surface_lab_orientation_data(self):
        cell = build_cell_geometry(
            self._spin_values(self.surface_lab_cell_length_spins),
            self._spin_values(self.surface_lab_cell_angle_spins),
        )
        crystal_to_lab, holder_basis_crystal = build_surface_orientation(
            cell,
            [int(spin.value()) for spin in self.surface_lab_hkl_spins],
            [int(spin.value()) for spin in self.surface_lab_uvw_spins],
            self._spin_values(self.surface_lab_normal_spins),
            float(self.surface_lab_azimuth_spin.value()),
            float(self.surface_lab_miscut_x_spin.value()),
            float(self.surface_lab_miscut_y_spin.value()),
        )
        return crystal_to_lab, holder_basis_crystal

    def _update_orientation_preview(self, *_):
        if not hasattr(self, "orientation_preview"):
            return
        try:
            U = self._orientation_matrix()
            pressure = float(self.pressure_spin.value())
            dims = np.asarray(self._spin_values(self.dimension_spins), dtype=float)
            face = str(self.load_face_combo.currentData() or "z+")
            axis = "xyz".index(face[0])
            sign = 1.0 if face[1] == "+" else -1.0
            outward_crystal = sign * U[:, axis]
            area = float(np.prod(np.delete(dims, axis)))
            force_body = np.zeros(3, dtype=float)
            force_body[axis] = -sign * pressure * area
            force_crystal = U @ force_body
            support_face = "xyz"[axis] + ("-" if sign > 0 else "+")

            mode = self.orientation_mode.currentData()
            cell = None
            cut_normal_body = None
            reference_body = None
            reference_label = ""
            cut_label = ""
            reflection_label = ""
            body_to_lab = None
            reflection_polygons = ()
            if mode == "instrument_config":
                frame = self._instrument_frame
                if frame is None:
                    raise ValueError("Сначала импортируйте конфигурацию Instrument Kinematics")
                cell = frame.cell
                cut_normal_body = frame.cut_normal_body
                reference_body = frame.reference_direction_body
                reference_label = f"[{frame.sample_orientation.in_plane_uvw_reference[0]} {frame.sample_orientation.in_plane_uvw_reference[1]} {frame.sample_orientation.in_plane_uvw_reference[2]}]"
                cut_label = f"срез ({''.join(map(str, frame.sample_orientation.surface_hkl_nominal))})"
                reflection_label = f"({frame.geometry.diffraction_h} {frame.geometry.diffraction_k} {frame.geometry.diffraction_l})"
                body_to_lab = frame.body_to_lab
                reflection_polygons = frame.reflection_polygons_body
                force_lab = frame.body_to_lab @ force_body
                force_crystal = frame.body_to_crystal @ force_body
            elif mode == "cut":
                cell = build_cell_geometry(self._spin_values(self.cell_length_spins), self._spin_values(self.cell_angle_spins))
                sample_orientation = build_sample_orientation(
                    cell, [int(x.value()) for x in self.hkl_spins],
                    [int(x.value()) for x in self.uvw_spins],
                    float(self.twist_spin.value()), float(self.miscut_spin.value()),
                    float(self.miscut_azimuth_spin.value()),
                )
                cut_normal_body = U.T @ sample_orientation.surface_normal_crystal
                reference_body = U.T @ cell.direct_direction(sample_orientation.in_plane_uvw_reference)
                reference_label = f"[{sample_orientation.in_plane_uvw_reference}]"
                cut_label = f"срез ({' '.join(map(str, sample_orientation.surface_hkl_nominal))})"
                force_lab = None
            elif mode == "surface_lab":
                crystal_to_lab, holder_basis = self._surface_lab_orientation_data()
                cell = build_cell_geometry(self._spin_values(self.surface_lab_cell_length_spins), self._spin_values(self.surface_lab_cell_angle_spins))
                uvw = tuple(int(x.value()) for x in self.surface_lab_uvw_spins)
                cut_normal_body = U.T @ holder_basis[:, 2]
                reference_body = U.T @ cell.direct_direction(uvw)
                reference_label = f"[{uvw}]"
                hkl = tuple(int(x.value()) for x in self.surface_lab_hkl_spins)
                cut_label = f"срез ({' '.join(map(str, hkl))})"
                body_to_lab = crystal_to_lab @ U
                force_lab = crystal_to_lab @ force_crystal
            elif mode == "lab":
                cell = build_cell_geometry((4.9137, 4.9137, 5.4047), (90, 90, 120))
                crystal_to_lab = self._matrix_values(self.crystal_to_lab_spins)
                ref_lab = np.asarray(self._spin_values(self.reference_lab_spins), dtype=float)
                reference_body = U.T @ (crystal_to_lab.T @ ref_lab)
                reference_label = "r (LAB)"
                body_to_lab = crystal_to_lab @ U
                force_lab = crystal_to_lab @ force_crystal
            else:
                cell = build_cell_geometry((4.9137, 4.9137, 5.4047), (90, 90, 120))
                reference_crystal = np.asarray(self._spin_values(self.reference_crystal_spins), dtype=float)
                reference_body = U.T @ reference_crystal
                reference_label = "r (crystal)"
                force_lab = None

            lines = [
                f"Грань {face} · опора {support_face} · A={area:.5g} мм² · |F|={np.linalg.norm(force_body):.5g} Н",
                "F Body: " + np.array2string(force_body, precision=4, suppress_small=True),
                "F crystal: " + np.array2string(force_crystal, precision=4, suppress_small=True),
            ]
            if force_lab is not None:
                lines.append("F LAB: " + np.array2string(force_lab, precision=4, suppress_small=True))
            if mode == "instrument_config" and self._instrument_config_path is not None:
                lines.insert(0, f"Источник: {self._instrument_config_path.name} · ориентация Body→crystal импортирована")
            self.orientation_preview.setText("\n".join(lines))
            self.orientation_preview.setStyleSheet("color:palette(text);")

            preview_payload = {
                "dimensions_mm": dims.tolist(),
                "body_to_crystal": U.tolist(),
                "load_face": face,
                "pressure_MPa": pressure,
                "cut_normal_body": None if cut_normal_body is None else np.asarray(cut_normal_body).tolist(),
                "cut_label": cut_label,
                "reflection_label": reflection_label,
                "reference_direction_body": None if reference_body is None else np.asarray(reference_body).tolist(),
                "reference_label": reference_label,
                "reflection_polygons_body": [np.asarray(poly).tolist() for poly in reflection_polygons],
                "body_to_lab": None if body_to_lab is None else np.asarray(body_to_lab).tolist(),
                "cell_geometry": cell,
            }
            if hasattr(self, "workspace"):
                self.workspace.set_orientation_preview(preview_payload)
                if not getattr(self, "_orientation_objects_sent", False):
                    self.workspace.set_orientation_objects(self._orientation_objects)
                    self._orientation_objects_sent = True
        except Exception as exc:
            self.orientation_preview.setText(f"Ориентация пока некорректна: {exc}")
            self.orientation_preview.setStyleSheet("color:#c05050;")
            if hasattr(self, "workspace"):
                self.workspace.set_orientation_preview(None)

    def _material_payload(self):
        model = self.material_combo.currentData()
        if model != "custom":
            return {"model": model, "name": model}
        if not self._custom_stiffness_path or not self._custom_stiffness_path.is_file():
            raise ValueError("Для пользовательского материала выберите JSON-файл с stiffness_crystal_MPa.")
        payload = json.loads(self._custom_stiffness_path.read_text(encoding="utf-8-sig"))
        matrix = payload.get("stiffness_crystal_MPa", payload) if isinstance(payload, dict) else payload
        validate_stiffness_matrix(matrix, "custom stiffness_crystal_MPa")
        return {"model": "custom_user_stiffness", "name": str(payload.get("name", "custom_user_stiffness")) if isinstance(payload, dict) else "custom_user_stiffness", "stiffness_crystal_MPa": np.asarray(matrix).tolist()}

    def _build_config(self):
        dimensions = self._spin_values(self.dimension_spins)
        mesh_shape = [int(spin.value()) for spin in self.mesh_spins]
        total_cells = math.prod(value - 1 for value in mesh_shape)
        if total_cells > 2_000_000:
            raise ValueError(f"Сетка содержит {total_cells:,} гексаэдров; лимит GUI — 2 000 000. Уменьшите число узлов.")
        pressure = float(self.pressure_spin.value())
        if pressure <= 0.0:
            raise ValueError("Давление должно быть больше нуля для текущего расчёта сжатия.")
        U = self._orientation_matrix()
        material = self._material_payload()
        orientation_mode = self.orientation_mode.currentData()
        provenance = {"orientation_source": orientation_mode}
        if orientation_mode == "crystal":
            provenance.update({"outward_normal_crystal": self._spin_values(self.normal_crystal_spins), "in_plane_reference_crystal": self._spin_values(self.reference_crystal_spins)})
        elif orientation_mode == "lab":
            provenance.update({"outward_normal_lab": self._spin_values(self.normal_lab_spins), "in_plane_reference_lab": self._spin_values(self.reference_lab_spins), "crystal_to_lab": self._matrix_values(self.crystal_to_lab_spins).tolist()})
        elif orientation_mode == "cut":
            provenance.update({
                "cell_lengths_A": self._spin_values(self.cell_length_spins),
                "cell_angles_deg": self._spin_values(self.cell_angle_spins),
                "surface_hkl": [int(x.value()) for x in self.hkl_spins],
                "in_plane_uvw": [int(x.value()) for x in self.uvw_spins],
                "twist_deg": float(self.twist_spin.value()),
                "miscut_deg": float(self.miscut_spin.value()),
                "miscut_azimuth_deg": float(self.miscut_azimuth_spin.value()),
            })
        elif orientation_mode == "instrument_config":
            if self._instrument_config_path is None or self._instrument_frame is None:
                raise ValueError("Для источника Instrument Kinematics отсутствует загруженная конфигурация")
            provenance.update({"instrument_config_path": str(self._instrument_config_path)})
        elif orientation_mode == "surface_lab":
            crystal_to_lab, _ = self._surface_lab_orientation_data()
            provenance.update({
                "cell_lengths_A": self._spin_values(self.surface_lab_cell_length_spins),
                "cell_angles_deg": self._spin_values(self.surface_lab_cell_angle_spins),
                "surface_hkl": [int(x.value()) for x in self.surface_lab_hkl_spins],
                "in_plane_uvw": [int(x.value()) for x in self.surface_lab_uvw_spins],
                "surface_normal_lab": self._spin_values(self.surface_lab_normal_spins),
                "in_plane_azimuth_deg": float(self.surface_lab_azimuth_spin.value()),
                "miscut_x_deg": float(self.surface_lab_miscut_x_spin.value()),
                "miscut_y_deg": float(self.surface_lab_miscut_y_spin.value()),
                "crystal_to_lab": crystal_to_lab.tolist(),
            })
        return {
            "geometry": {"dimensions_mm": dimensions, "mesh_shape": mesh_shape},
            "loading": {"pressure_MPa": pressure, "face": str(self.load_face_combo.currentData())},
            "orientation": {"body_to_crystal": U.tolist()},
            "visualization": {"orientation_objects": self._orientation_objects},
            "material": material,
            "provenance": provenance,
            "boundary_conditions": {
                "loaded_face": f"body {self.load_face_combo.currentData()}",
                "support_face": self.load_face_combo.currentData()[0] + ("-" if self.load_face_combo.currentData()[1] == "+" else "+"),
                "support_mode": self.support_mode_combo.currentData(),
            },
            "solver": {"linear": self.linear_solver_combo.currentData()},
            "output": {"directory": self.output_dir_edit.text().strip()},
        }

    def _save_config_to(self, path: Path):
        payload = self._build_config()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self._last_config = payload
        return payload

    def save_config_dialog(self):
        try:
            path, _ = QFileDialog.getSaveFileName(self, "Сохранить модель FEM", str(self.project_root / "config" / "crystal_mechanics_model.json"), "JSON (*.json)")
            if not path:
                return
            self._save_config_to(Path(path))
            self.status_label.setText("Конфигурация сохранена")
            self.log(f"Конфигурация сохранена: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка конфигурации", str(exc))

    def load_config_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Загрузить модель FEM", str(self.project_root / "config"), "JSON (*.json)")
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            self._load_config_payload(payload)
            self.status_label.setText(f"Модель загружена: {Path(path).name}")
            self.log(f"Загружена конфигурация: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось загрузить модель", str(exc))

    def _load_config_payload(self, payload):
        self._updating = True
        try:
            geometry = payload.get("geometry", {})
            loading = payload.get("loading", {})
            orientation = payload.get("orientation", {})
            for spin, value in zip(self.dimension_spins, geometry.get("dimensions_mm", (1.5, 9, 15))): spin.setValue(float(value))
            for spin, value in zip(self.mesh_spins, geometry.get("mesh_shape", (7, 19, 31))): spin.setValue(int(value))
            self.pressure_spin.setValue(float(loading.get("pressure_MPa", 10.0)))
            face = str(loading.get("face", "z+"))
            face_index = self.load_face_combo.findData(face)
            self.load_face_combo.setCurrentIndex(max(0, face_index))
            boundary = payload.get("boundary_conditions", {})
            support_index = self.support_mode_combo.findData(boundary.get("support_mode", "frictionless"))
            self.support_mode_combo.setCurrentIndex(max(0, support_index))
            solver = payload.get("solver", {})
            solver_index = self.linear_solver_combo.findData(solver.get("linear", "ls.scipy_superlu"))
            self.linear_solver_combo.setCurrentIndex(max(0, solver_index))
            output = payload.get("output", {})
            if output.get("directory"):
                self.output_dir_edit.setText(str(output["directory"]))
            U = np.asarray(orientation.get("body_to_crystal", np.eye(3)), dtype=float)
            if U.shape != (3, 3):
                raise ValueError("orientation.body_to_crystal должна быть матрицей 3×3")
            if not np.all(np.isfinite(U)) or not np.allclose(U.T @ U, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(U), 1.0, atol=1e-8):
                raise ValueError("orientation.body_to_crystal должна быть правой ортонормированной матрицей")

            provenance = payload.get("provenance", {})
            source = provenance.get("orientation_source", "crystal")
            restored = False
            if source == "instrument_config" and provenance.get("instrument_config_path"):
                path_value = Path(provenance["instrument_config_path"])
                if not path_value.is_absolute():
                    path_value = self.project_root / path_value
                self._load_instrument_config(
                    path_value, switch_mode=False, update_preview=False,
                    apply_specimen_geometry=False,
                )
                self.orientation_mode.setCurrentIndex(4)
                restored = np.allclose(self._orientation_matrix(), U, atol=1e-8, rtol=0.0)
            elif source == "lab" and "crystal_to_lab" in provenance:
                self.orientation_mode.setCurrentIndex(1)
                for spin, value in zip(self.normal_lab_spins, provenance.get("outward_normal_lab", (0, 0, 1))):
                    spin.setValue(float(value))
                for spin, value in zip(self.reference_lab_spins, provenance.get("in_plane_reference_lab", (1, 0, 0))):
                    spin.setValue(float(value))
                for row, values in zip(self.crystal_to_lab_spins, provenance["crystal_to_lab"]):
                    for spin, value in zip(row, values):
                        spin.setValue(float(value))
                restored = np.allclose(self._orientation_matrix(), U, atol=1e-8, rtol=0.0)
            elif source == "cut" and "surface_hkl" in provenance:
                self.orientation_mode.setCurrentIndex(2)
                for spin, value in zip(self.cell_length_spins, provenance.get("cell_lengths_A", (4.913, 4.913, 5.405))):
                    spin.setValue(float(value))
                for spin, value in zip(self.cell_angle_spins, provenance.get("cell_angles_deg", (90, 90, 120))):
                    spin.setValue(float(value))
                for spin, value in zip(self.hkl_spins, provenance.get("surface_hkl", (0, 0, 1))):
                    spin.setValue(int(value))
                for spin, value in zip(self.uvw_spins, provenance.get("in_plane_uvw", (1, 0, 0))):
                    spin.setValue(int(value))
                self.twist_spin.setValue(float(provenance.get("twist_deg", 0.0)))
                self.miscut_spin.setValue(float(provenance.get("miscut_deg", 0.0)))
                self.miscut_azimuth_spin.setValue(float(provenance.get("miscut_azimuth_deg", 0.0)))
                restored = np.allclose(self._orientation_matrix(), U, atol=1e-8, rtol=0.0)

            elif source == "surface_lab" and "surface_normal_lab" in provenance:
                self.orientation_mode.setCurrentIndex(3)
                for spin, value in zip(self.surface_lab_cell_length_spins, provenance.get("cell_lengths_A", (4.913, 4.913, 5.405))):
                    spin.setValue(float(value))
                for spin, value in zip(self.surface_lab_cell_angle_spins, provenance.get("cell_angles_deg", (90, 90, 120))):
                    spin.setValue(float(value))
                for spin, value in zip(self.surface_lab_hkl_spins, provenance.get("surface_hkl", (0, 0, 1))):
                    spin.setValue(int(value))
                for spin, value in zip(self.surface_lab_uvw_spins, provenance.get("in_plane_uvw", (1, 0, 0))):
                    spin.setValue(int(value))
                for spin, value in zip(self.surface_lab_normal_spins, provenance.get("surface_normal_lab", (0, 0, 1))):
                    spin.setValue(float(value))
                self.surface_lab_azimuth_spin.setValue(float(provenance.get("in_plane_azimuth_deg", 0.0)))
                self.surface_lab_miscut_x_spin.setValue(float(provenance.get("miscut_x_deg", 0.0)))
                self.surface_lab_miscut_y_spin.setValue(float(provenance.get("miscut_y_deg", 0.0)))
                restored = np.allclose(self._orientation_matrix(), U, atol=1e-8, rtol=0.0)

            if not restored:
                # Preserve the stored physical orientation even for older or
                # incomplete provenance records by using the equivalent frame vectors.
                self.orientation_mode.setCurrentIndex(0)
                axis = "xyz".index(face[0])
                sign = 1.0 if face[1] == "+" else -1.0
                normal = sign * U[:, axis]
                reference = U[:, 1] if axis == 0 else U[:, 0]
                for spin, value in zip(self.normal_crystal_spins, normal): spin.setValue(float(value))
                for spin, value in zip(self.reference_crystal_spins, reference): spin.setValue(float(value))
            material = payload.get("material", {})
            model = material.get("model", "alpha_quartz_AIP2006_30C")
            index = self.material_combo.findData(model)
            if index < 0 and "stiffness_crystal_MPa" in material:
                index = self.material_combo.findData("custom")
            self.material_combo.setCurrentIndex(max(0, index))
            visualization = payload.get("visualization", {})
            if isinstance(visualization, dict):
                self._orientation_objects = [dict(item) for item in visualization.get("orientation_objects", []) if isinstance(item, dict)]
            if "stiffness_crystal_MPa" in material:
                target = self.project_root / "config" / "crystal_mechanics_custom_material.json"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(material, indent=2), encoding="utf-8")
                self._custom_stiffness_path = target
                self.custom_material_edit.setText(str(target))
        finally:
            self._updating = False
        self._update_mesh_estimate()
        self._orientation_objects_sent = False
        self._update_orientation_preview()
        if hasattr(self, "workspace"):
            self.workspace.set_orientation_objects(self._orientation_objects)
            self._orientation_objects_sent = True

    # ------------------------------------------------------------- process
    def run_calculation(self):
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            return
        try:
            payload = self._build_config()
            output_dir = Path(self.output_dir_edit.text()).expanduser().resolve()
            output_dir.mkdir(parents=True, exist_ok=True)
            config_path = output_dir / "gui_model_config.json"
            config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            script = self.project_root / "tools" / "run_crystal_fem.py"
            if not script.is_file():
                raise FileNotFoundError(f"Не найден решатель: {script}")
            process = QProcess(self)
            self._process = process
            process.setWorkingDirectory(str(self.project_root))
            process.setProgram(sys.executable)
            process.setArguments([
                str(script), "--config", str(config_path), "--output", str(output_dir),
                "--linear-solver", str(self.linear_solver_combo.currentData()),
            ])
            process.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
            process.readyReadStandardOutput.connect(self._read_process_stdout)
            process.readyReadStandardError.connect(self._read_process_stderr)
            process.finished.connect(self._process_finished)
            process.errorOccurred.connect(self._process_error)
            self.log_box.clear()
            self.log(f"Запуск FEM · Python: {sys.executable}")
            self.log(f"Конфигурация: {config_path}")
            self.log(f"Выход: {output_dir}")
            self.status_label.setText("Расчёт выполняется…")
            self._set_running(True)
            process.start()
        except Exception as exc:
            self._set_running(False)
            QMessageBox.critical(self, "Не удалось запустить расчёт", str(exc))

    def cancel_calculation(self):
        process = self._process
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            process.terminate()
            if not process.waitForFinished(2500):
                process.kill()
            self.log("Запрос остановки расчёта отправлен.")

    def _read_process_stdout(self):
        if self._process is not None:
            text = bytes(self._process.readAllStandardOutput()).decode("utf-8", errors="replace")
            if text: self.log(text.rstrip())

    def _read_process_stderr(self):
        if self._process is not None:
            text = bytes(self._process.readAllStandardError()).decode("utf-8", errors="replace")
            if text: self.log(text.rstrip(), error=True)

    def _process_finished(self, exit_code, exit_status):
        self._read_process_stdout(); self._read_process_stderr()
        self._set_running(False)
        if int(exit_code) != 0:
            self.status_label.setText(f"Ошибка расчёта · код {exit_code}")
            self.log(f"Процесс завершился с кодом {exit_code} ({exit_status}).", error=True)
            return
        output_dir = Path(self.output_dir_edit.text()).expanduser().resolve()
        candidates = sorted(output_dir.rglob("*.vtk"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            self.status_label.setText("Расчёт завершён, VTK не найден")
            self.log("Решатель завершился с кодом 0, но файл .vtk не найден.", error=True)
            return
        self.open_result(candidates[0])
        self.status_label.setText("Расчёт завершён успешно")
        self.log(f"Результат загружен: {candidates[0]}")

    def _process_error(self, error):
        self.log(f"Ошибка запуска QProcess: {error}", error=True)
        self._set_running(False)

    def _set_running(self, running: bool):
        self.run_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.cancel_button.setText("Остановить расчёт" if running else "Остановить")

    # ------------------------------------------------------------- results
    def open_vtk_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Открыть FEM результат", str(self.project_root / "results" / "crystal_mechanics"), "VTK (*.vtk *.vtu)")
        if path:
            try:
                self.open_result(Path(path))
            except Exception as exc:
                QMessageBox.critical(self, "Ошибка чтения VTK", str(exc))

    def open_result(self, path: Path):
        dataset = read_vtk_dataset(path)
        # Commit new result only after complete validation and derived-field creation.
        fields = tuple(dataset_fields(dataset))
        self._result_dataset = dataset
        self._result_fields = fields
        self._result_path = Path(path).resolve()
        self.workspace.set_result(dataset, fields)
        self.field_combo.blockSignals(True)
        self.field_combo.clear()
        groups = (
            ("НАПРЯЖЕНИЯ", ("principal_stress_min", "principal_stress_max", "principal_stress_mid", "sigma_xx", "sigma_yy", "sigma_zz", "tau_xy", "tau_xz", "tau_yz", "mean_normal_stress", "hydrostatic_pressure", "maximum_shear_stress", "von_mises_equivalent_stress")),
            ("ДЕФОРМАЦИИ", ("principal_strain_min", "principal_strain_max", "principal_strain_mid", "epsilon_xx", "epsilon_yy", "epsilon_zz", "gamma_xy", "gamma_xz", "gamma_yz", "volumetric_strain", "equivalent_deviatoric_strain", "maximum_engineering_shear_strain")),
            ("ПЕРЕМЕЩЕНИЯ", ("displacement_magnitude", "displacement_x", "displacement_y", "displacement_z")),
            ("ЭНЕРГИЯ", ("strain_energy_density",)),
        )
        by_name = {item.name: item for item in fields}
        inserted = set()
        preferred_index = -1
        for title, names in groups:
            available = [by_name[name] for name in names if name in by_name]
            if not available:
                continue
            self.field_combo.addItem(f"── {title} ──", None)
            for field in available:
                label = f"{field.label} [{field.unit}]" if field.unit else field.label
                self.field_combo.addItem(label, field.name)
                inserted.add(field.name)
                if field.name == "principal_stress_min":
                    preferred_index = self.field_combo.count() - 1
        remaining = [item for item in fields if item.name not in inserted]
        if remaining:
            self.field_combo.addItem("── ДРУГИЕ ПОЛЯ ──", None)
            for field in remaining:
                self.field_combo.addItem(f"{field.label} [{field.unit}]" if field.unit else field.label, field.name)
        self.field_combo.blockSignals(False)
        if fields:
            selected_index = preferred_index if preferred_index >= 0 else next(
                (i for i in range(self.field_combo.count()) if self.field_combo.itemData(i) is not None), 0
            )
            self.field_combo.setCurrentIndex(selected_index)
            self.workspace.set_field(self.field_combo.currentData())
            self._update_field_statistics()
        bounds = dataset.GetBounds()
        i, axis = 0, "x"
        self.slice_spins[axis].blockSignals(True)
        self.slice_spins[axis].setRange(float(bounds[2*i]), float(bounds[2*i+1]))
        self.slice_spins[axis].setValue(0.5 * (bounds[2*i] + bounds[2*i+1]))
        self.slice_spins[axis].blockSignals(False)
        self.workspace.set_slice_position(axis, self.slice_spins[axis].value())
        self._on_warp_changed()
        self.workspace.set_edges(self.edges_check.isChecked())
        self.result_info.setText(
            f"{Path(path).name} · {dataset.GetNumberOfPoints():,} узлов · "
            f"{dataset.GetNumberOfCells():,} ячеек · {len(fields)} скалярных полей"
        )
        self.status_label.setText(f"Загружен результат: {Path(path).name}")

    def _on_field_changed(self, *_):
        name = self.field_combo.currentData()
        if name:
            self.workspace.set_field(name)
            self._update_field_statistics()

    def _update_field_statistics(self):
        name = self.field_combo.currentData()
        if not name or self._result_dataset is None:
            return
        try:
            stats = summarize_result_field(self._result_dataset, name)
            method = "среднее, взвешенное по объёму ячеек" if stats["association"] == "cell" else "среднее по узлам"
            self.field_statistics.setText(
                f"{name} · {stats['count']:,} значений\n"
                f"min = {stats['minimum']:.6g} · max = {stats['maximum']:.6g}\n"
                f"mean = {stats['mean']:.6g} · σ = {stats['standard_deviation']:.6g}\n"
                f"Статистика: {method}."
            )
        except Exception as exc:
            self.field_statistics.setText(f"Статистика недоступна: {exc}")

    def _open_output_folder(self):
        path = Path(self.output_dir_edit.text()).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _on_warp_changed(self, *_):
        self.workspace.set_warp(self.warp_check.isChecked(), self.warp_scale_spin.value())

    # -------------------------------------------------------------- helpers
    def _connect_model_signals(self):
        self.pressure_spin.valueChanged.connect(self._update_orientation_preview)
        self.load_face_combo.currentIndexChanged.connect(self._update_orientation_preview)
        for spin in self.dimension_spins:
            spin.valueChanged.connect(self._update_orientation_preview)

    def _update_mesh_estimate(self, *_):
        nodes = [int(x.value()) for x in self.mesh_spins]
        cells = math.prod(x - 1 for x in nodes)
        self.mesh_estimate_label.setText(
            f"Гексаэдров: {cells:,} · узлов: {math.prod(nodes):,}".replace(",", " ")
        )
        self.mesh_estimate_label.setStyleSheet("color:#b06b2d;" if cells > 2_000_000 else "")

    def _on_material_changed(self, *_):
        custom = self.material_combo.currentData() == "custom"
        self.custom_material_edit.setEnabled(custom)
        if custom:
            self.material_info_label.setText("Пользовательская симметричная положительно определённая матрица C (MPa).")
        elif self.material_combo.currentData() == "alpha_quartz_legacy_notebook":
            self.material_info_label.setText("Legacy-набор для воспроизводимости прежнего ноутбука; используйте только осознанно.")
        else:
            self.material_info_label.setText("Cᴱ · α-кварц · 30 °C · при E=0 в чисто механической постановке.")

    def _choose_custom_material(self):
        path, _ = QFileDialog.getOpenFileName(self, "Выбрать матрицу упругости", str(self.project_root / "config"), "JSON (*.json)")
        if path:
            try:
                payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
                matrix = payload.get("stiffness_crystal_MPa", payload) if isinstance(payload, dict) else payload
                validate_stiffness_matrix(matrix, "custom stiffness")
                self._custom_stiffness_path = Path(path)
                self.custom_material_edit.setText(path)
                self.material_combo.setCurrentIndex(self.material_combo.findData("custom"))
            except Exception as exc:
                QMessageBox.critical(self, "Некорректная матрица упругости", str(exc))

    def _choose_output_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Папка результатов", self.output_dir_edit.text())
        if path:
            self.output_dir_edit.setText(path)

    def log(self, text: str, *, error=False):
        for line in str(text).splitlines():
            self.log_box.appendPlainText(line)
        if error:
            self.statusBar().showMessage(str(text).splitlines()[-1] if text else "Ошибка", 10000)

    def _toggle_theme(self):
        self._apply_theme("light" if self._theme == "dark" else "dark")

    def _apply_theme(self, theme):
        self._theme = apply_widget_palette(self, theme)
        self.workspace.set_theme(self._theme)
        colors = theme_colors(self._theme)
        self.log_box.setStyleSheet(f"QPlainTextEdit{{background:{colors['base']};color:{colors['text']};border:1px solid {colors['border']};}}")

    def closeEvent(self, event):  # noqa: N802
        process = self._process
        self._process = None
        if process is not None:
            # Prevent a queued finished() callback from trying to open a result
            # while the VTK widgets are being torn down.
            process.blockSignals(True)
            if process.state() != QProcess.ProcessState.NotRunning:
                process.terminate()
                if not process.waitForFinished(1500):
                    process.kill()
                    process.waitForFinished(1500)
        try:
            self.workspace.finalize()
        except Exception as exc:
            # Cleanup is best-effort; do not emit an uncaught traceback from
            # a Qt close event. The process is already stopped at this point.
            self.statusBar().showMessage(f"Ошибка освобождения ресурсов: {exc}", 5000)
        super().closeEvent(event)


def dataset_fields(dataset):
    """Return the field descriptors saved on the dataset by the VTK loader."""
    # read_vtk_dataset's companion builds the descriptors as part of the same
    # deterministic pass; this adapter is kept separate to simplify GUI tests.
    from roc_mcs.mechanics.vtk_results import add_mechanical_derived_fields
    return add_mechanical_derived_fields(dataset)


def run_window(project_root: str | Path) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("ROC-MCS Crystal Mechanics")
    app.setOrganizationName("ROC-MCS")
    window = CrystalMechanicsWindow(project_root)
    window.show()
    return app.exec()


__all__ = ["CrystalMechanicsWindow", "run_window"]
