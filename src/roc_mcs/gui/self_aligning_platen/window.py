"""Standalone self-aligning GAC 30S platen mechanics application."""
from __future__ import annotations

from dataclasses import asdict, fields
import json
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, QCoreApplication
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QScrollArea, QSplitter, QToolButton, QVBoxLayout,
    QWidget,
)

from roc_mcs.gui.components.paste_aware_spinbox import PasteAwareDoubleSpinBox
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors
from roc_mcs.mechanics.self_aligning_platen import (
    PlatenParameters, default_parameters, solve_self_aligning_platen,
)
from .workspace import SelfAligningPlatenWorkspace


FIELD_GROUPS = (
    ("Нагрузка и направление силы", (
        ("load_N", "Сила сжатия F", "N", 0.001, 1.0e7, 2,
         "Полная сила, передаваемая через кристалл на подвижную шайбу. Нормальная и касательная составляющие вычисляются проекцией на плоскость образца."),
        ("load_tilt_x_deg", "Наклон линии силы по X", "°", -30.0, 30.0, 4,
         "Наклон линии действия нагрузки в фиксированной лабораторной системе относительно нормали к плоскости образца."),
        ("load_tilt_y_deg", "Наклон линии силы по Y", "°", -30.0, 30.0, 4,
         "Наклон линии действия нагрузки в фиксированной лабораторной системе относительно нормали к плоскости образца."),
        ("specimen_friction_coefficient", "μ контакта кристалл–шайба", "", 0.0, 2.0, 4,
         "Эффективный коэффициент статического трения на контакте кристалла и шайбы. Требует измерения. При |Ft| > μ Fn результат помечается как срыв сцепления."),
    )),
    ("Кристалл и контактная податливость", (
        ("crystal_x_mm", "Размер кристалла X", "мм", 0.01, 500.0, 4, "Размер прямоугольной контактной области по X."),
        ("crystal_y_mm", "Размер кристалла Y", "мм", 0.01, 500.0, 4, "Размер прямоугольной контактной области по Y."),
        ("crystal_thickness_mm", "Толщина кристалла", "мм", 0.01, 500.0, 4, "Используется в 3D-геометрии; контактная податливость отдельно задаётся через kₙ."),
        ("contact_stiffness_N_per_mm3", "Удельная нормальная жёсткость kₙ", "Н/мм³", 0.0001, 1.0e9, 4,
         "Параметр модели Винклера: p = kₙ·max(δ−g,0). Не является модулем Юнга. Для количественного прогноза должен быть определён экспериментально/по модели контактной податливости."),
    )),
    ("Начальное положение и положение центра сферы", (
        ("initial_tilt_x_deg", "Начальный наклон верхней шайбы X", "°", -20.0, 20.0, 4, "Наклон подвижной шайбы до самоустановки относительно плоскости кристалла."),
        ("initial_tilt_y_deg", "Начальный наклон верхней шайбы Y", "°", -20.0, 20.0, 4, "Наклон подвижной шайбы до самоустановки относительно плоскости кристалла."),
        ("pivot_offset_x_mm", "Смещение центра сферы по X", "мм", -100.0, 100.0, 4, "Координата проекции центра сферического сопряжения относительно центра кристалла."),
        ("pivot_offset_y_mm", "Смещение центра сферы по Y", "мм", -100.0, 100.0, 4, "Координата проекции центра сферического сопряжения относительно центра кристалла."),
        ("pivot_to_contact_mm", "Центр сферы → контактная плоскость", "мм", 0.01, 500.0, 4, "Расстояние от центра сферической поверхности до верхней контактной плоскости подвижной шайбы. Начальное значение 17/2 + 3 = 11,5 мм требует подтверждения сборочным разрезом."),
        ("bearing_angle_limit_deg", "Ограничение угла GAC 30S", "°", 0.1, 20.0, 3, "В каталогах GAC30S встречаются 3° и 4,5°. По умолчанию выбраны консервативные 3° до проверки изготовителя установленного подшипника."),
        ("bearing_friction_coefficient", "Эффективное μ сферического шарнира", "", 0.0, 2.0, 5, "Редуцированный коэффициент трения скольжения. В модели M_f = μ_b·F_b·r_eff. Не является паспортной константой GAC30S; калибруется на узле."),
        ("bearing_friction_radius_mm", "Эффективный радиус трения", "мм", 0.01, 100.0, 4, "По умолчанию dₖ/2 = 49,5/2 = 24,75 мм. Это эффективный радиус в редуцированной модели момента трения, не измеренный радиус дорожки контакта."),
    )),
    ("Подшипник GAC 30S · справочная геометрия", (
        ("bearing_bore_mm", "Диаметр отверстия d", "мм", 1.0, 200.0, 3, "Справочное номинальное значение GAC30S: 30 мм."),
        ("bearing_outer_diameter_mm", "Наружный диаметр D", "мм", 1.0, 300.0, 3, "Справочное номинальное значение GAC30S: 55 мм."),
        ("bearing_inner_ring_width_mm", "Ширина внутреннего кольца W", "мм", 1.0, 100.0, 3, "Справочное значение Aurora/Timken: 17 мм."),
        ("bearing_outer_ring_width_mm", "Ширина наружного кольца H", "мм", 1.0, 100.0, 3, "Справочное значение Aurora/Timken: 15 мм."),
        ("bearing_spherical_diameter_mm", "Диаметр сферы dₖ", "мм", 1.0, 300.0, 3, "Справочное значение GAC30S: 49,5 мм; внутренний и внешний профили построены как идеальные сферические поверхности."),
        ("bearing_clearance_mm", "Радиальный зазор визуализации", "мм", 0.0, 2.0, 3, "Только для раздельного отображения сферических поверхностей в VTK. Не является паспортным внутренним зазором конкретного экземпляра."),
    )),
    ("Шайбы · исходные габариты для настройки", (
        ("upper_washer_outer_diameter_mm", "Верхняя шайба · наружный Ø", "мм", 1.0, 500.0, 3, "Предварительное значение для сцены; заменить по деталировке АБШВ."),
        ("upper_washer_inner_diameter_mm", "Верхняя шайба · внутренний Ø", "мм", 0.0, 499.0, 3,
         "По умолчанию 0 мм: сплошная контактная поверхность — явное временное допущение для текущей модели давления. Уточнить по деталировке АБШВ. При отверстии > 0 расчёт давления блокируется, поскольку кольцевой контакт пока не моделируется."),
        ("upper_washer_thickness_mm", "Верхняя шайба · толщина", "мм", 0.01, 100.0, 3, "Предварительно 3 мм; не подтверждено деталировкой."),
        ("lower_washer_outer_diameter_mm", "Нижняя шайба · наружный Ø", "мм", 1.0, 500.0, 3, "Предварительное значение для сцены; заменить по деталировке АБШВ."),
        ("lower_washer_inner_diameter_mm", "Нижняя шайба · внутренний Ø", "мм", 0.001, 499.0, 3, "Предварительное значение для сцены; заменить по деталировке АБШВ."),
        ("lower_washer_thickness_mm", "Нижняя шайба · толщина", "мм", 0.01, 100.0, 3, "Предварительно 3 мм; не подтверждено деталировкой."),
    )),
)


class SelfAligningPlatenWindow(QMainWindow):
    """Independent app: does not import, launch or modify Crystal Mechanics GUI."""

    CONFIG_SCHEMA = "roc_mcs.self_aligning_platen.parameters"
    CONFIG_VERSION = 1

    def __init__(self, project_root: str | Path, parent=None):
        super().__init__(parent)
        self.project_root = Path(project_root).resolve()
        self._theme = resolve_theme(self)
        self._controls = {}
        self._last_parameters: PlatenParameters | None = None
        self._last_result = None
        self._updating = False
        self.setObjectName("SelfAligningPlatenMainWindow")
        self.setWindowTitle("ROC-MCS · Самоустанавливающаяся шайба · GAC 30S")
        self.setMinimumSize(1250, 800)
        self.resize(1740, 1040)
        self._build_ui()
        # IMPORTANT: QDoubleSpinBox starts at its minimum.  Explicitly load the
        # model defaults before the first solve; otherwise every control would
        # silently contain its minimum (e.g. D=d=1 mm for GAC 30S).
        self._write_parameters(default_parameters())
        self._apply_theme(self._theme)
        self._calculate_now()

    def _build_ui(self):
        central = QWidget(self)
        central.setObjectName("SelfAligningPlatenCentral")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(7, 6, 7, 7)
        root.setSpacing(5)

        header = QHBoxLayout()
        title = QLabel("SELF-ALIGNING PLATEN · GAC 30S · QUASI-STATIC CONTACT MODEL", central)
        title.setObjectName("selfAligningPlatenTitle")
        title.setStyleSheet("font-weight:700; letter-spacing:0.45px; font-size:11px;")
        header.addWidget(title)
        header.addStretch(1)
        self.status_label = QLabel("Модель не рассчитана", central)
        self.status_label.setObjectName("selfAligningPlatenStatus")
        header.addWidget(self.status_label)
        self.theme_button = QToolButton(central)
        self.theme_button.setText("◐")
        self.theme_button.setToolTip("Переключить тему приложения")
        self.theme_button.setFixedSize(28, 28)
        self.theme_button.clicked.connect(self._toggle_theme)
        header.addWidget(self.theme_button)
        root.addLayout(header)

        warning = QLabel(
            "ВАЖНО · GAC 30S показан по справочным размерам; профиль колец идеализирован. "
            "Давление сейчас рассчитывается для сплошной верхней контактной детали (внутренний Ø = 0 мм) — "
            "это временное допущение, НЕ подтверждённый размер АБШВ. При реальном отверстии расчёт блокируется: "
            "нужна модель кольцевого контакта/изгиба кристалла. Жёсткость и трение требуют калибровки.", central,
        )
        warning.setObjectName("selfAligningPlatenModelWarning")
        warning.setWordWrap(True)
        warning.setStyleSheet("padding:5px 8px; border-left:3px solid #c58b31;")
        root.addWidget(warning)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.main_splitter.setChildrenCollapsible(False)
        self.sidebar = self._build_sidebar()
        self.workspace = SelfAligningPlatenWorkspace(self.main_splitter)
        self.main_splitter.addWidget(self.sidebar)
        self.main_splitter.addWidget(self.workspace)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setSizes([405, 1300])
        root.addWidget(self.main_splitter, 1)

        footer = QHBoxLayout()
        self.result_summary = QLabel("Ожидание расчёта", central)
        self.result_summary.setObjectName("selfAligningPlatenResultSummary")
        footer.addWidget(self.result_summary, 1)
        self.calculate_button = QPushButton("Рассчитать сейчас", central)
        self.calculate_button.clicked.connect(self._calculate_now)
        footer.addWidget(self.calculate_button)
        root.addLayout(footer)

        self._calculate_timer = QTimer(self)
        self._calculate_timer.setSingleShot(True)
        self._calculate_timer.setInterval(240)
        self._calculate_timer.timeout.connect(self._calculate_now)

    def _build_sidebar(self):
        panel = QWidget(self)
        panel.setObjectName("SelfAligningPlatenSidebar")
        panel.setMinimumWidth(330)
        panel.setMaximumWidth(530)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)

        actions = QHBoxLayout()
        self.open_button = QPushButton("Открыть…", panel)
        self.open_button.clicked.connect(self._open_parameters)
        actions.addWidget(self.open_button)
        self.save_button = QPushButton("Сохранить…", panel)
        self.save_button.clicked.connect(self._save_parameters)
        actions.addWidget(self.save_button)
        self.reset_button = QPushButton("Сброс", panel)
        self.reset_button.clicked.connect(self._reset_parameters)
        actions.addWidget(self.reset_button)
        layout.addLayout(actions)

        scroll = QScrollArea(panel)
        scroll.setObjectName("leftSidebarScroll")
        scroll.setWidgetResizable(True)
        content = QWidget(scroll)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(5, 5, 8, 5)
        content_layout.setSpacing(7)

        for title, items in FIELD_GROUPS:
            group = QGroupBox(title, content)
            group.setObjectName("selfAligningPlatenParameterGroup")
            form = QFormLayout(group)
            form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            form.setFormAlignment(Qt.AlignmentFlag.AlignTop)
            form.setHorizontalSpacing(8)
            form.setVerticalSpacing(4)
            for name, label, suffix, minimum, maximum, decimals, tooltip in items:
                control = PasteAwareDoubleSpinBox(group)
                control.setDecimals(decimals)
                control.setRange(minimum, maximum)
                control.setSingleStep(0.1 if decimals >= 2 else 1.0)
                control.setKeyboardTracking(False)
                control.setAccelerated(True)
                control.setSuffix(f" {suffix}" if suffix else "")
                control.setToolTip(tooltip)
                control.setMinimumWidth(125)
                self._controls[name] = control
                control.valueChanged.connect(self._schedule_calculation)
                caption = QLabel(label, group)
                caption.setToolTip(tooltip)
                form.addRow(caption, control)
            content_layout.addWidget(group)
        content_layout.addStretch(1)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        note = QLabel(
            "ВАЖНОЕ ДОПУЩЕНИЕ v1: верхняя контактная деталь по умолчанию сплошная (внутренний Ø = 0 мм), "
            "поскольку расчёт давления предполагает поддержку всей прямоугольной площади кристалла. "
            "Это не подтверждённый размер детали АБШВ. Если в реальности есть отверстие, расчёт давления "
            "не выполняется: нужна модель кольцевого контакта и изгиба кристалла.\n\n"
            "Оси: Z — нормаль к исходной плоскости кристалла; положительные углы — правило правой руки.",
            panel,
        )
        note.setWordWrap(True)
        note.setObjectName("selfAligningPlatenSidebarNote")
        layout.addWidget(note)
        return panel

    def _read_parameters(self) -> PlatenParameters:
        base = asdict(default_parameters())
        for name, control in self._controls.items():
            base[name] = float(control.value())
        params = PlatenParameters(**base)
        params.validate()
        return params

    def _write_parameters(self, params: PlatenParameters):
        self._updating = True
        try:
            for name, control in self._controls.items():
                was_blocked = control.blockSignals(True)
                try:
                    control.setValue(float(getattr(params, name)))
                finally:
                    control.blockSignals(was_blocked)
        finally:
            self._updating = False

    def _schedule_calculation(self, *_):
        if not self._updating:
            self._calculate_timer.start()

    def _format_model_error(self, exc: Exception) -> str:
        """Turn validation failures into actionable Russian diagnostics."""
        message = str(exc)
        value = lambda key: float(self._controls[key].value())
        if message == "bearing outer diameter must exceed bore diameter":
            d = value("bearing_bore_mm")
            D = value("bearing_outer_diameter_mm")
            return (
                "Некорректная геометрия GAC 30S: наружный диаметр D "
                f"({D:g} мм) должен быть больше диаметра отверстия d ({d:g} мм). "
                "Проверьте поля «Диаметр отверстия d» и «Наружный диаметр D». "
                "Для справочной геометрии GAC 30S сейчас задано d=30 мм, D=55 мм."
            )
        if message == "bearing spherical diameter must exceed bore diameter":
            dk = value("bearing_spherical_diameter_mm")
            d = value("bearing_bore_mm")
            return (
                "Некорректная геометрия GAC 30S: диаметр сферической поверхности "
                f"dₖ ({dk:g} мм) должен быть больше диаметра отверстия d ({d:g} мм)."
            )
        if message == "spherical race diameter plus clearance must be smaller than bearing outer diameter":
            dk = value("bearing_spherical_diameter_mm")
            c = value("bearing_clearance_mm")
            D = value("bearing_outer_diameter_mm")
            return (
                "Некорректная геометрия GAC 30S: dₖ + 2c "
                f"({dk:g} + 2·{c:g} мм) должно быть меньше наружного диаметра D ({D:g} мм)."
            )
        if "washer inner diameter" in message:
            side = "верхней" if message.startswith("upper") else "нижней"
            prefix = "upper" if side == "верхней" else "lower"
            inner = value(f"{prefix}_washer_inner_diameter_mm")
            outer = value(f"{prefix}_washer_outer_diameter_mm")
            return (
                f"Некорректная геометрия {side} шайбы: внутренний диаметр "
                f"({inner:g} мм) должен быть неотрицательным и меньше наружного "
                f"({outer:g} мм). Нулевой внутренний диаметр означает сплошной диск."
            )
        if "current Winkler contact model requires a solid upper contact face" in message:
            inner = value("upper_washer_inner_diameter_mm")
            return (
                "РАСЧЁТ ДАВЛЕНИЯ ОСТАНОВЛЕН: текущая контактная модель предполагает "
                "сплошную верхнюю опорную поверхность (внутренний Ø = 0 мм). "
                f"Сейчас задано отверстие Ø {inner:g} мм. Кольцевой контакт и изгиб "
                "кристалла над отверстием пока не моделируются, поэтому выдавать карту "
                "давления было бы физически недостоверно. Уточните реальную геометрию "
                "по деталировке; не подменяйте её нулевым отверстием без проверки."
            )
        if "initial platen misalignment exceeds" in message:
            return (
                "Начальный наклон верхней шайбы превышает заданный предел самоустановки GAC 30S. "
                "Уменьшите начальные наклоны X/Y или измените предел только после проверки паспорта подшипника."
            )
        translations = {
            "inner ring width is incompatible with spherical diameter":
                "Ширина внутреннего кольца несовместима с заданным диаметром сферической поверхности.",
            "outer ring width is incompatible with spherical diameter":
                "Ширина наружного кольца несовместима с заданным диаметром сферической поверхности.",
        }
        return translations.get(message, f"Параметры модели не согласованы: {message}")

    def _calculate_now(self):
        self._calculate_timer.stop()
        params = None
        try:
            params = self._read_parameters()
            result = solve_self_aligning_platen(params)
        except Exception as exc:
            message = self._format_model_error(exc)
            self._last_parameters = None
            self._last_result = None
            self.status_label.setText("НЕКОРРЕКТНЫЕ ПАРАМЕТРЫ / МОДЕЛЬ НЕПРИМЕНИМА")
            self.result_summary.setText(message)
            self.status_label.setStyleSheet("color:#c45c4c; font-weight:700;")
            preview_parameters = None
            if params is not None:
                try:
                    params.validate()
                    preview_parameters = params
                except Exception:
                    # Invalid dimensions are not sent to VTK. The previous
                    # valid geometry remains visible, but all result overlays
                    # are invalidated.
                    preview_parameters = None
            if hasattr(self, "workspace"):
                self.workspace.set_error_state(message, parameters=preview_parameters)
            return

        self._last_parameters = params
        self._last_result = result
        self.workspace.set_result(result)
        if result.converged:
            self.status_label.setText("СТАТИЧЕСКОЕ РАВНОВЕСИЕ")
            self.status_label.setStyleSheet("color:#398f67; font-weight:700;")
        else:
            self.status_label.setText("ПРЕДУПРЕЖДЕНИЕ · ПРОВЕРИТЬ МОДЕЛЬ")
            self.status_label.setStyleSheet("color:#c58b31; font-weight:700;")
        self.result_summary.setText(
            f"Угол: {result.final_tilt_x_deg:+.5f}° / {result.final_tilt_y_deg:+.5f}°   ·   "
            f"p̄={result.mean_pressure_MPa:.5g} MPa   ·   pmax={result.max_pressure_MPa:.5g} MPa   ·   "
            f"контакт={100.0*result.active_contact_fraction:.2f}%   ·   {result.status}"
        )

    def _save_parameters(self):
        try:
            params = self._read_parameters()
        except Exception as exc:
            QMessageBox.warning(self, "Параметры некорректны", str(exc))
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить параметры модели", str(self.project_root / "config" / "self_aligning_platen.json"),
            "JSON (*.json)",
        )
        if not path:
            return
        payload = {
            "schema": self.CONFIG_SCHEMA,
            "version": self.CONFIG_VERSION,
            "model": "rigid spherical-seat platen + unilateral Winkler contact + Coulomb friction bound",
            "parameters": asdict(params),
        }
        try:
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Ошибка сохранения", str(exc))

    def _open_parameters(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Открыть параметры модели", str(self.project_root / "config"), "JSON (*.json)",
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if payload.get("schema") != self.CONFIG_SCHEMA or payload.get("version") != self.CONFIG_VERSION:
                raise ValueError("Неизвестная схема или версия файла параметров")
            values = payload.get("parameters")
            if not isinstance(values, dict):
                raise ValueError("В файле отсутствует объект parameters")
            allowed = {item.name for item in fields(PlatenParameters)}
            unknown = sorted(set(values) - allowed)
            if unknown:
                raise ValueError(f"Неизвестные параметры: {', '.join(unknown)}")
            params = PlatenParameters(**values)
            params.validate()
        except Exception as exc:
            QMessageBox.critical(self, "Не удалось загрузить параметры", str(exc))
            return
        self._write_parameters(params)
        self._calculate_now()

    def _reset_parameters(self):
        self._write_parameters(default_parameters())
        self._calculate_now()

    def _toggle_theme(self):
        self._apply_theme("light" if self._theme == "dark" else "dark")

    def _apply_theme(self, theme):
        self._theme = apply_widget_palette(self, theme)
        if hasattr(self, "workspace"):
            self.workspace.set_theme(self._theme)
        colors = theme_colors(self._theme)
        self.status_label.setStyleSheet(
            f"color:{colors['text']}; font-weight:700; padding:2px 6px;"
        )

    def closeEvent(self, event):  # noqa: N802 - Qt override
        self._calculate_timer.stop()
        if hasattr(self, "workspace"):
            self.workspace.finalize()
        super().closeEvent(event)


def run_window(project_root: str | Path) -> int:
    """Start the separate standalone application."""
    QCoreApplication.setOrganizationName("ROC-MCS")
    QCoreApplication.setApplicationName("SelfAligningPlaten")
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication([])
    app.setApplicationDisplayName("ROC-MCS · Self Aligning Platen")
    window = SelfAligningPlatenWindow(project_root)
    window.show()
    return app.exec() if owns_app else 0


__all__ = ["SelfAligningPlatenWindow", "run_window"]
