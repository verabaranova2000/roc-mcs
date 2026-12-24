from __future__ import annotations

"""Compact, screen-safe settings dialog for reciprocal-space visualization."""

from copy import deepcopy

from PyQt6.QtCore import QPoint, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from roc_mcs.diffraction_geometry.reciprocal_space import MAX_INDEX_LIMIT
from roc_mcs.gui.roi_explorer.hex_color_picker import CompactColorPicker
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors
from roc_mcs.gui.instrument_kinematics.reciprocal_space_options import (
    DEFAULT_RECIPROCAL_SPACE_OPTIONS,
    normalize_reciprocal_space_options,
)


class _ColorOptionRow(QFrame):
    color_changed = pyqtSignal(str, str)

    def __init__(self, key: str, label: str, color: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.key = str(key)
        self._color = str(color).upper()
        self._picker: CompactColorPicker | None = None
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setFixedHeight(25)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 2, 0)
        row.setSpacing(6)
        self.button = QPushButton(self)
        self.button.setObjectName(f"reciprocalColor_{self.key}")
        self.button.setFixedSize(25, 19)
        self.button.setToolTip(f"Выбрать цвет: {label}")
        self.button.setAccessibleName(f"Цвет: {label}")
        self.button.clicked.connect(self._open_picker)
        row.addWidget(self.button, 0, Qt.AlignmentFlag.AlignVCenter)
        self.label = QLabel(label, self)
        self.label.setMinimumWidth(112)
        self.label.setToolTip(label)
        row.addWidget(self.label, 1, Qt.AlignmentFlag.AlignVCenter)
        self._refresh()

    @property
    def color(self) -> str:
        return self._color

    def set_color(self, value: str) -> None:
        parsed = QColor(str(value))
        if not parsed.isValid():
            raise ValueError(f"Некорректный цвет {value!r}")
        self._color = parsed.name(QColor.NameFormat.HexRgb).upper()
        self._refresh()

    def _refresh(self) -> None:
        colors = theme_colors(resolve_theme(self))
        self.button.setStyleSheet(
            f"QPushButton{{background:{self._color};border:1px solid {colors['border']};border-radius:3px;}}"
            f"QPushButton:hover{{border:1px solid {colors['highlight']};}}"
        )

    def _open_picker(self) -> None:
        picker = self._picker
        if picker is not None:
            try:
                if picker.isVisible():
                    picker.raise_()
                    picker.activateWindow()
                    return
            except RuntimeError:
                self._picker = None

        picker = CompactColorPicker(self._color, self, popup=False)
        picker.color_selected.connect(self._on_color_selected)
        picker.destroyed.connect(lambda _obj=None: setattr(self, "_picker", None))
        self._picker = picker
        picker.ensurePolished()
        picker.adjustSize()
        anchor = self.button.mapToGlobal(QPoint(0, self.button.height() + 4))
        screen = self.button.screen() or QApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            x = max(area.left() + 4, min(anchor.x(), area.right() - picker.width() + 1))
            y = max(area.top() + 4, min(anchor.y(), area.bottom() - picker.height() + 1))
            picker.move(x, y)
        else:
            picker.move(anchor)
        picker.show()
        picker.raise_()
        picker.activateWindow()

    def _on_color_selected(self, value: str) -> None:
        self.set_color(value)
        self.color_changed.emit(self.key, self._color)

    def apply_theme(self) -> None:
        self._refresh()


class ReciprocalSpaceSettingsDialog(QDialog):
    """Edits display parameters only; scrollable tabs keep it on small screens."""

    settings_changed = pyqtSignal(dict)

    def __init__(self, values: dict | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Обратное пространство · параметры отображения")
        self.setObjectName("instrumentReciprocalSpaceSettingsDialog")
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.WindowTitleHint
            | Qt.WindowType.WindowSystemMenuHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setMinimumSize(300, 260)
        self.setMaximumSize(460, 480)
        self._options = normalize_reciprocal_space_options(values)
        self._color_rows: dict[str, _ColorOptionRow] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        intro = QLabel(
            "Только оформление и плотность изображения. Физические координаты и условие Эвальда не меняются.",
            self,
        )
        intro.setWordWrap(True)
        intro.setObjectName("reciprocalSpaceDialogIntro")
        root.addWidget(intro)

        self.tabs = QTabWidget(self)
        self.tabs.setObjectName("reciprocalSpaceSettingsTabs")
        self.tabs.addTab(self._build_nodes_page(), "Узлы")
        self.tabs.addTab(self._build_sphere_page(), "Сфера Эвальда")
        self.tabs.addTab(self._build_depth_page(), "Глубина")
        root.addWidget(self.tabs, 1)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Close,
            parent=self,
        )
        self.reset_button = self.buttons.addButton(
            "Рекомендуемые", QDialogButtonBox.ButtonRole.ResetRole,
        )
        self.apply_button = self.buttons.button(QDialogButtonBox.StandardButton.Apply)
        self.close_button = self.buttons.button(QDialogButtonBox.StandardButton.Close)
        self.apply_button.clicked.connect(self._apply)
        self.reset_button.clicked.connect(self._restore_recommended)
        self.close_button.clicked.connect(self.reject)
        self.close_button.setDefault(False)
        self.close_button.setAutoDefault(False)
        self.reset_button.setAutoDefault(False)
        self._escape_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._escape_shortcut.activated.connect(self.reject)
        root.addWidget(self.buttons, 0)

        self.show_nodes_check.toggled.connect(self._sync_controls)
        self.show_occluded_check.toggled.connect(self._sync_controls)
        self.depth_cue_check.toggled.connect(self._sync_controls)
        self._sync_controls()
        self.apply_theme(resolve_theme(parent if parent is not None else self))
        self.resize(440, 440)

    @staticmethod
    def _scroll_page(content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setObjectName("reciprocalSpaceSettingsScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(content)
        return scroll

    @staticmethod
    def _double(parent, lower, upper, decimals, step, value, suffix=""):
        spin = QDoubleSpinBox(parent)
        spin.setRange(lower, upper)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setSuffix(suffix)
        spin.setKeyboardTracking(False)
        spin.setMaximumWidth(150)
        return spin

    def _color_grid(self, parent: QWidget, entries: tuple[tuple[str, str], ...]) -> QGroupBox:
        group = QGroupBox("Цветовая схема", parent)
        grid = QGridLayout(group)
        grid.setContentsMargins(8, 7, 8, 7)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(3)
        for index, (key, label) in enumerate(entries):
            row = _ColorOptionRow(key, label, self._options[key], group)
            row.color_changed.connect(self._on_color_changed)
            self._color_rows[key] = row
            grid.addWidget(row, index // 2, index % 2)
        return group

    def _build_nodes_page(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        geometry_group = QGroupBox("Геометрия отображения", content)
        form = QFormLayout(geometry_group)
        form.setContentsMargins(9, 7, 9, 7)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(4)
        self.index_spin = QSpinBox(geometry_group)
        self.index_spin.setRange(1, MAX_INDEX_LIMIT)
        self.index_spin.setValue(self._options["index_limit"])
        self.index_spin.setSuffix("  (±h, ±k, ±l)")
        self.index_spin.setToolTip(
            "Задаёт диапазон индексов. Дополнительно действует физическое ограничение |G| ≤ 2k."
        )
        self.scale_spin = self._double(
            geometry_group, 0.10, 10.0, 2, 0.10, self._options["display_scale"], " ×"
        )
        self.scale_spin.setToolTip(
            "Безразмерный множитель визуализации m. При m=1 радиус сферы на экране равен "
            "1.7·D_eff, где D_eff=max(наибольший размер образца, 1 мм). Значение m>1 допустимо. "
            "Это только визуальная нормировка, не перевод миллиметров в Å⁻¹."
        )
        form.addRow("Предел индексов:", self.index_spin)
        form.addRow("Визуальный множитель m:", self.scale_spin)
        self.scale_note = QLabel(
            "m безразмерен; при m=1 радиус сферы на экране = 1,7·D_eff. "
            "m>1 раздвигает узлы дальше от образца. Физические векторы не меняются.",
            geometry_group,
        )
        self.scale_note.setWordWrap(True)
        self.scale_note.setObjectName("reciprocalSpaceScaleNote")
        form.addRow(self.scale_note)
        layout.addWidget(geometry_group)

        node_group = QGroupBox("Параметры узлов", content)
        node_form = QFormLayout(node_group)
        node_form.setContentsMargins(9, 7, 9, 7)
        node_form.setHorizontalSpacing(10)
        node_form.setVerticalSpacing(4)
        self.node_size_spin = self._double(
            node_group, 0.20, 4.0, 2, 0.10, self._options["node_size_factor"], " ×"
        )
        self.node_size_spin.setToolTip("Размер только графического маркера; не влияет на G или условие дифракции.")
        self.node_opacity_spin = self._double(
            node_group, 0.05, 1.0, 2, 0.05, self._options["node_opacity"], ""
        )
        node_form.addRow("Размер маркера:", self.node_size_spin)
        node_form.addRow("Непрозрачность:", self.node_opacity_spin)
        self.show_nodes_check = QCheckBox("Показывать узлы обратной решётки", node_group)
        self.show_nodes_check.setChecked(self._options["show_nodes"])
        self.show_labels_check = QCheckBox("Подписывать геометрически допустимые hkl", node_group)
        self.show_labels_check.setChecked(self._options["show_hkl_labels"])
        self.show_labels_check.setToolTip("Подписи могут перегружать плотную решётку; для остальных узлов используйте наведение.")
        node_form.addRow(self.show_nodes_check)
        node_form.addRow(self.show_labels_check)
        layout.addWidget(node_group)
        layout.addWidget(self._color_grid(content, (
            ("node_color", "Обычные узлы"),
            ("ewald_candidate_color", "В допуске Эвальда"),
            ("configured_reflection_color", "Рефлекс конфигурации"),
            ("selected_node_color", "Выбранный узел"),
            ("occluded_node_color", "Скрытый аппаратурой"),
        )))
        layout.addStretch(1)
        return self._scroll_page(content)

    def _build_sphere_page(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        group = QGroupBox("Параметры поверхности Эвальда", content)
        form = QFormLayout(group)
        form.setContentsMargins(9, 7, 9, 7)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(5)
        self.sphere_width_spin = self._double(
            group, 0.35, 4.0, 2, 0.10, self._options["ewald_line_width"], " px"
        )
        self.sphere_opacity_spin = self._double(
            group, 0.05, 1.0, 2, 0.05, self._options["ewald_opacity"], ""
        )
        form.addRow("Толщина линий:", self.sphere_width_spin)
        form.addRow("Непрозрачность:", self.sphere_opacity_spin)
        self.show_sphere_check = QCheckBox("Показывать сферу Эвальда", group)
        self.show_sphere_check.setChecked(self._options["show_ewald_sphere"])
        form.addRow(self.show_sphere_check)
        layout.addWidget(group)
        layout.addWidget(self._color_grid(content, (("ewald_color", "Цвет сферы"),)))
        explanation = QLabel(
            "Сфера неподвижна в LAB при фиксированном падающем пучке. "
            "Изменение оформления не меняет её физический радиус 2π/λ.", content,
        )
        explanation.setWordWrap(True)
        explanation.setObjectName("reciprocalSpaceDialogNote")
        layout.addWidget(explanation)
        layout.addStretch(1)
        return self._scroll_page(content)

    def _build_depth_page(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        group = QGroupBox("Перекрытие деталями установки", content)
        form = QFormLayout(group)
        form.setContentsMargins(9, 7, 9, 7)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(5)
        self.show_occluded_check = QCheckBox(
            "Показывать узлы, скрытые аппаратурой", group
        )
        self.show_occluded_check.setChecked(self._options["show_occluded_nodes"])
        self.show_occluded_check.setToolTip(
            "Скрытые узлы показываются тонким полупрозрачным контуром поверх модели. "
            "При включённом ghost-слое их можно выбрать; подсказка явно отметит перекрытие аппаратурой."
        )
        self.occluded_opacity_spin = self._double(
            group, 0.05, 0.60, 2, 0.05, self._options["occluded_opacity"], ""
        )
        form.addRow(self.show_occluded_check)
        form.addRow("Непрозрачность скрытых:", self.occluded_opacity_spin)
        layout.addWidget(group)

        depth_group = QGroupBox("Воздушная перспектива", content)
        depth_form = QFormLayout(depth_group)
        depth_form.setContentsMargins(9, 7, 9, 7)
        depth_form.setHorizontalSpacing(10)
        depth_form.setVerticalSpacing(5)
        self.depth_cue_check = QCheckBox("Ослаблять тон и насыщенность с глубиной", depth_group)
        self.depth_cue_check.setChecked(self._options["depth_cue_enabled"])
        self.depth_cue_spin = self._double(
            depth_group, 0.0, 1.0, 2, 0.05, self._options["depth_cue_strength"], ""
        )
        depth_form.addRow(self.depth_cue_check)
        depth_form.addRow("Сила эффекта:", self.depth_cue_spin)
        layout.addWidget(depth_group)
        note = QLabel(
            "Классификация скрытых узлов выполняется относительно непрозрачных деталей "
            "модели установки. Это визуальный признак перекрытия, а не физическая "
            "интенсивность или вероятность регистрации рефлекса.", content,
        )
        note.setWordWrap(True)
        note.setObjectName("reciprocalSpaceDialogNote")
        layout.addWidget(note)
        layout.addStretch(1)
        return self._scroll_page(content)

    def _on_color_changed(self, key: str, color: str) -> None:
        self._options[key] = color

    def _sync_controls(self) -> None:
        nodes = self.show_nodes_check.isChecked()
        self.show_labels_check.setEnabled(nodes)
        self.show_occluded_check.setEnabled(nodes)
        self.occluded_opacity_spin.setEnabled(nodes and self.show_occluded_check.isChecked())
        self.depth_cue_check.setEnabled(nodes)
        self.depth_cue_spin.setEnabled(nodes and self.depth_cue_check.isChecked())

    @property
    def options(self) -> dict:
        return deepcopy(self._options)

    def set_options(self, values: dict | None) -> None:
        self._options = normalize_reciprocal_space_options(values)
        self.index_spin.setValue(self._options["index_limit"])
        self.scale_spin.setValue(self._options["display_scale"])
        self.node_size_spin.setValue(self._options["node_size_factor"])
        self.node_opacity_spin.setValue(self._options["node_opacity"])
        self.sphere_opacity_spin.setValue(self._options["ewald_opacity"])
        self.sphere_width_spin.setValue(self._options["ewald_line_width"])
        self.occluded_opacity_spin.setValue(self._options["occluded_opacity"])
        self.depth_cue_spin.setValue(self._options["depth_cue_strength"])
        self.show_nodes_check.setChecked(self._options["show_nodes"])
        self.show_labels_check.setChecked(self._options["show_hkl_labels"])
        self.show_sphere_check.setChecked(self._options["show_ewald_sphere"])
        self.show_occluded_check.setChecked(self._options["show_occluded_nodes"])
        self.depth_cue_check.setChecked(self._options["depth_cue_enabled"])
        for key, row in self._color_rows.items():
            row.set_color(self._options[key])
        self._sync_controls()

    def _apply(self) -> None:
        candidate = {
            **self._options,
            "show_ewald_sphere": self.show_sphere_check.isChecked(),
            "show_nodes": self.show_nodes_check.isChecked(),
            "show_hkl_labels": self.show_labels_check.isChecked(),
            "show_occluded_nodes": self.show_occluded_check.isChecked(),
            "depth_cue_enabled": self.depth_cue_check.isChecked(),
            "index_limit": self.index_spin.value(),
            "display_scale": self.scale_spin.value(),
            "node_size_factor": self.node_size_spin.value(),
            "node_opacity": self.node_opacity_spin.value(),
            "ewald_opacity": self.sphere_opacity_spin.value(),
            "ewald_line_width": self.sphere_width_spin.value(),
            "occluded_opacity": self.occluded_opacity_spin.value(),
            "depth_cue_strength": self.depth_cue_spin.value(),
        }
        self._options = normalize_reciprocal_space_options(candidate)
        self.settings_changed.emit(self.options)

    def _restore_recommended(self) -> None:
        """Restore the restrained first-use profile without changing visibility."""
        recommended = deepcopy(DEFAULT_RECIPROCAL_SPACE_OPTIONS)
        recommended["visible"] = self._options["visible"]
        self.set_options(recommended)

    def _fit_to_available_screen(self) -> None:
        """Use a fixed compact footprint and clamp it to the owner monitor."""
        owner = self.parentWidget()
        owner_center = None
        if owner is not None and owner.isVisible():
            owner_center = owner.mapToGlobal(owner.rect().center())

        screen = QApplication.screenAt(owner_center) if owner_center is not None else None
        if screen is None:
            screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return

        area = screen.availableGeometry().adjusted(8, 8, -8, -8)
        # Tabs scroll internally; the native dialog itself never grows to the
        # sizeHint of its contents. This keeps Apply/Close permanently visible.
        target_width = max(1, min(440, area.width()))
        target_height = max(1, min(440, area.height()))
        self.setMinimumSize(target_width, target_height)
        self.setMaximumSize(target_width, target_height)
        self.resize(target_width, target_height)

        center = owner_center if owner_center is not None and area.contains(owner_center) else area.center()
        x = max(area.left(), min(center.x() - target_width // 2, area.right() - target_width + 1))
        y = max(area.top(), min(center.y() - target_height // 2, area.bottom() - target_height + 1))
        self.move(x, y)

    def showEvent(self, event):  # noqa: N802 - Qt override
        super().showEvent(event)
        QTimer.singleShot(0, self._fit_to_available_screen)

    def apply_theme(self, theme: str | None = None) -> None:
        resolved = apply_widget_palette(self, theme or resolve_theme(self))
        colors = theme_colors(resolved)
        self.setStyleSheet(
            f"QLabel#reciprocalSpaceDialogIntro{{color:{colors['text']};font-size:10px;}}"
            f"QLabel#reciprocalSpaceDialogNote{{color:{colors['muted']};font-size:9px;}}"
            f"QLabel#reciprocalSpaceScaleNote{{color:{colors['muted']};font-size:9px;}}"
            "QTabWidget::pane{border:1px solid palette(mid);top:-1px;}"
        )
        for row in self._color_rows.values():
            row.apply_theme()


__all__ = ["ReciprocalSpaceSettingsDialog"]
