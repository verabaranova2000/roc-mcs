from __future__ import annotations

"""Non-modal editor for the reciprocal-space construction overlay."""

from copy import deepcopy

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
    QDoubleSpinBox, QSpinBox, QVBoxLayout,
)

from roc_mcs.diffraction_geometry.reciprocal_space import MAX_INDEX_LIMIT
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors
from roc_mcs.gui.instrument_kinematics.reciprocal_space_options import (
    DEFAULT_RECIPROCAL_SPACE_OPTIONS, normalize_reciprocal_space_options,
)


class ReciprocalSpaceSettingsDialog(QDialog):
    """Edits only visualization parameters; never changes instrument physics."""

    settings_changed = pyqtSignal(dict)

    def __init__(self, values: dict | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Обратное пространство · параметры отображения")
        self.setObjectName("instrumentReciprocalSpaceSettingsDialog")
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setModal(False)
        self.setMinimumWidth(360)
        self._options = normalize_reciprocal_space_options(values)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 12)
        layout.setSpacing(10)
        intro = QLabel(
            "Обратная решётка и сфера Эвальда рисуются вокруг образца в основной 3D-сцене.\n"
            "Узлы рассчитываются из текущих ω/ψ и метрики ячейки; масштаб регулируется отдельно.", self,
        )
        intro.setWordWrap(True)
        intro.setObjectName("reciprocalSpaceDialogIntro")
        layout.addWidget(intro)

        self.sphere_check = QCheckBox("Сфера Эвальда", self)
        self.sphere_check.setChecked(self._options["show_ewald_sphere"])
        self.nodes_check = QCheckBox("Узлы обратной решётки", self)
        self.nodes_check.setChecked(self._options["show_nodes"])
        self.labels_check = QCheckBox("Подписывать узлы на сфере и выбранный hkl", self)
        self.labels_check.setChecked(self._options["show_hkl_labels"])
        self.labels_check.setToolTip(
            "При большом числе узлов подписи могут перегрузить сцену. "
            "Для обычной работы достаточно подсказок при наведении."
        )
        self.index_spin = QSpinBox(self)
        self.index_spin.setRange(1, MAX_INDEX_LIMIT)
        self.index_spin.setValue(self._options["index_limit"])
        self.index_spin.setSuffix("  (±h, ±k, ±l)")
        self.index_spin.setToolTip(
            "Отображаются узлы с |h|, |k|, |l| не больше этого значения, "
            "дополнительно ограниченные условием |G| ≤ 2k."
        )
        self.scale_spin = QDoubleSpinBox(self)
        self.scale_spin.setRange(0.25, 3.0)
        self.scale_spin.setDecimals(2)
        self.scale_spin.setSingleStep(0.10)
        self.scale_spin.setSuffix(" ×")
        self.scale_spin.setValue(self._options["display_scale"])
        self.scale_spin.setToolTip(
            "Визуальный масштаб reciprocal overlay: радиус сферы Эвальда "
            "равен 1.7 × этому множителю × максимальному размеру образца. "
            "Это не физическое преобразование миллиметров в Å⁻¹."
        )
        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.addRow("Предел индексов:", self.index_spin)
        form.addRow("Масштаб звёзд:", self.scale_spin)
        layout.addLayout(form)
        layout.addWidget(self.sphere_check)
        layout.addWidget(self.nodes_check)
        layout.addWidget(self.labels_check)

        note = QLabel(
            "Важно: сфера и звёзды совмещены с механической сценой только для наглядности; "
            "масштаб задаётся отдельно. Цвет и близость к сфере показывают геометрическое "
            "условие Эвальда, а не интенсивность или ширину rocking curve.", self,
        )
        note.setWordWrap(True)
        note.setObjectName("reciprocalSpaceDialogNote")
        layout.addWidget(note)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Apply | QDialogButtonBox.StandardButton.Close,
            parent=self,
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Apply).clicked.connect(self._apply)
        self.buttons.rejected.connect(self.hide)
        self.buttons.button(QDialogButtonBox.StandardButton.Close).clicked.connect(self.hide)
        layout.addWidget(self.buttons)
        self.nodes_check.toggled.connect(self.labels_check.setEnabled)
        self.labels_check.setEnabled(self.nodes_check.isChecked())
        self.apply_theme(resolve_theme(parent if parent is not None else self))

    @property
    def options(self) -> dict:
        return deepcopy(self._options)

    def set_options(self, values: dict | None) -> None:
        self._options = normalize_reciprocal_space_options(values)
        self.sphere_check.setChecked(self._options["show_ewald_sphere"])
        self.nodes_check.setChecked(self._options["show_nodes"])
        self.labels_check.setChecked(self._options["show_hkl_labels"])
        self.index_spin.setValue(self._options["index_limit"])
        self.scale_spin.setValue(self._options["display_scale"])

    def _apply(self) -> None:
        candidate = {
            **self._options,
            "show_ewald_sphere": self.sphere_check.isChecked(),
            "show_nodes": self.nodes_check.isChecked(),
            "show_hkl_labels": self.labels_check.isChecked(),
            "index_limit": self.index_spin.value(),
            "display_scale": self.scale_spin.value(),
        }
        self._options = normalize_reciprocal_space_options(candidate)
        self.settings_changed.emit(self.options)

    def apply_theme(self, theme: str | None = None) -> None:
        resolved = apply_widget_palette(self, theme or resolve_theme(self))
        colors = theme_colors(resolved)
        self.setStyleSheet(
            f"QLabel#reciprocalSpaceDialogIntro{{color:{colors['text']};}}"
            f"QLabel#reciprocalSpaceDialogNote{{color:{colors['muted']};font-size:11px;}}"
        )


__all__ = ["ReciprocalSpaceSettingsDialog"]
