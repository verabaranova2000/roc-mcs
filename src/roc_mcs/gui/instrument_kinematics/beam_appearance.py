from __future__ import annotations

"""Validated, user-adjustable 3D beam appearance and its non-modal editor."""

from copy import deepcopy
import re
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from roc_mcs.gui.components.qt_window_utils import point_sized_font
from roc_mcs.gui.roi_explorer.hex_color_picker import CompactColorPicker
from roc_mcs.gui.roi_explorer.theme import apply_popup_theme, apply_widget_palette, resolve_theme, theme_colors


from roc_mcs.gui.instrument_kinematics.beam_appearance_model import (
    DEFAULT_BEAM_APPEARANCE, normalize_beam_appearance,
)


class _ColorOpacityRow(QFrame):
    """One compact beam component row with a shared project hex-colour picker."""

    changed = pyqtSignal(str, str, float, bool)

    def __init__(
        self,
        key: str,
        label: str,
        color: str,
        opacity: float,
        parent: QWidget | None = None,
        *,
        visible: bool = True,
        checkable: bool = False,
    ):
        super().__init__(parent)
        self.key = str(key)
        self.setObjectName(f"beamAppearanceRow_{self.key}")
        self.setFrameShape(QFrame.Shape.NoFrame)
        row = QHBoxLayout(self)
        row.setContentsMargins(2, 1, 2, 1)
        row.setSpacing(6)

        self.visibility_check: QCheckBox | None = None
        if checkable:
            self.visibility_check = QCheckBox(self)
            self.visibility_check.setObjectName(f"beamAppearanceVisible_{self.key}")
            self.visibility_check.setAccessibleName(f"Показывать линию {label}")
            self.visibility_check.setChecked(bool(visible))
            self.visibility_check.setToolTip(f"Показывать линию {label}")
            self.visibility_check.setFixedWidth(18)
            self.visibility_check.toggled.connect(self._on_visibility_changed)
            row.addWidget(self.visibility_check)

        self.color_button = QToolButton(self)
        self.color_button.setObjectName(f"beamAppearanceColor_{self.key}")
        self.color_button.setAccessibleName(f"Выбрать цвет {label}")
        self.color_button.setFixedSize(24, 19)
        self.color_button.setAutoRaise(False)
        self.color_button.setToolTip(f"Выбрать цвет: {label}")
        self.color_button.clicked.connect(self._open_color_picker)
        row.addWidget(self.color_button)

        self.label = QLabel(str(label), self)
        self.label.setMinimumWidth(92 if checkable else 132)
        self.label.setObjectName("beamAppearanceLabel")
        row.addWidget(self.label)

        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setObjectName(f"beamAppearanceOpacity_{self.key}")
        self.slider.setAccessibleName(f"Непрозрачность {label}")
        self.slider.setRange(0, 100)
        self.slider.setFixedWidth(128)
        self.slider.setToolTip(
            "Непрозрачность α: 0% — невидимая огибающая, 100% — полностью непрозрачная."
        )
        row.addWidget(self.slider, 1)

        self.percent_label = QLabel(self)
        self.percent_label.setObjectName(f"beamAppearancePercent_{self.key}")
        self.percent_label.setFixedWidth(34)
        self.percent_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.percent_label)

        self._color = "#FFFFFF"
        self._picker: CompactColorPicker | None = None
        self.set_values(color, opacity, visible=visible)
        self.slider.valueChanged.connect(self._on_opacity_changed)

    @property
    def color(self) -> str:
        return self._color

    @property
    def opacity(self) -> float:
        return float(self.slider.value()) / 100.0

    @property
    def visible(self) -> bool:
        return self.visibility_check.isChecked() if self.visibility_check is not None else True

    def set_values(self, color: str, opacity: float, *, visible: bool | None = None) -> None:
        parsed = QColor(str(color))
        if not parsed.isValid():
            raise ValueError(f"Некорректный цвет {color!r}")
        self._color = parsed.name(QColor.NameFormat.HexRgb).upper()
        blocked = self.slider.blockSignals(True)
        self.slider.setValue(round(max(0.0, min(1.0, float(opacity))) * 100.0))
        self.slider.blockSignals(blocked)
        if self.visibility_check is not None and visible is not None:
            blocked = self.visibility_check.blockSignals(True)
            self.visibility_check.setChecked(bool(visible))
            self.visibility_check.blockSignals(blocked)
        self._refresh()

    def set_enabled(self, enabled: bool) -> None:
        for widget in (self.color_button, self.slider, self.percent_label, self.visibility_check):
            if widget is not None:
                widget.setEnabled(bool(enabled))

    def set_color_enabled(self, enabled: bool) -> None:
        self.color_button.setEnabled(bool(enabled))

    def set_theme(self, theme: str) -> None:
        colors = theme_colors(theme)
        self.label.setStyleSheet(f"color:{colors['text']};font-size:9px;")
        self.percent_label.setStyleSheet(f"color:{colors['muted']};font-size:9px;")
        self._refresh()

    def _refresh(self) -> None:
        palette = theme_colors(resolve_theme(self))
        border = palette["border"]
        self.color_button.setStyleSheet(
            f"QToolButton{{background:{self._color};border:1px solid {border};"
            "border-radius:3px;padding:0;}}"
            f"QToolButton:hover{{border:1px solid {palette['highlight']};}}"
        )
        self.percent_label.setText(f"{self.slider.value():d}%")

    def _on_opacity_changed(self, value: int) -> None:
        self.percent_label.setText(f"{int(value):d}%")
        self.changed.emit(self.key, self._color, float(value) / 100.0, self.visible)

    def _on_visibility_changed(self, visible: bool) -> None:
        self.changed.emit(self.key, self._color, self.opacity, bool(visible))

    def _open_color_picker(self) -> None:
        if self._picker is not None:
            try:
                if self._picker.isVisible():
                    self._picker.raise_()
                    self._picker.activateWindow()
                    return
            except RuntimeError:
                self._picker = None
        picker = CompactColorPicker(self._color, self, popup=False)
        picker.color_selected.connect(self._on_color_selected)
        picker.destroyed.connect(lambda _obj=None: setattr(self, "_picker", None))
        self._picker = picker
        picker.show()
        picker.raise_()
        picker.activateWindow()

    def _on_color_selected(self, color: str) -> None:
        parsed = QColor(str(color))
        if not parsed.isValid():
            return
        self._color = parsed.name(QColor.NameFormat.HexRgb).upper()
        self._refresh()
        self.changed.emit(self.key, self._color, self.opacity, self.visible)


class BeamAppearanceDialog(QDialog):
    """Persistent non-modal floating editor; live changes never close the window."""

    appearance_changed = pyqtSignal(dict)

    def __init__(self, appearance: dict | None = None, parent: QWidget | None = None):
        flags = Qt.WindowType.Tool | Qt.WindowType.WindowTitleHint | Qt.WindowType.WindowCloseButtonHint
        super().__init__(parent, flags)
        self.setObjectName("instrumentBeamAppearanceDialog")
        self.setWindowTitle("Отображение лучей")
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setFont(point_sized_font(parent or self, fallback=9.0))
        self._theme = resolve_theme(parent or self)
        self._appearance = normalize_beam_appearance(appearance)
        self._pickers: list[CompactColorPicker] = []
        self._shadow_picker: CompactColorPicker | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(9, 8, 9, 8)
        root.setSpacing(4)

        intro = QLabel(
            "Цвет и непрозрачность α геометрических огибающих. "
            "Параметры применяются сразу и не меняют физический расчёт.",
            self,
        )
        intro.setObjectName("beamAppearanceIntro")
        intro.setWordWrap(True)
        root.addWidget(intro)

        self.kalpha1_row = _ColorOpacityRow(
            "kalpha1", "Kα₁", self._appearance["kalpha1_color"],
            self._appearance["kalpha1_opacity"], self,
            visible=self._appearance["kalpha1_visible"], checkable=True,
        )
        self.kalpha2_row = _ColorOpacityRow(
            "kalpha2", "Kα₂", self._appearance["kalpha2_color"],
            self._appearance["kalpha2_opacity"], self,
            visible=self._appearance["kalpha2_visible"], checkable=True,
        )
        # Keep the old attribute name as a compatibility alias for integrations
        # that used the historical incident-row handle.
        self.incident_row = self.kalpha1_row
        self.interaction_row = _ColorOpacityRow(
            "interaction", "Область в образце",
            self._appearance["interaction_color"], self._appearance["interaction_opacity"], self,
        )
        self.outgoing_row = _ColorOpacityRow(
            "outgoing", "Дифрагированный пучок",
            self._appearance["outgoing_color"], self._appearance["outgoing_opacity"], self,
        )
        for component in (self.kalpha1_row, self.kalpha2_row, self.interaction_row, self.outgoing_row):
            root.addWidget(component)
            component.changed.connect(self._on_component_changed)

        separator = QFrame(self)
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setObjectName("beamAppearanceSeparator")
        root.addWidget(separator)

        shadow_container = QWidget(self)
        shadow_layout = QHBoxLayout(shadow_container)
        shadow_layout.setContentsMargins(2, 1, 2, 1)
        shadow_layout.setSpacing(6)
        shadow_label = QLabel("Затенённая часть", shadow_container)
        shadow_label.setMinimumWidth(132)
        shadow_label.setObjectName("beamAppearanceLabel")
        shadow_layout.addWidget(shadow_label)

        self.shadow_mode_combo = QComboBox(shadow_container)
        self.shadow_mode_combo.setObjectName("beamAppearanceShadowMode")
        self.shadow_mode_combo.addItem("Не показывать", "hidden")
        self.shadow_mode_combo.addItem("Цвет основного", "same")
        self.shadow_mode_combo.addItem("Отдельный цвет", "distinct")
        self.shadow_mode_combo.setFixedWidth(126)
        self.shadow_mode_combo.setToolTip(
            "Скрыть геометрически перекрытое продолжение; использовать цвет основного "
            "пучка; либо назначить ему отдельный цвет."
        )
        shadow_layout.addWidget(self.shadow_mode_combo)
        self.shadow_color_button = QToolButton(shadow_container)
        self.shadow_color_button.setObjectName("beamAppearanceColor_shadow")
        self.shadow_color_button.setFixedSize(24, 19)
        self.shadow_color_button.setToolTip("Выбрать отдельный цвет затенённого продолжения")
        shadow_layout.addWidget(self.shadow_color_button)
        self.shadow_slider = QSlider(Qt.Orientation.Horizontal, shadow_container)
        self.shadow_slider.setObjectName("beamAppearanceOpacity_shadow")
        self.shadow_slider.setRange(0, 100)
        self.shadow_slider.setFixedWidth(128)
        self.shadow_slider.setToolTip(
            "Непрозрачность α затенённого продолжения: 0% — скрыто, 100% — полностью непрозрачно."
        )
        shadow_layout.addWidget(self.shadow_slider, 1)
        self.shadow_percent = QLabel(shadow_container)
        self.shadow_percent.setObjectName("beamAppearancePercent_shadow")
        self.shadow_percent.setFixedWidth(34)
        self.shadow_percent.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        shadow_layout.addWidget(self.shadow_percent)
        root.addWidget(shadow_container)

        footer = QHBoxLayout()
        footer.setContentsMargins(2, 3, 2, 0)
        footer.addWidget(QLabel("Изменения видны сразу", self), 1)
        self.reset_button = QPushButton("Сбросить", self)
        self.reset_button.setObjectName("beamAppearanceReset")
        self.reset_button.setToolTip("Вернуть стандартное оформление лучей")
        footer.addWidget(self.reset_button)
        root.addLayout(footer)

        self.shadow_mode_combo.currentIndexChanged.connect(self._on_shadow_mode_changed)
        self.shadow_slider.valueChanged.connect(self._on_shadow_opacity_changed)
        self.shadow_color_button.clicked.connect(self._open_shadow_picker)
        self.reset_button.clicked.connect(self.reset_defaults)

        self._sync_controls()
        self.apply_theme(self._theme)
        self.setMinimumWidth(430)
        self.setMaximumWidth(470)
        self.adjustSize()

    @property
    def appearance(self) -> dict:
        return deepcopy(self._appearance)

    def set_appearance(self, values: dict | None, *, emit: bool = False) -> None:
        self._appearance = normalize_beam_appearance(values)
        self._sync_controls()
        if emit:
            self.appearance_changed.emit(self.appearance)

    def _sync_controls(self) -> None:
        values = self._appearance
        self.kalpha1_row.set_values(
            values["kalpha1_color"], values["kalpha1_opacity"],
            visible=values["kalpha1_visible"],
        )
        self.kalpha2_row.set_values(
            values["kalpha2_color"], values["kalpha2_opacity"],
            visible=values["kalpha2_visible"],
        )
        self.interaction_row.set_values(values["interaction_color"], values["interaction_opacity"])
        self.outgoing_row.set_values(values["outgoing_color"], values["outgoing_opacity"])
        index = self.shadow_mode_combo.findData(values["shadow_mode"])
        self.shadow_mode_combo.blockSignals(True)
        self.shadow_mode_combo.setCurrentIndex(max(0, index))
        self.shadow_mode_combo.blockSignals(False)
        slider_blocked = self.shadow_slider.blockSignals(True)
        self.shadow_slider.setValue(round(values["shadow_opacity"] * 100))
        self.shadow_slider.blockSignals(slider_blocked)
        self.shadow_percent.setText(f"{self.shadow_slider.value():d}%")
        self._refresh_shadow_controls()

    def _refresh_shadow_controls(self) -> None:
        mode = self._appearance["shadow_mode"]
        self.shadow_color_button.setStyleSheet(
            f"QToolButton{{background:{self._appearance['shadow_color']};"
            f"border:1px solid {theme_colors(self._theme)['border']};border-radius:3px;}}"
        )
        self.shadow_color_button.setVisible(mode == "distinct")
        self.shadow_color_button.setEnabled(mode == "distinct")
        enabled = mode != "hidden"
        self.shadow_slider.setEnabled(enabled)
        self.shadow_percent.setEnabled(enabled)

    def _on_component_changed(
        self, key: str, color: str, opacity: float, visible: bool = True,
    ) -> None:
        color_key = f"{key}_color"
        opacity_key = f"{key}_opacity"
        visible_key = f"{key}_visible"
        if color_key in self._appearance:
            self._appearance[color_key] = str(color).upper()
        if opacity_key in self._appearance:
            self._appearance[opacity_key] = float(opacity)
        if visible_key in self._appearance:
            self._appearance[visible_key] = bool(visible)
        # The legacy incident style follows Kα₁ only; Kα₂ is independent.
        if key == "kalpha1":
            self._appearance["incident_color"] = str(color).upper()
            self._appearance["incident_opacity"] = float(opacity)
        self.appearance_changed.emit(self.appearance)

    def _on_shadow_mode_changed(self, _index: int) -> None:
        self._appearance["shadow_mode"] = str(self.shadow_mode_combo.currentData() or "distinct")
        self._refresh_shadow_controls()
        self.appearance_changed.emit(self.appearance)

    def _on_shadow_opacity_changed(self, value: int) -> None:
        self._appearance["shadow_opacity"] = float(value) / 100.0
        self.shadow_percent.setText(f"{int(value):d}%")
        self.appearance_changed.emit(self.appearance)

    def _open_shadow_picker(self) -> None:
        picker = self._shadow_picker
        if picker is not None:
            try:
                if picker.isVisible():
                    picker.raise_()
                    picker.activateWindow()
                    return
            except RuntimeError:
                self._shadow_picker = None
                picker = None
        picker = CompactColorPicker(self._appearance["shadow_color"], self, popup=False)
        picker.color_selected.connect(self._on_shadow_color_selected)
        self._pickers.append(picker)
        picker.destroyed.connect(lambda _obj=None, p=picker: self._discard_picker(p))
        picker.destroyed.connect(
            lambda _obj=None, current=picker:
            setattr(self, "_shadow_picker", None)
            if self._shadow_picker is current else None
        )
        self._shadow_picker = picker
        picker.show()
        picker.raise_()
        picker.activateWindow()

    def _discard_picker(self, picker) -> None:
        try:
            self._pickers.remove(picker)
        except (ValueError, RuntimeError):
            pass

    def _on_shadow_color_selected(self, color: str) -> None:
        parsed = QColor(str(color))
        if not parsed.isValid():
            return
        self._appearance["shadow_color"] = parsed.name(QColor.NameFormat.HexRgb).upper()
        self._refresh_shadow_controls()
        self.appearance_changed.emit(self.appearance)

    def reset_defaults(self) -> None:
        self.set_appearance(DEFAULT_BEAM_APPEARANCE, emit=True)

    def apply_theme(self, theme: str | None = None) -> None:
        self._theme = apply_widget_palette(self, theme or self._theme)
        colors = theme_colors(self._theme)
        self.setStyleSheet(
            f"QDialog#instrumentBeamAppearanceDialog{{background:{colors['window']};"
            f"color:{colors['text']};border:1px solid {colors['border']};}}"
            f"QLabel#beamAppearanceIntro{{color:{colors['muted']};font-size:9px;}}"
            f"QLabel#beamAppearanceLabel{{color:{colors['text']};font-size:9px;}}"
            f"QLabel#beamAppearancePercent_kalpha1,QLabel#beamAppearancePercent_kalpha2,"
            f"QLabel#beamAppearancePercent_interaction,"
            f"QLabel#beamAppearancePercent_outgoing,QLabel#beamAppearancePercent_shadow"
            f"{{color:{colors['muted']};font-size:9px;}}"
            f"QComboBox,QPushButton{{background:{colors['base']};color:{colors['text']};"
            f"border:1px solid {colors['border']};border-radius:3px;padding:2px 5px;font-size:9px;}}"
            f"QPushButton:hover{{background:{colors['hover']};}}"
            f"QSlider::groove:horizontal{{height:3px;background:{colors['border']};}}"
            f"QSlider::handle:horizontal{{width:10px;margin:-4px 0;background:{colors['highlight']};"
            f"border:1px solid {colors['border']};border-radius:5px;}}"
            f"QFrame#beamAppearanceSeparator{{color:{colors['border']};}}"
        )
        for row in (self.kalpha1_row, self.kalpha2_row, self.interaction_row, self.outgoing_row):
            row.set_theme(self._theme)
        self._refresh_shadow_controls()
