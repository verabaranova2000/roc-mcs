"""Compact non-modal editor for crystallographic objects in specimen preview C."""
from __future__ import annotations

from copy import deepcopy
import uuid

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
    QToolButton, QVBoxLayout,
)


class _ObjectEditor(QDialog):
    def __init__(self, kind: str, values: dict | None = None, parent=None):
        super().__init__(parent)
        self.kind = str(kind)
        values = values or {}
        self.setWindowTitle("Параметры кристаллографического объекта")
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)
        self.setModal(True)
        self.setMinimumWidth(330)
        root = QVBoxLayout(self)
        form = QFormLayout()
        self.index_spins = []
        indices = values.get("indices", (1, 1, 0) if kind == "plane" else (0, 0, 1))
        host = QHBoxLayout()
        for value in indices:
            spin = QSpinBox(self)
            spin.setRange(-999, 999)
            spin.setValue(int(value))
            spin.setFixedWidth(66)
            self.index_spins.append(spin)
            host.addWidget(spin)
        form.addRow("Индексы (h k l)" if kind == "plane" else "Индексы [u v w]", host)
        self.offset_spin = None
        self.origin_spins = []
        self.length_spin = None
        if kind == "plane":
            self.offset_spin = QDoubleSpinBox(self)
            self.offset_spin.setRange(-1e5, 1e5)
            self.offset_spin.setDecimals(4)
            self.offset_spin.setSuffix(" мм")
            self.offset_spin.setValue(float(values.get("offset_mm", 0.0)))
            form.addRow("Смещение от центра", self.offset_spin)
        else:
            origin = QHBoxLayout()
            for value in values.get("origin_mm", (0.0, 0.0, 0.0)):
                spin = QDoubleSpinBox(self)
                spin.setRange(-1e5, 1e5)
                spin.setDecimals(3)
                spin.setValue(float(value))
                spin.setFixedWidth(78)
                self.origin_spins.append(spin)
                origin.addWidget(spin)
            form.addRow("Начало в Body (мм)", origin)
            self.length_spin = QDoubleSpinBox(self)
            self.length_spin.setRange(0.001, 1e5)
            self.length_spin.setDecimals(3)
            self.length_spin.setSuffix(" мм")
            self.length_spin.setValue(float(values.get("length_mm", 7.5)))
            form.addRow("Длина вектора", self.length_spin)
        root.addLayout(form)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QPushButton("Отмена", self)
        self.ok_button = QPushButton("Применить", self)
        self.ok_button.setDefault(True)
        self.cancel_button.clicked.connect(self.reject)
        self.ok_button.clicked.connect(self.accept)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.ok_button)
        root.addLayout(buttons)

    def values(self):
        result = {"kind": self.kind, "indices": [int(s.value()) for s in self.index_spins]}
        if result["indices"] == [0, 0, 0]:
            raise ValueError("Все три индекса не могут быть равны нулю")
        if self.kind == "plane":
            result["offset_mm"] = float(self.offset_spin.value())
        else:
            result["origin_mm"] = [float(s.value()) for s in self.origin_spins]
            result["length_mm"] = float(self.length_spin.value())
        return result


class OrientationObjectManager(QDialog):
    """Persistent non-modal table for user-defined plane and direction overlays."""

    objects_changed = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent, Qt.WindowType.Tool)
        self.setObjectName("CrystalOrientationObjectManager")
        self.setWindowTitle("Дополнительные объекты 3D-сцены")
        self.setModal(False)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setMinimumSize(570, 245)
        self.resize(650, 310)
        self._objects: list[dict] = []
        self._color_pickers = []
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 7, 8, 7)
        root.setSpacing(6)
        caption = QLabel("Дополнительные плоскости и направления отображаются только как геометрические оверлеи; на FEM-нагрузку и сетку не влияют.", self)
        caption.setWordWrap(True)
        root.addWidget(caption)
        self.table = QTableWidget(0, 6, self)
        self.table.setObjectName("CrystalOrientationObjectsTable")
        self.table.setHorizontalHeaderLabels(("Тип", "Индексы", "Цвет", "Положение", "Прозрачность", "Видно"))
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.setColumnWidth(0, 105)
        self.table.setColumnWidth(1, 90)
        self.table.setColumnWidth(2, 65)
        self.table.setColumnWidth(3, 135)
        self.table.setColumnWidth(4, 95)
        self.table.setColumnWidth(5, 52)
        self.table.cellDoubleClicked.connect(self._edit_row)
        root.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        self.add_plane_button = QPushButton("＋ Плоскость", self)
        self.add_direction_button = QPushButton("＋ Направление", self)
        self.edit_button = QPushButton("Изменить", self)
        self.remove_button = QPushButton("Удалить", self)
        self.close_button = QPushButton("Закрыть", self)
        self.add_plane_button.clicked.connect(lambda: self._add("plane"))
        self.add_direction_button.clicked.connect(lambda: self._add("direction"))
        self.edit_button.clicked.connect(self._edit_selected)
        self.remove_button.clicked.connect(self._remove_selected)
        self.close_button.clicked.connect(self.hide)
        for button in (self.add_plane_button, self.add_direction_button,
                       self.edit_button, self.remove_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        root.addLayout(buttons)

    def set_objects(self, objects):
        self._objects = []
        for item in objects or ():
            record = deepcopy(dict(item))
            record.setdefault("id", uuid.uuid4().hex)
            record.setdefault("color", "#e6a23c" if record.get("kind") == "plane" else "#46a1a0")
            record.setdefault("opacity", 0.24)
            record.setdefault("visible", True)
            self._objects.append(record)
        self._refresh_table()

    def objects(self):
        return deepcopy(self._objects)

    def _emit(self):
        self.objects_changed.emit(self.objects())

    def _refresh_table(self):
        self.table.setRowCount(0)
        for record in self._objects:
            row = self.table.rowCount()
            self.table.insertRow(row)
            kind = record.get("kind")
            type_text = "Плоскость" if kind == "plane" else "Направление"
            indices = tuple(record.get("indices", ()))
            index_text = f"({','.join(map(str, indices))})" if kind == "plane" else f"[{','.join(map(str, indices))}]"
            pos_text = (f"Δ={float(record.get('offset_mm',0.0)):g} мм" if kind == "plane"
                        else "O=" + ", ".join(f"{v:g}" for v in record.get("origin_mm", (0,0,0))) + " мм")
            for col, text in ((0, type_text), (1, index_text), (3, pos_text)):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, record["id"])
                self.table.setItem(row, col, item)
            color_button = QToolButton(self.table)
            color_button.setFixedSize(26, 20)
            color_button.setStyleSheet(f"QToolButton{{background:{record['color']};border:1px solid palette(mid);border-radius:3px;}}")
            color_button.setToolTip(record["color"])
            color_button.clicked.connect(lambda _checked=False, object_id=record["id"]: self._pick_color(object_id))
            self.table.setCellWidget(row, 2, color_button)
            opacity = QDoubleSpinBox(self.table)
            opacity.setRange(0.0, 1.0)
            opacity.setSingleStep(0.05)
            opacity.setDecimals(2)
            opacity.setValue(float(record["opacity"]))
            opacity.valueChanged.connect(lambda value, object_id=record["id"]: self._set_value(object_id, "opacity", float(value)))
            self.table.setCellWidget(row, 4, opacity)
            visible = QCheckBox(self.table)
            visible.setChecked(bool(record["visible"]))
            visible.stateChanged.connect(lambda state, object_id=record["id"]: self._set_value(object_id, "visible", state == int(Qt.CheckState.Checked.value)))
            self.table.setCellWidget(row, 5, visible)
            self.table.setRowHeight(row, 25)
        self.table.resizeRowsToContents()

    def _find(self, object_id):
        return next((item for item in self._objects if item["id"] == object_id), None)

    def _set_value(self, object_id, key, value):
        record = self._find(object_id)
        if record is not None:
            record[key] = value
            self._emit()

    def _pick_color(self, object_id):
        record = self._find(object_id)
        if record is None:
            return
        from roc_mcs.gui.roi_explorer.hex_color_picker import CompactColorPicker
        picker = CompactColorPicker(record["color"], self)
        self._color_pickers.append(picker)
        picker.color_selected.connect(lambda color, oid=object_id: self._set_color(oid, color))
        picker.destroyed.connect(lambda *_args, ref=picker: self._forget_picker(ref))
        picker.show()

    def _forget_picker(self, picker):
        if picker in self._color_pickers:
            self._color_pickers.remove(picker)

    def _set_color(self, object_id, value):
        record = self._find(object_id)
        if record is None:
            return
        color = QColor(str(value))
        if not color.isValid():
            return
        record["color"] = color.name(QColor.NameFormat.HexRgb)
        self._refresh_table()
        self._emit()

    def _selected_record(self):
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return None
        row = rows[0].row()
        item = self.table.item(row, 0)
        object_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        return self._find(object_id)

    def add_plane(self):
        self._add("plane")

    def add_direction(self):
        self._add("direction")

    def show_manager(self):
        self.show()
        self.raise_()
        self.activateWindow()

    def _add(self, kind):
        dialog = _ObjectEditor(kind, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            record = dialog.values()
        except ValueError as exc:
            QMessageBox.warning(self, "Некорректные индексы", str(exc))
            return
        record.update(id=uuid.uuid4().hex,
                      color="#e6a23c" if kind == "plane" else "#46a1a0",
                      opacity=0.24, visible=True)
        self._objects.append(record)
        self._refresh_table()
        self.table.selectRow(self.table.rowCount() - 1)
        self._emit()

    def _edit_selected(self):
        record = self._selected_record()
        if record is None:
            return
        kind = record["kind"]
        dialog = _ObjectEditor(kind, record, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            updated = dialog.values()
        except ValueError as exc:
            QMessageBox.warning(self, "Некорректные индексы", str(exc))
            return
        identity = record["id"]
        record.update(updated)
        record["id"] = identity
        self._refresh_table()
        self._emit()

    def _edit_row(self, row, _column):
        self.table.selectRow(row)
        self._edit_selected()

    def _remove_selected(self):
        record = self._selected_record()
        if record is None:
            return
        self._objects = [item for item in self._objects if item["id"] != record["id"]]
        self._refresh_table()
        self._emit()

    def closeEvent(self, event):  # noqa: N802 - persistent non-modal manager
        event.ignore()
        self.hide()


__all__ = ["OrientationObjectManager"]
