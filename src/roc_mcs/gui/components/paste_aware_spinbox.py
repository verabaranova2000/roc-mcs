"""QSpinBox variants with deterministic locale-independent paste handling."""
from __future__ import annotations

from decimal import Decimal

from PyQt6.QtCore import QEvent, Qt, QPoint
from PyQt6.QtWidgets import QApplication, QDoubleSpinBox, QMenu, QSpinBox, QToolTip

from .numeric_input import (
    normalize_unit, parse_pasted_decimal, parse_pasted_integer, pasted_unit, round_decimal,
)


class _PasteAwareMixin:
    """Shared clipboard handling; normal editing remains native Qt behavior."""

    def _install_paste_context_menu(self) -> None:
        self.lineEdit().installEventFilter(self)

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API
        if watched is self.lineEdit():
            if event.type() == QEvent.Type.KeyPress:
                key = event.key()
                modifiers = event.modifiers()
                is_paste = (
                    (key == Qt.Key.Key_V and bool(modifiers & Qt.KeyboardModifier.ControlModifier))
                    or (key == Qt.Key.Key_Insert and bool(modifiers & Qt.KeyboardModifier.ShiftModifier))
                )
                if is_paste:
                    self._paste_from_clipboard()
                    event.accept()
                    return True
            elif event.type() == QEvent.Type.ContextMenu:
                line_edit = self.lineEdit()
                menu = QMenu(self)
                undo = menu.addAction("Отменить")
                undo.setEnabled(line_edit.isUndoAvailable())
                undo.triggered.connect(line_edit.undo)
                redo = menu.addAction("Повторить")
                redo.setEnabled(line_edit.isRedoAvailable())
                redo.triggered.connect(line_edit.redo)
                menu.addSeparator()
                cut = menu.addAction("Вырезать")
                cut.setEnabled(bool(line_edit.selectedText()) and not line_edit.isReadOnly())
                cut.triggered.connect(line_edit.cut)
                copy = menu.addAction("Копировать")
                copy.setEnabled(bool(line_edit.selectedText()))
                copy.triggered.connect(line_edit.copy)
                paste = menu.addAction("Вставить")
                paste.setEnabled(not line_edit.isReadOnly() and bool(QApplication.clipboard().text()))
                paste.triggered.connect(self._paste_from_clipboard)
                menu.addSeparator()
                select_all = menu.addAction("Выделить всё")
                select_all.triggered.connect(line_edit.selectAll)
                menu.exec(event.globalPos())
                return True
        return super().eventFilter(watched, event)

    def _paste_from_clipboard(self) -> bool:
        text = QApplication.clipboard().text()
        try:
            selected = self._parse_clipboard_value(text)
            unit = pasted_unit(text)
            if unit is not None:
                pasted_dimension = normalize_unit(unit)
                target_suffix = str(self.suffix()).strip()
                if not target_suffix or normalize_unit(target_suffix) != pasted_dimension:
                    raise ValueError(
                        f"единица {unit!r} не совпадает с единицей поля "
                        f"{target_suffix or '(без единиц)'}"
                    )
            low = Decimal(str(self.minimum()))
            high = Decimal(str(self.maximum()))
            if selected < low or selected > high:
                raise ValueError(
                    f"Значение {selected} вне допустимого диапазона [{low}; {high}]"
                )
            selected = self._round_clipboard_value(selected)
            # setValue is the single state-changing operation. It preserves
            # QSpinBox signals, validators, suffix handling and model binding.
            self.setValue(self._to_qt_value(selected))
            self.lineEdit().selectAll()
            return True
        except (ValueError, ArithmeticError) as exc:
            QApplication.beep()
            QToolTip.showText(
                self.mapToGlobal(QPoint(0, self.height())),
                f"Вставка отклонена: {exc}",
                self,
            )
            return False

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        key = event.key()
        modifiers = event.modifiers()
        is_paste = (
            (key == Qt.Key.Key_V and bool(modifiers & Qt.KeyboardModifier.ControlModifier))
            or (key == Qt.Key.Key_Insert and bool(modifiers & Qt.KeyboardModifier.ShiftModifier))
        )
        if is_paste:
            self._paste_from_clipboard()
            event.accept()
            return
        super().keyPressEvent(event)


class PasteAwareDoubleSpinBox(_PasteAwareMixin, QDoubleSpinBox):
    """Double spin box accepting decimal comma, point, exponent and unit suffixes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._install_paste_context_menu()

    def _parse_clipboard_value(self, text: str) -> Decimal:
        return parse_pasted_decimal(text)

    def _round_clipboard_value(self, value: Decimal) -> Decimal:
        return round_decimal(value, self.decimals())

    @staticmethod
    def _to_qt_value(value: Decimal) -> float:
        return float(value)


class PasteAwareIntSpinBox(_PasteAwareMixin, QSpinBox):
    """Integer spin box that refuses non-integral clipboard values."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._install_paste_context_menu()

    def _parse_clipboard_value(self, text: str) -> Decimal:
        return Decimal(parse_pasted_integer(text))

    @staticmethod
    def _round_clipboard_value(value: Decimal) -> Decimal:
        return value

    @staticmethod
    def _to_qt_value(value: Decimal) -> int:
        return int(value)
