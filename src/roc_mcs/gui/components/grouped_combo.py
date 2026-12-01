"""Compact, collapsible scientific layer selectors.

The combo keeps its ordinary flat QComboBox model and stable userData keys.
Only popup presentation changes: framed section captions can collapse their
items, and the native list view keeps its selection/scrolling behavior.
"""
from __future__ import annotations

from PyQt6.QtCore import QEvent, QObject, Qt, QSize
from PyQt6.QtGui import QFont, QFontMetrics, QPalette, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QAbstractItemView,
    QComboBox,
    QStyle,
    QStyleOptionViewItem,
    QStyledItemDelegate,
)


GROUP_HEADER_ROLE = int(Qt.ItemDataRole.UserRole) + 1
GROUP_ID_ROLE = int(Qt.ItemDataRole.UserRole) + 2
GROUP_NAME_ROLE = int(Qt.ItemDataRole.UserRole) + 3


class GroupedComboBoxDelegate(QStyledItemDelegate):
    """Paint framed headings and collapse their rows without replacing the model."""

    HEADER_HEIGHT = 19
    ITEM_MIN_HEIGHT = 21
    HORIZONTAL_INSET = 7

    def __init__(self, parent=None, *, collapsed_groups=()):
        super().__init__(parent)
        self._collapsed_groups = {str(name) for name in collapsed_groups}

    @staticmethod
    def _is_header(index) -> bool:
        return bool(index.data(GROUP_HEADER_ROLE))

    @staticmethod
    def _group_id(index):
        return index.data(GROUP_ID_ROLE)

    @staticmethod
    def _group_name(index) -> str:
        value = index.data(GROUP_NAME_ROLE)
        if value is None and GroupedComboBoxDelegate._is_header(index):
            value = index.data(Qt.ItemDataRole.DisplayRole)
        return str(value or "")

    def is_group_collapsed(self, group_name: str) -> bool:
        return str(group_name) in self._collapsed_groups

    def collapsed_groups(self) -> frozenset[str]:
        return frozenset(self._collapsed_groups)

    def set_group_collapsed(self, group_name: str, collapsed: bool, view=None) -> bool:
        """Collapse/expand one section and notify the popup that row heights changed."""
        name = str(group_name)
        before = name in self._collapsed_groups
        if bool(collapsed) == before:
            return False
        if collapsed:
            self._collapsed_groups.add(name)
        else:
            self._collapsed_groups.discard(name)
        model = view.model() if view is not None else None
        if model is not None:
            for row in range(model.rowCount()):
                index = model.index(row, 0)
                if not self._is_header(index) and self._group_name(index) == name:
                    self.sizeHintChanged.emit(index)
            # QListView recalculates its row positions from delegate size hints;
            # the model and QComboBox currentData remain untouched.
            if hasattr(view, "scheduleDelayedItemsLayout"):
                view.scheduleDelayedItemsLayout()
            if hasattr(view, "doItemsLayout"):
                view.doItemsLayout()
            view.viewport().update()
            view.updateGeometry()
        return True

    def toggle_group(self, group_name: str, view=None) -> bool:
        name = str(group_name)
        return self.set_group_collapsed(name, not self.is_group_collapsed(name), view)

    def sizeHint(self, option, index):  # noqa: N802 - Qt API
        size = super().sizeHint(option, index)
        if self._is_header(index):
            return QSize(max(size.width(), 120), self.HEADER_HEIGHT)
        if self._group_id(index) is not None:
            if self.is_group_collapsed(self._group_name(index)):
                # A zero-height delegate hint removes the row from the popup's
                # layout without filtering it out of the model or invalidating
                # the selected item's stable userData.
                return QSize(0, 0)
            return QSize(size.width(), max(size.height() + 2, self.ITEM_MIN_HEIGHT))
        return size

    def paint(self, painter, option, index):  # noqa: N802 - Qt API
        if self._is_header(index):
            self._paint_group_header(painter, option, index)
            return

        group_id = self._group_id(index)
        if group_id is None:
            super().paint(painter, option, index)
            return

        item_option = QStyleOptionViewItem(option)
        self.initStyleOption(item_option, index)
        item_option.rect = option.rect.adjusted(12, 0, -10, 0)
        widget = option.widget
        style = widget.style() if widget is not None else QApplication.style()
        style.drawControl(
            QStyle.ControlElement.CE_ItemViewItem,
            item_option,
            painter,
            widget,
        )

        rect = option.rect
        palette = option.palette
        border = palette.color(QPalette.ColorRole.Mid)
        painter.save()
        painter.setPen(QPen(border, 0.7))
        left = rect.left() + self.HORIZONTAL_INSET
        right = rect.right() - self.HORIZONTAL_INSET
        painter.drawLine(left, rect.top(), left, rect.bottom())
        painter.drawLine(right, rect.top(), right, rect.bottom())
        next_index = index.sibling(index.row() + 1, index.column())
        if not next_index.isValid() or self._group_id(next_index) != group_id:
            painter.drawLine(left, rect.bottom(), right, rect.bottom())
        painter.restore()

    def _paint_group_header(self, painter, option, index) -> None:
        rect = option.rect
        palette = option.palette
        base = palette.color(QPalette.ColorRole.Base)
        border = palette.color(QPalette.ColorRole.Mid)
        text = str(index.data(Qt.ItemDataRole.DisplayRole) or "")
        collapsed = self.is_group_collapsed(self._group_name(index))

        painter.save()
        painter.fillRect(rect, base)
        left = rect.left() + self.HORIZONTAL_INSET
        right = rect.right() - self.HORIZONTAL_INSET
        line_y = rect.center().y()

        font = QFont(option.font)
        font.setBold(True)
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1.0))
        painter.setFont(font)
        metrics = painter.fontMetrics()
        label_width = metrics.horizontalAdvance(text) + 12
        label_x = left + 17
        label_rect = option.rect.__class__(
            label_x, rect.top(), label_width, rect.height()
        )

        painter.setPen(QPen(border, 0.7))
        painter.drawLine(left, line_y, label_x - 4, line_y)
        painter.drawLine(label_x + label_width + 4, line_y, right, line_y)
        painter.drawLine(left, line_y, left, rect.bottom())
        painter.drawLine(right, line_y, right, rect.bottom())
        if collapsed:
            # A collapsed group has no item rows below its caption; close the
            # frame at the caption baseline instead of leaving two short rails.
            painter.drawLine(left, rect.bottom(), right, rect.bottom())
        painter.fillRect(label_rect, base)
        painter.setPen(palette.color(QPalette.ColorRole.Text))
        painter.drawText(
            label_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )

        # Small disclosure chevron: down = expanded, right = collapsed.
        cx = left + 7
        cy = line_y
        painter.setPen(QPen(palette.color(QPalette.ColorRole.Mid), 1.2))
        if collapsed:
            painter.drawLine(cx - 1, cy - 3, cx + 2, cy)
            painter.drawLine(cx + 2, cy, cx - 1, cy + 3)
        else:
            painter.drawLine(cx - 3, cy - 1, cx, cy + 2)
            painter.drawLine(cx, cy + 2, cx + 3, cy - 1)
        painter.restore()


class _GroupHeaderToggleFilter(QObject):
    """Keep the popup open when a section caption is clicked to toggle it."""

    def __init__(self, combo: QComboBox, delegate: GroupedComboBoxDelegate):
        super().__init__(combo)
        self._combo = combo
        self._delegate = delegate

    def eventFilter(self, watched, event):  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
            view = self._combo.view()
            index = view.indexAt(event.position().toPoint())
            if index.isValid() and self._delegate._is_header(index):
                name = self._delegate._group_name(index)
                self._delegate.toggle_group(name, view)
                event.accept()
                return True
        return super().eventFilter(watched, event)


def configure_grouped_combo(
    combo: QComboBox,
    *,
    popup_object_name: str | None = None,
    default_collapsed_groups=(),
) -> None:
    """Install the compact, collapsible popup while preserving combo identities."""
    view = combo.view()
    popup_font = QFont(view.font())
    point_size = float(popup_font.pointSizeF())
    if point_size > 8.0:
        popup_font.setPointSizeF(min(9.0, point_size - 0.5))
    else:
        pixel_size = int(popup_font.pixelSize())
        if pixel_size > 10:
            popup_font.setPixelSize(max(8, round(pixel_size * 0.92)))
    view.setFont(popup_font)
    if hasattr(view, "setSpacing"):
        view.setSpacing(0)
    view.setUniformItemSizes(False)
    view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
    view.setObjectName(str(popup_object_name or f"{combo.objectName()}PopupView"))
    combo.setMaxVisibleItems(14)

    delegate = combo.itemDelegate()
    if not isinstance(delegate, GroupedComboBoxDelegate):
        delegate = GroupedComboBoxDelegate(combo, collapsed_groups=default_collapsed_groups)
        combo.setItemDelegate(delegate)
    combo._grouped_combo_delegate = delegate
    combo._grouped_combo_toggle_filter = _GroupHeaderToggleFilter(combo, delegate)
    view.viewport().installEventFilter(combo._grouped_combo_toggle_filter)


def fit_grouped_combo_popup(combo: QComboBox) -> None:
    """Size only the popup to its longest entry; keep the header control compact."""
    view = combo.view()
    metrics = QFontMetrics(view.font())
    longest = max(
        (metrics.horizontalAdvance(combo.itemText(index)) for index in range(combo.count())),
        default=0,
    )
    frame = 2 * int(view.frameWidth())
    scrollbar = int(view.verticalScrollBar().sizeHint().width())
    view.setMinimumWidth(max(combo.width(), longest + 44 + frame + scrollbar))
