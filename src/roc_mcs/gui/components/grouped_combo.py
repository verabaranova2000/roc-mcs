"""Compact, clearly separated group headings for scientific layer selectors.

The combo keeps its ordinary flat value in the line edit.  Only popup rows are
custom-painted: group headings become thin framed section labels, while normal
items retain Qt's native selection, palette, and keyboard behavior.
"""
from __future__ import annotations

from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QFont, QFontMetrics, QPalette, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QStyle,
    QStyleOptionViewItem,
    QStyledItemDelegate,
)


GROUP_HEADER_ROLE = int(Qt.ItemDataRole.UserRole) + 1
GROUP_ID_ROLE = int(Qt.ItemDataRole.UserRole) + 2


class GroupedComboBoxDelegate(QStyledItemDelegate):
    """Paint non-selectable group headings and a light frame around each group."""

    HEADER_HEIGHT = 19
    ITEM_MIN_HEIGHT = 21
    HORIZONTAL_INSET = 7

    @staticmethod
    def _is_header(index) -> bool:
        return bool(index.data(GROUP_HEADER_ROLE))

    @staticmethod
    def _group_id(index):
        return index.data(GROUP_ID_ROLE)

    def sizeHint(self, option, index):  # noqa: N802 - Qt API
        size = super().sizeHint(option, index)
        if self._is_header(index):
            return QSize(max(size.width(), 120), self.HEADER_HEIGHT)
        if self._group_id(index) is not None:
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

        # Frame sides are painted independently of the text/selection.  This
        # keeps the group visually coherent without replacing Qt's item view.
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
        label_x = left + 9
        label_rect = option.rect.__class__(
            label_x, rect.top(), label_width, rect.height()
        )

        painter.setPen(QPen(border, 0.7))
        painter.drawLine(left, line_y, label_x - 4, line_y)
        painter.drawLine(label_x + label_width + 4, line_y, right, line_y)
        painter.drawLine(left, line_y, left, rect.bottom())
        painter.drawLine(right, line_y, right, rect.bottom())
        # The background patch interrupts the fine frame line under the title,
        # like a compact group-box caption.
        painter.fillRect(label_rect, base)
        painter.setPen(palette.color(QPalette.ColorRole.Text))
        painter.drawText(
            label_rect,
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            text,
        )
        painter.restore()


def configure_grouped_combo(combo: QComboBox) -> None:
    """Install a compact popup delegate without changing layer identities."""
    view = combo.view()
    # Keep the popup denser than the surrounding controls while respecting
    # unusually small system fonts. The selected-value field keeps its own
    # existing font and stylesheet; only the expanded list is compacted.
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
    if not isinstance(combo.itemDelegate(), GroupedComboBoxDelegate):
        combo.setItemDelegate(GroupedComboBoxDelegate(combo))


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
    # The 44 px allowance covers item insets, section frame rails and style
    # spacing.  Setting the view's minimum width does not widen the header combo.
    view.setMinimumWidth(max(combo.width(), longest + 44 + frame + scrollbar))
