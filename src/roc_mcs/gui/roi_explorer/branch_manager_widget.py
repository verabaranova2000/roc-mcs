"""Compact, multi-select manager for connected diffraction branches."""
from __future__ import annotations

from typing import Any, Iterable

from PyQt6.QtCore import (
    QAbstractListModel,
    QItemSelectionModel,
    QModelIndex,
    QPoint,
    QSize,
    QSortFilterProxyModel,
    Qt,
    pyqtSignal,
)
from PyQt6.QtGui import QColor, QBrush, QFont, QMouseEvent, QPainter, QPen, QPalette
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListView,
    QMenu,
    QSizePolicy,
    QStyledItemDelegate,
    QStyle,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from roc_mcs.gui.roi_explorer.hex_color_picker import CompactColorPicker
from roc_mcs.gui.roi_explorer.theme import (
    apply_popup_theme,
    apply_widget_palette,
    resolve_theme,
    theme_colors,
)


class _BranchListModel(QAbstractListModel):
    BranchIdRole = int(Qt.ItemDataRole.UserRole) + 1
    ColorRole = int(Qt.ItemDataRole.UserRole) + 2
    SummaryRole = int(Qt.ItemDataRole.UserRole) + 3
    SortOrderRole = int(Qt.ItemDataRole.UserRole) + 4
    SectionRole = int(Qt.ItemDataRole.UserRole) + 5

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows: list[dict[str, Any]] = []
        self._row_by_branch_id: dict[int, int] = {}
        self._accepted_branch_ids: tuple[int, ...] = ()
        self._excluded_branch_ids: tuple[int, ...] = ()
        self._excluded_branch_id_set: set[int] = set()
        self._sort_order_by_branch_id: dict[int, int] = {}
        self._section_row: int | None = None
        self._section_sort_order = 0

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._rows)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return None
        row = self._rows[index.row()]
        if row.get("_row_type") == "excluded_section":
            if role == self.SectionRole:
                return True
            if role == self.SortOrderRole:
                return int(self._section_sort_order)
            if role == Qt.ItemDataRole.ToolTipRole:
                action = "Скрыть" if self.parent()._show_excluded_branches else "Показать"
                return (
                    f"{action} {len(self._excluded_branch_ids):,} ветвей, "
                    "исключённых фильтром размера."
                )
            if role == self.BranchIdRole:
                return None
            return None
        if role == Qt.ItemDataRole.DisplayRole:
            return f"Ветвь {row['branch_id']}"
        if role == Qt.ItemDataRole.ToolTipRole:
            included = "включена в анализ" if row["analysis_included"] else "исключена порогом размера"
            theta = "θ: нет конечных значений"
            if row["median_theta"] is not None:
                theta = (
                    f"θ: median {row['median_theta']:.6g}; "
                    f"range {row['theta_min']:.6g}…{row['theta_max']:.6g}"
                )
            color_note = (
                "Индивидуальный цвет скрыт: включите «Цвета» в менеджере."
                if not row["analysis_included"] else ""
            )
            return (
                f"Ветвь {row['branch_id']}\n"
                f"Событий: {row['event_count']:,}\n"
                f"Занятых пикселей: {row['occupied_pixels']:,}\n"
                f"{theta}\nСтатус: {included}\n"
                f"{color_note}\n\n"
                "Ctrl+click — добавить/убрать ветвь из выделения; "
                "Shift+click — диапазон; правый клик — действия."
            )
        if role == self.BranchIdRole:
            return int(row["branch_id"])
        if role == self.ColorRole:
            return str(row["color"])
        if role == self.SummaryRole:
            return dict(row)
        if role == self.SortOrderRole:
            return int(self._sort_order_by_branch_id.get(int(row["branch_id"]), index.row()))
        if role == self.SectionRole:
            return False
        return None

    def flags(self, index):
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        row = self._rows[index.row()]
        if row.get("_row_type") == "excluded_section":
            # The disclosure row is keyboard-navigable but never resolves to a
            # branch ID; selection extraction deliberately ignores it.
            return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable

    @staticmethod
    def _size_sort_key(row: dict[str, Any]) -> tuple[int, int]:
        try:
            count = max(0, int(row.get("event_count", 0)))
        except (TypeError, ValueError, OverflowError):
            count = 0
        return (-count, int(row["branch_id"]))

    def set_rows(self, rows: Iterable[dict[str, Any]]) -> None:
        """Install the catalogue in accepted/excluded size order.

        The section marker is a presentation-only row. It has no branch ID,
        no selection identity and never enters scientific/display sidecars.
        """
        normalized: list[dict[str, Any]] = []
        seen: set[int] = set()
        for raw in rows:
            row = dict(raw)
            try:
                branch_id = int(row["branch_id"])
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if branch_id < 0 or branch_id in seen:
                continue
            seen.add(branch_id)
            row["branch_id"] = branch_id
            row["analysis_included"] = bool(row.get("analysis_included", True))
            try:
                row["event_count"] = max(0, int(row.get("event_count", 0)))
            except (TypeError, ValueError, OverflowError):
                row["event_count"] = 0
            row.setdefault("occupied_pixels", 0)
            row.setdefault("median_theta", None)
            row.setdefault("theta_min", None)
            row.setdefault("theta_max", None)
            normalized.append(row)

        accepted = sorted(
            (row for row in normalized if row["analysis_included"]),
            key=self._size_sort_key,
        )
        excluded = sorted(
            (row for row in normalized if not row["analysis_included"]),
            key=self._size_sort_key,
        )

        self.beginResetModel()
        self._accepted_branch_ids = tuple(int(row["branch_id"]) for row in accepted)
        self._excluded_branch_ids = tuple(int(row["branch_id"]) for row in excluded)
        self._excluded_branch_id_set = set(self._excluded_branch_ids)
        self._rows = list(accepted)
        self._section_row = None
        if excluded:
            self._section_row = len(self._rows)
            self._rows.append({
                "_row_type": "excluded_section",
                "excluded_count": len(excluded),
            })
        self._rows.extend(excluded)
        self._row_by_branch_id = {
            int(row["branch_id"]): row_index
            for row_index, row in enumerate(self._rows)
            if row.get("_row_type") != "excluded_section"
        }
        self._rebuild_sort_order()
        self.endResetModel()

    def _rebuild_sort_order(self) -> None:
        """Keep the display order identical to the size-ranked catalogue."""
        order: dict[int, int] = {}
        self._section_sort_order = len(self._rows)
        for rank, row in enumerate(self._rows):
            if row.get("_row_type") == "excluded_section":
                self._section_sort_order = rank
                continue
            order[int(row["branch_id"])] = rank
        self._sort_order_by_branch_id = order

    @property
    def accepted_count(self) -> int:
        return len(self._accepted_branch_ids)

    @property
    def excluded_count(self) -> int:
        return len(self._excluded_branch_ids)

    def is_excluded(self, branch_id: int) -> bool:
        return int(branch_id) in self._excluded_branch_id_set

    def index_for_branch_id(self, branch_id: int) -> QModelIndex:
        row = self._row_by_branch_id.get(int(branch_id))
        return self.index(row, 0) if row is not None else QModelIndex()

    def update_color(self, branch_id: int, color: str) -> None:
        row_index = self._row_by_branch_id.get(int(branch_id))
        if row_index is None:
            return
        row = self._rows[row_index]
        row["color"] = str(color)
        model_index = self.index(row_index, 0)
        self.dataChanged.emit(
            model_index, model_index,
            [self.ColorRole, Qt.ItemDataRole.ToolTipRole],
        )


class _BranchSortFilterProxyModel(QSortFilterProxyModel):
    """Hide size-excluded rows until the user opens their compact section."""

    def __init__(self, owner: "BranchManagerWidget"):
        super().__init__(owner)
        self.owner = owner

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        source = self.sourceModel()
        index = source.index(source_row, 0, source_parent)
        if index.data(_BranchListModel.SectionRole):
            return True
        summary = index.data(_BranchListModel.SummaryRole)
        if not summary:
            return False
        if bool(summary.get("analysis_included", True)):
            return True
        return bool(
            self.owner._show_excluded_branches
            or int(summary.get("branch_id", -1)) in self.owner._selected_ids
        )


class _BranchItemDelegate(QStyledItemDelegate):
    def __init__(self, owner: "BranchManagerWidget"):
        super().__init__(owner)
        self.owner = owner

    def sizeHint(self, option, index):
        width = 22 if not self.owner.is_expanded else 240
        height = (
            self.owner._excluded_section_row_height()
            if index.data(_BranchListModel.SectionRole)
            else self.owner._branch_row_height()
        )
        return QSize(width, height)

    def paint(self, painter: QPainter, option, index):
        if index.data(_BranchListModel.SectionRole):
            self._paint_excluded_section(painter, option)
            return
        row = index.data(_BranchListModel.SummaryRole) or {}
        if not row:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = option.rect
        palette = option.palette
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected:
            painter.fillRect(rect, palette.brush(QPalette.ColorRole.Highlight))
        elif hovered and self.owner.is_expanded:
            painter.fillRect(rect, palette.brush(QPalette.ColorRole.AlternateBase))
        elif self.owner.is_expanded and index.row() % 2:
            painter.fillRect(rect, palette.brush(QPalette.ColorRole.Base))

        color = self.owner._branch_display_color(row)
        center = rect.left() + 12
        radius = max(4.0, self.owner._global_icon_size() * 0.5 - 1.5)
        included = bool(row.get("analysis_included", True))
        pen_color = palette.color(QPalette.ColorRole.Highlight) if selected else color.darker(125)
        pen = QPen(pen_color, 2.0 if selected else 1.15)
        if not included:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(QBrush(color if included else color.lighter(145)))
        # The ROI rail adds a two-pixel inner top inset around each square;
        # the list row includes that same two-pixel pitch. Shift the circle's
        # center by one pixel to align its centreline with the ROI swatches.
        painter.drawEllipse(
            QPoint(round(center), round(rect.center().y() - 1.0)),
            round(radius), round(radius),
        )

        if self.owner.is_expanded:
            text_color = (
                palette.color(QPalette.ColorRole.HighlightedText)
                if selected else palette.color(QPalette.ColorRole.Text)
            )
            painter.setPen(text_color)
            font = self.owner._derived_point_font(option.font, decrement=1.0, minimum=8.0)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            branch_text = f"Ветвь {int(row['branch_id'])}"
            painter.drawText(
                rect.adjusted(29, 0, -88, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                branch_text,
            )
            detail_color = QColor(text_color)
            detail_color.setAlpha(190)
            painter.setPen(detail_color)
            detail_font = self.owner._derived_point_font(option.font, decrement=2.0, minimum=7.0)
            painter.setFont(detail_font)
            theta = row.get("median_theta")
            detail = (
                f"{int(row['event_count']):,} событий"
                + (f" · θ̄={float(theta):.4g}" if theta is not None else "")
                + (" · исключена" if not included else "")
            )
            painter.drawText(
                rect.adjusted(112, 0, -8, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                detail,
            )
        painter.restore()

    def _paint_excluded_section(self, painter: QPainter, option) -> None:
        """Draw the excluded-group toggle as a quiet break in the circle rail."""
        owner = self.owner
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = option.rect
        palette = option.palette
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if hovered:
            painter.fillRect(rect, palette.brush(QPalette.ColorRole.AlternateBase))

        line_color = palette.color(QPalette.ColorRole.Mid)
        line_color.setAlpha(185 if hovered or selected else 125)
        label_color = (
            palette.color(QPalette.ColorRole.Highlight)
            if selected else palette.color(QPalette.ColorRole.PlaceholderText)
        )
        y = rect.center().y()
        if owner.is_expanded:
            count = owner.model.excluded_count
            label = (
                f"ИСКЛЮЧЕНО · {count:,}"
                if owner._show_excluded_branches else f"··· {count:,}"
            )
            font = owner._derived_point_font(option.font, decrement=1.8, minimum=7.0)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            label_width = metrics.horizontalAdvance(label) + 10
            center_x = rect.center().x()
            left_end = center_x - label_width // 2 - 4
            right_start = center_x + label_width // 2 + 4
            painter.setPen(QPen(line_color, 1.0))
            if left_end > rect.left() + 4:
                painter.drawLine(rect.left() + 4, y, left_end, y)
            if right_start < rect.right() - 4:
                painter.drawLine(right_start, y, rect.right() - 4, y)
            painter.setPen(label_color)
            painter.drawText(
                rect.adjusted(2, 0, -2, 0),
                Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
        else:
            label = "−" if owner._show_excluded_branches else "···"
            font = owner._derived_point_font(option.font, decrement=1.6, minimum=7.0)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            label_width = max(8, painter.fontMetrics().horizontalAdvance(label) + 4)
            center_x = rect.center().x()
            left_end = center_x - label_width // 2 - 2
            right_start = center_x + label_width // 2 + 2
            painter.setPen(QPen(line_color, 1.0))
            if left_end > rect.left() + 2:
                painter.drawLine(rect.left() + 2, y, left_end, y)
            if right_start < rect.right() - 2:
                painter.drawLine(right_start, y, rect.right() - 2, y)
            painter.setPen(label_color)
            painter.drawText(
                rect.adjusted(0, 0, 0, 0),
                Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
        painter.restore()


class _BranchListView(QListView):
    """List view with an accessible, in-flow excluded-group disclosure row."""

    section_activated = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pressed_section_row: int | None = None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        position = event.position().toPoint()
        index = self.indexAt(position)
        if event.button() == Qt.MouseButton.LeftButton and index.isValid() and index.data(_BranchListModel.SectionRole):
            self._pressed_section_row = index.row()
            event.accept()
            return
        self._pressed_section_row = None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        pressed_row = self._pressed_section_row
        self._pressed_section_row = None
        if event.button() == Qt.MouseButton.LeftButton and pressed_row is not None:
            index = self.indexAt(event.position().toPoint())
            if index.isValid() and index.row() == pressed_row and index.data(_BranchListModel.SectionRole):
                self.section_activated.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        index = self.indexAt(event.position().toPoint())
        if index.isValid() and index.data(_BranchListModel.SectionRole):
            self._pressed_section_row = None
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        index = self.indexAt(event.position().toPoint())
        if index.isValid() and index.data(_BranchListModel.SectionRole):
            self.viewport().setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.viewport().unsetCursor()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self.viewport().unsetCursor()
        super().leaveEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            index = self.currentIndex()
            if index.isValid() and index.data(_BranchListModel.SectionRole):
                self.section_activated.emit()
                event.accept()
                return
        super().keyPressEvent(event)


class BranchManagerWidget(QWidget):
    """A narrow coloured-circle rail that expands into a branch object manager.

    Selection is transient. User colour overrides are stored by the owner in a
    per-analysis display sidecar, never in the scientific branch artifact.
    """

    selection_changed = pyqtSignal(object)       # tuple[int, ...]
    color_changed = pyqtSignal(int, str)
    footprints_toggled = pyqtSignal(bool)
    focus_3d_toggled = pyqtSignal(bool)
    parameter_map_requested = pyqtSignal(int, str)
    expanded_changed = pyqtSignal(bool)
    excluded_branches_visibility_changed = pyqtSignal(bool)

    COMPACT_WIDTH = 24
    EXPANDED_WIDTH = 270

    def __init__(self, parent=None):
        super().__init__(parent)
        inherited_font = QFont(QApplication.font())
        inherited_points = float(inherited_font.pointSizeF())
        if not (inherited_points > 0.0):
            inherited_font.setPointSizeF(9.0)
        self.setFont(inherited_font)
        self.setObjectName("branchManager")
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setFixedWidth(self.COMPACT_WIDTH)
        self._expanded = False
        self._selected_ids: tuple[int, ...] = ()
        self._show_excluded_branches = False
        self._excluded_colors_enabled = False
        self._parameter_fields: list[dict[str, str]] = []
        self._footprints_enabled = False
        self._focus_3d_enabled = False
        self._active_color_picker = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        # Header 20px + 3px gap aligns the first circle with the ROI rail's
        # 20px header + 1px layout gap + 2px body inset.
        root.setSpacing(3)

        header = QWidget(self)
        header.setObjectName("branchManagerHeader")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(1, 0, 1, 0)
        header_layout.setSpacing(4)
        self.expand_button = QToolButton(header)
        self.expand_button.setObjectName("branchManagerExpand")
        self.expand_button.setFixedSize(20, 20)
        self.expand_button.setAutoRaise(True)
        self.expand_button.setText("›")
        self.expand_button.setToolTip("Развернуть менеджер ветвей")
        self.expand_button.clicked.connect(self._toggle_expanded)
        header_layout.addWidget(self.expand_button)
        self.title_label = QLabel("ВЕТВИ", header)
        self.title_label.setObjectName("branchManagerTitle")
        self.title_label.setStyleSheet("font-weight: 700; font-size: 9px; letter-spacing: 0.6px;")
        header_layout.addWidget(self.title_label)
        self.count_label = QLabel("0", header)
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.count_label.setObjectName("branchManagerCount")
        header_layout.addWidget(self.count_label, 1)
        root.addWidget(header)

        self.view = _BranchListView(self)
        self.view.setObjectName("branchManagerList")
        self.view.setFrameShape(QFrame.Shape.NoFrame)
        # Branch rows and the in-flow disclosure divider intentionally have
        # different heights; uniformItemSizes would clip/expand one of them.
        self.view.setUniformItemSizes(False)
        self.view.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.view.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.view.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.view.setAlternatingRowColors(False)
        self.view.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.model = _BranchListModel(self)
        self._sort_model = _BranchSortFilterProxyModel(self)
        self._sort_model.setSourceModel(self.model)
        self._sort_model.setSortRole(_BranchListModel.SortOrderRole)
        # Sort only after explicit selection/catalogue changes, not for every
        # unrelated source-role update such as changing a branch colour.
        self._sort_model.setDynamicSortFilter(False)
        self._sort_model.sort(0, Qt.SortOrder.AscendingOrder)
        self.view.setModel(self._sort_model)
        self.view.setItemDelegate(_BranchItemDelegate(self))
        self.view.selectionModel().selectionChanged.connect(self._on_selection_changed)
        self.view.section_activated.connect(self._toggle_excluded_group)
        self.view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._show_context_menu)
        root.addWidget(self.view, 1)

        # Excluded-category colour mode is an optional presentation control.
        # The disclosure itself is the in-flow section row inside the list,
        # immediately after the last accepted branch.
        self.excluded_colors_button = QToolButton(self)
        self.excluded_colors_button.setObjectName("branchExcludedColors")
        self.excluded_colors_button.setText("Цвета")
        self.excluded_colors_button.setCheckable(True)
        self.excluded_colors_button.setAutoRaise(True)
        self.excluded_colors_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.excluded_colors_button.setFixedHeight(18)
        self.excluded_colors_button.setToolTip(
            "Показывать индивидуальные цвета исключённых ветвей вместо нейтрально-серого"
        )
        self.excluded_colors_button.setAccessibleName(
            "Индивидуальные цвета исключённых ветвей"
        )
        self.excluded_colors_button.toggled.connect(self._set_excluded_colors_enabled)
        self.excluded_colors_button.hide()

        self.actions_widget = QWidget(self)
        self.actions_widget.setObjectName("branchManagerActions")
        actions = QVBoxLayout(self.actions_widget)
        actions.setContentsMargins(3, 4, 3, 3)
        actions.setSpacing(4)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.setSpacing(4)
        self.footprints_button = QToolButton(self.actions_widget)
        self.footprints_button.setObjectName("branchFootprintsButton")
        self.footprints_button.setText("2D footprints")
        self.footprints_button.setCheckable(True)
        self.footprints_button.setToolTip(
            "Наложить XY-проекции выбранных ветвей: бинарную занятость "
            "пикселей детектора, а не карту интенсивности. Сглаживание "
            "применяется только для отображения; цвета соответствуют кружкам менеджера."
        )
        self.footprints_button.toggled.connect(self._set_footprints)
        # Footprint visibility is owned by the shared 2D Mask selector. Keep
        # this legacy button object hidden for API compatibility only.
        self.footprints_button.hide()
        self.focus_3d_button = QToolButton(self.actions_widget)
        self.focus_3d_button.setObjectName("branchFocus3DButton")
        self.focus_3d_button.setText("3D")
        self.focus_3d_button.setCheckable(True)
        self.focus_3d_button.setToolTip(
            "Сфокусировать 3D на центрах событий и рёбрах выбранных ветвей. "
            "Маркеры и рёбра остальных ветвей скрываются; интенсивностный "
            "объём остаётся контекстным фоном и не сегментируется по branch_id."
        )
        self.focus_3d_button.toggled.connect(self._set_focus_3d)
        buttons.addWidget(self.focus_3d_button)
        buttons.addWidget(self.excluded_colors_button)
        actions.addLayout(buttons)

        self.parameter_button = QToolButton(self.actions_widget)
        self.parameter_button.setObjectName("branchParameterButton")
        self.parameter_button.setText("Карта параметра  ▾")
        self.parameter_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.parameter_menu = QMenu(self.parameter_button)
        self.parameter_button.setMenu(self.parameter_menu)
        # Branch parameter maps are selected from the shared 2D Map selector.
        # The old menu remains available to legacy integrations, not to users.
        self.parameter_button.hide()

        self.clear_button = QToolButton(self.actions_widget)
        self.clear_button.setObjectName("branchClearSelectionButton")
        self.clear_button.setText("Снять выделение")
        self.clear_button.setToolTip("Снять выделение всех ветвей")
        self.clear_button.clicked.connect(self.clear_selection)
        actions.addWidget(self.clear_button)
        root.addWidget(self.actions_widget)
        self.actions_widget.hide()
        self._sync_parameter_menu()
        self._sync_enabled_actions()
        self._sync_excluded_controls()
        self.apply_theme()

    @staticmethod
    def _global_icon_size() -> int:
        app = QApplication.instance()
        try:
            return min(20, max(12, int(app.property("rocMcsIconSize") if app is not None else 16)))
        except (TypeError, ValueError, OverflowError):
            return 16

    def _branch_row_height(self) -> int:
        # ROI swatches use an icon-sized square plus a two-pixel row gap.
        return self._global_icon_size() + 2

    def _excluded_section_row_height(self) -> int:
        return 12 if not self._expanded else 18

    def _branch_display_color(self, row: dict[str, Any]) -> QColor:
        if not bool(row.get("analysis_included", True)) and not self._excluded_colors_enabled:
            return QColor("#858B95")
        color = QColor(str(row.get("color", "#4C9FD6")))
        return color if color.isValid() else QColor("#4C9FD6")

    def _sync_excluded_controls(self) -> None:
        count = self.model.excluded_count
        if count <= 0:
            self._show_excluded_branches = False
            self._excluded_colors_enabled = False
        self.excluded_colors_button.setVisible(
            bool(count > 0 and self._expanded and self._show_excluded_branches)
        )
        self.excluded_colors_button.blockSignals(True)
        self.excluded_colors_button.setChecked(self._excluded_colors_enabled)
        self.excluded_colors_button.blockSignals(False)
        if count > 0:
            action = "Скрыть" if self._show_excluded_branches else "Показать"
            self.view.setToolTip(
                f"{action} {count:,} ветвей, исключённых фильтром размера"
            )

    def _toggle_excluded_group(self) -> None:
        self.set_excluded_branches_expanded(not self._show_excluded_branches, reveal=True)

    def set_excluded_branches_expanded(
        self, expanded: bool, *, reveal: bool = False, emit: bool = True,
    ) -> None:
        expanded = bool(expanded and self.model.excluded_count > 0)
        if expanded == self._show_excluded_branches:
            return
        self._show_excluded_branches = expanded
        self._sort_model.invalidateFilter()
        self._sync_excluded_controls()
        self.view.viewport().update()
        if emit:
            self.excluded_branches_visibility_changed.emit(expanded)
        if expanded and reveal:
            first_unselected = next(
                (value for value in self.model._excluded_branch_ids if value not in self._selected_ids),
                None,
            )
            target = first_unselected
            if target is None and self.model._excluded_branch_ids:
                target = self.model._excluded_branch_ids[0]
            if target is not None:
                self._reveal_branch(int(target))

    def set_excluded_colors_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled and self._expanded and self._show_excluded_branches)
        self._set_excluded_colors_enabled(enabled)

    def _set_excluded_colors_enabled(self, enabled: bool) -> None:
        self._excluded_colors_enabled = bool(
            enabled and self._expanded and self._show_excluded_branches
        )
        if self.excluded_colors_button.isChecked() != self._excluded_colors_enabled:
            self.excluded_colors_button.blockSignals(True)
            self.excluded_colors_button.setChecked(self._excluded_colors_enabled)
            self.excluded_colors_button.blockSignals(False)
        self.view.viewport().update()

    @staticmethod
    def _derived_point_font(source: QFont, *, decrement: float, minimum: float) -> QFont:
        font = QFont(source)
        point_size = float(font.pointSizeF())
        if not (point_size > 0.0):
            app = QApplication.instance()
            fallback = float(QFont(app.font()).pointSizeF()) if app is not None else 9.0
            point_size = fallback if fallback > 0.0 else 9.0
        font.setPointSizeF(max(float(minimum), point_size - float(decrement)))
        return font

    def apply_global_icon_size(self) -> None:
        """Keep branch circles in lockstep with the shared ROI swatch size."""
        self.view.doItemsLayout()
        self.view.viewport().update()

    @property
    def is_expanded(self) -> bool:
        return bool(self._expanded)

    @property
    def selected_branch_ids(self) -> tuple[int, ...]:
        return self._selected_ids

    @property
    def excluded_branches_expanded(self) -> bool:
        """Whether the size-excluded catalogue group is currently visible."""
        return bool(self._show_excluded_branches)

    @property
    def footprints_enabled(self) -> bool:
        return bool(self._footprints_enabled)

    @property
    def focus_3d_enabled(self) -> bool:
        return bool(self._focus_3d_enabled)

    def apply_theme(self, theme: str | None = None) -> None:
        active = apply_widget_palette(self, theme)
        colors = theme_colors(active)
        self.setStyleSheet(
            "QWidget#branchManager {"
            f"background:{colors['window']}; border-right:1px solid {colors['border']};"
            "}"
            "QWidget#branchManagerHeader {"
            f"background:{colors['alternate']}; border-bottom:1px solid {colors['border']};"
            "}"
            f"QLabel#branchManagerTitle, QLabel#branchManagerCount {{ color:{colors['text']}; }}"
            "QListView#branchManagerList {"
            f"background:{colors['window']}; border:0; color:{colors['text']};"
            "outline:0; padding:0;"
            "}"
            "QToolButton {"
            f"color:{colors['text']}; background:{colors['button']};"
            f"border:1px solid {colors['border']}; border-radius:3px;"
            "padding:3px 5px; font-size:9px;"
            "}"
            "QToolButton:hover {"
            f"background:{colors['hover']}; border-color:{colors['highlight']};"
            "}"
            "QToolButton:checked {"
            f"background:{colors['highlight']}; border-color:{colors['highlight']};"
            "}"
            "QToolButton#branchExcludedColors {"
            f"color:{colors['muted']}; background:transparent; border:0; font-size:8px;"
            "padding:0 3px; border-radius:2px; }"
            "QToolButton#branchExcludedColors:hover {"
            f"color:{colors['text']}; background:{colors['hover']};"
            "}"
            "QToolButton#branchExcludedColors:checked {"
            f"color:{colors['highlight_text']}; background:{colors['highlight']};"
            "}"
        )
        self.expand_button.setStyleSheet(
            "QToolButton { background:transparent; border:0; padding:0; font-size:16px; }"
            f"QToolButton:hover {{ background:{colors['hover']}; border-radius:3px; }}"
        )
        if self._active_color_picker is not None:
            self._active_color_picker.apply_theme(active)
        self.view.viewport().update()

    def set_branches(
        self,
        summaries: Iterable[dict[str, Any]],
        colors: dict[int, str] | None = None,
        parameter_fields: Iterable[dict[str, str]] = (),
        *,
        preserve_excluded_visibility: bool = False,
    ) -> None:
        palette = colors or {}
        rows = []
        for summary in summaries:
            row = dict(summary)
            branch_id = int(row["branch_id"])
            row["color"] = str(palette.get(branch_id, "#4C9FD6"))
            rows.append(row)

        was_excluded_expanded = self._show_excluded_branches
        was_individual_colors = self._excluded_colors_enabled
        selection_model = self.view.selectionModel()
        view_blocker = self.view.blockSignals(True)
        selection_blocker = selection_model.blockSignals(True)
        try:
            selection_model.clearSelection()
            self.view.setCurrentIndex(QModelIndex())
            self.model.set_rows(rows)
            self._selected_ids = ()
            keep_excluded_view = bool(
                preserve_excluded_visibility and was_excluded_expanded
                and self.model.excluded_count > 0
            )
            self._show_excluded_branches = keep_excluded_view
            self._excluded_colors_enabled = bool(
                keep_excluded_view and was_individual_colors
            )
            self._sort_model.invalidateFilter()
            self._sort_model.sort(0, Qt.SortOrder.AscendingOrder)
        finally:
            selection_model.blockSignals(selection_blocker)
            self.view.blockSignals(view_blocker)
        self._parameter_fields = [dict(item) for item in parameter_fields]
        has_fit_values = any(
            str(item.get("key", "")) in {"FWHM", "S", "sigma", "gamma", "H", "eta", "Delta",
                                         "lam", "beta_Gl", "beta_Cl", "beta_Gr", "beta_Cr"}
            for item in self._parameter_fields
        )
        self._parameter_help = (
            "Доступны RCI-показатели и параметры подгонки каждого события."
            if has_fit_values else
            "Сейчас ветви построены по обнаруженным пикам. Для карт FWHM, S и параметров модели "
            "создайте этап «Определение ветвей» непосредственно от принятого результата «Fit»."
        )
        # Replacing the catalogue is a new branch context. Excluded visibility
        # and presentation-only color mode must not leak into the next result.
        self._footprints_enabled = False
        self._focus_3d_enabled = False
        for button in (self.footprints_button, self.focus_3d_button):
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
        self.count_label.setText(str(self.model.accepted_count))
        self.count_label.setToolTip(
            f"Включено в анализ: {self.model.accepted_count:,}; "
            f"исключено порогом размера: {self.model.excluded_count:,}"
        )
        self.expand_button.setToolTip(
            f"Развернуть менеджер ветвей · принято {self.model.accepted_count:,} · "
            f"исключено {self.model.excluded_count:,}"
        )
        self._sync_parameter_menu()
        self._sync_enabled_actions()
        self._sync_excluded_controls()
        self.view.viewport().update()
        if was_excluded_expanded and not self._show_excluded_branches:
            self.excluded_branches_visibility_changed.emit(False)

    def set_parameter_fields(self, parameter_fields: Iterable[dict[str, str]]) -> None:
        """Update the menu for the current single-branch selection.

        The menu is intentionally branch-specific: a parameter from a
        different model may exist elsewhere in the catalogue but is not a
        meaningful map choice for this branch.
        """
        self._parameter_fields = [dict(item) for item in parameter_fields]
        self._sync_parameter_menu()
        self._sync_enabled_actions()

    def is_branch_color_available(self, branch_id: int, color: str) -> bool:
        """Return whether a valid color is unused by every other branch."""
        parsed = QColor(str(color))
        if not parsed.isValid():
            return False
        candidate = parsed.name(QColor.NameFormat.HexRgb).upper()
        return all(
            row.get("_row_type") == "excluded_section"
            or int(row["branch_id"]) == int(branch_id)
            or QColor(str(row.get("color", ""))).name(QColor.NameFormat.HexRgb).upper() != candidate
            for row in self.model._rows
        )

    def set_branch_color(self, branch_id: int, color: str) -> bool:
        if not self.is_branch_color_available(branch_id, color):
            return False
        parsed = QColor(str(color))
        self.model.update_color(
            int(branch_id), parsed.name(QColor.NameFormat.HexRgb).upper()
        )
        return True

    def branch_colors(self) -> dict[int, str]:
        return {
            int(row["branch_id"]): str(row["color"])
            for row in self.model._rows
            if row.get("_row_type") != "excluded_section"
        }

    def _view_index_for_branch_id(self, branch_id: int) -> QModelIndex:
        source_index = self.model.index_for_branch_id(int(branch_id))
        if not source_index.isValid():
            return QModelIndex()
        return self._sort_model.mapFromSource(source_index)

    def _reveal_branch(self, branch_id: int) -> None:
        """Reveal a branch after the proxy has applied its new row order."""
        index = self._view_index_for_branch_id(branch_id)
        if index.isValid():
            self.view.scrollTo(index, QAbstractItemView.ScrollHint.EnsureVisible)
            self.view.viewport().update()

    def select_branch(self, branch_id: int) -> bool:
        """Replace the selection with one branch and reveal its fixed row.

        The model's ID index avoids scanning large branch catalogs on a double
        click. Selection never changes the size-ranked display order.
        """
        try:
            branch_id = int(branch_id)
        except (TypeError, ValueError, OverflowError):
            return False
        if self.model.is_excluded(branch_id) and not self._show_excluded_branches:
            self.set_excluded_branches_expanded(True, reveal=False)
        index = self._view_index_for_branch_id(branch_id)
        if not index.isValid():
            return False
        selection_model = self.view.selectionModel()
        selection_model.setCurrentIndex(
            index,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )
        # The row remains at its size-ranked catalogue position.
        self._reveal_branch(branch_id)
        return True

    def toggle_branch_selection(self, branch_id: int) -> bool:
        """Toggle one branch while keeping every row in catalogue order.

        This is the Ctrl+double-click action from the 3D view. Adding a branch
        reveals its existing row; removing it does not move or scroll the list.
        """
        try:
            branch_id = int(branch_id)
        except (TypeError, ValueError, OverflowError):
            return False
        if self.model.is_excluded(branch_id) and not self._show_excluded_branches:
            self.set_excluded_branches_expanded(True, reveal=False)
        index = self._view_index_for_branch_id(branch_id)
        if not index.isValid():
            return False

        was_selected = branch_id in self._selected_ids
        self.view.selectionModel().setCurrentIndex(
            index,
            QItemSelectionModel.SelectionFlag.Toggle
            | QItemSelectionModel.SelectionFlag.Rows,
        )
        if not was_selected:
            self._reveal_branch(branch_id)
        else:
            self.view.viewport().update()
        return True

    def clear_selection(self) -> None:
        self.view.selectionModel().clearSelection()
        self.view.setCurrentIndex(QModelIndex())

    def _toggle_expanded(self) -> None:
        self._expanded = not self._expanded
        width = self.EXPANDED_WIDTH if self._expanded else self.COMPACT_WIDTH
        self.setFixedWidth(width)
        self.title_label.setVisible(self._expanded)
        self.count_label.setVisible(self._expanded)
        self.actions_widget.setVisible(self._expanded)
        self.view.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
            if self._expanded else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.expand_button.setText("‹" if self._expanded else "›")
        self.expand_button.setToolTip(
            "Свернуть менеджер ветвей" if self._expanded else
            f"Развернуть менеджер ветвей ({self.model.rowCount()})"
        )
        self.excluded_colors_button.setVisible(bool(self._expanded and self._show_excluded_branches))
        if not self._expanded:
            self._excluded_colors_enabled = False
        self._sync_excluded_controls()
        self.model.layoutChanged.emit()
        self.view.doItemsLayout()
        self.view.viewport().update()
        self.expanded_changed.emit(self._expanded)

    def _selected_branch_from_indexes(self) -> tuple[int, ...]:
        values = []
        for index in self.view.selectionModel().selectedIndexes():
            value = index.data(_BranchListModel.BranchIdRole)
            if value is not None:
                values.append(int(value))
        return tuple(sorted(set(values)))

    def _on_selection_changed(self, *_args) -> None:
        """Publish branch selection without changing the size-ranked row order."""
        selected_ids = self._selected_branch_from_indexes()
        if selected_ids == self._selected_ids:
            # Navigating to the divider row must not trigger map/VTK updates.
            self.view.viewport().update()
            return
        self._selected_ids = selected_ids
        self._sync_enabled_actions()
        # A display mode is bound to the current selection, but repeatedly
        # emitting its signals here would synchronously rebuild the map/VTK
        # scene before Qt can paint the newly selected circle. The Explorer's
        # coalesced selection handler applies the new IDs once after this event
        # returns. Only normalize the local toggle state when selection becomes
        # empty; explicit user clicks still emit their normal signals.
        if not self._selected_ids:
            if self._footprints_enabled:
                self._footprints_enabled = False
                self.footprints_button.blockSignals(True)
                self.footprints_button.setChecked(False)
                self.footprints_button.blockSignals(False)
            if self._focus_3d_enabled:
                self._focus_3d_enabled = False
                self.focus_3d_button.blockSignals(True)
                self.focus_3d_button.setChecked(False)
                self.focus_3d_button.blockSignals(False)
        self.selection_changed.emit(self._selected_ids)
        self.view.viewport().update()

    def _sync_enabled_actions(self) -> None:
        count = len(self._selected_ids)
        self.footprints_button.setEnabled(count >= 1)
        self.focus_3d_button.setEnabled(count >= 1)
        self.parameter_button.setEnabled(count == 1 and bool(self._parameter_fields))
        self.clear_button.setEnabled(count > 0)
        if count == 0:
            self.parameter_button.setToolTip("Выберите одну ветвь, чтобы построить карту параметра")
        elif count > 1:
            self.parameter_button.setToolTip("Карта параметра доступна только для одной ветви")
        else:
            self.parameter_button.setToolTip(
                self._parameter_help if self._parameter_fields else
                "Для этой ветви нет конечных значений доступных параметров"
            )

    def _sync_parameter_menu(self) -> None:
        self.parameter_menu.clear()
        for field in self._parameter_fields:
            key = str(field.get("key", ""))
            label = str(field.get("label", key))
            unit = str(field.get("unit", ""))
            text = f"{label} [{unit}]" if unit else label
            action = self.parameter_menu.addAction(text)
            action.setData(key)
            action.triggered.connect(
                lambda _checked=False, parameter=key: self._request_parameter_map(parameter)
            )
        self.parameter_button.setEnabled(
            len(self._selected_ids) == 1 and bool(self._parameter_fields)
        )

    def _request_parameter_map(self, parameter: str) -> None:
        if len(self._selected_ids) != 1:
            return
        self.parameter_map_requested.emit(int(self._selected_ids[0]), str(parameter))

    def set_footprints_enabled(self, enabled: bool, *, emit: bool = False) -> None:
        """Synchronize the legacy state flag with the central 2D Mask selector."""
        enabled = bool(enabled and self._selected_ids)
        self._footprints_enabled = enabled
        self.footprints_button.blockSignals(True)
        self.footprints_button.setChecked(enabled)
        self.footprints_button.blockSignals(False)
        if emit:
            self.footprints_toggled.emit(enabled)

    def _set_footprints(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self._footprints_enabled = enabled
        if self.footprints_button.isChecked() != enabled:
            self.footprints_button.blockSignals(True)
            self.footprints_button.setChecked(enabled)
            self.footprints_button.blockSignals(False)
        if enabled and not self._selected_ids:
            self._footprints_enabled = False
            self.footprints_button.blockSignals(True)
            self.footprints_button.setChecked(False)
            self.footprints_button.blockSignals(False)
            return
        self.footprints_toggled.emit(enabled)

    def _set_focus_3d(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self._focus_3d_enabled = enabled
        if self.focus_3d_button.isChecked() != enabled:
            self.focus_3d_button.blockSignals(True)
            self.focus_3d_button.setChecked(enabled)
            self.focus_3d_button.blockSignals(False)
        if enabled and not self._selected_ids:
            self._focus_3d_enabled = False
            self.focus_3d_button.blockSignals(True)
            self.focus_3d_button.setChecked(False)
            self.focus_3d_button.blockSignals(False)
            return
        self.focus_3d_toggled.emit(enabled)

    def _show_context_menu(self, position: QPoint) -> None:
        index = self.view.indexAt(position)
        if not index.isValid() or index.data(_BranchListModel.SectionRole):
            return
        branch_id = int(index.data(_BranchListModel.BranchIdRole))
        selected = self._selected_branch_from_indexes()
        if branch_id not in selected:
            self.view.selectionModel().setCurrentIndex(
                index,
                QItemSelectionModel.SelectionFlag.ClearAndSelect
                | QItemSelectionModel.SelectionFlag.Rows,
            )
            selected = (branch_id,)
            # The selection may have moved this row into the selected block.
            # Do not keep using the pre-sort QModelIndex afterwards.
            index = self._view_index_for_branch_id(branch_id)
        summary = index.data(_BranchListModel.SummaryRole) or {}
        menu = QMenu(self)
        apply_popup_theme(menu, resolve_theme(self))
        # 2D footprints and branch-parameter maps are now controlled only by
        # the shared Scan | Map | Mask header. Keep this branch context menu
        # focused on branch-local actions and the independent 3D focus mode.
        focus_action = menu.addAction("Фокус на маркерах и рёбрах выбранных ветвей в 3D")
        focus_action.setCheckable(True)
        focus_action.setChecked(self._focus_3d_enabled)
        menu.addSeparator()
        color_action = menu.addAction(
            f"Изменить цвет ветви {branch_id}…" if len(selected) == 1
            else f"Изменить цвет ветви {branch_id}…"
        )
        clear_action = menu.addAction("Снять выделение")
        action = menu.exec(self.view.viewport().mapToGlobal(position))
        if action == focus_action:
            self._set_focus_3d(focus_action.isChecked())
        elif action == color_action:
            self._choose_color(branch_id, index)
        elif action == clear_action:
            self.clear_selection()

    def _choose_color(self, branch_id: int, index: QModelIndex | None = None) -> None:
        color = index.data(_BranchListModel.ColorRole) if index is not None else None
        if not color:
            summary = next(
                (row for row in self.model._rows
                 if row.get("_row_type") != "excluded_section"
                 and int(row["branch_id"]) == int(branch_id)),
                None,
            )
            color = summary.get("color", "#4C9FD6") if summary else "#4C9FD6"
        unavailable_colors = [
            str(row.get("color", ""))
            for row in self.model._rows
            if row.get("_row_type") != "excluded_section"
            and int(row["branch_id"]) != int(branch_id)
        ]
        picker = CompactColorPicker(
            str(color), self, unavailable_colors=unavailable_colors,
        )
        self._active_color_picker = picker
        picker.destroyed.connect(lambda *_args, p=picker: self._forget_color_picker(p))
        picker.color_selected.connect(
            lambda value, rid=int(branch_id): self.color_changed.emit(rid, str(value))
        )
        rect = self.view.visualRect(index) if index is not None and index.isValid() else self.expand_button.rect()
        anchor = self.view.viewport() if index is not None and index.isValid() else self.expand_button
        position = anchor.mapToGlobal(QPoint(rect.right() + 4, rect.top()))
        screen = anchor.screen() or QApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            x = min(max(area.left() + 4, position.x()), area.right() - picker.width() + 1)
            y = min(max(area.top() + 4, position.y()), area.bottom() - picker.height() + 1)
            picker.move(x, y)
        else:
            picker.move(position)
        picker.show()

    def _forget_color_picker(self, picker) -> None:
        if self._active_color_picker is picker:
            self._active_color_picker = None
