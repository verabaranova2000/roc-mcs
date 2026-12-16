"""Compact collapsible section with an optional, consistently placed Info action."""
from __future__ import annotations

from PyQt6.QtCore import Qt, QSize, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (
    QMessageBox, QHBoxLayout, QToolButton, QVBoxLayout, QWidget, QSizePolicy,
)


class CollapsibleSection(QWidget):
    """Collapsible block with a stable header and optional compact help affordance.

    ``header`` and ``body`` remain public attributes for compatibility. The
    optional Info control lives in a dedicated header row and does not widen
    the body or change section expansion/persistence semantics.
    """

    expandedChanged = pyqtSignal(bool)

    def __init__(self, title: str, *, expanded: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("collapsibleSection")
        self._title = str(title)
        self._expanded = bool(expanded)
        self.info_button: QToolButton | None = None
        self._info_title = "Справка"
        self._info_text = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(2)

        self.header_row = QWidget(self)
        self.header_row.setObjectName("collapsibleSectionHeaderRow")
        header_layout = QHBoxLayout(self.header_row)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(3)

        self.header = QToolButton(self.header_row)
        self.header.setObjectName("collapsibleSectionHeader")
        self.header.setText(title)
        self.header.setCheckable(True)
        self.header.setChecked(bool(expanded))
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.header.setAccessibleName(title)
        self.header.setToolTip("Свернуть/развернуть раздел")
        header_layout.addWidget(self.header, 1)

        self.body = QWidget(self)
        self.body.setObjectName("collapsibleSectionBody")
        self.content_layout = QVBoxLayout(self.body)
        self.content_layout.setContentsMargins(5, 3, 3, 5)
        self.content_layout.setSpacing(5)

        root.addWidget(self.header_row)
        root.addWidget(self.body)
        self.body.setVisible(bool(expanded))
        self.header.toggled.connect(self.setExpanded)

    def set_info(self, title: str, text: str, *, icon: QIcon | None = None) -> QToolButton:
        """Attach a 20×20 Info button and show the supplied text on demand."""
        self._info_title = str(title).strip() or "Справка"
        self._info_text = str(text).strip()
        if self.info_button is None:
            button = QToolButton(self.header_row)
            button.setObjectName("collapsibleSectionInfoButton")
            button.setAutoRaise(False)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
            button.setFixedSize(20, 20)
            button.setIconSize(QSize(13, 13))
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.setAccessibleName(f"Справка: {self._info_title}")
            button.clicked.connect(self._show_info)
            self.info_button = button
            self.header_row.layout().addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        else:
            self.info_button.setAccessibleName(f"Справка: {self._info_title}")
        self.info_button.setToolTip(f"Справка: {self._info_title}")
        if icon is not None:
            self.info_button.setIcon(icon)
        return self.info_button

    def set_info_icon(self, icon: QIcon) -> None:
        """Replace the theme-dependent icon without changing help content."""
        if self.info_button is not None:
            self.info_button.setIcon(icon)

    def _show_info(self, _checked: bool = False) -> None:
        if not self._info_text:
            return
        dialog = QMessageBox(self)
        dialog.setIcon(QMessageBox.Icon.Information)
        dialog.setWindowTitle(self._info_title)
        dialog.setText(self._info_text)
        dialog.setTextFormat(Qt.TextFormat.PlainText)
        dialog.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
        dialog.setObjectName("collapsibleSectionInfoDialog")
        dialog.exec()

    def setExpanded(self, expanded: bool) -> None:
        expanded = bool(expanded)
        changed = self._expanded != expanded
        self._expanded = expanded
        self.header.blockSignals(True)
        self.header.setChecked(expanded)
        self.header.blockSignals(False)
        self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.body.setVisible(expanded)
        if changed:
            self.expandedChanged.emit(expanded)

    def isExpanded(self) -> bool:
        return self._expanded
