"""Reusable compact, menu-backed scientific parameter-mode selector."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QToolButton


class CompactModeButton(QToolButton):
    """A narrow label-sized control for choosing which equivalent variable is edited.

    The control deliberately occupies the form label column and leaves the
    numerical editor at its existing width. Menu actions are explicit and
    checkable; the active symbol stays visible on the button face.
    """

    modeChanged = pyqtSignal(str)

    def __init__(self, modes: tuple[tuple[str, str, str], ...], current: str, parent=None):
        super().__init__(parent)
        self.setObjectName("compactScientificModeButton")
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.setFixedHeight(23)
        self.setMinimumWidth(42)
        self.setMaximumWidth(58)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAutoRaise(False)
        self._modes = {key: (symbol, description) for key, symbol, description in modes}
        self._actions: dict[str, QAction] = {}
        menu = QMenu(self)
        menu.setObjectName("compactScientificModeMenu")
        for key, symbol, description in modes:
            action = menu.addAction(f"{symbol}  ·  задавать")
            action.setCheckable(True)
            action.setToolTip(description)
            action.triggered.connect(lambda checked=False, selected=key: self.set_mode(selected, emit=True))
            self._actions[key] = action
        self.setMenu(menu)
        self.set_mode(current, emit=False)
        self.setToolTip("Выбрать, какая из связанных физических величин задаётся вручную")

    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str, *, emit: bool = False) -> None:
        if mode not in self._modes:
            raise ValueError(f"Неизвестный режим параметра: {mode}")
        changed = getattr(self, "_mode", None) != mode
        self._mode = mode
        symbol, description = self._modes[mode]
        self.setText(f"{symbol}  ▾")
        self.setAccessibleName(f"Режим задаваемого параметра: {symbol}")
        self.setToolTip(description)
        for key, action in self._actions.items():
            action.setChecked(key == mode)
        if emit and changed:
            self.modeChanged.emit(mode)
