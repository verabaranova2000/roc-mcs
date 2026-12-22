"""VTK toolbar matching ROC-MCS camera tools, with explicit scene visibility."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QToolButton

from roc_mcs.gui.instrument_kinematics.tools_widget import InstrumentPlotToolsWidget


class SelfAligningPlatenToolsWidget(InstrumentPlotToolsWidget):
    """Shared ROC-MCS VTK navigation plus a functional component visibility menu."""

    scene_visibility_changed = pyqtSignal(dict)

    VISIBILITY_ITEMS = (
        ("crystal", "Кристалл"),
        ("washer_upper", "Верхняя подвижная шайба"),
        ("washer_lower", "Нижняя неподвижная шайба"),
        ("bearing_inner", "Внутреннее кольцо GAC 30S"),
        ("bearing_outer", "Наружное кольцо GAC 30S"),
        ("support_base", "Основание"),
        ("pivot_center", "Центр сферического шарнира (маркер)"),
        ("loading_head", "Нагружающая головка (схема)"),
        ("force_arrow", "Вектор нагрузки"),
        ("pressure_map", "Карта контактного давления"),
    )

    def __init__(self, parent=None):
        super().__init__(include_orientation=True, capture_enabled=False, parent=parent)
        self.setObjectName("InstrumentPlotToolsWidget")
        self.visibility_button = QToolButton(self)
        self.visibility_button.setAutoRaise(True)
        self.visibility_button.setText("Состав ▾")
        self.visibility_button.setToolTip("Показывать или скрывать компоненты сцены")
        self.visibility_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.visibility_button)
        menu.setToolTipsVisible(True)
        self._visibility_actions = {}
        for key, title in self.VISIBILITY_ITEMS:
            action = QAction(title, menu)
            action.setCheckable(True)
            action.setChecked(True)
            action.toggled.connect(lambda checked, k=key: self.scene_visibility_changed.emit({k: bool(checked)}))
            menu.addAction(action)
            self._visibility_actions[key] = action
        self.visibility_button.setMenu(menu)
        layout = self.layout()
        layout.insertWidget(2, self.visibility_button)

    def set_visibility_state(self, values: dict[str, bool]):
        for key, checked in values.items():
            action = self._visibility_actions.get(key)
            if action is not None:
                action.blockSignals(True)
                action.setChecked(bool(checked))
                action.blockSignals(False)
