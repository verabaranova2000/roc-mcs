"""Compact C-panel toolbar using the Instrument Kinematics VTK controls."""
from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QAction
from PyQt6.QtWidgets import QMenu, QToolButton, QWidgetAction

from roc_mcs.gui.instrument_kinematics.tools_widget import InstrumentPlotToolsWidget
from roc_mcs.gui.roi_explorer.map_tools_widget import SmartDropdownButton
from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR


class CrystalOrientationToolsWidget(InstrumentPlotToolsWidget):
    """The same fit/view controls plus a small triangle dropdown for overlays."""

    add_plane_requested = pyqtSignal()
    add_direction_requested = pyqtSignal()
    manage_objects_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(include_orientation=True, parent=parent)
        # Keep the base objectName: the shared InstrumentPlotToolsWidget
        # stylesheet intentionally targets this selector. This preserves the
        # exact fit/view button treatment used by Instrument Kinematics.
        self.setObjectName("InstrumentPlotToolsWidget")
        self.objects_button = SmartDropdownButton(self)
        self.objects_button.setObjectName("crystalOrientationObjectsButton")
        self.objects_button.setAutoRaise(True)
        self.objects_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.objects_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self.objects_button.setStyleSheet("SmartDropdownButton::menu-indicator { image:none; }")
        self.objects_button.setFixedSize(self._VTK_BUTTON_SIZE, self._VTK_BUTTON_SIZE)
        self.objects_button.setIconSize(QSize(self._icon_px, self._icon_px))
        icon_path = ICON_DIR / "vtk_theta_plane_3.svg"
        if icon_path.is_file():
            self.objects_button.setIcon(svg_icon(icon_path, widget=self.objects_button))
        self.objects_button.setToolTip("Дополнительные объекты 3D-сцены")
        self.objects_button.setAccessibleName("Дополнительные объекты 3D-сцены")
        menu = QMenu(self.objects_button)
        menu.setObjectName("CrystalOrientationObjectsMenu")
        menu.setToolTipsVisible(True)
        menu.setStyleSheet("QMenu{padding:2px;} QMenu::item{padding:4px 9px;}")
        for title, signal in (
            ("Добавить плоскость…", self.add_plane_requested),
            ("Добавить направление…", self.add_direction_requested),
            ("Управление объектами…", self.manage_objects_requested),
        ):
            action = QAction(title, menu)
            action.triggered.connect(lambda _checked=False, target=signal: target.emit())
            menu.addAction(action)
        self.objects_button.setMenu(menu)
        # Base toolbar has [fit, standard-views, stretch]. Insert the extra
        # dropdown after the two canonical buttons without changing their order.
        layout = self.layout()
        layout.insertWidget(2, self.objects_button)


__all__ = ["CrystalOrientationToolsWidget"]
