"""Live Qt checks for branch row navigation and side-rail MDI adaptation."""
from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QApplication, QComboBox

from roc_mcs.gui.roi_explorer.branch_manager_widget import BranchManagerWidget, _BranchListModel
from roc_mcs.gui.roi_explorer.plot_workspace_widget import PlotWorkspaceWidget
from roc_mcs.gui.components.grouped_combo import (
    GroupedComboBoxDelegate, configure_grouped_combo,
)
from roc_mcs.gui.roi_explorer.vtk_backend.embedded_widget import EmbeddedVTKVolumeWidget


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _settle(app: QApplication, milliseconds: int = 35) -> None:
    app.processEvents()
    loop = QEventLoop()
    QTimer.singleShot(milliseconds, loop.quit)
    loop.exec()
    app.processEvents()


def test_map_popup_font_and_row_spacing_are_compact_without_changing_header_font():
    app = _app()
    combo = QComboBox()
    combo.addItems(["Среднее по θ", "Максимум по θ"])
    header_font = combo.font()
    configure_grouped_combo(combo)
    view_font = combo.view().font()
    delegate = combo.itemDelegate()
    try:
        assert isinstance(delegate, GroupedComboBoxDelegate)
        if header_font.pointSizeF() > 0.0 and view_font.pointSizeF() > 0.0:
            assert view_font.pointSizeF() <= header_font.pointSizeF()
        assert delegate.HEADER_HEIGHT == 19
        assert delegate.ITEM_MIN_HEIGHT == 21
        assert combo.font() == header_font
    finally:
        combo.deleteLater()
        app.processEvents()


def _branch_summary(branch_id: int) -> dict:
    return {
        "branch_id": branch_id,
        "analysis_included": True,
        "event_count": 4,
        "occupied_pixels": 3,
        "median_theta": None,
        "theta_min": None,
        "theta_max": None,
    }


def test_select_branch_selects_one_circle_and_scrolls_it_into_view():
    app = _app()
    manager = BranchManagerWidget()
    try:
        manager.set_branches([_branch_summary(value) for value in range(120)])
        manager.resize(manager.COMPACT_WIDTH, 190)
        manager.show()
        _settle(app)

        # Programmatic EnsureVisible must also work in the narrow circle rail,
        # where the scrollbar is intentionally hidden.
        assert manager.select_branch(97) is True
        _settle(app)
        index = manager.model.index_for_branch_id(97)
        assert manager.view.viewport().rect().intersects(manager.view.visualRect(index))
        assert manager.selected_branch_ids == (97,)

        manager._toggle_expanded()
        manager.resize(manager.EXPANDED_WIDTH, 190)
        _settle(app)
        assert manager.select_branch(45) is True
        _settle(app)
        assert manager.selected_branch_ids == (45,)
        index = manager.model.index_for_branch_id(45)
        assert manager.view.viewport().rect().intersects(manager.view.visualRect(index))
        assert manager.select_branch(9999) is False
        assert manager.selected_branch_ids == (45,)
    finally:
        manager.close()
        _settle(app)


def _assert_visible_subwindows_do_not_overlap(workspace: PlotWorkspaceWidget) -> None:
    area = workspace.mdi_area
    bounds = area.viewport().rect().adjusted(2, 2, -2, -2)
    visible = [win for win in area._keys.values() if not win.isHidden() and not win.isMinimized()]
    for index, first in enumerate(visible):
        assert bounds.contains(first.geometry()), (first.plot_key, first.geometry(), bounds)
        for second in visible[index + 1:]:
            assert not first.geometry().intersects(second.geometry()), (
                first.plot_key, second.plot_key, first.geometry(), second.geometry()
            )


def test_branch_rail_appearance_and_expansion_retile_visible_mdi_panels_once():
    app = _app()
    workspace = PlotWorkspaceWidget()
    try:
        workspace.resize(1420, 850)
        workspace.show()
        _settle(app, 70)
        workspace.mdi_area.set_layout_choice("focus")
        workspace.mdi_area.show_panel("volume", True)
        _settle(app, 50)
        before = workspace.map_subwindow.geometry()

        workspace.set_branch_manager_visible(True)
        _settle(app, 50)
        workspace.branch_manager._toggle_expanded()
        _settle(app, 50)

        assert workspace.mdi_area._workspace_layout_pending is False
        assert workspace.map_subwindow.geometry() != before
        _assert_visible_subwindows_do_not_overlap(workspace)

        # Expanding ROI collapses Branch Manager by the existing mutual-exclusion
        # rule and still schedules one geometry pass for the new viewport.
        workspace.roi_manager._toggle_expanded()
        _settle(app, 50)
        assert not workspace.branch_manager.is_expanded
        assert workspace.mdi_area._workspace_layout_pending is False
        _assert_visible_subwindows_do_not_overlap(workspace)
    finally:
        workspace.close()
        _settle(app, 50)


def test_vtk_double_click_bridge_emits_branch_only_for_a_real_double_click():
    app = _app()

    class Actor:
        visible = True

        def GetVisibility(self):
            return self.visible

    class Interactor:
        repeat = 0

        def GetRepeatCount(self):
            return self.repeat

        def GetEventPosition(self):
            return (120, 80)

    class Scene:
        def __init__(self):
            self._peak_marker_actor = Actor()
            self.result = {"branch_id": 24}
            self.picks = 0

        def pick_peak_at_display(self, x, y, *, tolerance):
            self.picks += 1
            assert (x, y) == (120.0, 80.0)
            assert 0.006 <= tolerance <= 0.030
            return self.result

    widget = EmbeddedVTKVolumeWidget()
    scene = Scene()
    interactor = Interactor()
    received = []
    widget._scene = scene
    widget._interactor = interactor
    widget.branch_double_clicked.connect(received.append)
    try:
        widget._on_peak_double_click()
        assert received == []
        assert scene.picks == 0

        interactor.repeat = 1
        widget._on_peak_double_click()
        assert received == [24]
        assert scene.picks == 1

        scene.result = {"branch_id": None}
        widget._on_peak_double_click()
        assert received == [24]

        scene._peak_marker_actor.visible = False
        widget._on_peak_double_click()
        assert received == [24]
    finally:
        widget.hide()
        widget.deleteLater()
        app.processEvents()
