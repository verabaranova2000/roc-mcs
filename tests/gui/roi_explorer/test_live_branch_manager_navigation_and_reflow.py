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
        index = manager._view_index_for_branch_id(97)
        assert manager.view.viewport().rect().intersects(manager.view.visualRect(index))
        assert manager.selected_branch_ids == (97,)

        manager._toggle_expanded()
        manager.resize(manager.EXPANDED_WIDTH, 190)
        _settle(app)
        assert manager.select_branch(45) is True
        _settle(app)
        assert manager.selected_branch_ids == (45,)
        index = manager._view_index_for_branch_id(45)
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
        control = 0

        def GetRepeatCount(self):
            return self.repeat

        def GetEventPosition(self):
            return getattr(self, "position", (120, 80))

        def GetControlKey(self):
            return self.control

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
    ctrl_received = []
    widget._scene = scene
    widget._interactor = interactor
    widget.branch_double_clicked.connect(received.append)
    widget.branch_ctrl_double_clicked.connect(ctrl_received.append)
    try:
        widget._on_peak_double_click()
        assert received == []
        assert scene.picks == 0

        interactor.repeat = 1
        widget._on_peak_double_click()
        assert received == [24]
        assert scene.picks == 1

        # The second activation at the same pixel reuses the most recent
        # hover/pick result instead of running vtkPointPicker a second time.
        interactor.control = 1
        widget._on_peak_double_click()
        assert received == [24]
        assert ctrl_received == [24]
        assert scene.picks == 1

        scene.result = {"branch_id": None}
        widget._invalidate_peak_pick_cache()
        widget._on_peak_double_click()
        assert received == [24]
        assert ctrl_received == [24]
        assert scene.picks == 2

        scene._peak_marker_actor.visible = False
        widget._on_peak_double_click()
        assert received == [24]
    finally:
        widget.hide()
        widget.deleteLater()
        app.processEvents()


def _view_branch_ids(manager: BranchManagerWidget) -> tuple[int, ...]:
    model = manager.view.model()
    return tuple(
        int(model.index(row, 0).data(_BranchListModel.BranchIdRole))
        for row in range(model.rowCount())
    )


def test_ctrl_toggle_keeps_selection_in_one_ordered_block_and_restores_original_order():
    app = _app()
    manager = BranchManagerWidget()
    try:
        manager.set_branches([_branch_summary(value) for value in range(100)])
        manager.resize(manager.COMPACT_WIDTH, 190)
        manager.show()
        _settle(app)

        # Ordinary 3D double-click semantics: replace with one branch.
        assert manager.select_branch(70) is True
        assert manager.selected_branch_ids == (70,)
        assert manager._selected_display_order == (70,)
        assert _view_branch_ids(manager)[:4] == (70, 0, 1, 2)

        # Ctrl+double-click adds the next branch directly below the first.
        assert manager.toggle_branch_selection(25) is True
        assert manager.selected_branch_ids == (25, 70)
        assert manager._selected_display_order == (70, 25)
        assert _view_branch_ids(manager)[:5] == (70, 25, 0, 1, 2)

        # Toggling an already-selected item removes only that item. The other
        # selected branch remains at the top and the removed row returns to
        # its catalogue position among the unselected branches.
        assert manager.toggle_branch_selection(70) is True
        assert manager.selected_branch_ids == (25,)
        assert manager._selected_display_order == (25,)
        assert _view_branch_ids(manager)[:5] == (25, 0, 1, 2, 3)

        # Removing the last selected branch restores the complete original order.
        assert manager.toggle_branch_selection(25) is True
        assert manager.selected_branch_ids == ()
        assert manager._selected_display_order == ()
        assert _view_branch_ids(manager) == tuple(range(100))

        # A non-Ctrl selection always replaces an existing multi-selection.
        assert manager.toggle_branch_selection(60) is True
        assert manager.toggle_branch_selection(61) is True
        assert manager.selected_branch_ids == (60, 61)
        assert manager.select_branch(9) is True
        assert manager.selected_branch_ids == (9,)
        assert _view_branch_ids(manager)[:3] == (9, 0, 1)

        assert manager.toggle_branch_selection(9999) is False
        assert manager.selected_branch_ids == (9,)
    finally:
        manager.close()
        _settle(app)


def test_selection_only_updates_do_not_rebuild_vtk_scene_when_3d_focus_is_off():
    class Scene:
        def __init__(self):
            self.calls = []

        def set_branch_display_style(self, *args, **kwargs):
            self.calls.append((args, kwargs))

    class State:
        pass

    state = State()
    state._branch_display_colors = {1: "#112233"}
    state._branch_display_selected_ids = ()
    state._branch_display_focus_selected = False
    state._scene = Scene()
    state._update_branch_legend = lambda: None
    state._invalidate_peak_pick_cache = lambda: None

    # Selecting a branch with the normal, non-focus mode changes no 3D visual
    # input; rebuilding all peak/edge geometry here was the main avoidable lag.
    EmbeddedVTKVolumeWidget.set_branch_display_state(
        state, {1: "#112233"}, (18,), focus_selected=False,
    )
    assert state._branch_display_selected_ids == (18,)
    assert state._scene.calls == []

    # Enabling explicit focus applies the current selection exactly once.
    EmbeddedVTKVolumeWidget.set_branch_display_state(
        state, {1: "#112233"}, (18,), focus_selected=True,
    )
    assert len(state._scene.calls) == 1

    # Changing the selected set while focus is active must update the 3D subset.
    EmbeddedVTKVolumeWidget.set_branch_display_state(
        state, {1: "#112233"}, (18, 19), focus_selected=True,
    )
    assert len(state._scene.calls) == 2


def test_selection_change_does_not_repeat_expensive_display_mode_signals():
    app = _app()
    manager = BranchManagerWidget()
    try:
        manager.set_branches([_branch_summary(value) for value in range(20)])
        manager.show()
        _settle(app)

        focus_signals = []
        footprint_signals = []
        manager.focus_3d_toggled.connect(focus_signals.append)
        manager.footprints_toggled.connect(footprint_signals.append)

        assert manager.select_branch(5) is True
        manager._set_focus_3d(True)
        manager.set_footprints_enabled(True)
        assert focus_signals == [True]
        focus_signals.clear()
        assert footprint_signals == []

        # Adding/removing a selected branch changes the IDs but does not emit
        # another synchronous scene/map rebuild request per selection event.
        assert manager.toggle_branch_selection(9) is True
        assert manager.focus_3d_enabled is True
        assert manager.footprints_enabled is True
        assert focus_signals == []
        assert footprint_signals == []

        assert manager.toggle_branch_selection(5) is True
        assert manager.selected_branch_ids == (9,)
        assert manager.focus_3d_enabled is True
        assert manager.footprints_enabled is True
        assert focus_signals == []
        assert footprint_signals == []

        # Removing the last selected branch clears the local toggle states;
        # the Explorer's coalesced selection callback restores the view once.
        assert manager.toggle_branch_selection(9) is True
        assert manager.selected_branch_ids == ()
        assert manager.focus_3d_enabled is False
        assert manager.footprints_enabled is False
        assert not manager.focus_3d_button.isChecked()
        assert not manager.footprints_button.isChecked()
        assert focus_signals == []
        assert footprint_signals == []
    finally:
        manager.close()
        _settle(app)
