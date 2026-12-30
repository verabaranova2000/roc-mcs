from __future__ import annotations

"""Five-view MDI workspace for the instrument-kinematics GUI.

The component intentionally has its own settings namespace and layout policies.
It follows the proven ROI Explorer/rocking-simulator interaction model without
changing the existing three-panel PlotMdiArea implementation.
"""

import logging
import time

from PyQt6.QtCore import QEvent, QRect, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QColor, QCursor, QPainter, QPen
from PyQt6.QtWidgets import (
    QHBoxLayout, QMenu, QMdiArea, QMdiSubWindow, QSizePolicy,
    QLabel, QSplitter, QToolButton, QToolTip, QVBoxLayout, QWidget,
)

from roc_mcs.gui.roi_explorer.plot_display_settings import (
    load_workspace_layout_settings,
    save_workspace_layout_settings,
)
from roc_mcs.gui.components.icon_provider import svg_icon
from roc_mcs.gui.roi_explorer.plot_toolbar_style import ICON_DIR
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme, theme_colors


LAYOUTS = ("grid", "row", "column", "focus_3d", "focus_a")
LAYOUT_VERSION = 1
logger = logging.getLogger(__name__)

PANEL_ORDER = ("a", "b", "c", "d", "e")
PANEL_TITLES = {
    "a": "A · ВИД СБОКУ · X–Z",
    "b": "B · ВИД ПО ОСИ ПУЧКА · Y–Z",
    "c": "C · ВИД СВЕРХУ · X–Y",
    "d": "D · 3D · ИНТЕРАКТИВНАЯ СЦЕНА",
    "e": "E · 2D · ДЕТЕКТОР",
}


class _InstrumentSubWindow(QMdiSubWindow):
    """Closing a panel hides it; the Matplotlib canvas remains reusable."""

    def __init__(self, area: "InstrumentMdiArea", key: str, title: str, *, closable: bool = True):
        super().__init__()
        self._area = area
        self.panel_key = key
        self._closable = bool(closable)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, False)
        self.setOption(QMdiSubWindow.SubWindowOption.RubberBandMove, True)
        # Matplotlib must receive live resize events rather than only the final
        # resize rectangle on mouse release.
        self.setOption(QMdiSubWindow.SubWindowOption.RubberBandResize, False)
        flags = (
            Qt.WindowType.SubWindow
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.WindowTitleHint
        )
        if self._closable:
            flags |= Qt.WindowType.WindowMinMaxButtonsHint | Qt.WindowType.WindowCloseButtonHint
        else:
            # Fixed orientation panel C must not be hidden through the native
            # minimize button; it remains part of the workspace at all times.
            flags |= Qt.WindowType.WindowMaximizeButtonHint
        self.setWindowFlags(flags)

    def closeEvent(self, event):  # noqa: N802 - Qt override
        if not self._closable:
            event.ignore()
            self.showNormal()
            self.show()
            return
        event.accept()
        self.hide()
        self._area._on_subwindow_closed(self.panel_key)


class InstrumentMdiArea(QMdiArea):
    """Independent, persistent MDI window manager for views A/B/C/D/Detector."""

    panel_visibility_changed = pyqtSignal(str, bool)
    layout_choice_changed = pyqtSignal(str)
    panel_restored = pyqtSignal(str)

    def __init__(self, parent=None, *, settings_scope: str = "instrument_kinematics"):
        super().__init__(parent)
        self.setObjectName("instrumentKinematicsMdiArea")
        self._settings_scope = str(settings_scope or "instrument_kinematics")
        self.setViewMode(QMdiArea.ViewMode.SubWindowView)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setActivationOrder(QMdiArea.WindowOrder.ActivationHistoryOrder)
        self.setOption(QMdiArea.AreaOption.DontMaximizeSubWindowOnActivation, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(420, 360)

        self._windows: dict[str, _InstrumentSubWindow] = {}
        self._layout_choice = "grid"
        self._initial_layout_done = False
        self._initial_layout_pending = False
        self._maximized_key: str | None = None
        self._viewport_size = QSize()
        self._area_size = QSize()

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(450)
        self._save_timer.timeout.connect(self.save_geometry)

        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(24)
        self._resize_timer.timeout.connect(self._fit_after_viewport_resize)

        self.panel_visibility_changed.connect(self._schedule_save)

    # ------------------------------------------------------------------ panels
    def add_panel(self, key: str, widget: QWidget, *, title: str | None = None,
                  initial_visible: bool = True, closable: bool = True) -> _InstrumentSubWindow:
        key = str(key).lower()
        if key not in PANEL_ORDER:
            raise ValueError(f"Неизвестный ключ панели {key!r}.")
        if key in self._windows:
            raise ValueError(f"Панель {key!r} уже добавлена.")

        window = _InstrumentSubWindow(self, key, title or PANEL_TITLES[key], closable=closable)
        window.setWidget(widget)
        hint = widget.minimumSizeHint()
        minimum = widget.minimumSize()
        window.setMinimumSize(
            QSize(max(218, minimum.width(), hint.width()) + 2,
                  max(176, minimum.height(), hint.height()) + 24)
        )
        self.addSubWindow(window)
        self._windows[key] = window
        window.installEventFilter(self)
        window.windowStateChanged.connect(
            lambda old, new, panel_key=key: self._on_window_state_changed(panel_key, old, new)
        )
        if initial_visible:
            window.show()
        else:
            window.hide()
        return window

    def panel_window(self, key: str) -> _InstrumentSubWindow | None:
        return self._windows.get(str(key).lower())

    def visible_panel_keys(self) -> tuple[str, ...]:
        return tuple(key for key in PANEL_ORDER if self.is_panel_visible(key))

    def is_panel_visible(self, key: str) -> bool:
        window = self._windows.get(str(key).lower())
        return bool(window is not None and not window.isHidden() and not window.isMinimized())

    def show_panel(self, key: str, visible: bool) -> None:
        key = str(key).lower()
        window = self._windows.get(key)
        if window is None:
            return
        visible = bool(visible)
        if not getattr(window, "_closable", True):
            visible = True
        if visible:
            if window.isMinimized():
                window.showNormal()
            target = [item for item in self._visible_windows() if item is not window]
            target.append(window)
            if self._current_maximized_key() is None:
                self._apply_layout(self._layout_choice, windows=target)
            window.show()
            if self._current_maximized_key() is None:
                window.raise_()
                self.setActiveSubWindow(window)
        else:
            if window.isMaximized():
                window.showNormal()
            window.hide()
            if self._maximized_key == key:
                self._maximized_key = None
            if self._current_maximized_key() is None:
                self._apply_layout(self._layout_choice, windows=self._visible_windows())
        self.panel_visibility_changed.emit(key, visible)

    def show_all(self) -> None:
        for key in PANEL_ORDER:
            self.show_panel(key, True)

    def hide_all(self) -> None:
        for key in PANEL_ORDER:
            self.show_panel(key, False)

    def minimize_all(self) -> None:
        for window in self._visible_windows():
            if getattr(window, "_closable", True):
                window.showMinimized()
        self._schedule_save()

    def restore_all(self) -> None:
        # Use the same geometry-before-show path as an individual panel toggle.
        for window in self._windows.values():
            if window.isMaximized() or window.isMinimized():
                window.showNormal()
        self._maximized_key = None
        for key in PANEL_ORDER:
            self.show_panel(key, True)
        self._apply_layout(self._layout_choice)

    # ------------------------------------------------------------------ layout
    def set_layout_choice(self, choice: str) -> None:
        choice = str(choice)
        if choice not in LAYOUTS:
            return
        self._layout_choice = choice
        if self._current_maximized_key() is None:
            self._apply_layout(choice)
        self.layout_choice_changed.emit(choice)
        self._schedule_save()

    @property
    def layout_choice(self) -> str:
        return self._layout_choice

    def arrange(self) -> None:
        """Reapply the selected layout to all currently visible, non-minimized panels."""
        if self._current_maximized_key() is not None:
            active = self._current_maximized_key()
            if active and self._windows[active].isMaximized():
                self._windows[active].showNormal()
                self._maximized_key = None
        self._apply_layout(self._layout_choice)
        self._schedule_save()

    def cascade(self) -> None:
        visible = self._visible_windows()
        if not visible:
            return
        for window in visible:
            if window.isMaximized() or window.isMinimized():
                window.showNormal()
        self.cascadeSubWindows()
        self._schedule_save()

    def maximize_active(self) -> None:
        active = self.activeSubWindow()
        if active is None:
            visible = self._visible_windows()
            active = visible[-1] if visible else None
        if active is not None:
            active.showMaximized()
            self.setActiveSubWindow(active)

    def restore_active(self) -> None:
        active = self.activeSubWindow()
        if active is not None and (active.isMaximized() or active.isMinimized()):
            active.showNormal()
            self._maximized_key = None
            self._apply_layout(self._layout_choice)
            self._restack_panel(active.panel_key)
            self._schedule_save()

    def _visible_windows(self) -> list[_InstrumentSubWindow]:
        return [window for window in self._windows.values()
                if not window.isHidden() and not window.isMinimized()]

    def _current_maximized_key(self) -> str | None:
        for key, window in self._windows.items():
            if not window.isHidden() and not window.isMinimized() and window.isMaximized():
                return key
        return None

    def _bounds(self) -> QRect:
        return self.viewport().rect().adjusted(3, 3, -3, -3)

    @staticmethod
    def _rectangles(bounds: QRect, weights: list[float], minimums: list[int],
                    orientation: str, gap: int = 7) -> list[QRect]:
        """Allocate non-overlapping rectangles with min-size-aware weighted splits."""
        n = len(weights)
        if n == 0:
            return []
        horizontal = orientation == "horizontal"
        total = bounds.width() if horizontal else bounds.height()
        cross = bounds.height() if horizontal else bounds.width()
        available = max(n, total - gap * (n - 1))
        mins = [max(1, int(value)) for value in minimums]
        if sum(mins) > available:
            mins = [max(1, available // n)] * n
        weights = [max(0.01, float(value)) for value in weights]
        weight_sum = sum(weights)
        sizes = [max(mins[i], int(available * weights[i] / weight_sum)) for i in range(n)]
        while sum(sizes) > available:
            candidates = [i for i in range(n) if sizes[i] > mins[i]]
            if not candidates:
                break
            idx = max(candidates, key=lambda i: sizes[i] - mins[i])
            sizes[idx] -= 1
        while sum(sizes) < available:
            idx = max(range(n), key=lambda i: weights[i])
            sizes[idx] += 1
        rects = []
        offset = bounds.x() if horizontal else bounds.y()
        for size in sizes:
            if horizontal:
                rects.append(QRect(offset, bounds.y(), size, cross))
            else:
                rects.append(QRect(bounds.x(), offset, cross, size))
            offset += size + gap
        return rects

    def _apply_layout(self, choice: str | None = None, *, windows=None) -> None:
        if choice in LAYOUTS:
            self._layout_choice = str(choice)
        # An explicit list is a target set, not a visibility query. In
        # particular show_panel() passes the just-restored (still hidden)
        # subwindow so its geometry can be assigned before show(). Filtering
        # isHidden() here caused reopened panels to keep Qt's default rect and
        # overlap their neighbours. Automatic calls still use only visible
        # windows via _visible_windows().
        if windows is None:
            wins = self._visible_windows()
        else:
            wins = [w for w in windows if w is not None and not w.isMinimized()]
        if not wins or any(w.isMaximized() for w in wins):
            return
        bounds = self._bounds()
        if bounds.width() < 140 or bounds.height() < 120:
            return
        if len(wins) == 1:
            wins[0].setGeometry(bounds)
            self._after_layout()
            return
        by_key = {w.panel_key: w for w in wins}
        mode = self._layout_choice
        gap = 7
        min_w = {key: max(220, w.minimumWidth()) for key, w in by_key.items()}
        min_h = {key: max(180, w.minimumHeight()) for key, w in by_key.items()}

        if mode == "row":
            if bounds.width() >= sum(min_w.values()) + gap * (len(wins)-1):
                rects = self._rectangles(bounds, [1.0]*len(wins),
                                         [min_w[w.panel_key] for w in wins], "horizontal", gap)
            else:
                rects = self._grid_rectangles(bounds, wins, gap, min_w, min_h)
            for window, rect in zip(wins, rects):
                window.setGeometry(rect)

        elif mode == "column":
            if bounds.height() >= sum(min_h.values()) + gap * (len(wins)-1):
                rects = self._rectangles(bounds, [1.0]*len(wins),
                                         [min_h[w.panel_key] for w in wins], "vertical", gap)
            else:
                rects = self._grid_rectangles(bounds, wins, gap, min_w, min_h)
            for window, rect in zip(wins, rects):
                window.setGeometry(rect)

        elif mode == "focus_3d" and "d" in by_key and len(wins) > 1:
            d_window = by_key["d"]
            others = [by_key[k] for k in PANEL_ORDER if k != "d" and k in by_key]
            left_stack_min = sum(min_h[w.panel_key] for w in others) + gap * (len(others)-1)
            left_w = max(min_w.get(others[0].panel_key, 220), round((bounds.width()-gap)*0.34))
            left_w = min(left_w, bounds.width()-gap-min_w["d"])
            if (left_w < min_w.get(others[0].panel_key, 220)
                    or bounds.height() < left_stack_min
                    or bounds.width() < min_w.get(others[0].panel_key, 220) + gap + min_w["d"]):
                rects = self._grid_rectangles(bounds, wins, gap, min_w, min_h)
                for window, rect in zip(wins, rects):
                    window.setGeometry(rect)
            else:
                right = QRect(bounds.x()+left_w+gap, bounds.y(), bounds.width()-left_w-gap, bounds.height())
                left = QRect(bounds.x(), bounds.y(), left_w, bounds.height())
                rects = self._rectangles(left, [1.0]*len(others),
                                         [min_h[w.panel_key] for w in others], "vertical", gap)
                for window, rect in zip(others, rects):
                    window.setGeometry(rect)
                d_window.setGeometry(right)

        elif mode == "focus_a" and "a" in by_key and len(wins) > 1:
            a_window = by_key["a"]
            others = [by_key[k] for k in PANEL_ORDER if k != "a" and k in by_key]
            right_stack_min = sum(min_h[w.panel_key] for w in others) + gap * (len(others)-1)
            left_w = max(min_w["a"], round((bounds.width()-gap)*0.60))
            left_w = min(left_w, bounds.width()-gap-min_w[others[0].panel_key])
            if (left_w < min_w["a"]
                    or bounds.height() < right_stack_min
                    or bounds.width() < min_w["a"] + gap + min_w[others[0].panel_key]):
                rects = self._grid_rectangles(bounds, wins, gap, min_w, min_h)
                for window, rect in zip(wins, rects):
                    window.setGeometry(rect)
            else:
                a_window.setGeometry(QRect(bounds.x(), bounds.y(), left_w, bounds.height()))
                right = QRect(bounds.x()+left_w+gap, bounds.y(), bounds.width()-left_w-gap, bounds.height())
                rects = self._rectangles(right, [1.0]*len(others),
                                         [min_h[w.panel_key] for w in others], "vertical", gap)
                for window, rect in zip(others, rects):
                    window.setGeometry(rect)

        else:
            rects = self._grid_rectangles(bounds, wins, gap, min_w, min_h)
            for window, rect in zip(wins, rects):
                window.setGeometry(rect)

        self._after_layout()

    @classmethod
    def _grid_rectangles(cls, bounds: QRect, wins: list[_InstrumentSubWindow], gap: int,
                         min_w: dict[str, int], min_h: dict[str, int]) -> list[QRect]:
        """Stable grid in A/B/C/D/Detector order, including partial visibility sets."""
        keys = {w.panel_key for w in wins}
        if keys == {"a", "c", "d"} and len(wins) == 3:
            half_w = max(min_w["a"], round((bounds.width() - gap) * 0.34))
            half_w = min(half_w, bounds.width() - gap - min_w["d"])
            if half_w >= min_w["a"] and bounds.height() >= min_h["a"] + min_h["c"] + gap:
                left = QRect(bounds.x(), bounds.y(), half_w, bounds.height())
                right = QRect(bounds.x() + half_w + gap, bounds.y(), bounds.width() - half_w - gap, bounds.height())
                stacked = cls._rectangles(left, [1.0, 1.0], [min_h["a"], min_h["c"]], "vertical", gap)
                rects = {"a": stacked[0], "c": stacked[1], "d": right}
                return [rects[w.panel_key] for w in wins]
        if len(wins) == 2:
            return cls._rectangles(bounds, [1, 1],
                                   [min_w[w.panel_key] for w in wins], "horizontal", gap)
        if len(wins) <= 4:
            columns = 2
            rows = (len(wins) + columns - 1) // columns
            widths = cls._rectangles(bounds, [1.0] * columns, [1] * columns, "horizontal", gap)
            heights = cls._rectangles(bounds, [1.0] * rows, [1] * rows, "vertical", gap)
            ordered = sorted(wins, key=lambda window: PANEL_ORDER.index(window.panel_key))
            slots = {}
            for index, window in enumerate(ordered):
                row, column = divmod(index, columns)
                slots[window.panel_key] = QRect(
                    widths[column].x(), heights[row].y(),
                    widths[column].width(), heights[row].height(),
                )
            return [slots[window.panel_key] for window in wins]
        # Five-panel layout (A/B/C/D/Detector): a stable row-major 3×2 grid.
        count = len(wins)
        columns = 3
        rows = (count + columns - 1) // columns
        widths = cls._rectangles(bounds, [1.0] * columns, [1] * columns, "horizontal", gap)
        heights = cls._rectangles(bounds, [1.0] * rows, [1] * rows, "vertical", gap)
        rects = []
        for index, window in enumerate(wins):
            row, column = divmod(index, columns)
            cell = QRect(widths[column].x(), heights[row].y(), widths[column].width(), heights[row].height())
            rects.append(cell)
        return rects

    def _after_layout(self) -> None:
        self._viewport_size = self.viewport().size()
        self._area_size = self.size()
        self._schedule_save()

    # --------------------------------------------------------------- lifecycle
    def _queue_initial_layout(self) -> None:
        if self._initial_layout_done or self._initial_layout_pending:
            return
        self._initial_layout_pending = True
        QTimer.singleShot(0, self._run_initial_layout)

    def _run_initial_layout(self) -> None:
        self._initial_layout_pending = False
        self._layout_initial()

    def showEvent(self, event):  # noqa: N802 - Qt override
        super().showEvent(event)
        self._queue_initial_layout()

    def _layout_initial(self) -> None:
        if self._initial_layout_done or not self.isVisible():
            return
        bounds = self._bounds()
        if bounds.width() < 140 or bounds.height() < 120:
            return
        try:
            saved = load_workspace_layout_settings(self._settings_scope)
        except Exception:
            # Persisted layout is optional; a damaged settings entry must not
            # prevent the instrument geometry editor from opening.
            saved = {}
        if not isinstance(saved, dict):
            saved = {}
        choice = saved.get("layout_choice", "grid")
        self._layout_choice = choice if choice in LAYOUTS else "grid"

        visibility = saved.get("panel_visibility", {})
        if isinstance(visibility, dict):
            for key, visible in visibility.items():
                if key in self._windows:
                    window = self._windows[key]
                    window.setVisible(True if not getattr(window, "_closable", True) else bool(visible))

        restored = {}
        old_size = saved.get("viewport_size") or [bounds.width(), bounds.height()]
        try:
            sx = bounds.width() / max(1, int(old_size[0]))
            sy = bounds.height() / max(1, int(old_size[1]))
        except (ValueError, TypeError, IndexError, ZeroDivisionError):
            sx = sy = 1.0
        for key in self._windows:
            value = saved.get(f"{key}_geometry")
            if isinstance(value, (list, tuple)) and len(value) == 4:
                try:
                    x, y, width, height = map(int, value)
                    restored[key] = self._clamp(
                        QRect(round(x*sx), round(y*sy), round(width*sx), round(height*sy)), bounds
                    )
                except (TypeError, ValueError, OverflowError):
                    pass

        visible = [w for w in self._visible_windows()]
        if (int(saved.get("layout_version", 0) or 0) == LAYOUT_VERSION
                and visible and all(w.panel_key in restored for w in visible)):
            for key, rect in restored.items():
                if key in self._windows:
                    self._windows[key].setGeometry(rect)
        else:
            self._apply_layout(self._layout_choice, windows=visible)

        self._initial_layout_done = True
        self._viewport_size = self.viewport().size()
        self._area_size = self.size()
        self.layout_choice_changed.emit(self._layout_choice)
        # Synchronize all view buttons with persisted visibility.
        for key in PANEL_ORDER:
            self.panel_visibility_changed.emit(key, self.is_panel_visible(key))
        self._schedule_save()

    def _on_subwindow_closed(self, key: str) -> None:
        if self._maximized_key == key:
            self._maximized_key = None
        self._apply_layout(self._layout_choice, windows=self._visible_windows())
        self.panel_visibility_changed.emit(key, False)

    def _on_window_state_changed(self, key: str, old_state, new_state) -> None:
        window = self._windows.get(key)
        if window is None:
            return
        minimized = Qt.WindowState.WindowMinimized
        maximized = Qt.WindowState.WindowMaximized
        if new_state & maximized:
            self._maximized_key = key
            QTimer.singleShot(0, lambda panel_key=key: self._restack_panel(panel_key))
        elif old_state & maximized:
            if self._maximized_key == key:
                self._maximized_key = None
            QTimer.singleShot(0, lambda panel_key=key: self._restack_panel(panel_key))
        if bool(new_state & minimized) != bool(old_state & minimized):
            QTimer.singleShot(0, lambda panel_key=key: self._on_minimize_transition(panel_key))
        if bool(old_state & minimized) and not bool(new_state & minimized):
            QTimer.singleShot(0, lambda panel_key=key: self.panel_restored.emit(panel_key))

    def _on_minimize_transition(self, key: str) -> None:
        self.panel_visibility_changed.emit(key, self.is_panel_visible(key))
        if self._current_maximized_key() is None:
            self._apply_layout(self._layout_choice, windows=self._visible_windows())

    def _restack_panel(self, key: str) -> None:
        window = self._windows.get(key)
        if window is None or window.isHidden() or window.isMinimized():
            return
        for other in self._windows.values():
            if other is not window and not other.isHidden() and not other.isMinimized():
                other.lower()
        window.raise_()
        self.setActiveSubWindow(window)

    def _fit_after_viewport_resize(self) -> None:
        bounds = self._bounds()
        for window in self._visible_windows():
            if window.isMaximized():
                continue
            window.setGeometry(self._clamp(window.geometry(), bounds))
        self._viewport_size = self.viewport().size()
        self._area_size = self.size()
        self._schedule_save()

    def resizeEvent(self, event):  # noqa: N802 - Qt override
        old = QSize(self._area_size)
        super().resizeEvent(event)
        new = QSize(self.size())
        if not self._initial_layout_done and self.isVisible():
            self._queue_initial_layout()
        elif old.isValid() and old.width() > 0 and old.height() > 0 and new != old:
            self._resize_timer.start()
        else:
            self._area_size = new
            self._viewport_size = self.viewport().size()

    def eventFilter(self, watched, event):  # noqa: N802 - Qt override
        if watched in self._windows.values() and event.type() in (QEvent.Type.Move, QEvent.Type.Resize):
            self._schedule_save()
        return super().eventFilter(watched, event)

    @staticmethod
    def _clamp(rect: QRect, bounds: QRect) -> QRect:
        width = max(1, min(rect.width(), bounds.width()))
        height = max(1, min(rect.height(), bounds.height()))
        return QRect(
            max(bounds.x(), min(rect.x(), bounds.right()-width+1)),
            max(bounds.y(), min(rect.y(), bounds.bottom()-height+1)),
            width, height,
        )

    def _schedule_save(self, *_args) -> None:
        self._save_timer.start()

    def save_geometry(self) -> None:
        try:
            workspace = load_workspace_layout_settings(self._settings_scope)
            if not isinstance(workspace, dict):
                workspace = {}
            for key, window in self._windows.items():
                geometry = (
                    window.normalGeometry()
                    if (window.isMaximized() or window.isMinimized())
                    else window.geometry()
                )
                workspace[f"{key}_geometry"] = (
                    list(geometry.getRect()) if not window.isHidden() else None
                )
            workspace["panel_visibility"] = {
                key: self.is_panel_visible(key) for key in self._windows
            }
            workspace["layout_choice"] = self._layout_choice
            workspace["layout_version"] = LAYOUT_VERSION
            workspace["viewport_size"] = [
                max(1, self.viewport().width()), max(1, self.viewport().height())
            ]
            save_workspace_layout_settings(self._settings_scope, workspace)
        except Exception:
            # Layout persistence must never interrupt interaction or shutdown.
            pass


class LayoutPreviewButton(QToolButton):
    """Compact four-panel schematic for the workspace-layout popup."""

    def __init__(self, mode: str, label: str, parent=None, *, panel_keys=None):
        super().__init__(parent)
        self.mode = str(mode)
        self.label = str(label)
        self.panel_keys = tuple(str(key).lower() for key in (panel_keys or ("a", "b", "c", "d")))
        if not self.panel_keys or any(key not in {"a", "b", "c", "d"} for key in self.panel_keys):
            raise ValueError("panel_keys должны содержать A/B/C/D")
        self._selected = False
        self.setFixedSize(178, 62)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(self.label)

    def set_selected(self, value: bool) -> None:
        self._selected = bool(value)
        self.update()

    def paintEvent(self, event):  # noqa: N802 - Qt override
        painter = QPainter(self)
        if not painter.isActive():
            return
        palette = self.palette()
        foreground = palette.color(palette.ColorRole.Text)
        background = palette.color(palette.ColorRole.Base)
        border = palette.color(palette.ColorRole.Highlight if self._selected else palette.ColorRole.Mid)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(border, 1.5 if self._selected else 0.8))
        painter.setBrush(background)
        painter.drawRoundedRect(1, 1, self.width()-2, self.height()-2, 4, 4)

        x0, y0, width, height, gap = 7, 7, 88, 46, 3
        tile_fill = QColor(80, 145, 190, 62)

        def tile(x, y, w, h, letter):
            painter.setPen(QPen(QColor(80, 145, 190, 180), 0.75))
            painter.setBrush(tile_fill)
            painter.drawRoundedRect(int(x), int(y), max(1, int(w)), max(1, int(h)), 2, 2)
            painter.setPen(foreground)
            painter.drawText(int(x), int(y), max(1, int(w)), max(1, int(h)),
                             int(Qt.AlignmentFlag.AlignCenter), letter)

        keys = self.panel_keys
        labels = {"a": "A", "b": "B", "c": "C", "d": "3D"}
        if self.mode == "row":
            w = (width - (len(keys)-1)*gap)/len(keys)
            for i, key in enumerate(keys):
                tile(x0+i*(w+gap), y0, w, height, labels[key])
        elif self.mode == "column":
            h = (height - (len(keys)-1)*gap)/len(keys)
            for i, key in enumerate(keys):
                tile(x0, y0+i*(h+gap), width, h, labels[key])
        elif self.mode == "focus_3d" and "d" in keys and len(keys) > 1:
            others = [key for key in keys if key != "d"]
            left_w = width*0.34-gap/2
            h = (height-(len(others)-1)*gap)/len(others)
            for i, key in enumerate(others):
                tile(x0, y0+i*(h+gap), left_w, h, labels[key])
            tile(x0+left_w+gap, y0, width-left_w-gap, height, "3D")
        elif self.mode == "focus_a" and "a" in keys and len(keys) > 1:
            others = [key for key in keys if key != "a"]
            left_w = width*0.60-gap/2
            tile(x0, y0, left_w, height, "A")
            h = (height-(len(others)-1)*gap)/len(others)
            for i, key in enumerate(others):
                tile(x0+left_w+gap, y0+i*(h+gap), width-left_w-gap, h, labels[key])
        elif set(keys) == {"a", "c", "d"}:
            left_w = width*0.34-gap/2
            h = (height-gap)/2
            tile(x0, y0, left_w, h, "A")
            tile(x0, y0+h+gap, left_w, h, "C")
            tile(x0+left_w+gap, y0, width-left_w-gap, height, "3D")
        else:  # balanced 2x2 grid for the original A/B/C/D workspace
            w = (width-gap)/2
            h = (height-gap)/2
            for i, key in enumerate(keys):
                tile(x0+(i%2)*(w+gap), y0+(i//2)*(h+gap), w, h, labels[key])

        painter.setPen(foreground)
        painter.drawText(101, 5, 73, 52,
                         int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap),
                         self.label)
        painter.end()


class InstrumentWorkspaceWidget(QWidget):
    """Toolbar + five MDI views and a resizable, session-scoped Scans strip."""

    scan_capture_requested = pyqtSignal()
    restore_scan_requested = pyqtSignal(str)
    beam_appearance_changed = pyqtSignal(dict)
    reciprocal_space_options_changed = pyqtSignal(dict)
    reciprocal_pose_apply_requested = pyqtSignal(dict)
    reciprocal_pose_restore_requested = pyqtSignal()
    detector_compute_requested = pyqtSignal()
    detector_geometry_changed = pyqtSignal(object)
    detector_full_calculation_requested = pyqtSignal()
    detector_scan_requested = pyqtSignal()

    def __init__(self, geometry, parent=None):
        super().__init__(parent)
        self.setObjectName("InstrumentWorkspaceWidget")
        self._theme = resolve_theme(self)
        self._geometry = geometry
        self._view_panels: dict[str, QWidget] = {}
        self._window_buttons: dict[str, QToolButton] = {}
        self._layout_previews: dict[str, LayoutPreviewButton] = {}
        self._scan_panel_last_height = 176
        self._scan_session = None
        self._vtk_shutdown = False
        self._pending_beam_appearance = None
        self._pending_beam_appearance_scene = None
        self._pending_beam_appearance_tools = None
        self._beam_appearance_timer = QTimer(self)
        self._beam_appearance_timer.setSingleShot(True)
        self._beam_appearance_timer.setInterval(45)
        self._beam_appearance_timer.timeout.connect(self._flush_toolbar_beam_appearance)

        # Create the MDI area before wiring toolbar actions to its bound methods.
        # Accessing self.mdi_area in clicked.connect(...) evaluates the attribute
        # immediately (unlike the deferred lambda used for panel visibility).
        self.mdi_area = InstrumentMdiArea(self)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)

        toolbar = QWidget(self)
        toolbar.setObjectName("InstrumentWorkspaceToolbar")
        row = QHBoxLayout(toolbar)
        row.setContentsMargins(3, 1, 3, 1)
        row.setSpacing(3)

        for key, label, tooltip in (
            ("a", "A", "Показать или скрыть боковой вид X–Z"),
            ("b", "B", "Показать или скрыть вид по оси пучка Y–Z"),
            ("c", "C", "Показать или скрыть вид сверху X–Y"),
            ("d", "3D", "Показать или скрыть интерактивную трёхмерную сцену"),
            ("e", "Detector", "Открыть модельную проекцию первичного пучка на 2D-матрице"),
        ):
            button = QToolButton(toolbar)
            button.setText(label)
            button.setCheckable(True)
            button.setChecked(key != "e")
            button.setAutoRaise(True)
            button.setFixedHeight(25)
            button.setToolTip(tooltip)
            button.toggled.connect(lambda visible, panel_key=key: self.mdi_area.show_panel(panel_key, visible))
            row.addWidget(button)
            self._window_buttons[key] = button

        self.layout_button = QToolButton(toolbar)
        self.layout_button.setText("Схема ▦")
        self.layout_button.setToolTip("Выбрать схему расположения четырёх окон")
        self.layout_button.setAutoRaise(True)
        self.layout_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.layout_menu = QMenu(self.layout_button)
        self.layout_button.setMenu(self.layout_menu)
        row.addWidget(self.layout_button)

        self.arrange_button = QToolButton(toolbar)
        self.arrange_button.setText("Выровнять")
        self.arrange_button.setAutoRaise(True)
        self.arrange_button.setToolTip("Расположить видимые окна по выбранной схеме")
        self.arrange_button.clicked.connect(self.mdi_arrange)
        row.addWidget(self.arrange_button)

        self.maximize_button = QToolButton(toolbar)
        self.maximize_button.setText("Макс.")
        self.maximize_button.setAutoRaise(True)
        self.maximize_button.setToolTip("Развернуть активный вид на всю рабочую область")
        self.maximize_button.clicked.connect(self.mdi_area.maximize_active)
        row.addWidget(self.maximize_button)

        self.restore_button = QToolButton(toolbar)
        self.restore_button.setText("Восст.")
        self.restore_button.setAutoRaise(True)
        self.restore_button.setToolTip("Восстановить обычный размер активного окна")
        self.restore_button.clicked.connect(self.mdi_area.restore_active)
        row.addWidget(self.restore_button)

        self.windows_button = QToolButton(toolbar)
        self.windows_button.setText("Окна ▾")
        self.windows_button.setAutoRaise(True)
        self.windows_menu = QMenu(self.windows_button)
        self.windows_button.setMenu(self.windows_menu)
        self.windows_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.windows_button.setToolTip(
            "Показать/скрыть окна, свернуть, восстановить, развернуть активный вид или разложить каскадом. "
            "Окна перемещаются внутри правой рабочей области."
        )
        row.addWidget(self.windows_button)

        self.scans_toggle_button = QToolButton(toolbar)
        self.scans_toggle_button.setObjectName("instrumentScansPanelToggle")
        self.scans_toggle_button.setText("Scans")
        self.scans_toggle_button.setCheckable(True)
        self.scans_toggle_button.setChecked(False)
        self.scans_toggle_button.setAutoRaise(True)
        self.scans_toggle_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.scans_toggle_button.setIconSize(QSize(15, 15))
        self.scans_toggle_button.setIcon(svg_icon(ICON_DIR / "scan_filmstrip.svg", widget=self.scans_toggle_button))
        self.scans_toggle_button.setToolTip(
            "Показать или скрыть нижнюю ленту геометрических снимков детектора"
        )
        self.scans_toggle_button.toggled.connect(self.set_scans_visible)
        row.addWidget(self.scans_toggle_button)
        row.addStretch(1)

        from PyQt6.QtWidgets import QWidgetAction
        for mode, label in (
            ("grid", "Сетка · все видимые окна"),
            ("focus_3d", "3D крупно · A/B/C слева"),
            ("focus_a", "Вид A крупно · остальные справа"),
            ("row", "Все окна в один ряд"),
            ("column", "Все окна в один столбец"),
        ):
            preview = LayoutPreviewButton(mode, label, self.layout_menu)
            action = QWidgetAction(self.layout_menu)
            action.setDefaultWidget(preview)
            self.layout_menu.addAction(action)
            preview.clicked.connect(lambda _checked=False, choice=mode: self.choose_layout(choice))
            self._layout_previews[mode] = preview

        root.addWidget(toolbar)

        # Scans is deliberately outside QMdiArea: it spans the complete right
        # work area and can be resized independently without changing the A/B/C/D
        # MDI layout or adding a fifth pseudo-window to its persistence model.
        self.content_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.content_splitter.setObjectName("instrumentWorkspaceVerticalSplitter")
        self.content_splitter.setChildrenCollapsible(False)
        self.content_splitter.addWidget(self.mdi_area)
        from .scan_widgets import ScanFilmstripWidget
        self.scans_panel = ScanFilmstripWidget(self.content_splitter)
        self.scans_panel.setMinimumHeight(112)
        self.content_splitter.addWidget(self.scans_panel)
        self.scans_panel.hide()
        self.content_splitter.setStretchFactor(0, 1)
        self.content_splitter.setStretchFactor(1, 0)
        self.content_splitter.splitterMoved.connect(self._remember_scans_panel_height)
        root.addWidget(self.content_splitter, 1)
        self.scans_panel.restore_configuration_requested.connect(self.restore_scan_requested.emit)

        self._create_view_panels(geometry)
        self._create_windows_menu()

        self.mdi_area.panel_visibility_changed.connect(self._on_panel_visibility_changed)
        self.mdi_area.layout_choice_changed.connect(self._sync_layout_previews)
        self._style_toolbar()
        self._sync_layout_previews(self.mdi_area.layout_choice)

    def set_scan_session(self, session) -> None:
        """Attach the main-window-owned in-memory scan collection."""
        self._scan_session = session
        self.scans_panel.set_session(session)

    def refresh_scans(self, *, show: bool = False) -> None:
        """Refresh the filmstrip after capture/import/rename/delete."""
        self.scans_panel.refresh()
        if show:
            self.set_scans_visible(True)

    def set_scans_visible(self, visible: bool) -> None:
        visible = bool(visible)
        if visible:
            self.scans_panel.show()
            sizes = self.content_splitter.sizes()
            total = sum(sizes) if sizes else self.content_splitter.height()
            if total < 220:
                QTimer.singleShot(0, self._apply_scans_splitter_sizes)
            else:
                target = min(max(112, self._scan_panel_last_height), max(112, int(total * 0.42)))
                self.content_splitter.setSizes([max(160, total - target), target])
        else:
            sizes = self.content_splitter.sizes()
            if len(sizes) > 1 and sizes[1] >= 100:
                self._scan_panel_last_height = int(sizes[1])
            self.scans_panel.hide()
        self.scans_toggle_button.blockSignals(True)
        self.scans_toggle_button.setChecked(visible)
        self.scans_toggle_button.blockSignals(False)

    def _apply_scans_splitter_sizes(self) -> None:
        if not self.scans_panel.isVisible():
            return
        total = max(220, self.content_splitter.height())
        target = min(max(112, self._scan_panel_last_height), max(112, int(total * 0.42)))
        self.content_splitter.setSizes([max(160, total - target), target])

    def _remember_scans_panel_height(self, _position: int, _index: int) -> None:
        sizes = self.content_splitter.sizes()
        if len(sizes) > 1 and sizes[1] >= 100:
            self._scan_panel_last_height = int(sizes[1])

    def restore_scans_panel_state(self, *, visible: bool, height: int | None = None) -> None:
        if height is not None:
            try:
                self._scan_panel_last_height = max(112, min(520, int(height)))
            except (TypeError, ValueError, OverflowError):
                self._scan_panel_last_height = 176
        if visible:
            self.set_scans_visible(True)

    def scans_panel_height(self) -> int:
        sizes = self.content_splitter.sizes()
        if self.scans_panel.isVisible() and len(sizes) > 1 and sizes[1] >= 100:
            return int(sizes[1])
        return int(self._scan_panel_last_height)

    def _create_view_panels(self, geometry) -> None:
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from PyQt6.QtWidgets import QSizePolicy, QVBoxLayout
        from .plot_interaction import InstrumentCanvasInteraction
        from .plotting import make_panel_figure
        from .tools_widget import InstrumentPlotToolsWidget

        class _InstrumentFigureCanvas(FigureCanvasQTAgg):
            """QTAgg canvas that routes wheel gestures to the panel interaction."""

            interaction = None

            def wheelEvent(self, event):  # noqa: N802 - Qt override
                interaction = self.interaction
                if interaction is not None and interaction.handle_qt_wheel_event(event):
                    event.accept()
                    return
                super().wheelEvent(event)

        def _create_vtk_canvas(parent):
            """Create a tracked QVTK widget; leave A/B/C usable if VTK is absent."""
            try:
                import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
                import vtkmodules.vtkInteractionStyle  # noqa: F401
                from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
                import vtkmodules.qt as vtk_qt
                vtk_qt.PyQtImpl = "PyQt6"
                from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor
                from .vtk_scene import InstrumentKinematicsVTKScene

                def _rebase_vtk_mouse_move(interactor, previous_position):
                    if interactor is None or previous_position is None:
                        return None
                    try:
                        style = interactor.GetInteractorStyle()
                        if style is None or int(style.GetState()) == 0:
                            return None
                        current = tuple(map(int, interactor.GetEventPosition()))
                        interactor.SetLastEventPosition(*map(int, previous_position))
                        return current
                    except Exception:
                        return None

                class _TrackedQVTK(QVTKRenderWindowInteractor):
                    """VTK camera widget with robust drag deltas on high-DPI Qt."""

                    def __init__(self, widget_parent=None):
                        super().__init__(widget_parent)
                        self._roc_mouse_move_dispatch = False
                        self._roc_drag_previous_vtk_position = None
                        self._roc_finalized = False
                        self._roc_resources_finalized = False
                        self._roc_reciprocal_click_callback = None

                    def set_reciprocal_click_callback(self, callback):
                        """Install the workspace-owned double-click selection handler."""
                        self._roc_reciprocal_click_callback = callback

                    def _setEventInformation(self, x, y, ctrl, shift, key, repeat=0, keysum=None):
                        if self._roc_finalized or self._roc_resources_finalized:
                            return
                        super()._setEventInformation(x, y, ctrl, shift, key, repeat, keysum)
                        if self._roc_mouse_move_dispatch:
                            self._roc_drag_previous_vtk_position = _rebase_vtk_mouse_move(
                                self._Iren, self._roc_drag_previous_vtk_position,
                            )

                    def TimerEvent(self):
                        # QTimer may already have a queued timeout when shutdown
                        # starts. Never forward it into a finalized native interactor.
                        if not self._roc_finalized and not self._roc_resources_finalized:
                            super().TimerEvent()

                    def paintEvent(self, event):
                        # QVTK's implementation calls Interactor.Render() directly.
                        # A queued paint after RenderWindow.Finalize() is unsafe.
                        if self._roc_finalized or self._roc_resources_finalized:
                            event.accept()
                            return
                        super().paintEvent(event)

                    def resizeEvent(self, event):
                        # QVTK's base resize handler calls SetSize/ConfigureEvent
                        # on native VTK objects; ignore queued resize events after
                        # teardown has begun.
                        if self._roc_finalized or self._roc_resources_finalized:
                            event.accept()
                            return
                        super().resizeEvent(event)

                    def wheelEvent(self, event):
                        if self._roc_finalized or self._roc_resources_finalized:
                            event.accept()
                            return
                        super().wheelEvent(event)

                    def enterEvent(self, event):
                        if self._roc_finalized or self._roc_resources_finalized:
                            event.accept()
                            return
                        super().enterEvent(event)

                    def leaveEvent(self, event):
                        if self._roc_finalized or self._roc_resources_finalized:
                            event.accept()
                            return
                        super().leaveEvent(event)

                    def keyPressEvent(self, event):
                        if self._roc_finalized or self._roc_resources_finalized:
                            event.accept()
                            return
                        super().keyPressEvent(event)

                    def keyReleaseEvent(self, event):
                        if self._roc_finalized or self._roc_resources_finalized:
                            event.accept()
                            return
                        super().keyReleaseEvent(event)

                    def CursorChangedEvent(self, obj, event):
                        if not self._roc_finalized and not self._roc_resources_finalized:
                            super().CursorChangedEvent(obj, event)

                    def ShowCursor(self):
                        if not self._roc_finalized and not self._roc_resources_finalized:
                            super().ShowCursor()

                    def mousePressEvent(self, event):
                        if self._roc_finalized:
                            event.accept()
                            return
                        self._roc_drag_previous_vtk_position = None
                        style = None
                        try:
                            style = self._Iren.GetInteractorStyle() if self._Iren is not None else None
                            if style is not None and int(style.GetState()) != 0:
                                style.StopState()
                                style.ReleaseFocus()
                        except Exception:
                            # A stale VTK drag state must not block a fresh Qt press.
                            style = None
                        super().mousePressEvent(event)
                        try:
                            if style is not None and int(style.GetState()) != 0:
                                self._roc_drag_previous_vtk_position = tuple(
                                    map(int, self._Iren.GetEventPosition())
                                )
                        except Exception:
                            self._roc_drag_previous_vtk_position = None

                    def mouseDoubleClickEvent(self, event):
                        """Select reciprocal nodes only on an explicit double-click.

                        QVTKRenderWindowInteractor does not override Qt's
                        mouseDoubleClickEvent. Its mousePressEvent does,
                        however, recognize MouseButtonDblClick and forwards
                        repeat=1 into vtkRenderWindowInteractor. Calling that
                        base handler here preserves VTK's native camera/event
                        state while making selection a deliberate gesture.
                        Ordinary mousePressEvent remains camera-only.
                        """
                        if self._roc_finalized or self._roc_resources_finalized:
                            event.accept()
                            return
                        self._roc_drag_previous_vtk_position = None
                        super().mousePressEvent(event)
                        if event.button() == Qt.MouseButton.LeftButton:
                            callback = self._roc_reciprocal_click_callback
                            if callable(callback):
                                try:
                                    callback(event)
                                except Exception:
                                    logger.exception(
                                        "Ошибка обработки двойного щелчка по узлу обратной решётки"
                                    )

                    def mouseMoveEvent(self, event):
                        if self._roc_finalized:
                            event.accept()
                            return
                        self._roc_mouse_move_dispatch = True
                        try:
                            super().mouseMoveEvent(event)
                        finally:
                            self._roc_mouse_move_dispatch = False

                    def mouseReleaseEvent(self, event):
                        if self._roc_finalized:
                            event.accept()
                            return
                        try:
                            super().mouseReleaseEvent(event)
                        finally:
                            self._roc_drag_previous_vtk_position = None

                    def leaveEvent(self, event):
                        try:
                            QToolTip.hideText()
                        except RuntimeError:
                            pass
                        super().leaveEvent(event)

                    def prepare_for_shutdown(self):
                        """Stop Qt-driven VTK timer callbacks before scene destruction."""
                        if self._roc_finalized:
                            return
                        self._roc_finalized = True
                        try:
                            timer = getattr(self, "_Timer", None)
                            if timer is not None:
                                timer.stop()
                        except RuntimeError:
                            pass
                        try:
                            self.setUpdatesEnabled(False)
                        except RuntimeError:
                            pass

                    def finalize_vtk_resources(self):
                        """Release interactor and OpenGL render window exactly once."""
                        if self._roc_resources_finalized:
                            return
                        # Set the guard before touching native VTK objects: an
                        # event or QObject callback re-entering teardown must not
                        # call RenderWindow.Finalize() a second time.
                        self._roc_resources_finalized = True
                        self.prepare_for_shutdown()
                        interactor = getattr(self, "_Iren", None)
                        if interactor is not None:
                            try:
                                style = interactor.GetInteractorStyle()
                                if style is not None:
                                    try:
                                        style.StopState()
                                    except Exception:
                                        pass
                                    try:
                                        style.ReleaseFocus()
                                    except Exception:
                                        pass
                                interactor.Disable()
                            except Exception:
                                pass
                            try:
                                interactor.TerminateApp()
                            except Exception:
                                pass
                        try:
                            render_window = self.GetRenderWindow()
                            if render_window is not None:
                                render_window.Finalize()
                        except Exception:
                            pass

                    def closeEvent(self, event):
                        # QVTKRenderWindowInteractor.closeEvent() calls its own
                        # RenderWindow.Finalize().  The workspace owns teardown
                        # and has already finalized the same native window in
                        # shutdown_vtk(); calling the base implementation here
                        # would finalize it twice and can crash in OpenGL drivers.
                        # Closing/hiding the 3D subwindow alone must not destroy
                        # the workspace-owned scene; the resources remain reusable.
                        if self._roc_finalized or self._roc_resources_finalized:
                            event.accept()
                            return
                        event.accept()

                canvas = _TrackedQVTK(parent)
                from roc_mcs.gui.components.qt_window_utils import point_sized_font
                canvas.setFont(point_sized_font(parent, fallback=9.0))
                canvas.setObjectName("instrumentKinematicsVTKCanvas")
                canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                canvas.setMouseTracking(True)
                canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                canvas.setMinimumSize(0, 0)
                render_window = canvas.GetRenderWindow()
                # Configure the OpenGL framebuffer before Initialize() creates
                # the context. This is required for reliable transparent beam
                # volumes and depth peeling on supported drivers.
                render_window.SetAlphaBitPlanes(1)
                render_window.SetMultiSamples(0)
                canvas.Initialize()
                interactor = canvas._Iren
                interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
                scene = InstrumentKinematicsVTKScene(
                    render_window, interactor, geometry, theme=self._theme,
                )
                return canvas, scene, None
            except Exception as exc:
                message = QLabel(
                    "Интерактивная 3D-сцена недоступна.\n"
                    "Требуется совместимая сборка VTK для Qt 6.\n\n"
                    f"{type(exc).__name__}: {exc}", parent,
                )
                message.setObjectName("instrumentVTKUnavailable")
                message.setWordWrap(True)
                message.setAlignment(Qt.AlignmentFlag.AlignCenter)
                message.setMinimumSize(0, 0)
                message.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                return message, None, exc

        specs = (("a", "A · ВИД СБОКУ"), ("b", "B · ПО ОСИ ПУЧКА"),
                 ("c", "C · ВИД СВЕРХУ"), ("d", "D · ИНТЕРАКТИВНАЯ 3D-СЦЕНА"))
        for key, title in specs:
            panel = QWidget(self.mdi_area)
            panel.setObjectName(f"instrumentViewPanel_{key}")
            panel.setAutoFillBackground(True)
            panel.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
            layout = QVBoxLayout(panel)
            # Panel margins are intentionally almost zero; all plot whitespace
            # is controlled by the figure layout in plotting.py.
            layout.setContentsMargins(1, 1, 1, 1)
            layout.setSpacing(0)

            tools = InstrumentPlotToolsWidget(
                include_orientation=(key == "d"), capture_enabled=(key == "d"), parent=panel,
            )
            if key == "d":
                tools.scan_capture_requested.connect(self.scan_capture_requested.emit)
            layout.addWidget(tools, 0)
            panel.tools_widget = tools
            panel.panel_title = title
            panel.interaction = None
            panel.scene = None
            panel.reciprocal_hover_observer_id = None
            panel.reciprocal_hover_last_pick_time = 0.0
            panel.reciprocal_hover_last_key = None

            if key in {"a", "b", "c"}:
                figure = make_panel_figure(geometry, key, theme=self._theme)
                canvas = _InstrumentFigureCanvas(figure)
                canvas.setObjectName(f"instrumentCanvas_{key}")
                canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
                canvas.setAutoFillBackground(True)
                layout.addWidget(canvas, 1)
                interaction = InstrumentCanvasInteraction(canvas, key)
                canvas.interaction = interaction
                tools.reset_view_requested.connect(interaction.reset_view)
                panel.figure = figure
                panel.interaction = interaction
            else:
                canvas, scene, vtk_error = _create_vtk_canvas(panel)
                layout.addWidget(canvas, 1)
                tools.set_scene_available(scene is not None)
                if scene is not None:
                    tools.reset_view_requested.connect(scene.fit_view)
                    tools.camera_axis_direction_requested.connect(scene.set_camera_axis)
                    tools.perspective_view_requested.connect(scene.set_isometric_view)
                    if tools.sample_visibility_button is not None:
                        tools.sample_visibility_changed.connect(scene.set_sample_visible)
                    panel.scene = scene
                    if hasattr(canvas, "set_reciprocal_click_callback"):
                        canvas.set_reciprocal_click_callback(
                            lambda event, target_panel=panel: self._on_reciprocal_node_click(
                                target_panel,
                                control_pressed=bool(
                                    event.modifiers() & Qt.KeyboardModifier.ControlModifier
                                ),
                            )
                        )
                    tools.beam_appearance_changed.connect(
                        lambda values, vtk_scene=scene, toolbar=tools:
                        self._queue_toolbar_beam_appearance(values, vtk_scene, toolbar)
                    )
                    tools.reciprocal_space_changed.connect(
                        lambda values, vtk_scene=scene, toolbar=tools:
                        self._apply_reciprocal_space_options(values, vtk_scene, toolbar)
                    )
                    tools.reciprocal_pose_apply_requested.connect(
                        self.reciprocal_pose_apply_requested.emit
                    )
                    tools.reciprocal_pose_restore_requested.connect(
                        self.reciprocal_pose_restore_requested.emit
                    )
                    scene.set_beam_appearance(tools.beam_appearance)
                    panel.reciprocal_hover_observer_id = scene.interactor.AddObserver(
                        "MouseMoveEvent",
                        lambda caller, event, target_panel=panel:
                        self._on_reciprocal_space_hover(target_panel),
                        0.08,
                    )
                    panel.destroyed.connect(
                        lambda _object=None, vtk_scene=scene: vtk_scene.finalize()
                    )
                else:
                    panel.vtk_error = vtk_error
                panel.figure = None  # The interactive D panel is no longer Matplotlib.
            panel.canvas = canvas
            panel.setMinimumSize(200, 145)
            self._view_panels[key] = panel
            self.mdi_area.add_panel(key, panel, title=title, initial_visible=True)

        # E is a separate physical 2-D detector view.  It starts hidden to keep
        # the historical A/B/C/3D workspace fast and visually unchanged.
        from .detector_panel import ModelledDetectorPanel
        detector_panel = ModelledDetectorPanel(self.mdi_area)
        detector_panel.scan_requested.connect(self.detector_scan_requested.emit)
        detector_panel.full_calculation_requested.connect(self.detector_full_calculation_requested.emit)
        detector_panel.tools_widget = detector_panel.tools_widget  # common toolbar/theme hook
        detector_panel.panel_title = PANEL_TITLES["e"]
        detector_panel.scene = None
        detector_panel.figure = detector_panel.figure
        detector_panel.canvas = detector_panel.canvas
        self.detector_panel = detector_panel
        self._view_panels["e"] = detector_panel
        self.mdi_area.add_panel("e", detector_panel, title=PANEL_TITLES["e"], initial_visible=False)

    def _create_windows_menu(self) -> None:
        self.windows_menu.clear()
        actions = (
            ("Показать все окна", self.mdi_area.show_all),
            ("Скрыть все окна", self.mdi_area.hide_all),
            ("Свернуть все окна", self.mdi_area.minimize_all),
            ("Восстановить все окна и выровнять", self.mdi_area.restore_all),
            ("Развернуть активное окно", self.mdi_area.maximize_active),
            ("Восстановить активное окно", self.mdi_area.restore_active),
            ("Разложить каскадом", self.mdi_area.cascade),
        )
        for text, callback in actions:
            action = QAction(text, self.windows_menu)
            action.triggered.connect(lambda _checked=False, slot=callback: slot())
            self.windows_menu.addAction(action)

    def choose_layout(self, mode: str) -> None:
        self.mdi_area.set_layout_choice(mode)
        self._sync_layout_previews(mode)
        self.layout_menu.close()

    def mdi_arrange(self) -> None:
        self.mdi_area.arrange()

    def _prepare_panel_figures(self, geometry, theme: str):
        """Build a full replacement set before touching any visible canvas."""
        from .plotting import (
            apply_panel_view_limits, capture_panel_view_limits, make_panel_figure,
            panel_view_was_adjusted,
        )

        prepared = {}
        try:
            for key in ("a", "b", "c"):
                panel = self._view_panels[key]
                old_figure = panel.figure
                saved_view_limits = None
                if old_figure.axes:
                    old_ax = old_figure.axes[0]
                    old_limits = capture_panel_view_limits(old_ax, key)
                    old_defaults = getattr(old_ax, "_instrument_default_view_limits", None)
                    if panel_view_was_adjusted(old_limits, old_defaults):
                        saved_view_limits = old_limits

                new_figure = make_panel_figure(geometry, key, theme=theme)
                if new_figure.axes and saved_view_limits is not None:
                    apply_panel_view_limits(new_figure.axes[0], key, saved_view_limits)
                prepared[key] = (panel, old_figure, new_figure)
        except Exception:
            # Release figures built before a later panel failed. Visible canvases
            # have not yet been touched, so the previous complete workspace lives on.
            for _panel, _old_figure, new_figure in prepared.values():
                new_figure.clear()
            raise
        return prepared

    @staticmethod
    def _install_panel_figures(prepared) -> None:
        """Swap every canvas only after all replacement figures rendered successfully."""
        for panel, _old_figure, new_figure in prepared.values():
            panel.canvas.figure = new_figure
            new_figure.set_canvas(panel.canvas)
            panel.figure = new_figure

        for panel, old_figure, new_figure in prepared.values():
            panel.canvas.draw_idle()
            old_figure.clear()

    def update_geometry(self, geometry) -> None:
        # Prepare every numerical renderer before mutating any visible panel.
        # The VTK scene commits first; A/B/C replacement is then a no-fail swap.
        prepared = self._prepare_panel_figures(geometry, self._theme)
        vtk_prepared = None
        scene = self._view_panels["d"].scene
        if scene is not None:
            vtk_prepared = scene.prepare(geometry, self._theme)
        if scene is not None and vtk_prepared is not None:
            scene.commit(vtk_prepared, preserve_camera=True)
            # Keep the selected HKL attached to the updated crystal pose and
            # refresh its ψ/ω guidance rather than leaving stale hover data.
            panel = self._view_panels.get("d")
            tools = getattr(panel, "tools_widget", None) if panel is not None else None
            if tools is not None:
                tools.set_reciprocal_node_selection(
                    scene.selected_reciprocal_node_info(),
                    selected_count=scene.selected_reciprocal_node_count,
                )
        self._install_panel_figures(prepared)
        self._geometry = geometry
        self.detector_geometry_changed.emit(geometry)

    @property
    def reciprocal_space_options(self) -> dict:
        panel = self._view_panels.get("d")
        tools = getattr(panel, "tools_widget", None) if panel is not None else None
        return tools.reciprocal_space_options if tools is not None else {}

    def set_reciprocal_space_options(self, values: dict | None) -> None:
        """Restore validated reciprocal-view preferences without changing geometry."""
        from roc_mcs.gui.instrument_kinematics.reciprocal_space_options import (
            normalize_reciprocal_space_options,
        )
        normalized = normalize_reciprocal_space_options(values)
        panel = self._view_panels.get("d")
        if panel is None:
            return
        scene = getattr(panel, "scene", None)
        tools = getattr(panel, "tools_widget", None)
        previous = scene.reciprocal_space_options if scene is not None else None
        try:
            if scene is not None:
                scene.set_reciprocal_space_options(normalized)
            if tools is not None:
                tools.set_reciprocal_space_options(normalized, emit=False)
        except Exception:
            if scene is not None and previous is not None:
                try:
                    scene.set_reciprocal_space_options(previous)
                except Exception:
                    pass
            raise

    @property
    def beam_appearance(self) -> dict:
        panel = self._view_panels.get("d")
        tools = getattr(panel, "tools_widget", None) if panel is not None else None
        return tools.beam_appearance if tools is not None else {}

    def _queue_toolbar_beam_appearance(self, values: dict, scene, tools) -> None:
        """Coalesce rapid slider drags into bounded VTK scene rebuilds."""
        if self._vtk_shutdown:
            return
        self._pending_beam_appearance = dict(values or {})
        self._pending_beam_appearance_scene = scene
        self._pending_beam_appearance_tools = tools
        self._beam_appearance_timer.start()

    def _flush_toolbar_beam_appearance(self) -> None:
        values = self._pending_beam_appearance
        scene = self._pending_beam_appearance_scene
        tools = self._pending_beam_appearance_tools
        self._pending_beam_appearance = None
        self._pending_beam_appearance_scene = None
        self._pending_beam_appearance_tools = None
        if values is not None and scene is not None and tools is not None:
            self._apply_toolbar_beam_appearance(values, scene, tools)

    def _apply_toolbar_beam_appearance(self, values: dict, scene, tools) -> None:
        """Apply live toolbar changes without allowing a VTK error to escape a Qt slot."""
        previous = scene.beam_appearance
        try:
            scene.set_beam_appearance(values)
        except Exception as exc:
            tools.set_beam_appearance(previous, emit=False)
            try:
                tools.setToolTip(
                    "Не удалось применить оформление лучей; сохранено предыдущее. "
                    f"{type(exc).__name__}: {exc}"
                )
            except RuntimeError:
                pass
            return
        self.beam_appearance_changed.emit(tools.beam_appearance)

    def _apply_reciprocal_space_options(self, values: dict, scene, tools) -> None:
        """Apply reciprocal-space view options without disturbing the live scene."""
        previous = scene.reciprocal_space_options
        try:
            scene.set_reciprocal_space_options(values)
        except Exception as exc:
            tools.set_reciprocal_space_options(previous, emit=False)
            try:
                tools.setToolTip(
                    "Не удалось обновить обратное пространство; сохранены прежние настройки. "
                    f"{type(exc).__name__}: {exc}"
                )
            except RuntimeError:
                pass
            return
        self.reciprocal_space_options_changed.emit(scene.reciprocal_space_options)
        panel = self._view_panels.get("d")
        if panel is not None:
            panel.reciprocal_hover_last_key = None
            options = scene.reciprocal_space_options
            if not options.get("visible", False) or not options.get("show_nodes", False):
                try:
                    scene.set_selected_reciprocal_node(None)
                except Exception:
                    pass
                panel.tools_widget.set_reciprocal_node_selection(None, selected_count=0)
            else:
                panel.tools_widget.set_reciprocal_node_selection(
                    scene.selected_reciprocal_node_info(),
                    selected_count=scene.selected_reciprocal_node_count,
                )
        QToolTip.hideText()

    @staticmethod
    def _reciprocal_hover_html(info: dict) -> str:
        """Create a compact, explicitly geometric HKL/motor tooltip."""
        h, k, l = info["hkl"]
        hkl = f"({int(h)} {int(k)} {int(l)})"
        residual = float(info["ewald_signed_distance_Ainv"])
        relative = float(info["ewald_relative_residual"])
        if bool(info["is_on_ewald"]):
            ewald_label = "вблизи сферы · в допуске отображения"
            ewald_color = "#269C91"
        else:
            ewald_label = "вне допуска сферы"
            ewald_color = "#87939A"
        selected = bool(info.get("is_configured_reflection"))
        selected_line = (
            '<div style="color:#D89A42; font-weight:600;">Выбранный конфигурацией рефлекс</div>'
            if selected else ""
        )
        occluded_line = (
            '<div style="color:#C47A45; font-weight:600;">Узел скрыт непрозрачной деталью установки; показан призрачным маркером.</div>'
            if info.get("is_occluded_by_hardware") else ""
        )
        parts = [
            '<div style="white-space:nowrap; padding:3px 5px;">',
            f'<div style="font-size:14px; font-weight:600;">hkl {hkl}</div>',
            selected_line,
            f'<div style="color:#888;">d = {float(info["d_spacing_A"]):.6g} Å</div>',
            f'<div style="color:{ewald_color};">{ewald_label}</div>',
            f'<div style="color:#888;">Δ<sub>E</sub> = {residual:+.4g} Å⁻¹ '
            f'Δ<sub>E</sub>/k = {relative:+.3g}</div>',
        ]
        guidance = info.get("motor_guidance")
        if guidance is not None:
            parts.append('<hr style="border:0; border-top:1px solid #888; margin:4px 0;">')
            parts.append(
                '<div style="font-weight:600;">Ориентация для заданного азимута</div>'
                f'<div>ψ → {guidance.target_psi_deg:+.4f}° '
                f'({guidance.delta_psi_deg:+.4f}°)</div>'
                f'<div>ω → {guidance.target_omega_deg:+.4f}° '
                f'({guidance.delta_omega_deg:+.4f}°)</div>'
                f'<div style="color:#888;">φ = {guidance.diffraction_azimuth_deg:+.3f}°; '
                f'2θ = {guidance.two_theta_deg:.4f}°; '
                f'ошибка ориентации = {guidance.orientation_error_deg:.4g}°</div>'
            )
            if not guidance.orientation_reachable:
                parts.append('<div style="color:#C47A45;">Оси ψ/ω: показано ближайшее положение, точное недостижимо.</div>')
            if not guidance.surface_path_compatible:
                parts.append('<div style="color:#C47A45;">Предупреждение: путь через срез несовместим с режимом.</div>')
        elif info.get("guidance_error"):
            parts.append(
                '<div style="color:#C47A45;">Решение моторов недоступно: '
                f'{str(info["guidance_error"])}</div>'
            )
        parts.append(
            '<div style="color:#888; margin-top:3px;">Подсказка по ψ/ω для заданного φ. '
            'Не является командой моторам или гарантией попадания в пиксель.</div>'
        )
        parts.append('</div>')
        return ''.join(parts)

    def _on_reciprocal_node_click(self, panel, *, control_pressed: bool = False) -> None:
        """Select a reciprocal node from an explicit QVTK left double-click.

        QVTK first forwards the Qt double-click press into the VTK interactor;
        this callback then uses the resulting HiDPI-correct display coordinates.
        Ordinary single clicks remain reserved for camera interaction.
        """
        if self._vtk_shutdown:
            return
        scene = getattr(panel, "scene", None)
        tools = getattr(panel, "tools_widget", None)
        if scene is None or tools is None:
            return
        try:
            position = scene.interactor.GetEventPosition()
            x, y = int(position[0]), int(position[1])
            candidate = scene.pick_reciprocal_node_at_display(
                float(x), float(y), hit_radius_px=20.0,
            )
            if candidate is None:
                # Preserve the last selection on empty-space clicks.  A short
                # diagnostic makes it clear that the click reached this handler
                # but no visible reciprocal node was under the pointer.
                if scene.selected_reciprocal_node_info() is None:
                    QToolTip.showText(
                        QCursor.pos(),
                        "Узел не обнаружен. Выполните двойной щелчок ближе к центру маркера; "
                        "для узлов за аппаратурой включите отображение скрытых узлов.",
                        panel.canvas,
                    )
                return
            info = scene.set_selected_reciprocal_node(
                candidate, additive=bool(control_pressed),
            )
            tools.set_reciprocal_node_selection(
                info, selected_count=scene.selected_reciprocal_node_count,
            )
            if scene._render_window is not None:
                scene._render_window.Render()
            panel.reciprocal_hover_last_key = None
            if info is not None:
                QToolTip.showText(
                    QCursor.pos(),
                    self._reciprocal_hover_html(info)
                    + '<div style="margin-top:4px;color:#D89A42;">'
                    + ('Рефлекс добавлен/снят через Ctrl+щелчок. ' if control_pressed else 'Рефлекс выбран. ')
                    + 'Рассчитанную позу можно применить к виртуальной геометрии ' +
                    'через меню дополнительных объектов 3D-сцены.</div>',
                    panel.canvas,
                )
        except Exception:
            logger.exception("Не удалось выбрать узел обратной решётки по щелчку мыши")
            QToolTip.showText(
                QCursor.pos(),
                "Ошибка выбора узла обратной решётки. Подробности записаны в журнал приложения.",
                panel.canvas,
            )

    def set_reciprocal_pose_preview_active(self, active: bool) -> None:
        """Reflect the virtual motor-pose preview state in the 3D toolbar."""
        panel = self._view_panels.get("d")
        tools = getattr(panel, "tools_widget", None) if panel is not None else None
        if tools is not None:
            tools.set_reciprocal_pose_preview_active(active)

    def _on_reciprocal_space_hover(self, panel) -> None:
        """Throttled, non-blocking hover over reciprocal-lattice nodes."""
        if self._vtk_shutdown:
            return
        scene = getattr(panel, "scene", None)
        canvas = getattr(panel, "canvas", None)
        if scene is None or canvas is None:
            QToolTip.hideText()
            return
        now = time.monotonic()
        if now - float(getattr(panel, "reciprocal_hover_last_pick_time", 0.0)) < (1.0 / 24.0):
            return
        panel.reciprocal_hover_last_pick_time = now
        try:
            interactor = scene.interactor
            position = interactor.GetEventPosition()
            node_index = scene.pick_reciprocal_node_at_display(
                float(position[0]), float(position[1]),
            )
            if node_index is None:
                if panel.reciprocal_hover_last_key is not None:
                    QToolTip.hideText()
                    panel.reciprocal_hover_last_key = None
                return
            info = scene.reciprocal_node_hover_info(node_index)
        except Exception:
            QToolTip.hideText()
            panel.reciprocal_hover_last_key = None
            return
        if info is None:
            QToolTip.hideText()
            panel.reciprocal_hover_last_key = None
            return
        # A given HKL can move and receive different ψ/ω guidance after an
        # instrument-state commit. Include the scene revision so a stationary
        # cursor never leaves a tooltip from the preceding pose on screen.
        key = (tuple(info.get("hkl", ())), int(info.get("scene_revision", 0)))
        if key == panel.reciprocal_hover_last_key:
            return
        panel.reciprocal_hover_last_key = key
        QToolTip.showText(QCursor.pos(), self._reciprocal_hover_html(info), canvas)

    def set_beam_appearance(self, values: dict | None) -> None:
        """Apply one validated beam style to toolbar, VTK scene and persistence view."""
        from roc_mcs.gui.instrument_kinematics.beam_appearance_model import (
            normalize_beam_appearance,
        )
        panel = self._view_panels.get("d")
        if panel is None:
            return
        tools = getattr(panel, "tools_widget", None)
        scene = getattr(panel, "scene", None)
        normalized = normalize_beam_appearance(values)
        self._beam_appearance_timer.stop()
        self._pending_beam_appearance = None
        self._pending_beam_appearance_scene = None
        self._pending_beam_appearance_tools = None
        if scene is not None:
            scene.set_beam_appearance(normalized)
        if tools is not None:
            tools.set_beam_appearance(normalized, emit=False)

    def shutdown_vtk(self) -> None:
        """Orderly, idempotent shutdown of the embedded QVTK/OpenGL resources."""
        if self._vtk_shutdown:
            return
        self._vtk_shutdown = True
        try:
            self._beam_appearance_timer.stop()
        except RuntimeError:
            pass
        self._pending_beam_appearance = None
        self._pending_beam_appearance_scene = None
        self._pending_beam_appearance_tools = None
        panel = self._view_panels.get("d")
        if panel is None:
            return
        canvas = getattr(panel, "canvas", None)
        scene = getattr(panel, "scene", None)
        if canvas is not None and hasattr(canvas, "set_reciprocal_click_callback"):
            try:
                canvas.set_reciprocal_click_callback(None)
            except RuntimeError:
                pass
        # 0. Detach the lightweight hover observer while the interactor is alive.
        observer_id = getattr(panel, "reciprocal_hover_observer_id", None)
        if observer_id is not None and scene is not None:
            try:
                scene.interactor.RemoveObserver(observer_id)
            except Exception:
                pass
            panel.reciprocal_hover_observer_id = None
        QToolTip.hideText()
        # 1. Stop queued toolbar camera commands before the scene is detached.
        tools = getattr(panel, "tools_widget", None)
        if tools is not None:
            prepare_tools = getattr(tools, "prepare_for_shutdown", None)
            if callable(prepare_tools):
                try:
                    prepare_tools()
                except Exception:
                    pass
        # 2. Stop Qt timer callbacks while the interactor and render window live.
        if canvas is not None:
            prepare = getattr(canvas, "prepare_for_shutdown", None)
            if callable(prepare):
                try:
                    prepare()
                except RuntimeError:
                    pass
        # 3. Detach VTK widgets/actors/renderers from the still-live window.
        if scene is not None:
            try:
                scene.finalize()
            except Exception:
                # Teardown must continue even if an individual VTK prop is stale.
                pass
            panel.scene = None
        # 4. Disable the interactor and finalize its render window last.
        if canvas is not None:
            finalize = getattr(canvas, "finalize_vtk_resources", None)
            if callable(finalize):
                try:
                    finalize()
                except RuntimeError:
                    pass

    def export_composite(self, geometry, path) -> None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from .plotting import make_figure
        figure = make_figure(geometry, theme=self._theme)
        FigureCanvasAgg(figure)
        figure.savefig(path, dpi=180, facecolor=figure.get_facecolor())
        figure.clear()

    def _on_panel_visibility_changed(self, key: str, visible: bool) -> None:
        self._sync_window_button(key, visible)
        if str(key).lower() == "e" and bool(visible):
            self.detector_compute_requested.emit()

    def update_detector_result(self, result, *, geometry_summary: str = "") -> None:
        if getattr(self, "detector_panel", None) is not None:
            self.detector_panel.set_result(result, geometry_summary=geometry_summary)

    def set_detector_status(self, message: str, *, error: bool = False) -> None:
        if getattr(self, "detector_panel", None) is not None:
            self.detector_panel.set_status(message, error=error)

    def clear_detector_result(self, message: str) -> None:
        if getattr(self, "detector_panel", None) is not None:
            self.detector_panel.clear_result(message)

    def _sync_window_button(self, key: str, visible: bool) -> None:
        button = self._window_buttons.get(key)
        if button is not None:
            button.blockSignals(True)
            button.setChecked(bool(visible))
            button.blockSignals(False)

    def _sync_layout_previews(self, mode: str) -> None:
        for key, preview in self._layout_previews.items():
            preview.set_selected(key == mode)

    def _style_toolbar(self) -> None:
        colors = theme_colors(self._theme)
        self.setStyleSheet(
            f"QWidget#InstrumentWorkspaceWidget{{background:{colors['window']};}}"
            f"QWidget#InstrumentWorkspaceToolbar{{background:{colors['window']};}}"
            f"QWidget#InstrumentWorkspaceToolbar QToolButton{{color:{colors['text']};"
            f"background:transparent;border:1px solid transparent;border-radius:3px;"
            f"padding:2px 6px;font-size:10px;}}"
            f"QWidget#InstrumentWorkspaceToolbar QToolButton:hover{{background:{colors['hover']};"
            f"border-color:{colors['border']};}}"
            f"QWidget#InstrumentWorkspaceToolbar QToolButton:checked{{background:{colors['button']};"
            f"border-color:{colors['border']};}}"
            f"QMdiSubWindow{{background:{colors['window']};border:1px solid {colors['border']};"
            f"border-radius:2px;}}"
            f"QMdiSubWindow:hover{{border-color:{colors['highlight']};}}"
        )
        background = self.palette().window()
        self.mdi_area.setBackground(background)
        viewport = self.mdi_area.viewport()
        viewport.setPalette(self.palette())
        viewport.setAutoFillBackground(True)
        viewport.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        for panel in self._view_panels.values():
            panel.setPalette(self.palette())
            panel.setAutoFillBackground(True)
            panel.canvas.setPalette(self.palette())
            panel.canvas.setAutoFillBackground(True)

    def apply_theme(self, theme: str | None = None) -> None:
        requested = str(theme or resolve_theme(self)).strip().lower()
        if requested not in {"light", "dark"}:
            requested = "light"

        # Render the replacement figures first. This makes theme switching
        # transactional: a rendering error cannot leave half the panels themed.
        if requested != self._theme:
            prepared = self._prepare_panel_figures(self._geometry, requested)
            scene = self._view_panels["d"].scene
            vtk_prepared = scene.prepare(self._geometry, requested) if scene is not None else None
            if scene is not None and vtk_prepared is not None:
                scene.commit(vtk_prepared, preserve_camera=True)
            self._install_panel_figures(prepared)
            self._theme = requested

        self._theme = apply_widget_palette(self, requested)
        for panel in self._view_panels.values():
            tools_widget = getattr(panel, "tools_widget", None)
            if tools_widget is not None and hasattr(tools_widget, "apply_theme"):
                tools_widget.apply_theme(self._theme)
        self.scans_panel.apply_theme(self._theme)
        self.scans_toggle_button.setIcon(svg_icon(
            ICON_DIR / "scan_filmstrip.svg", color=theme_colors(self._theme)["text"],
            widget=self.scans_toggle_button,
        ))
        self._style_toolbar()

