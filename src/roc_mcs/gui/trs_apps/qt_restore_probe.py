"""Temporary, read-only Qt input/lifecycle probe for TRS Apps.

Install temporarily from TRSAppsWindow.__init__:
    from .qt_restore_probe import install_qt_restore_probe
    self._qt_restore_probe = install_qt_restore_probe(self)

The probe never consumes or modifies events. It logs Qt's in-process focus,
mouse-grab, modal/popup, application-state, and actual input-event delivery.
Remove the import/call after diagnosis.
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import tempfile
import weakref

from PyQt6 import QtCore, QtGui, QtWidgets


def _enum_name(value) -> str:
    try:
        return value.name
    except Exception:
        return str(value)


def _safe(call, default="<error>"):
    try:
        return call()
    except Exception as exc:
        return f"{default}:{type(exc).__name__}"


def _obj_name(obj) -> str:
    if obj is None:
        return "NULL"
    cls = type(obj).__name__
    name = _safe(lambda: obj.objectName(), "")
    text = ""
    if isinstance(obj, QtWidgets.QAbstractButton):
        text = _safe(lambda: obj.text(), "")
    elif isinstance(obj, QtWidgets.QComboBox):
        text = _safe(lambda: obj.currentText(), "")
    elif isinstance(obj, QtWidgets.QLabel):
        text = _safe(lambda: obj.text(), "")
    parts = [cls]
    if name:
        parts.append(f"objectName={name!r}")
    if text:
        parts.append(f"text={text!r}")
    return " ".join(parts)


def _widget_chain(widget, limit: int = 8) -> str:
    if not isinstance(widget, QtWidgets.QWidget):
        return _obj_name(widget)
    result = []
    current = widget
    while current is not None and len(result) < limit:
        attrs = []
        for attr, label in (
            (QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, "mouseTransparent"),
            (QtCore.Qt.WidgetAttribute.WA_Disabled, "WA_Disabled"),
            (QtCore.Qt.WidgetAttribute.WA_NativeWindow, "native"),
            (QtCore.Qt.WidgetAttribute.WA_PaintOnScreen, "paintOnScreen"),
            (QtCore.Qt.WidgetAttribute.WA_AlwaysStackOnTop, "alwaysOnTop"),
        ):
            if _safe(lambda a=attr: current.testAttribute(a), False):
                attrs.append(label)
        rect = _safe(lambda: current.geometry().getRect(), None)
        result.append(
            f"{_obj_name(current)}"
            f"(enabled={_safe(current.isEnabled)},visible={_safe(current.isVisible)},"
            f"focus={_safe(current.hasFocus)},underMouse={_safe(current.underMouse)},"
            f"rect={rect},attrs={','.join(attrs) or '-'})"
        )
        current = current.parentWidget()
    return " <- ".join(result)


class QtRestoreProbe(QtCore.QObject):
    """Passive application-level event observer; returns False for every event."""

    _INPUT_TYPES = {
        QtCore.QEvent.Type.MouseButtonPress,
        QtCore.QEvent.Type.MouseButtonRelease,
        QtCore.QEvent.Type.MouseButtonDblClick,
        QtCore.QEvent.Type.Wheel,
        QtCore.QEvent.Type.KeyPress,
        QtCore.QEvent.Type.KeyRelease,
    }
    _LIFECYCLE_TYPES = {
        QtCore.QEvent.Type.ApplicationStateChange,
        QtCore.QEvent.Type.WindowStateChange,
        QtCore.QEvent.Type.WindowActivate,
        QtCore.QEvent.Type.WindowDeactivate,
        QtCore.QEvent.Type.Show,
        QtCore.QEvent.Type.Hide,
        QtCore.QEvent.Type.ShowToParent,
        QtCore.QEvent.Type.HideToParent,
        QtCore.QEvent.Type.FocusIn,
        QtCore.QEvent.Type.FocusOut,
        QtCore.QEvent.Type.UngrabMouse,
        QtCore.QEvent.Type.UngrabKeyboard,
        QtCore.QEvent.Type.WinIdChange,
    }

    def __init__(self, host_window: QtWidgets.QWidget):
        super().__init__(host_window)
        app = QtWidgets.QApplication.instance()
        if app is None:
            raise RuntimeError("QApplication does not exist")
        self._app = app
        self._host_ref = weakref.ref(host_window)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = Path(tempfile.gettempdir()) / f"trs_apps_qt_restore_{stamp}.log"
        self._stream = self.log_path.open("w", encoding="utf-8", buffering=1)
        self._connected = set()
        self._closed = False

        self._write("PROBE_START")
        self._write(f"log_path={self.log_path}")
        self._write(f"python={os.sys.executable}")
        self._write(f"Qt={QtCore.qVersion()} PyQt={getattr(QtCore, 'PYQT_VERSION_STR', 'unknown')}")
        self._write("NOTE: passive observer; eventFilter always returns False")

        # QApplication-level event filter sees events delivered to widgets in
        # the GUI thread. It is installed after TRSAppsWindow's existing filter
        # and never consumes an event.
        app.installEventFilter(self)
        app.focusChanged.connect(self._on_focus_changed)
        self._connect_existing_controls(host_window)

        self._schedule_snapshots("startup", (0, 500, 2000))

    def _write(self, message: str) -> None:
        if self._closed:
            return
        try:
            stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
            self._stream.write(f"[{stamp}] {message}\n")
            self._stream.flush()
        except Exception:
            pass

    def _is_host_or_descendant(self, obj) -> bool:
        host = self._host_ref()
        if host is None:
            return False
        if obj is host:
            return True
        if isinstance(obj, QtWidgets.QWidget):
            try:
                # QWidget.window() may return an MDI SubWindow rather than
                # TRSAppsWindow. Parent-chain ancestry includes those windows.
                return host.isAncestorOf(obj)
            except RuntimeError:
                return False
        return False

    def _snapshot(self, label: str) -> None:
        host = self._host_ref()
        if host is None:
            self._write(f"SNAPSHOT {label}: host destroyed")
            return
        app = self._app
        try:
            pos = QtGui.QCursor.pos()
            under = QtWidgets.QApplication.widgetAt(pos)
            active = app.activeWindow()
            focus = app.focusWidget()
            mouse_grabber = QtWidgets.QWidget.mouseGrabber()
            keyboard_grabber = QtWidgets.QWidget.keyboardGrabber()
            popup = app.activePopupWidget()
            modal = app.activeModalWidget()
            buttons = app.mouseButtons()
            state = app.applicationState()
            wh = host.windowHandle()
            exposed = _safe(lambda: wh.isExposed(), None) if wh is not None else None

            self._write(
                f"SNAPSHOT {label}: appState={_enum_name(state)} "
                f"mouseButtons={buttons} cursor=({pos.x()},{pos.y()}) "
                f"host[minimized={host.isMinimized()},visible={host.isVisible()},"
                f"enabled={host.isEnabled()},active={host.isActiveWindow()},"
                f"windowState={host.windowState()},exposed={exposed}]"
            )
            self._write(f"  activeWindow={_widget_chain(active)}")
            self._write(f"  focusWidget={_widget_chain(focus)}")
            self._write(f"  mouseGrabber={_widget_chain(mouse_grabber)}")
            self._write(f"  keyboardGrabber={_widget_chain(keyboard_grabber)}")
            self._write(f"  activePopup={_widget_chain(popup)}")
            self._write(f"  activeModal={_widget_chain(modal)}")
            self._write(f"  widgetAtCursor={_widget_chain(under)}")

            # Include the VTK input state without importing VTK or touching it.
            qvtk = host.findChild(QtWidgets.QWidget, "EmbeddedVTKVolumeWidget")
            if qvtk is not None:
                qvtk_inner = qvtk.findChildren(QtWidgets.QWidget)
                render_widgets = [
                    w for w in qvtk_inner
                    if type(w).__name__ in ("_TrackedQVTK", "QVTKRenderWindowInteractor")
                ]
                self._write(
                    f"  embeddedVTK={_widget_chain(qvtk)} "
                    f"renderWidgetCount={len(render_widgets)}"
                )
                for widget in render_widgets[:3]:
                    iren = getattr(widget, "_Iren", None)
                    style = _safe(lambda: iren.GetInteractorStyle(), None) if iren else None
                    vtk_state = _safe(lambda: style.GetState(), None) if style else None
                    self._write(
                        f"    QVTK={_widget_chain(widget)} "
                        f"vtkStyleState={vtk_state}"
                    )
        except Exception as exc:
            self._write(f"SNAPSHOT {label} ERROR: {type(exc).__name__}: {exc}")

    def _schedule_snapshots(self, reason: str, delays) -> None:
        for delay in delays:
            QtCore.QTimer.singleShot(
                int(delay),
                lambda why=reason, ms=int(delay): self._snapshot(f"{why}+{ms}ms"),
            )

    def _event_detail(self, watched, event) -> str:
        event_name = _enum_name(event.type())
        detail = f"event={event_name} receiver={_widget_chain(watched)}"
        try:
            if event.type() in (
                QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QEvent.Type.MouseButtonRelease,
                QtCore.QEvent.Type.MouseButtonDblClick,
            ):
                detail += (
                    f" button={_enum_name(event.button())}"
                    f" buttons={event.buttons()}"
                    f" local={event.position().toPoint()}"
                    f" global={event.globalPosition().toPoint()}"
                )
            elif event.type() == QtCore.QEvent.Type.Wheel:
                detail += (
                    f" angleDelta={event.angleDelta()}"
                    f" buttons={event.buttons()}"
                    f" global={event.globalPosition().toPoint()}"
                )
            elif event.type() in (QtCore.QEvent.Type.KeyPress, QtCore.QEvent.Type.KeyRelease):
                detail += (
                    f" key={event.key()} text={event.text()!r}"
                    f" modifiers={event.modifiers()} autoRepeat={event.isAutoRepeat()}"
                )
        except Exception as exc:
            detail += f" detail_error={type(exc).__name__}"
        return detail

    def eventFilter(self, watched, event):
        try:
            event_type = event.type()
            belongs = self._is_host_or_descendant(watched)

            if event_type in self._INPUT_TYPES and belongs:
                host = self._host_ref()
                if host is not None:
                    # ROI Explorer is opened lazily by TRS Apps. Connect signal
                    # observers immediately before dispatch of the first input
                    # to any newly created button/combo.
                    self._connect_existing_controls(host)
                self._write("INPUT " + self._event_detail(watched, event))
                # A snapshot after the press/release reveals Qt's *internal*
                # mouse-button and grabber state, not merely Win32 HWND state.
                self._schedule_snapshots("after-input", (0,))

            is_host = watched is self._host_ref()
            app_state_event = event_type == QtCore.QEvent.Type.ApplicationStateChange
            important_lifecycle = event_type in {
                QtCore.QEvent.Type.WindowStateChange,
                QtCore.QEvent.Type.WindowActivate,
                QtCore.QEvent.Type.WindowDeactivate,
                QtCore.QEvent.Type.FocusIn,
                QtCore.QEvent.Type.FocusOut,
                QtCore.QEvent.Type.UngrabMouse,
                QtCore.QEvent.Type.UngrabKeyboard,
                QtCore.QEvent.Type.WinIdChange,
            }
            if (belongs and important_lifecycle) or is_host or (
                app_state_event and watched is self._app
            ):
                self._write(
                    f"LIFECYCLE event={_enum_name(event_type)} "
                    f"receiver={_obj_name(watched)} belongsToHost={belongs}"
                )
                self._schedule_snapshots(
                    f"after-{_enum_name(event_type)}", (0, 50, 250, 1000)
                )
        except Exception as exc:
            self._write(f"EVENT_FILTER_ERROR {type(exc).__name__}: {exc}")
        return False

    def _on_focus_changed(self, old, now):
        self._write(
            f"FOCUS_CHANGED old={_widget_chain(old)} new={_widget_chain(now)}"
        )
        self._schedule_snapshots("focus-changed", (0, 100))

    def _connect_existing_controls(self, root):
        for button in root.findChildren(QtWidgets.QAbstractButton):
            token = id(button)
            if token in self._connected:
                continue
            self._connected.add(token)
            ref = weakref.ref(button)

            def on_clicked(checked=False, widget_ref=ref):
                widget = widget_ref()
                self._write(
                    f"SIGNAL clicked widget={_widget_chain(widget)} checked={checked}"
                )

            button.clicked.connect(on_clicked)

        for combo in root.findChildren(QtWidgets.QComboBox):
            token = id(combo)
            if token in self._connected:
                continue
            self._connected.add(token)
            ref = weakref.ref(combo)

            def on_activated(value, widget_ref=ref):
                widget = widget_ref()
                self._write(
                    f"SIGNAL combo.activated widget={_widget_chain(widget)} value={value!r}"
                )

            combo.activated.connect(on_activated)

    def close_probe(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._app.removeEventFilter(self)
            self._app.focusChanged.disconnect(self._on_focus_changed)
        except Exception:
            pass
        try:
            self._stream.close()
        except Exception:
            pass


def install_qt_restore_probe(host_window: QtWidgets.QWidget) -> QtRestoreProbe:
    """Install and return a passive probe. Keep its return value on the host."""
    return QtRestoreProbe(host_window)
