from __future__ import annotations

"""Mouse interaction policy for the four Matplotlib instrument views."""

import math

import numpy as np


class InstrumentCanvasInteraction:
    """Wheel zoom, middle-drag pan and predictable 3D orbit/right-drag zoom."""

    def __init__(self, canvas, panel_key: str):
        self.canvas = canvas
        self.panel_key = str(panel_key).lower()
        self._drag_state = None
        self._connections = (
            canvas.mpl_connect("scroll_event", self._on_scroll),
            canvas.mpl_connect("button_press_event", self._on_press),
            canvas.mpl_connect("motion_notify_event", self._on_motion),
            canvas.mpl_connect("button_release_event", self._on_release),
            canvas.mpl_connect("figure_leave_event", self._on_leave),
        )

    @property
    def axes(self):
        figure = self.canvas.figure
        return figure.axes[0] if figure is not None and figure.axes else None

    def reset_view(self) -> None:
        from .plotting import reset_panel_view

        axes = self.axes
        if axes is None:
            return
        reset_panel_view(axes, self.panel_key)
        self._drag_state = None
        self.canvas.draw_idle()

    def apply_camera_axis_direction(self, axis: str, polarity: int) -> None:
        from .plotting import set_camera_axis_view

        axes = self.axes
        if axes is None or self.panel_key != "d":
            return
        set_camera_axis_view(axes, axis, polarity)
        self.canvas.draw_idle()

    def apply_perspective_view(self) -> None:
        from .plotting import set_camera_perspective_view

        axes = self.axes
        if axes is None or self.panel_key != "d":
            return
        set_camera_perspective_view(axes)
        self.canvas.draw_idle()

    def disconnect(self) -> None:
        for connection in self._connections:
            self.canvas.mpl_disconnect(connection)
        self._connections = ()
        self._drag_state = None

    def _on_scroll(self, event) -> None:
        """Matplotlib scroll-event fallback for non-Qt canvases and tests."""
        axes = self.axes
        if axes is None:
            return

        # Normally Matplotlib supplies ``inaxes`` and data coordinates. Some
        # backends return no inaxes for events on the axes' inner margin; use
        # the display coordinates as a safe fallback instead of dropping the
        # wheel gesture altogether.
        if getattr(event, "inaxes", None) is axes:
            x_anchor = getattr(event, "xdata", None)
            y_anchor = getattr(event, "ydata", None)
        else:
            x = getattr(event, "x", None)
            y = getattr(event, "y", None)
            if x is None or y is None or not axes.bbox.contains(float(x), float(y)):
                return
            x_anchor, y_anchor = axes.transData.inverted().transform((float(x), float(y)))

        steps = self._normalise_scroll_steps(
            getattr(event, "step", 0.0), getattr(event, "button", None)
        )
        if steps == 0.0:
            return
        self._apply_scroll_zoom(axes, steps, x_anchor, y_anchor)

    @staticmethod
    def _normalise_scroll_steps(step, button=None) -> float:
        try:
            steps = float(step or 0.0)
        except (TypeError, ValueError, OverflowError):
            steps = 0.0
        if steps == 0.0:
            direction = str(getattr(button, "value", button) or "").lower()
            if direction == "up":
                steps = 1.0
            elif direction == "down":
                steps = -1.0
        return min(20.0, max(-20.0, steps))

    def handle_qt_wheel_event(self, event) -> bool:
        """Handle a Qt QWheelEvent directly and report whether it was consumed.

        The QTAgg backend normally converts Qt wheel events to Matplotlib
        ``scroll_event`` objects.  That path can lose the target axes when the
        pointer is close to an axes boundary or when a platform uses high-DPI
        coordinates.  This method uses the backend's own coordinate mapper and
        applies the same zoom policy before the event can be swallowed by an
        enclosing MDI widget.
        """
        axes = self.axes
        if axes is None:
            return False

        angle_delta = getattr(event, "angleDelta", None)
        pixel_delta = getattr(event, "pixelDelta", None)
        angle_y = 0.0
        pixel_y = 0.0
        if callable(angle_delta):
            delta = angle_delta()
            value = getattr(delta, "y", None)
            angle_y = float(value() if callable(value) else value or 0.0)
        if callable(pixel_delta):
            delta = pixel_delta()
            value = getattr(delta, "y", None)
            pixel_y = float(value() if callable(value) else value or 0.0)

        # Angle delta is device-independent (120 units per wheel detent).
        # Pixel delta supports precision touchpads; 40 px is one zoom step.
        steps = angle_y / 120.0 if angle_y else pixel_y / 40.0
        steps = min(20.0, max(-20.0, steps))
        if steps == 0.0:
            return False

        mapper = getattr(self.canvas, "mouseEventCoords", None)
        if callable(mapper):
            x, y = mapper(event)
        else:
            # FigureCanvasAgg is used by the headless tests; QTAgg provides
            # mouseEventCoords() and therefore always takes the branch above.
            position_getter = getattr(event, "position", None)
            if not callable(position_getter):
                return False
            position = position_getter()
            dpr = float(getattr(self.canvas, "device_pixel_ratio", 1.0) or 1.0)
            x = float(position.x()) * dpr
            y = float(self.canvas.figure.bbox.height) - float(position.y()) * dpr

        x, y = float(x), float(y)
        if not axes.bbox.contains(x, y):
            return False
        x_anchor, y_anchor = axes.transData.inverted().transform((x, y))
        self._apply_scroll_zoom(axes, steps, x_anchor, y_anchor)
        return True

    def _apply_scroll_zoom(self, axes, steps: float, x_anchor=None, y_anchor=None) -> None:
        factor = min(10.0, max(0.1, math.pow(1.18, -steps)))
        if self.panel_key == "d":
            self._zoom_3d(axes, factor)
        else:
            self._zoom_2d(axes, x_anchor, y_anchor, factor)
        self.canvas.draw_idle()

    @staticmethod
    def _zoom_2d(axes, x_anchor, y_anchor, factor: float) -> None:
        if x_anchor is None or y_anchor is None:
            x_anchor = 0.5 * sum(map(float, axes.get_xlim()))
            y_anchor = 0.5 * sum(map(float, axes.get_ylim()))
        x0, x1 = map(float, axes.get_xlim())
        y0, y1 = map(float, axes.get_ylim())
        x_anchor, y_anchor = float(x_anchor), float(y_anchor)
        axes.set_xlim(
            x_anchor + (x0 - x_anchor) * factor,
            x_anchor + (x1 - x_anchor) * factor,
        )
        axes.set_ylim(
            y_anchor + (y0 - y_anchor) * factor,
            y_anchor + (y1 - y_anchor) * factor,
        )
        # Re-enable aspect-driven data-limit expansion after explicit pan/zoom.
        # This keeps equal millimetres on screen without logging fixed-limit warnings.
        axes.set_autoscalex_on(True)
        axes.set_autoscaley_on(True)

    @staticmethod
    def _zoom_3d(axes, factor: float) -> None:
        for getter, setter in (
            (axes.get_xlim3d, axes.set_xlim3d),
            (axes.get_ylim3d, axes.set_ylim3d),
            (axes.get_zlim3d, axes.set_zlim3d),
        ):
            low, high = map(float, getter())
            center = 0.5 * (low + high)
            half_span = max(1e-12, 0.5 * (high - low) * factor)
            setter(center - half_span, center + half_span)

    def _on_press(self, event) -> None:
        axes = self.axes
        button = getattr(event, "button", None)
        button_value = getattr(button, "value", button)
        allowed_buttons = (2, 3) if self.panel_key == "d" else (2,)
        if axes is None or event.inaxes is not axes or button_value not in allowed_buttons:
            return
        if event.x is None or event.y is None:
            return
        bbox = axes.bbox
        if bbox.width <= 0 or bbox.height <= 0:
            return
        if self.panel_key == "d":
            limits = (
                tuple(map(float, axes.get_xlim3d())),
                tuple(map(float, axes.get_ylim3d())),
                tuple(map(float, axes.get_zlim3d())),
            )
        else:
            limits = (
                tuple(map(float, axes.get_xlim())),
                tuple(map(float, axes.get_ylim())),
            )
        self._drag_state = {
            "x": float(event.x),
            "y": float(event.y),
            "limits": limits,
            "button": button_value,
            "width": float(bbox.width),
            "height": float(bbox.height),
            "bbox": bbox,
        }

    def _on_motion(self, event) -> None:
        state = self._drag_state
        axes = self.axes
        if state is None or axes is None or event.x is None or event.y is None:
            return
        # A drag remains anchored to the original pixel/limit pair. This avoids
        # cumulative drift and scale changes while the axes are being translated.
        dx_pixels = float(event.x) - state["x"]
        dy_pixels = float(event.y) - state["y"]
        if self.panel_key == "d":
            if state["button"] == 3:
                self._zoom_3d_drag(axes, state, dy_pixels)
            else:
                self._pan_3d(axes, state, dx_pixels, dy_pixels)
        else:
            self._pan_2d(axes, state, dx_pixels, dy_pixels)
        self.canvas.draw_idle()

    @staticmethod
    def _pan_2d(axes, state: dict, dx_pixels: float, dy_pixels: float) -> None:
        (x0, x1), (y0, y1) = state["limits"]
        dx = -dx_pixels * (x1 - x0) / state["width"]
        dy = -dy_pixels * (y1 - y0) / state["height"]
        axes.set_xlim(x0 + dx, x1 + dx)
        axes.set_ylim(y0 + dy, y1 + dy)
        axes.set_autoscalex_on(True)
        axes.set_autoscaley_on(True)

    @staticmethod
    def _zoom_3d_drag(axes, state: dict, dy_pixels: float) -> None:
        """Right-drag zoom with limits as state, so geometry refresh preserves it."""
        factor = math.exp(-2.0 * dy_pixels / max(state["height"], 1.0))
        factor = min(8.0, max(0.125, factor))
        for (low, high), setter in zip(
            state["limits"], (axes.set_xlim3d, axes.set_ylim3d, axes.set_zlim3d)
        ):
            center = 0.5 * (low + high)
            half_span = max(1e-12, 0.5 * (high - low) * factor)
            setter(center - half_span, center + half_span)

    @staticmethod
    def _pan_3d(axes, state: dict, dx_pixels: float, dy_pixels: float) -> None:
        limits = state["limits"]
        ranges = np.asarray([high - low for low, high in limits], dtype=float)
        span = max(float(np.max(np.abs(ranges))), 1e-12)
        azimuth = math.radians(float(axes.azim))
        elevation = math.radians(float(axes.elev))
        view_right = np.asarray((-math.sin(azimuth), math.cos(azimuth), 0.0))
        view_direction = np.asarray((
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ))
        view_up = np.cross(view_direction, view_right)
        pixel_right = dx_pixels / state["width"]
        pixel_up = dy_pixels / state["height"]
        world_shift = -span * (pixel_right * view_right + pixel_up * view_up)
        setters = (axes.set_xlim3d, axes.set_ylim3d, axes.set_zlim3d)
        for (low, high), shift, setter in zip(limits, world_shift, setters):
            setter(low + float(shift), high + float(shift))

    def _on_release(self, event) -> None:
        button = getattr(event, "button", None)
        button_value = getattr(button, "value", button)
        if button_value in (2, 3):
            self._drag_state = None

    def _on_leave(self, _event) -> None:
        # Avoid a stuck pan if the pointer leaves the Qt canvas mid-drag.
        self._drag_state = None
