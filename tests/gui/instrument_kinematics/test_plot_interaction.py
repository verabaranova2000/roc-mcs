from __future__ import annotations

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg", force=True)
from matplotlib.backends.backend_agg import FigureCanvasAgg

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from roc_mcs.gui.instrument_kinematics.plot_interaction import InstrumentCanvasInteraction
from roc_mcs.gui.instrument_kinematics.plotting import make_panel_figure


def _ranges_2d(ax):
    return tuple(map(float, ax.get_xlim())), tuple(map(float, ax.get_ylim()))


def _ranges_3d(ax):
    return (
        tuple(map(float, ax.get_xlim3d())),
        tuple(map(float, ax.get_ylim3d())),
        tuple(map(float, ax.get_zlim3d())),
    )


def test_2d_scroll_zoom_is_cursor_anchored_and_middle_drag_pans():
    figure = make_panel_figure(InstrumentGeometry(), "a")
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    ax = figure.axes[0]
    interaction = InstrumentCanvasInteraction(canvas, "a")

    before = _ranges_2d(ax)
    interaction._on_scroll(SimpleNamespace(inaxes=ax, step=1, xdata=0.0, ydata=0.0))
    zoomed = _ranges_2d(ax)
    assert zoomed[0][1] - zoomed[0][0] < before[0][1] - before[0][0]
    assert zoomed[1][1] - zoomed[1][0] < before[1][1] - before[1][0]

    before_pan = _ranges_2d(ax)
    interaction._on_press(SimpleNamespace(
        inaxes=ax, button=2, x=100.0, y=100.0,
    ))
    interaction._on_motion(SimpleNamespace(x=125.0, y=115.0))
    after_pan = _ranges_2d(ax)
    assert after_pan != before_pan
    assert abs((after_pan[0][1] - after_pan[0][0]) -
               (before_pan[0][1] - before_pan[0][0])) < 1e-8
    interaction._on_release(SimpleNamespace(button=2))
    interaction.disconnect()
    figure.clear()


def test_3d_scroll_zoom_and_middle_drag_pan_change_view_limits():
    figure = make_panel_figure(InstrumentGeometry(), "d")
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    ax = figure.axes[0]
    interaction = InstrumentCanvasInteraction(canvas, "d")

    before = _ranges_3d(ax)
    interaction._on_scroll(SimpleNamespace(inaxes=ax, step=1, button="up"))
    zoomed = _ranges_3d(ax)
    assert all(
        (new[1] - new[0]) < (old[1] - old[0])
        for old, new in zip(before, zoomed)
    )

    before_pan = _ranges_3d(ax)
    interaction._on_press(SimpleNamespace(
        inaxes=ax, button=2, x=100.0, y=100.0,
    ))
    interaction._on_motion(SimpleNamespace(x=120.0, y=112.0))
    after_pan = _ranges_3d(ax)
    assert after_pan != before_pan
    assert all(
        abs((new[1] - new[0]) - (old[1] - old[0])) < 1e-8
        for old, new in zip(before_pan, after_pan)
    )
    interaction._on_release(SimpleNamespace(button=2))
    interaction.disconnect()
    figure.clear()


def test_3d_right_drag_is_a_persistent_zoom_gesture():
    figure = make_panel_figure(InstrumentGeometry(), "d")
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    ax = figure.axes[0]
    interaction = InstrumentCanvasInteraction(canvas, "d")

    before = _ranges_3d(ax)
    interaction._on_press(SimpleNamespace(
        inaxes=ax, button=3, x=100.0, y=100.0,
    ))
    interaction._on_motion(SimpleNamespace(x=100.0, y=135.0))
    zoomed = _ranges_3d(ax)
    assert all(
        (new[1] - new[0]) < (old[1] - old[0])
        for old, new in zip(before, zoomed)
    )
    interaction._on_release(SimpleNamespace(button=3))
    interaction.disconnect()
    figure.clear()


def test_qt_wheel_event_is_routed_directly_and_zooms_2d_axes():
    """The Qt canvas path must not depend on Matplotlib's inaxes hit-test."""
    figure = make_panel_figure(InstrumentGeometry(), "a")
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    ax = figure.axes[0]
    interaction = InstrumentCanvasInteraction(canvas, "a")
    anchor = ax.transData.transform((0.0, 0.0))
    canvas.mouseEventCoords = lambda _event: anchor

    class Delta:
        def __init__(self, value):
            self._value = value

        def y(self):
            return self._value

    event = SimpleNamespace(
        angleDelta=lambda: Delta(120),
        pixelDelta=lambda: Delta(0),
    )
    before = _ranges_2d(ax)
    assert interaction.handle_qt_wheel_event(event) is True
    after = _ranges_2d(ax)
    assert after[0][1] - after[0][0] < before[0][1] - before[0][0]
    assert after[1][1] - after[1][0] < before[1][1] - before[1][0]

    interaction.disconnect()
    figure.clear()


def test_qt_precision_touchpad_wheel_event_zooms_3d_axes():
    figure = make_panel_figure(InstrumentGeometry(), "d")
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    ax = figure.axes[0]
    interaction = InstrumentCanvasInteraction(canvas, "d")
    canvas.mouseEventCoords = lambda _event: (
        ax.bbox.x0 + ax.bbox.width / 2, ax.bbox.y0 + ax.bbox.height / 2
    )

    class Delta:
        def __init__(self, value):
            self._value = value

        def y(self):
            return self._value

    event = SimpleNamespace(
        angleDelta=lambda: Delta(0),
        pixelDelta=lambda: Delta(40),
    )
    before = _ranges_3d(ax)
    assert interaction.handle_qt_wheel_event(event) is True
    after = _ranges_3d(ax)
    assert all(
        (new[1] - new[0]) < (old[1] - old[0])
        for old, new in zip(before, after)
    )

    interaction.disconnect()
    figure.clear()


def test_matplotlib_scroll_fallback_uses_display_coordinates_when_inaxes_missing():
    figure = make_panel_figure(InstrumentGeometry(), "b")
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    ax = figure.axes[0]
    interaction = InstrumentCanvasInteraction(canvas, "b")
    x, y = ax.transData.transform((0.0, 0.0))

    before = _ranges_2d(ax)
    interaction._on_scroll(SimpleNamespace(
        inaxes=None, x=x, y=y, step=1, button="up",
    ))
    after = _ranges_2d(ax)
    assert after[0][1] - after[0][0] < before[0][1] - before[0][0]
    assert after[1][1] - after[1][0] < before[1][1] - before[1][0]

    interaction.disconnect()
    figure.clear()
