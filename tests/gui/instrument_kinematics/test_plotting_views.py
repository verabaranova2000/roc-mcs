from __future__ import annotations

import matplotlib

matplotlib.use("Agg", force=True)

from matplotlib.backends.backend_agg import FigureCanvasAgg

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry, self_test
from roc_mcs.gui.instrument_kinematics.plotting import make_figure, make_panel_figure


def test_domain_self_test_remains_the_single_geometry_invariant_oracle():
    # The GUI must consume the domain module's tested geometry, not duplicate it.
    self_test()


def test_each_orthographic_or_3d_view_renders_as_an_independent_figure():
    geometry = InstrumentGeometry()
    for key in ("a", "b", "c", "d"):
        figure = make_panel_figure(geometry, key)
        assert len(figure.axes) == 1
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        assert figure.axes[0].get_title(loc="left") or figure.axes[0].get_title()
        figure.clear()


def test_composite_export_remains_four_view_and_nonzero_pose_renders():
    geometry = InstrumentGeometry(
        omega_deg=27.0,
        psi_deg=18.0,
        psi_bearing_deg=17.0,
        omega_eccentricity_x_mm=3.0,
        omega_eccentricity_y_mm=-2.0,
        specimen_x_mm=10.0,
        specimen_y_mm=7.0,
        specimen_z_mm=24.0,
    )
    composite = make_figure(geometry)
    assert len(composite.axes) == 4
    FigureCanvasAgg(composite)
    composite.canvas.draw()
    composite.clear()
    for key in ("a", "b", "c", "d"):
        figure = make_panel_figure(geometry, key)
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        figure.clear()


def test_unknown_panel_key_is_rejected_explicitly():
    try:
        make_panel_figure(InstrumentGeometry(), "e")
    except ValueError as exc:
        assert "A, B, C или D" in str(exc)
    else:
        raise AssertionError("Unknown panel key should raise ValueError")


def test_view_limits_are_registered_for_each_independent_panel():
    from roc_mcs.gui.instrument_kinematics.plotting import (
        capture_panel_view_limits, panel_view_was_adjusted,
    )

    geometry = InstrumentGeometry()
    for key in "abcd":
        figure = make_panel_figure(geometry, key)
        ax = figure.axes[0]
        default = getattr(ax, "_instrument_default_view_limits")
        current = capture_panel_view_limits(ax, key)
        assert not panel_view_was_adjusted(current, default)
        if key == "d":
            ax.set_xlim3d(ax.get_xlim3d()[0] + 1.0, ax.get_xlim3d()[1] + 1.0)
        else:
            ax.set_xlim(ax.get_xlim()[0] + 1.0, ax.get_xlim()[1] + 1.0)
        current = capture_panel_view_limits(ax, key)
        assert panel_view_was_adjusted(current, default)
        figure.clear()
