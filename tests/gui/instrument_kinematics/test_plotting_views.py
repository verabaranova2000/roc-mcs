from __future__ import annotations

import math
import sys
import types

import pytest

from roc_mcs.diffraction_geometry import silicon_monochromator as mono_module


class _XraylibPlotStub(types.ModuleType):
    KEV2ANGST = 12.39841930
    KA1_LINE = 101
    KA2_LINE = 102

    def __init__(self):
        super().__init__("xraylib")

    def Crystal_GetCrystal(self, name):
        if name != "Si":
            raise ValueError(name)
        a = 5.43070
        return {"name": "Si", "a": a, "b": a, "c": a,
                "alpha": 90.0, "beta": 90.0, "gamma": 90.0, "volume": a**3}

    def Crystal_dSpacing(self, crystal, h, k, l):
        return float(crystal["a"]) / math.sqrt(h*h+k*k+l*l)

    def Bragg_angle(self, crystal, energy_kev, h, k, l):
        wavelength = self.KEV2ANGST / float(energy_kev)
        d = self.Crystal_dSpacing(crystal, h, k, l)
        return math.asin(wavelength/(2.0*d))

    def LineEnergy(self, atomic_number, line):
        if atomic_number != 42:
            raise ValueError(atomic_number)
        return {self.KA1_LINE: 17.47910, self.KA2_LINE: 17.37418}[line]


@pytest.fixture
def _xraylib_for_mono_plots(monkeypatch):
    monkeypatch.setitem(sys.modules, "xraylib", _XraylibPlotStub())
    mono_module._load_xraylib.cache_clear()
    mono_module._silicon_record.cache_clear()
    yield
    mono_module._load_xraylib.cache_clear()
    mono_module._silicon_record.cache_clear()


import matplotlib

matplotlib.use("Agg", force=True)

from matplotlib.backends.backend_agg import FigureCanvasAgg

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry, incident_beam_point, self_test,
)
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
        if key == "d":
            # The 3D panel title belongs to the MDI window; no duplicate heading
            # is rendered inside the scene itself.
            assert not figure.axes[0].get_title(loc="left")
        else:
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


def test_plot_theme_is_applied_to_all_four_views_and_3d_planes():
    from matplotlib.colors import to_hex

    expected = {"light": "#f5f7fa", "dark": "#11151b"}
    for theme, background in expected.items():
        for key in "abcd":
            figure = make_panel_figure(InstrumentGeometry(), key, theme=theme)
            assert to_hex(figure.get_facecolor()) == background
            assert to_hex(figure.axes[0].get_facecolor()) == background
            if key == "d":
                for axis in (figure.axes[0].xaxis, figure.axes[0].yaxis, figure.axes[0].zaxis):
                    assert to_hex(axis.pane.get_facecolor()) == background
                    assert to_hex(axis.line.get_color()) == (
                        "#cbd5e1" if theme == "light" else "#384454"
                    )
            FigureCanvasAgg(figure)
            figure.canvas.draw()
            figure.clear()


def test_3d_camera_presets_follow_signed_lab_axes_and_reset_to_isometric_default():
    from roc_mcs.gui.instrument_kinematics.plotting import (
        reset_panel_view, set_camera_axis_view, set_camera_perspective_view,
    )

    figure = make_panel_figure(InstrumentGeometry(), "d", theme="dark")
    ax = figure.axes[0]
    default_camera = getattr(ax, "_instrument_default_camera")
    default_limits = tuple(tuple(values) for values in ax._instrument_default_view_limits)

    for axis, positive, negative in (
        ("x", (0.0, 0.0), (0.0, -180.0)),
        ("y", (0.0, 90.0), (0.0, -90.0)),
        ("z", (90.0, -90.0), (-90.0, 90.0)),
    ):
        # Choosing a standard axis must also recover the complete instrument
        # extents, just as the VTK reference applications' ResetCamera does.
        ax.set_xlim3d(-20.0, 20.0)
        ax.set_ylim3d(-30.0, 30.0)
        ax.set_zlim3d(-40.0, 40.0)
        set_camera_axis_view(ax, axis, 1)
        assert (round(ax.elev), round(ax.azim)) == positive
        assert tuple(tuple(values) for values in (
            ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
        )) == default_limits
        set_camera_axis_view(ax, axis, -1)
        assert (round(ax.elev), round(ax.azim)) == negative
        assert tuple(tuple(values) for values in (
            ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
        )) == default_limits

    set_camera_perspective_view(ax)
    assert (ax.elev, ax.azim) == default_camera[:2]
    assert tuple(tuple(values) for values in (
        ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
    )) == default_limits

    ax.view_init(elev=4, azim=123)
    ax.set_xlim3d(ax.get_xlim3d()[0] + 4.0, ax.get_xlim3d()[1] + 4.0)
    reset_panel_view(ax, "d")
    assert (ax.elev, ax.azim) == default_camera[:2]
    assert tuple(tuple(values) for values in (
        ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()
    )) == default_limits
    figure.clear()


def test_incident_beam_arrow_is_inside_side_and_plan_panel_extents():
    geometry = InstrumentGeometry()
    beam_span = max(
        geometry.ring_to_sample_mm + 1.8 * geometry.omega_stage_radius_mm,
        180.0,
    )
    for key in ("a", "c"):
        figure = make_panel_figure(geometry, key)
        assert figure.axes[0].get_xlim()[1] >= beam_span * 1.04
        figure.clear()


def test_signed_lab_camera_views_keep_the_reference_world_up_and_right_axes():
    import numpy as np
    from mpl_toolkits.mplot3d import proj3d
    from roc_mcs.gui.instrument_kinematics.plotting import set_camera_axis_view

    figure = make_panel_figure(InstrumentGeometry(), "d")
    axes = figure.axes[0]
    world_axes = {
        "x": np.array((1.0, 0.0, 0.0)),
        "y": np.array((0.0, 1.0, 0.0)),
        "z": np.array((0.0, 0.0, 1.0)),
    }
    for axis, direction in world_axes.items():
        world_up = np.array((0.0, 1.0, 0.0)) if axis == "z" else np.array((0.0, 0.0, 1.0))
        for polarity in (1, -1):
            set_camera_axis_view(axes, axis, polarity)
            matrix = axes.get_proj()
            origin = np.asarray(proj3d.proj_transform(0.0, 0.0, 0.0, matrix)[:2])
            up_screen = np.asarray(proj3d.proj_transform(*(100.0 * world_up), matrix)[:2]) - origin
            view_direction = -polarity * direction
            world_right = np.cross(view_direction, world_up)
            right_screen = np.asarray(proj3d.proj_transform(*(100.0 * world_right), matrix)[:2]) - origin
            assert up_screen[1] > 0.0
            assert right_screen[0] > 0.0
    figure.clear()


def test_incident_beam_height_is_consistent_across_orthographic_and_3d_views():
    import numpy as np

    geometry = InstrumentGeometry(
        psi_axis_height_mm=91.0,
        ring_radius_mm=67.0,
        incident_beam_height_offset_mm=23.0,
    )
    beam_z = float(incident_beam_point(geometry)[2])

    # A (side/X-Z): the actual projected beam line and visible limits move in Z.
    side = make_panel_figure(geometry, "a")
    side_ax = side.axes[0]
    assert any(
        abs(float(line.get_ydata()[0]) - beam_z) < 1e-9
        and abs(float(line.get_ydata()[-1]) - beam_z) < 1e-9
        and line.get_color() == "#a8750d"
        for line in side_ax.lines
    )
    assert side_ax.get_ylim()[0] <= beam_z <= side_ax.get_ylim()[1]
    side.clear()

    # B (end/Y-Z): a beam cross-section marker is placed at the same LAB height.
    end = make_panel_figure(geometry, "b")
    end_ax = end.axes[0]
    assert any(
        len(line.get_xdata()) == 1
        and len(line.get_ydata()) == 1
        and abs(float(line.get_xdata()[0])) < 1e-9
        and abs(float(line.get_ydata()[0]) - beam_z) < 1e-9
        and line.get_marker() == "o"
        for line in end_ax.lines
    )
    assert end_ax.get_ylim()[0] <= beam_z <= end_ax.get_ylim()[1]
    end.clear()

    # C (plan/X-Y): height is not representable in this projection, so the
    # view explicitly reports the offset instead of silently appearing to move.
    plan = make_panel_figure(geometry, "c")
    assert any("ΔZ пучка = +23.0 мм" in text.get_text() for text in plan.axes[0].texts)
    plan.clear()

    # D (3D): the beam remains at its LAB height and contributes to scene bounds.
    scene = make_panel_figure(geometry, "d")
    scene_ax = scene.axes[0]
    assert scene_ax.get_zlim3d()[0] <= beam_z <= scene_ax.get_zlim3d()[1]
    quiver_segments = [
        getattr(collection, "_segments3d", None)
        for collection in scene_ax.collections
        if getattr(collection, "_segments3d", None)
    ]
    assert any(
        any(np.allclose(np.asarray(segment)[:, 2], beam_z, atol=1e-8)
            for segment in segments)
        for segments in quiver_segments
    )
    scene.clear()


def test_optional_monochromator_renders_two_paths_in_all_four_views(_xraylib_for_mono_plots):
    geometry = InstrumentGeometry(monochromator_enabled=True)
    for key in "abcd":
        figure = make_panel_figure(geometry, key)
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        axes = figure.axes[0]
        if key in "abc":
            assert any("Si(400)" in text.get_text() for text in axes.texts) or key == "b"
            assert len(axes.collections) >= 1  # finite crystal footprint
        else:
            labels = [line.get_label() for line in axes.lines]
            assert "вход Kα₁" in labels
            assert "вход Kα₂" in labels
            assert "выход Kα₁ → прежний +X" in labels
            assert "выход Kα₂" in labels
        figure.clear()


def test_monochromator_disabled_keeps_original_beam_artists_and_hides_optics():
    geometry = InstrumentGeometry(monochromator_enabled=False)
    for key in "abc":
        figure = make_panel_figure(geometry, key)
        axes = figure.axes[0]
        assert not any("Si(" in text.get_text() for text in axes.texts)
        if key in "ac":
            assert any(
                line.get_color() == "#a8750d" and len(line.get_xdata()) >= 2
                for line in axes.lines
            )
        figure.clear()


def test_monochromator_enabled_replaces_the_old_upstream_beam_line_in_side_view(_xraylib_for_mono_plots):
    from roc_mcs.diffraction_geometry.silicon_monochromator import trace_silicon_bragg_monochromator

    geometry = InstrumentGeometry(monochromator_enabled=True)
    figure = make_panel_figure(geometry, "a")
    axes = figure.axes[0]
    assert any("Mo-трубка" in text.get_text() for text in axes.texts)
    assert any("Kα₁" in text.get_text() for text in axes.texts)
    assert any("Kα₂" in text.get_text() for text in axes.texts)
    # The former full-width +X beam annotation is not drawn before the crystal.
    assert not any(text.get_text() == r"$\vec{k}_i$  (+X)" for text in axes.texts)
    figure.clear()


def test_monochromator_roll_is_visible_as_horizontal_dispersion_in_plan_and_end_views(_xraylib_for_mono_plots):
    import numpy as np

    geometry = InstrumentGeometry(monochromator_enabled=True, monochromator_roll_deg=90.0)
    plan = make_panel_figure(geometry, "c")
    plan_text = " ".join(text.get_text() for text in plan.axes[0].texts)
    assert "ΔY=" in plan_text and "ΔZ=" in plan_text
    assert "ΔY=+" in plan_text
    plan.canvas.draw()
    plan.clear()

    end = make_panel_figure(geometry, "b")
    end_text = " ".join(text.get_text() for text in end.axes[0].texts)
    assert "ΔY=" in end_text and "ΔZ=" in end_text
    assert "ΔZ=+0.000" in end_text or "ΔZ=-0.000" in end_text
    end.canvas.draw()
    end.clear()
