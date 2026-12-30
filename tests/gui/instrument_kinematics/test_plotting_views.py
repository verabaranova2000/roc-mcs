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

    def Crystal_F_H_StructureFactor(self, crystal, energy_kev, h, k, l, debye, rel_angle):
        # The GUI geometry test needs only a finite non-zero structure factor
        # to exercise the Darwin-weighted finite-beam rendering path.
        # Scientific structure-factor values are covered by theory/crystals tests.
        return complex(32.0, 0.0)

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
        incident_beam_height_above_omega_surface_mm=23.0,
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
    assert any("hω пучка = 23.0 мм над цилиндром ω" in text.get_text() for text in plan.axes[0].texts)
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


def test_orthographic_box_fills_and_edges_use_only_camera_visible_faces():
    import numpy as np
    from roc_mcs.gui.instrument_kinematics.plotting import (
        _projection_view_vector, _visible_box_faces,
    )
    from roc_mcs.diffraction_geometry.instrument_kinematics import sample_vertices, transform_points

    box = transform_points(sample_vertices(InstrumentGeometry()), InstrumentGeometry())
    for view in ("side", "end", "plan"):
        viewer = _projection_view_vector(view)
        visible = _visible_box_faces(box, view)
        assert visible
        for face in visible:
            points = box[list(face)]
            normal = np.cross(points[1] - points[0], points[2] - points[0])
            normal /= np.linalg.norm(normal)
            if np.dot(normal, points.mean(axis=0) - box.mean(axis=0)) < 0:
                normal = -normal
            assert float(np.dot(normal, viewer)) > 0.0
        assert len(visible) == 1  # Axis-aligned sample: one front face per orthographic view.


def test_combined_mechanical_mesh_keeps_table_and_specimen_opaque_and_omits_only_contact_face(monkeypatch):
    import numpy as np
    import mpl_toolkits.mplot3d.art3d as art3d
    from roc_mcs.diffraction_geometry.instrument_kinematics import sample_vertices, table_vertices, transform_points
    from roc_mcs.gui.instrument_kinematics.plotting import (
        BOX_FACES, _draw_mechanical_solid_mesh_3d,
    )

    captured = {}

    class CaptureCollection:
        def __init__(self, polygons, **kwargs):
            captured["polygons"] = [np.asarray(polygon, dtype=float) for polygon in polygons]
            captured["kwargs"] = kwargs
        def set_zorder(self, value):
            captured["zorder"] = value

    class CaptureAxes:
        def add_collection3d(self, collection):
            captured["collection"] = collection

    monkeypatch.setattr(art3d, "Poly3DCollection", CaptureCollection)
    geometry = InstrumentGeometry()
    sample = transform_points(sample_vertices(geometry), geometry)
    table = transform_points(table_vertices(geometry), geometry)
    _draw_mechanical_solid_mesh_3d(CaptureAxes(), geometry, table, sample)

    polygons = captured["polygons"]
    # sample_vertices stores its four lower vertices first: face 0 is the
    # −n underside, coincident with the table top.
    underside = sample[list(BOX_FACES[0])]
    def contains_polygon(expected):
        return any(
            poly.shape == expected.shape and np.allclose(poly, expected)
            for poly in polygons
        )

    assert not contains_polygon(underside)
    # The other five specimen faces are present; no lateral wall is discarded.
    for face_index in (1, 2, 3, 4, 5):
        expected = sample[list(BOX_FACES[face_index])]
        assert contains_polygon(expected)
    # All physical surfaces are opaque; there is no alpha-through tabletop/sample mesh.
    colors = captured["kwargs"]["facecolors"]
    assert all(float(color[3]) == pytest.approx(1.0) for color in colors)


def test_detector_scale_and_table_are_built_in_the_same_physical_depth_mesh(monkeypatch):
    import mpl_toolkits.mplot3d.art3d as art3d
    from roc_mcs.diffraction_geometry.detector_assembly import detector_assembly_geometry
    from roc_mcs.gui.instrument_kinematics.plotting import _draw_mechanical_solid_mesh_3d
    captured = {}

    class CaptureCollection:
        def __init__(self, polygons, **kwargs):
            captured["polygons"] = list(polygons)
        def set_zorder(self, value):
            pass

    class CaptureAxes:
        def add_collection3d(self, collection):
            captured["collection"] = collection
        def scatter(self, *args, **kwargs):
            pass
        def plot(self, *args, **kwargs):
            pass

    monkeypatch.setattr(art3d, "Poly3DCollection", CaptureCollection)
    geometry = InstrumentGeometry(detector_enabled=True)
    from roc_mcs.diffraction_geometry.instrument_kinematics import sample_vertices, table_vertices, transform_points
    _draw_mechanical_solid_mesh_3d(
        CaptureAxes(), geometry,
        transform_points(table_vertices(geometry), geometry),
        transform_points(sample_vertices(geometry), geometry),
        detector=detector_assembly_geometry(geometry),
    )
    # One collection contains both the detector scale side facets and table faces.
    assert len(captured["polygons"]) > 150


def test_orthographic_panels_fill_the_available_figure_area_without_distorting_scale():
    for key in "abc":
        figure = make_panel_figure(InstrumentGeometry(), key)
        axes = figure.axes[0]
        assert axes.get_aspect() == 1.0
        assert axes.get_adjustable() == "datalim"
        assert axes.get_autoscalex_on() and axes.get_autoscaley_on()
        assert figure.subplotpars.left == pytest.approx(0.065)
        assert figure.subplotpars.right == pytest.approx(0.995)
        assert figure.subplotpars.bottom == pytest.approx(0.075)
        assert figure.subplotpars.top == pytest.approx(0.975)
        FigureCanvasAgg(figure)
        figure.canvas.draw()
        # Equal physical units are retained; the available axes box is not
        # reduced to a small centred rectangle by adjustable='box'.
        assert axes.get_position().width > 0.85
        assert axes.get_position().height > 0.82
        figure.clear()


def test_vtk_scene_primitives_reuse_the_validated_domain_geometry():
    import numpy as np
    from roc_mcs.diffraction_geometry.instrument_kinematics import (
        arm_endpoints, nominal_points, ring_paths, sample_vertices,
        state, table_vertices, transform_points,
    )
    from roc_mcs.gui.instrument_kinematics.vtk_scene import build_instrument_scene_data

    geometry = InstrumentGeometry(
        omega_deg=21.0, psi_deg=-13.0, psi_bearing_deg=17.0,
        specimen_position_radius_mm=4.0, specimen_position_azimuth_deg=28.0,
    )
    scene = build_instrument_scene_data(geometry, "dark")
    expected_table = transform_points(table_vertices(geometry), geometry)
    expected_sample = transform_points(sample_vertices(geometry), geometry)
    expected_ring = np.vstack([transform_points(path, geometry) for path in ring_paths(geometry)])
    # The mechanical reconstruction names the physical tabletop explicitly;
    # the legacy schematic "table" collection remains empty for compatibility.
    scene_table_points = np.vstack(scene.solids["support_upper_plate"])
    scene_sample_points = np.vstack(scene.solids["sample"])
    scene_ring_points = np.vstack(scene.solids["ring_face"])

    assert np.all(np.isfinite(scene_table_points))
    assert np.all(np.isfinite(scene_sample_points))
    assert np.all(np.isfinite(scene_ring_points))
    assert scene.solids["support_upper_plate"]
    assert scene.solids["sample"]  # five faces: tabletop-contacting underside is omitted
    assert len(scene.solids["ring_face"]) > 400  # segmented arch plus the notched mounting body
    assert np.allclose(np.min(scene_table_points, axis=0), np.min(expected_table, axis=0))
    assert np.allclose(np.max(scene_table_points, axis=0), np.max(expected_table, axis=0))
    assert np.allclose(np.min(scene_sample_points, axis=0), np.min(expected_sample, axis=0))
    assert np.allclose(np.max(scene_sample_points, axis=0), np.max(expected_sample, axis=0))
    # The ring arch and notched lower mounting body use a segmented solid mesh;
    # tessellation remains within 0.1 mm of the analytical annotation paths.
    assert np.max(np.abs(np.min(scene_ring_points, axis=0) - np.min(expected_ring, axis=0))) < 0.1
    assert np.max(np.abs(np.max(scene_ring_points, axis=0) - np.max(expected_ring, axis=0))) < 0.1
    assert np.allclose(arm_endpoints(geometry)[0], state(geometry).sample_seat)
    assert np.all(np.isfinite(scene.bounds))
    assert scene.initial_camera_direction == (1.7, -2.3, 1.6)


def test_vtk_scene_detector_components_are_generated_only_when_detector_is_enabled():
    from roc_mcs.gui.instrument_kinematics.vtk_scene import build_instrument_scene_data

    disabled = build_instrument_scene_data(InstrumentGeometry(detector_enabled=False))
    enabled = build_instrument_scene_data(InstrumentGeometry(detector_enabled=True))
    assert not disabled.solids["detector_scale"]
    assert len(enabled.solids["detector_scale"]) >= 96
    assert enabled.solids["detector_metal"]
    assert enabled.solids["detector_body"]
    assert enabled.solids["detector_glass"]
    assert len(enabled.translucent["sensor"]) == 6
    assert any("AdvaPIX TPX3" in label for _, label, _ in enabled.labels)


def test_vtk_scene_preserves_the_configured_silicon_optic_and_two_wavelength_beam(_xraylib_for_mono_plots):
    import numpy as np
    from roc_mcs.gui.instrument_kinematics.vtk_scene import build_instrument_scene_data

    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_hkl="400",
        monochromator_roll_deg=12.0,
        beam_envelope_enabled=True,
        beam_input_width_mm=8.25,
        beam_input_height_mm=14.08,
    )
    scene = build_instrument_scene_data(geometry)
    assert len(scene.solids["monochromator"]) == 6
    assert scene.lines["beam"]
    assert scene.lines["kalpha2"]
    assert scene.translucent["beam"]
    assert scene.translucent["kalpha2"]
    assert any(label == "Kα₁" for _, label, _ in scene.labels)
    assert any(label == "Kα₂" for _, label, _ in scene.labels)
    for group in (*scene.solids.values(), *scene.translucent.values(), *scene.lines.values()):
        for primitive in group:
            assert np.all(np.isfinite(primitive))


def test_incident_beam_terminates_at_full_virtual_sample_section_when_sample_intersects(_xraylib_for_mono_plots):
    """The incident beam keeps its full section; detector continuation is not rendered."""
    import numpy as np
    from roc_mcs.gui.instrument_kinematics.plotting import (
        _beam_envelope_for, _silicon_monochromator_trace,
    )
    from roc_mcs.gui.instrument_kinematics.vtk_scene import build_instrument_scene_data

    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_hkl="400",
        monochromator_roll_deg=12.0,
        beam_envelope_enabled=True,
        beam_input_width_mm=8.25,
        beam_input_height_mm=14.08,
        detector_enabled=True,
    )
    trace = _silicon_monochromator_trace(geometry)
    envelope = _beam_envelope_for(geometry, trace)
    assert envelope is not None
    scene = build_instrument_scene_data(geometry)

    for branch, material in zip(envelope.branches, ("beam", "kalpha2")):
        assert branch.specimen_face_patches, "fixture must exercise the sample-intersection path"
        expected_outline = np.vstack((branch.sample_plane_polygon, branch.sample_plane_polygon[0]))
        assert any(
            path.shape == expected_outline.shape
            and np.allclose(path, expected_outline, rtol=0.0, atol=1e-8)
            for path in scene.lines[material]
        ), f"{material} full virtual sample-plane section was omitted"

        # All full-section cap vertices remain in the incident volume.  The
        # actual specimen footprint is smaller and appears only as its own
        # entry-face outline; it cannot become the free-space beam terminal.
        rendered_vertices = np.vstack(scene.translucent[material])
        for point in branch.sample_plane_polygon:
            assert np.min(np.linalg.norm(rendered_vertices - point[None, :], axis=1)) <= 1.0e-7

        detector_outline = np.vstack((branch.detector_polygon, branch.detector_polygon[0]))
        assert not any(
            path.shape == detector_outline.shape
            and np.allclose(path, detector_outline, rtol=0.0, atol=1e-8)
            for path in scene.lines[material]
        ), f"{material} primary bundle must not continue to the detector"
