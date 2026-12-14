from __future__ import annotations

import numpy as np

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from roc_mcs.gui.instrument_kinematics.vtk_scene import (
    _vtk_mechanical_palette, build_instrument_scene_data,
)


def _finite_polygons(polygons):
    return all(np.all(np.isfinite(poly)) and poly.shape[1] == 3 and len(poly) >= 3
               for poly in polygons)


def test_omega_housing_is_a_solid_renderer_only_reconstruction():
    geometry = InstrumentGeometry()
    scene = build_instrument_scene_data(geometry, "light")

    assert len(scene.solids["omega_housing"]) >= 160
    assert len(scene.solids["omega_rotor"]) >= 160
    assert len(scene.solids["omega_flange"]) >= 500
    assert len(scene.solids["omega_scale_band"]) >= 300
    assert len(scene.lines["omega_scale_minor"]) == 2 * 36
    assert len(scene.lines["omega_scale_major"]) == 2 * 36
    assert sum(1 for _point, _text, material in scene.labels if material == "scale_text") == 24

    for key in ("omega_housing", "omega_rotor", "omega_flange", "omega_scale_band"):
        assert _finite_polygons(scene.solids[key])

    x0, x1, y0, y1, z0, z1 = scene.bounds
    radius = geometry.omega_stage_radius_mm
    axis = geometry.omega_eccentricity_x_mm, geometry.omega_eccentricity_y_mm
    assert x0 <= axis[0] - radius and x1 >= axis[0] + radius
    assert y0 <= axis[1] - radius and y1 >= axis[1] + radius
    # The displayed housing follows the photo-derived aspect ratio, while the
    # numerical model keeps its original schematic envelope unchanged.
    from roc_mcs.diffraction_geometry.instrument_kinematics import omega_stage_bounds
    model_low, model_high = omega_stage_bounds(geometry)
    assert np.isclose(model_high[2] - model_low[2], geometry.omega_stage_height_mm)
    rendered_low = min(poly[:, 2].min() for poly in scene.solids["omega_housing"])
    assert rendered_low < model_low[2] - 100.0
    assert z0 < rendered_low and z1 > model_high[2]


def test_omega_graduations_follow_existing_omega_angle_without_moving_housing():
    zero = build_instrument_scene_data(InstrumentGeometry(omega_deg=0.0), "light")
    rotated = build_instrument_scene_data(InstrumentGeometry(omega_deg=37.0), "light")

    assert np.allclose(zero.solids["omega_housing"][0], rotated.solids["omega_housing"][0])
    assert np.allclose(zero.solids["omega_rotor"][0], rotated.solids["omega_rotor"][0])
    assert not np.allclose(zero.lines["omega_scale_minor"][0], rotated.lines["omega_scale_minor"][0])
    assert np.allclose(zero.solids["omega_reference"][0],
                       rotated.solids["omega_reference"][0])

    zero_screws = [p for p, material, _r in zero.markers if material == "machine_fastener"]
    rotated_screws = [p for p, material, _r in rotated.markers if material == "machine_fastener"]
    assert len(zero_screws) == len(rotated_screws) == 4
    assert not np.allclose(zero_screws[0], rotated_screws[0])


def test_detector_drum_has_its_own_rotating_scale_and_fixed_zero_reference():
    geometry_zero = InstrumentGeometry(detector_enabled=True, detector_angle_deg=0.0)
    geometry_rotated = InstrumentGeometry(detector_enabled=True, detector_angle_deg=28.0)
    zero = build_instrument_scene_data(geometry_zero, "light")
    rotated = build_instrument_scene_data(geometry_rotated, "light")

    assert len(zero.solids["detector_scale"]) >= 180
    assert len(zero.solids["detector_scale_band"]) >= 500
    assert len(zero.solids["detector_zero"]) == 1
    assert len(zero.solids["detector_zero_pointer"]) == 1
    assert len(zero.solids["detector_marker"]) == 1
    assert len(zero.lines["detector_zero_pointer"]) == 5
    assert len(zero.lines["detector_scale_minor"]) == 36
    assert len(zero.lines["detector_scale_major"]) == 36
    assert _finite_polygons(zero.solids["detector_scale"])
    assert _finite_polygons(zero.solids["detector_scale_band"])

    # The scale markings and orange witness mark follow detector_angle_deg;
    # the stationary zero plate remains in the same LAB location.
    assert not np.allclose(zero.lines["detector_scale_minor"][0], rotated.lines["detector_scale_minor"][0])
    assert np.allclose(zero.solids["detector_zero"][0], rotated.solids["detector_zero"][0])
    assert np.allclose(zero.solids["detector_zero_pointer"][0],
                       rotated.solids["detector_zero_pointer"][0])
    assert not np.allclose(zero.solids["detector_marker"][0],
                           rotated.solids["detector_marker"][0])

    # At the zero detector angle, the orange witness and fixed index lie on
    # the same radial line; the display offset changes radius, not phase.
    pointer_tip = zero.solids["detector_zero_pointer"][0][2, :2]
    marker_center = zero.solids["detector_marker"][0][:, :2].mean(axis=0)
    axis_xy = np.asarray((
        geometry_zero.omega_eccentricity_x_mm,
        geometry_zero.omega_eccentricity_y_mm,
    ), dtype=float)
    pointer_direction = pointer_tip - axis_xy
    marker_direction = marker_center - axis_xy
    cosine = np.dot(pointer_direction, marker_direction) / (
        np.linalg.norm(pointer_direction) * np.linalg.norm(marker_direction)
    )
    assert cosine > 0.999
    assert geometry_zero.detector_angle_deg == 0.0
    assert geometry_rotated.detector_angle_deg == 28.0


def test_vtk_mechanical_palette_keeps_scale_drums_readable_in_both_themes():
    light = _vtk_mechanical_palette("light")
    dark = _vtk_mechanical_palette("dark")
    assert light["detector_scale"] == "#C9D1D4"
    assert dark["detector_scale"] == "#B7C3C9"
    assert light["omega_housing"] != light["omega_rotor"]
    assert light["detector_marker"].startswith("#")
    assert light["detector_zero_pointer"] != light["detector_zero"]


def test_support_platforms_gussets_and_sample_carrier_follow_the_existing_rigid_body():
    geometry = InstrumentGeometry()
    scene = build_instrument_scene_data(geometry, "light")

    assert len(scene.solids["support_base_plate"]) == 10
    assert len(scene.solids["support_upper_plate"]) == 10
    assert len(scene.solids["support_bracket"]) == 10
    assert len(scene.solids["sample_carrier_disk"]) == 96 * 2
    assert len(scene.lines["support_plate_edges"]) == 4
    assert len(scene.lines["support_bracket_edges"]) == 4
    for key in ("support_base_plate", "support_upper_plate", "support_bracket", "sample_carrier_disk"):
        assert _finite_polygons(scene.solids[key])

    # At the nominal pose, the two plates are exactly stacked: red base
    # [-9,-6] mm, green upper [-6,-3] mm, and the existing table starts at -3.
    base_upper_face = scene.solids["support_base_plate"][0]
    upper_upper_face = scene.solids["support_upper_plate"][0]
    assert np.allclose(base_upper_face[:, 2], -6.0)
    assert np.allclose(upper_upper_face[:, 2], -3.0)
    table_bottom = min(float(poly[:, 2].min()) for poly in scene.solids["table"])
    np.testing.assert_allclose(table_bottom, -3.0, atol=1e-9)

    moved = build_instrument_scene_data(
        InstrumentGeometry(psi_deg=37.0, omega_deg=-21.0), "light"
    )
    assert not np.allclose(scene.solids["support_base_plate"][0], moved.solids["support_base_plate"][0])
    assert not np.allclose(scene.solids["sample_carrier_disk"][0], moved.solids["sample_carrier_disk"][0])


def test_omega_scale_collar_height_is_reduced_without_changing_tick_count():
    geometry = InstrumentGeometry()
    scene = build_instrument_scene_data(geometry, "light")
    z_spans = [float(np.ptp(poly[:, 2])) for poly in scene.solids["omega_scale_band"]]
    assert z_spans and max(z_spans) <= 0.44 + 1.0e-9
    visual_stage_height = max(
        geometry.omega_stage_height_mm,
        0.92 * (2.0 * geometry.omega_stage_radius_mm),
    )
    rotor_z = np.concatenate([poly[:, 2] for poly in scene.solids["omega_rotor"]])
    assert float(np.ptp(rotor_z)) < 0.23 * visual_stage_height
    assert len(scene.lines["omega_scale_minor"]) == 72
    assert len(scene.lines["omega_scale_major"]) == 72
    # The two graduation rows remain distinct within the slimmer collar.
    row_centres = sorted({round(float(np.mean(poly[:, 2])), 2)
                          for poly in scene.solids["omega_scale_band"]})
    assert len(row_centres) == 2
    assert row_centres[1] - row_centres[0] > 10.0


def test_detector_vertical_riser_is_tapered_only_in_the_renderer():
    from roc_mcs.diffraction_geometry.detector_assembly import detector_assembly_geometry

    geometry = InstrumentGeometry(detector_enabled=True)
    domain = detector_assembly_geometry(geometry)
    scene = build_instrument_scene_data(geometry, "light")
    edges = scene.lines["detector_riser_edges"]
    assert len(edges) == 4
    assert all(np.all(np.isfinite(line)) and line.shape == (2, 3) for line in edges)

    # The domain remains an ordinary constant-section arm; the display copy
    # is broader at the elbow and narrower at its upper attachment.
    display_bottom = np.asarray([edge[0] for edge in edges])
    display_top = np.asarray([edge[1] for edge in edges])
    radial = domain.radial
    tangent = domain.tangent

    def projected_span(points, axis):
        projection = points @ axis
        return float(projection.max() - projection.min())

    assert all(float(edge[1, 2]) > float(edge[0, 2]) for edge in edges)
    assert projected_span(display_top, radial) < projected_span(display_bottom, radial)
    assert projected_span(display_top, tangent) < projected_span(display_bottom, tangent)
    # Building the render scene must not mutate the frozen domain assembly.
    domain_again = detector_assembly_geometry(geometry)
    np.testing.assert_allclose(domain.vertical_arm_vertices, domain_again.vertical_arm_vertices)


def test_vtk_scene_exposes_subtle_transverse_axis_and_nonzero_slide_vector():
    from roc_mcs.diffraction_geometry.instrument_kinematics import state

    base_geometry = InstrumentGeometry(
        psi_bearing_deg=27.0, psi_deg=43.0, omega_deg=-51.0,
    )
    shifted_geometry = InstrumentGeometry(
        **{
            **base_geometry.__dict__,
            "carrier_transverse_offset_mm": 7.5,
        }
    )
    base = build_instrument_scene_data(base_geometry, "light")
    shifted = build_instrument_scene_data(shifted_geometry, "dark")

    assert len(base.lines["transverse_slide_axis"]) == 9
    assert base.lines["transverse_slide_offset"] == ()
    assert len(shifted.lines["transverse_slide_axis"]) == 9
    assert len(shifted.lines["transverse_slide_offset"]) == 1

    current = state(shifted_geometry)
    offset_line = shifted.lines["transverse_slide_offset"][0]
    assert np.allclose(
        offset_line[1] - offset_line[0],
        7.5 * current.transverse_stage_axis_direction,
        atol=1e-10,
    )
    axis_directions = [
        path[1] - path[0] for path in shifted.lines["transverse_slide_axis"]
    ]
    for direction in axis_directions:
        np.testing.assert_allclose(direction[2], 0.0, atol=1e-12)
        assert abs(float(np.dot(direction, current.psi_axis_direction))) < 1e-10
    assert any("s⊥" in label for _point, label, material in shifted.labels if material == "slide")
    assert "s⊥=+7.50 мм" in shifted.caption

    for path in shifted.lines["transverse_slide_axis"]:
        assert path.shape == (2, 3)
        assert np.isfinite(path).all()
    for point, _material, _radius in shifted.markers:
        assert np.isfinite(point).all()
