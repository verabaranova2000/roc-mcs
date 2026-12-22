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


def test_mechanical_table_ring_mount_without_triangular_plates_washers_and_columns_follow_rigid_body():
    geometry = InstrumentGeometry()
    scene = build_instrument_scene_data(geometry, "light")

    assert len(scene.solids["support_base_plate"]) == 8  # hexagonal prism: 6 sides + 2 caps
    assert len(scene.solids["support_upper_plate"]) == 10  # octagonal prism: 8 sides + 2 caps
    # The former web/flange and the later-added triangular plates are both
    # absent. The ring meets the lower platform through its notched rectangular
    # mounting body directly; no auxiliary bracket solids are generated.
    assert len(scene.solids["ring_face"]) > 400
    assert len(scene.solids["support_ring_web"]) == 0
    assert len(scene.solids["support_bracket"]) == 0
    assert len(scene.solids["press_column"]) == 4 * (32 * 3)
    column_points = np.concatenate(scene.solids["press_column"], axis=0)
    assert np.isclose(float(column_points[:, 2].min()), 88.0)
    assert np.isclose(float(column_points[:, 2].max()), 579.0)
    assert len(scene.solids["sample_carrier_disk"]) == 0
    assert len(scene.solids["sample_carrier_washer_lower"]) == 96 * 4
    assert len(scene.solids["sample_carrier_washer_upper"]) == 96 * 3
    assert len(scene.lines["support_plate_edges"]) == 4
    assert len(scene.lines["support_bracket_edges"]) == 0
    for key in (
        "ring_face", "support_base_plate", "support_upper_plate",
        "press_column", "sample_carrier_washer_lower", "sample_carrier_washer_upper",
    ):
        assert _finite_polygons(scene.solids[key])

    # Calibrated LAB datum: cylinder top Z=0; lower plate [88,98],
    # upper plate [98,118], lower washer [118,121], upper washer [121,124].
    base_top = scene.solids["support_base_plate"][1]
    table_bottom = scene.solids["support_upper_plate"][0]
    table_top = scene.solids["support_upper_plate"][1]
    assert np.allclose(base_top[:, 2], 98.0)
    assert np.allclose(table_bottom[:, 2], 98.0)
    assert np.allclose(table_top[:, 2], 118.0)

    # The lower plate is measured from the ring-face joint datum: its rear
    # edge spans u=0..106 mm, the transverse width is 106 mm, and the plate
    # occupies the measured vertical interval [88,98] mm.
    lower_platform_points = np.concatenate(scene.solids["support_base_plate"], axis=0)
    assert np.isclose(float(np.ptp(lower_platform_points[:, 0])), 106.0)
    assert np.isclose(float(np.ptp(lower_platform_points[:, 1])), 106.0)
    assert np.isclose(float(lower_platform_points[:, 2].min()), 88.0)
    assert np.isclose(float(lower_platform_points[:, 2].max()), 98.0)
    ring_points = np.concatenate(scene.solids["ring_face"], axis=0)
    assert np.isclose(float(ring_points[:, 2].min()), 98.0, atol=0.03)
    assert np.isclose(float(ring_points[:, 2].max()), 214.0, atol=0.03)
    # On the front face (x=61), the bore and outer rim are concentric about
    # the ψ axis at LAB Z=161 mm, with radii 31 and 53 mm.
    front_face_x = float(ring_points[:, 0].min())
    front_face = ring_points[np.isclose(ring_points[:, 0], front_face_x)]
    radial = np.hypot(front_face[:, 1], front_face[:, 2] - 161.0)
    circular_profile = radial[radial <= 53.0 + 1.0e-8]
    assert np.isclose(float(circular_profile.min()), 31.0, atol=1e-8)
    assert np.isclose(float(circular_profile.max()), 53.0, atol=1e-8)

    lower_washer_top_z = max(float(poly[:, 2].max()) for poly in scene.solids["sample_carrier_washer_lower"])
    upper_washer_top_z = max(float(poly[:, 2].max()) for poly in scene.solids["sample_carrier_washer_upper"])
    assert np.isclose(lower_washer_top_z, 121.0)
    assert np.isclose(upper_washer_top_z, 124.0)

    # The upper washer is a solid seating disk: its top is triangulated to the
    # centre point rather than built as an annulus around a through-hole.
    upper_top_faces = [
        poly for poly in scene.solids["sample_carrier_washer_upper"]
        if poly.shape == (3, 3) and np.allclose(poly[:, 2], 124.0)
    ]
    assert len(upper_top_faces) == 96
    assert all(
        np.any(np.linalg.norm(poly[:, :2], axis=1) < 1.0e-10)
        for poly in upper_top_faces
    )

    # The washer stack is concentric with the sample-seat datum; the omega axis
    # belongs to the graduated cylinder and is intentionally a separate Z=0 line.
    from roc_mcs.diffraction_geometry.instrument_kinematics import nominal_points
    reference = nominal_points(geometry)
    assert np.allclose(reference["omega_axis_point"][:2], (0.0, 0.0))
    assert reference["omega_axis_point"][2] == 0.0
    assert not np.allclose(reference["omega_axis_point"], reference["sample_seat"])
    washer_points = np.concatenate(scene.solids["sample_carrier_washer_lower"], axis=0)
    assert np.allclose(washer_points[:, :2].mean(axis=0), reference["sample_seat"][:2], atol=1e-10)

    moved = build_instrument_scene_data(
        InstrumentGeometry(psi_deg=37.0, omega_deg=-21.0), "light"
    )
    assert not np.allclose(scene.solids["support_base_plate"][0], moved.solids["support_base_plate"][0])
    assert not np.allclose(scene.solids["sample_carrier_washer_lower"][0],
                           moved.solids["sample_carrier_washer_lower"][0])


def test_washer_dimensions_drive_rendered_diameters_and_heights_independently():
    geometry = InstrumentGeometry(
        washer_lower_outer_diameter_mm=32.0,
        washer_lower_thickness_mm=7.0,
        washer_upper_outer_diameter_mm=44.0,
        washer_upper_thickness_mm=5.0,
    )
    scene = build_instrument_scene_data(geometry, "light")
    lower = np.concatenate(scene.solids["sample_carrier_washer_lower"], axis=0)
    upper = np.concatenate(scene.solids["sample_carrier_washer_upper"], axis=0)

    assert np.isclose(np.linalg.norm(lower[:, :2], axis=1).max(), 16.0)
    assert np.isclose(np.linalg.norm(upper[:, :2], axis=1).max(), 22.0)
    # The support plates remain fixed in LAB. The custom washer stack is
    # built directly on the upper plate at Z=118 mm and raises the seat to 130.
    assert np.isclose(float(lower[:, 2].min()), 118.0)
    assert np.isclose(float(lower[:, 2].max()), 125.0)
    assert np.isclose(float(upper[:, 2].min()), 125.0)
    assert np.isclose(float(upper[:, 2].max()), 130.0)


def test_press_columns_are_controlled_by_the_json_geometry_switch_only():
    enabled = InstrumentGeometry(show_press_columns=True)
    disabled = InstrumentGeometry(show_press_columns=False)
    scene_enabled = build_instrument_scene_data(enabled, "light")
    scene_disabled = build_instrument_scene_data(disabled, "light")
    assert len(scene_enabled.solids["press_column"]) == 384
    assert len(scene_disabled.solids["press_column"]) == 0
    # Rendering switch does not alter any kinematic axis or the support/table geometry.
    from roc_mcs.diffraction_geometry.instrument_kinematics import nominal_points
    for key in ("sample_seat", "ring_center", "omega_axis_point", "psi_axis_point"):
        assert np.allclose(nominal_points(enabled)[key], nominal_points(disabled)[key])
    for key in ("ring_face", "support_base_plate", "support_upper_plate", "support_bracket"):
        assert len(scene_enabled.solids[key]) == len(scene_disabled.solids[key])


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


def test_changing_upper_washer_height_does_not_move_ring_or_support_structure():
    from roc_mcs.diffraction_geometry.instrument_kinematics import (
        incident_beam_point, nominal_points,
    )
    from roc_mcs.diffraction_geometry.instrument_support_geometry import (
        minimum_omega_stage_top_clearance_mm, omega_stage_top_z,
    )

    base_g = InstrumentGeometry()
    taller_g = InstrumentGeometry(washer_upper_thickness_mm=9.0)
    base = build_instrument_scene_data(base_g, "light")
    taller = build_instrument_scene_data(taller_g, "light")

    base_points = nominal_points(base_g)
    taller_points = nominal_points(taller_g)
    assert taller_points["ring_center"][2] == base_points["ring_center"][2]
    assert taller_points["psi_axis_point"][2] == base_points["psi_axis_point"][2]
    np.testing.assert_allclose(taller_points["omega_axis_point"], base_points["omega_axis_point"])
    assert taller_points["sample_seat"][2] - base_points["sample_seat"][2] == 6.0
    assert np.allclose(incident_beam_point(base_g), incident_beam_point(taller_g))
    assert omega_stage_top_z(base_g) == omega_stage_top_z(taller_g)
    assert minimum_omega_stage_top_clearance_mm(base_g) == minimum_omega_stage_top_clearance_mm(taller_g)

    # Ring, red lower platform, upper table, and press columns are identical
    # as LAB-space geometry; only the upper shim and sample-seat move upward.
    for key in ("ring_face", "support_base_plate", "support_upper_plate", "press_column",
                "sample_carrier_washer_lower"):
        assert len(base.solids[key]) == len(taller.solids[key])
        for p0, p1 in zip(base.solids[key], taller.solids[key]):
            np.testing.assert_allclose(p0, p1, atol=1e-10)

    base_sample = np.concatenate(base.solids["sample"], axis=0)
    taller_sample = np.concatenate(taller.solids["sample"], axis=0)
    np.testing.assert_allclose(
        taller_sample - base_sample,
        np.tile((0.0, 0.0, 6.0), (len(base_sample), 1)), atol=1e-10,
    )

    base_upper = np.concatenate(base.solids["sample_carrier_washer_upper"], axis=0)
    taller_upper = np.concatenate(taller.solids["sample_carrier_washer_upper"], axis=0)
    assert np.isclose(float(base_upper[:, 2].min()), 121.0)
    assert np.isclose(float(base_upper[:, 2].max()), 124.0)
    assert np.isclose(float(taller_upper[:, 2].min()), 121.0)
    assert np.isclose(float(taller_upper[:, 2].max()), 130.0)
