"""Regression tests for the four-view instrument geometry."""
from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    arm_endpoints,
    incident_beam_point,
    nominal_points,
    ring_paths,
    sample_vertices,
    sample_pose_matrix,
    sample_transform_reference,
    sample_transform_lab,
    omega_stage_bounds,
    state,
    table_vertices,
    transform_points,
    self_test,
)


@pytest.mark.parametrize("bearing", [-143.0, -31.0, 0.0, 37.0, 119.0])
@pytest.mark.parametrize("psi", [-91.0, -23.0, 0.0, 41.0, 78.0])
@pytest.mark.parametrize("omega", [-170.0, -42.0, 0.0, 63.0, 179.0])
def test_table_arm_stays_horizontal_for_axis_bearings_and_motor_poses(bearing, psi, omega):
    g = InstrumentGeometry(
        psi_bearing_deg=bearing,
        psi_deg=psi,
        omega_deg=omega,
        omega_eccentricity_x_mm=3.1,
        omega_eccentricity_y_mm=-2.4,
    )
    ends = arm_endpoints(g)
    assert abs(ends[1, 2] - ends[0, 2]) < 2e-9
    assert abs(state(g).table_arm_direction[2]) < 2e-9


def test_sample_lower_face_coincides_with_upper_washer_plane_after_motion():
    g = InstrumentGeometry(psi_bearing_deg=24.0, psi_deg=36.0, omega_deg=-52.0)
    st = state(g)
    sample = transform_points(sample_vertices(g), g)
    table = transform_points(table_vertices(g), g)
    normal = st.table_normal
    assert np.allclose((sample[:4] - st.sample_seat) @ normal, 0.0, atol=2e-9)
    assert np.allclose(
        (table[8:] - st.sample_seat) @ normal,
        -(g.washer_lower_thickness_mm + g.washer_upper_thickness_mm), atol=2e-9,
    )


def test_specimen_is_an_upright_block_with_independent_xyz_dimensions():
    g = InstrumentGeometry(specimen_x_mm=7.0, specimen_y_mm=9.0, specimen_z_mm=23.0)
    p = sample_vertices(g)
    # The first four points are the lower rectangular face; the next four are upper.
    assert np.linalg.norm(p[1] - p[0]) == pytest.approx(7.0)
    assert np.linalg.norm(p[2] - p[1]) == pytest.approx(9.0)
    assert np.linalg.norm(p[4] - p[0]) == pytest.approx(23.0)


def test_ring_attachment_and_table_arm_are_collinear_with_horizontal_psi_axis():
    g = InstrumentGeometry(psi_bearing_deg=53.0)
    p = nominal_points(g)
    arm = p["ring_attachment"] - p["sample_seat"]
    axis = p["psi_axis_direction"]
    assert np.allclose(arm / np.linalg.norm(arm), axis, atol=1e-12)
    assert abs(arm[2]) < 1e-12
    assert np.linalg.norm(arm) == pytest.approx(g.ring_to_sample_mm)


def test_rigid_body_geometry_is_preserved_and_rotation_is_proper():
    g = InstrumentGeometry(psi_bearing_deg=-38.0, psi_deg=47.0, omega_deg=82.0)
    q = nominal_points(g)
    before = np.vstack((q["sample_seat"], q["ring_attachment"], q["ring_center"],
                        table_vertices(g), sample_vertices(g)))
    after = transform_points(before, g)
    d0 = np.linalg.norm(before[:, None, :] - before[None, :, :], axis=2)
    d1 = np.linalg.norm(after[:, None, :] - after[None, :, :], axis=2)
    assert np.allclose(d0, d1, atol=2e-8)
    r = state(g).rotation
    assert np.allclose(r.T @ r, np.eye(3), atol=1e-10)
    assert np.linalg.det(r) == pytest.approx(1.0, abs=1e-10)


def test_specimen_must_fit_table_width():
    g = InstrumentGeometry(specimen_y_mm=100.0, table_width_mm=95.0)
    with pytest.raises(ValueError, match="восьмиугольной поверхности plate_upper"):
        g.validate()


def test_full_internal_geometry_regression_matrix():
    # Includes the shared ROC-MCS motor-core composition check.
    self_test()


def test_specimen_base_must_fit_table_arm_length():
    g = InstrumentGeometry(table_length_mm=100.0, specimen_x_mm=101.0)
    with pytest.raises(ValueError, match="восьмиугольной поверхности plate_upper"):
        g.validate()



def test_specimen_moves_on_table_as_polar_radius_vector_without_moving_carrier():
    g = InstrumentGeometry(
        specimen_position_radius_mm=8.0,
        specimen_position_azimuth_deg=20.0,
        specimen_yaw_deg=0.0,
        psi_deg=0.0,
        omega_deg=0.0,
    )
    q = nominal_points(g)
    st = state(g)
    expected_offset = np.array((8.0*np.cos(np.deg2rad(20.0)),
                                8.0*np.sin(np.deg2rad(20.0)), 0.0))
    assert np.allclose(st.sample_base_center - st.sample_seat, expected_offset, atol=1e-10)
    # The carrier/reference points are independent of the specimen placement.
    baseline = nominal_points(InstrumentGeometry())
    for key in ("sample_seat", "ring_attachment", "ring_center", "omega_axis_point"):
        assert np.allclose(q[key], baseline[key], atol=1e-12)


def test_specimen_yaw_is_about_its_own_centre_and_table_normal_only():
    g0 = InstrumentGeometry(specimen_position_radius_mm=6.0,
                            specimen_position_azimuth_deg=0.0,
                            specimen_yaw_deg=0.0)
    g1 = InstrumentGeometry(specimen_position_radius_mm=6.0,
                            specimen_position_azimuth_deg=0.0,
                            specimen_yaw_deg=37.0)
    p0, p1 = sample_vertices(g0), sample_vertices(g1)
    c0, c1 = state(g0).sample_center, state(g1).sample_center
    assert np.allclose(c0, c1, atol=1e-12)
    assert np.allclose(p0.mean(axis=0), c0, atol=1e-12)
    assert np.allclose(p1.mean(axis=0), c1, atol=1e-12)
    assert np.allclose(state(g1).sample_normal, (0.0, 0.0, 1.0), atol=1e-12)
    assert np.linalg.norm(p1[1] - p1[0]) == pytest.approx(8.0)
    assert np.linalg.norm(p1[2] - p1[1]) == pytest.approx(8.0)
    assert not np.allclose(p0[0], p1[0])


def test_sample_transform_lab_maps_local_body_coordinates_to_rendered_corners():
    g = InstrumentGeometry(
        psi_bearing_deg=-17.0, psi_deg=28.0, omega_deg=64.0,
        specimen_position_radius_mm=7.0,
        specimen_position_azimuth_deg=24.0,
        specimen_yaw_deg=-31.0,
    )
    transform = sample_transform_lab(g)
    hx, hy, hz = g.specimen_x_mm / 2, g.specimen_y_mm / 2, g.specimen_z_mm / 2
    local = np.asarray((
        (-hx, -hy, -hz, 1.0), (hx, -hy, -hz, 1.0),
        (hx, hy, -hz, 1.0), (-hx, hy, -hz, 1.0),
        (-hx, -hy, hz, 1.0), (hx, -hy, hz, 1.0),
        (hx, hy, hz, 1.0), (-hx, hy, hz, 1.0),
    ))
    by_matrix = (transform @ local.T).T[:, :3]
    by_geometry = transform_points(sample_vertices(g), g)
    assert np.allclose(by_matrix, by_geometry, atol=2e-9)


def test_specimen_pose_does_not_move_table_ring_axes_beam_or_detector():
    from roc_mcs.diffraction_geometry.detector_assembly import detector_assembly_geometry

    base = InstrumentGeometry(detector_enabled=True, detector_angle_deg=37.0)
    moved = InstrumentGeometry(
        **{
            **base.__dict__,
            "specimen_position_radius_mm": 8.0,
            "specimen_position_azimuth_deg": 0.0,
            "specimen_yaw_deg": 28.0,
        }
    )
    base.validate()
    moved.validate()

    for key in ("sample_seat", "ring_center", "ring_attachment",
                "omega_axis_point", "psi_axis_point", "psi_axis_direction"):
        assert np.allclose(nominal_points(base)[key], nominal_points(moved)[key], atol=1e-12)
    assert np.allclose(transform_points(table_vertices(base), base),
                       transform_points(table_vertices(moved), moved), atol=1e-12)
    base_ring = [transform_points(path, base) for path in ring_paths(base)]
    moved_ring = [transform_points(path, moved) for path in ring_paths(moved)]
    assert all(np.allclose(a, b, atol=1e-12) for a, b in zip(base_ring, moved_ring))
    assert np.allclose(incident_beam_point(base), incident_beam_point(moved), atol=1e-12)
    det0 = detector_assembly_geometry(base)
    det1 = detector_assembly_geometry(moved)
    assert np.allclose(det0.active_center, det1.active_center, atol=1e-12)


def test_sample_bottom_face_has_full_planar_contact_after_translation_yaw_and_motors():
    g = InstrumentGeometry(
        specimen_position_radius_mm=8.0,
        specimen_position_azimuth_deg=20.0,
        specimen_yaw_deg=37.0,
        psi_bearing_deg=23.0,
        psi_deg=31.0,
        omega_deg=-47.0,
    )
    st = state(g)
    specimen_lab = transform_points(sample_vertices(g), g)
    table_lab = transform_points(table_vertices(g), g)
    # All four lower-face corners lie in the current sample-seat plane (upper washer face).
    signed = (specimen_lab[:4] - st.sample_base_center) @ st.table_normal
    assert np.allclose(signed, 0.0, atol=2e-9)
    # The bottom and support-plane normals are parallel and the whole base is
    # contained in the finite support rectangle (validated in table coordinates).
    assert np.allclose(st.sample_normal, st.table_normal, atol=2e-9)
    assert np.allclose(table_lab[[4, 5, 6, 7]] @ st.table_normal,
                       np.full(4, table_lab[4] @ st.table_normal), atol=2e-9)


def test_sample_pose_matrix_is_a_constrained_homogeneous_transform():
    g = InstrumentGeometry(specimen_position_radius_mm=7.0,
                           specimen_position_azimuth_deg=-30.0,
                           specimen_yaw_deg=28.0)
    transform = sample_pose_matrix(g)
    assert transform.shape == (4, 4)
    assert np.allclose(transform[3], (0.0, 0.0, 0.0, 1.0))
    rotation = transform[:3, :3]
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-12)
    # This model intentionally exposes no independent pitch/roll coordinates.
    assert not hasattr(g, "specimen_pitch_deg")
    assert not hasattr(g, "specimen_roll_deg")
    lab_reference = sample_transform_reference(g)
    assert lab_reference.shape == (4, 4)
    assert np.allclose(lab_reference[:3, :3].T @ lab_reference[:3, :3], np.eye(3), atol=1e-12)



def test_lab_sample_transform_matches_state_centre_and_frame_axes():
    g = InstrumentGeometry(
        psi_bearing_deg=23.0, psi_deg=31.0, omega_deg=-47.0,
        specimen_position_radius_mm=8.0,
        specimen_position_azimuth_deg=20.0,
        specimen_yaw_deg=37.0,
    )
    transform = sample_transform_lab(g)
    st = state(g)
    assert np.allclose(transform[:3, 3], st.sample_center, atol=1e-12)
    assert np.allclose(transform[:3, :3], st.sample_rotation, atol=1e-12)
    assert np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-12)
    assert np.linalg.det(transform[:3, :3]) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(transform[:3, 2], st.table_normal, atol=1e-12)

def test_sample_cannot_be_placed_with_partial_table_support():
    g = InstrumentGeometry(specimen_position_radius_mm=47.0,
                           specimen_position_azimuth_deg=90.0)
    with pytest.raises(ValueError, match="восьмиугольной поверхности plate_upper"):
        g.validate()


def test_sample_yaw_remains_fully_supported_for_square_base():
    # The specimen remains supported inside the measured 90 × 90 mm chamfered tabletop.
    g = InstrumentGeometry(specimen_position_radius_mm=2.0,
                           specimen_position_azimuth_deg=0.0,
                           specimen_yaw_deg=45.0)
    g.validate()
    xy = sample_vertices(g)[:4, :2]
    assert np.all(xy[:, 0] >= -0.5*g.table_length_mm - 1e-12)
    assert np.all(xy[:, 0] <= +0.5*g.table_length_mm + 1e-12)
    assert np.all(np.abs(xy[:, 1]) <= 0.5*g.table_width_mm + 1e-12)

def test_omega_housing_top_is_the_lab_zero_surface_of_the_graduated_cylinder():
    g = InstrumentGeometry(
        psi_axis_height_mm=120.5,
        ring_radius_mm=67.0,
        table_thickness_mm=4.0,
    )
    lower, upper = omega_stage_bounds(g)
    assert upper[2] == pytest.approx(0.0)
    assert lower[2] == pytest.approx(-g.omega_stage_height_mm)
    assert g.omega_stage_top_clearance_mm == pytest.approx(
        g.psi_axis_height_mm - g.support_platform_top_below_psi_axis_mm
        - g.support_plate_thickness_mm
    )


def test_omega_axis_is_the_centreline_of_the_graduated_cylinder_not_the_sample_washers():
    from roc_mcs.diffraction_geometry.instrument_kinematics import nominal_points

    geometry = InstrumentGeometry(
        omega_eccentricity_x_mm=3.25,
        omega_eccentricity_y_mm=-1.75,
    )
    low, high = omega_stage_bounds(geometry)
    reference = nominal_points(geometry)
    axis = reference["omega_axis_point"]
    cylinder_xy = 0.5 * (low[:2] + high[:2])
    assert axis == pytest.approx((3.25, -1.75, 0.0))
    assert axis[:2] == pytest.approx(cylinder_xy)
    assert high[2] == pytest.approx(0.0)
    assert low[2] == pytest.approx(-geometry.omega_stage_height_mm)
    assert reference["omega_axis_direction"] == pytest.approx((0.0, 0.0, 1.0))
    # The sample-seat/washer stack is a distinct, elevated datum. The physical
    # omega axis remains the centreline of the scale cylinder, never that stack.
    assert reference["sample_seat"][2] > axis[2]
    assert not np.allclose(reference["sample_seat"], axis)


def test_omega_stage_clearance_rejects_a_full_psi_sweep_collision():
    # In the canonical convention the cylinder top is fixed at Z=0;
    # lowering H_psi brings the support plate into its keep-out envelope.
    g = InstrumentGeometry(psi_axis_height_mm=90.0)
    with pytest.raises(ValueError, match="полного поворота ψ"):
        g.validate()


def test_incident_beam_height_is_fixed_above_the_omega_cylinder_surface():
    g = InstrumentGeometry(
        incident_beam_height_above_omega_surface_mm=145.0,
        psi_deg=0.0,
        omega_deg=0.0,
    )
    assert np.allclose(incident_beam_point(g), (0.0, 0.0, 145.0))

    # Motor pose, ring dimensions and the complete specimen washer stack do
    # not redefine the beam datum or move the beam.
    g.psi_deg = 38.0
    g.omega_deg = -27.0
    g.ring_radius_mm = 72.0
    g.washer_upper_thickness_mm += 5.0
    assert np.allclose(incident_beam_point(g), (0.0, 0.0, 145.0))


def test_upper_seating_disk_is_not_constrained_by_lower_washer_bore():
    # The upper washer is solid. Its diameter is independent of the lower
    # washer diameter and bore as long as both components fit the tabletop.
    geometry = InstrumentGeometry(
        washer_lower_outer_diameter_mm=32.0,
        washer_bore_diameter_mm=18.0,
        washer_upper_outer_diameter_mm=44.0,
    )
    geometry.validate()

    invalid_lower = InstrumentGeometry(
        washer_lower_outer_diameter_mm=18.0,
        washer_bore_diameter_mm=18.0,
        washer_upper_outer_diameter_mm=16.0,
    )
    with pytest.raises(ValueError, match="отверстия нижней шайбы"):
        invalid_lower.validate()


def test_incident_beam_height_above_omega_surface_must_be_finite():
    g = InstrumentGeometry(incident_beam_height_above_omega_surface_mm=float("nan"))
    with pytest.raises(ValueError, match="конечным"):
        g.validate()


def test_new_geometry_options_preserve_existing_positional_constructor_order():
    from dataclasses import fields

    added_fields = {
        "monochromator_enabled", "monochromator_hkl", "monochromator_asymmetry_deg",
        "monochromator_source_distance_mm", "monochromator_to_sample_mm",
        "monochromator_crystal_length_mm", "monochromator_crystal_thickness_mm",
        "monochromator_crystal_width_mm", "monochromator_roll_deg",
        "monochromator_line_source", "monochromator_cell_source",
        "detector_enabled", "detector_angle_deg", "detector_distance_mm",
        "detector_vertical_offset_mm", "detector_scale_height_mm", "detector_scale_gap_mm",
        "detector_hub_radius_mm", "detector_hub_height_mm", "detector_arm_level_offset_mm",
        "detector_arm_section_width_mm", "detector_arm_section_height_mm", "detector_arm_section_depth_mm",
        "detector_body_height_mm", "detector_body_width_mm", "detector_body_depth_mm",
        "detector_matrix_size_mm", "detector_sensor_thickness_mm", "detector_matrix_recess_mm",
        "detector_matrix_center_from_top_mm", "detector_window_frame_mm",
        "detector_mount_plate_width_mm", "detector_mount_plate_height_mm",
        "detector_mount_plate_thickness_mm",
        "detector_scale_mount_depth_mm", "detector_scale_mount_width_mm",
        "detector_scale_mount_height_mm", "detector_scale_mount_embed_mm",
        "specimen_position_radius_mm", "specimen_position_azimuth_deg", "specimen_yaw_deg",
        "beam_envelope_enabled", "beam_input_width_mm", "beam_input_height_mm",
        "beam_profile_azimuth_deg", "beam_meridional_half_divergence_mrad",
        "beam_sagittal_half_divergence_mrad", "beam_observed_detector_dx_px",
        "carrier_transverse_offset_mm", "incident_beam_height_above_omega_surface_mm",
        "diffraction_enabled", "diffraction_material_id", "diffraction_a_A",
        "diffraction_b_A", "diffraction_c_A", "diffraction_alpha_deg",
        "diffraction_beta_deg", "diffraction_gamma_deg", "diffraction_h",
        "diffraction_k", "diffraction_l", "diffraction_wavelength_A",
        "diffraction_azimuth_deg", "diffraction_surface_h", "diffraction_surface_k",
        "diffraction_surface_l", "diffraction_uvw_u", "diffraction_uvw_v",
        "diffraction_uvw_w", "diffraction_in_plane_rotation_deg",
        "diffraction_miscut_angle_deg", "diffraction_miscut_azimuth_deg",
        "diffraction_geometry_mode",
        "beam_profile_reference", "beam_divergence_reference",
        "monochromator_focus_short_mm", "monochromator_focus_long_mm",
        "monochromator_focus_azimuth_deg", "tube_takeoff_angle_deg",
        "beam_observed_detector_dx_enabled", "monochromator_asymmetry_mode",
        "table_length_mm", "support_plate_length_mm", "support_plate_width_mm",
        "support_plate_thickness_mm", "press_column_pitch_mm", "press_column_height_mm",
        "press_column_diameter_mm", "show_press_columns", "washer_lower_outer_diameter_mm",
        "washer_upper_outer_diameter_mm", "washer_bore_diameter_mm",
        "washer_lower_thickness_mm", "washer_upper_thickness_mm", "ring_web_width_mm",
        "ring_gusset_thickness_mm", "support_platform_top_below_psi_axis_mm",
        "support_plan_datum", "plate_lower_attachment_edge_mm", "plate_lower_side_length_mm",
        "plate_lower_thickness_mm", "plate_upper_width_mm", "plate_upper_straight_side_mm",
        "plate_upper_thickness_mm", "plate_lower_bottom_above_omega_top_mm",
        "washer_lower_circumference_mm", "washer_upper_radius_reduction_mm",
        "washer_lower_outer_radius_mm", "washer_upper_outer_radius_mm",
        "plate_lower_corner_cut_mm", "plate_upper_corner_cut_mm", "plate_lower_far_edge_mm",
        "ring_face_to_omega_axis_mm", "source_anode_takeoff_angle_deg",
        "source_focus_beta_deg",
    }
    existing_defaults = [field.default for field in fields(InstrumentGeometry)
                         if field.name not in added_fields]
    geometry = InstrumentGeometry(*existing_defaults)
    assert geometry.incident_beam_height_offset_mm is None
    assert geometry.incident_beam_height_above_omega_surface_mm == pytest.approx(145.0)
    assert geometry.monochromator_enabled is False
    assert geometry.monochromator_hkl == "400"


def test_instrument_geometry_defaults_to_oxford_spectrum_and_mo_alpha1_sample_lambda():
    geometry = InstrumentGeometry()
    assert geometry.monochromator_line_source == "oxford_xcalibur"
    assert geometry.diffraction_wavelength_A == pytest.approx(0.7093187)


def test_legacy_instrument_json_loads_with_default_finite_beam_parameters():
    import json
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    with (project_root / "config" / "instrument_kinematics_nominal.json").open(
        "r", encoding="utf-8"
    ) as stream:
        legacy_data = json.load(stream)
    legacy_data["monochromator_enabled"] = False

    from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping
    # The marker is part of the serialized coordinate convention and must be
    # consumed by the loader, not passed to the dataclass constructor.
    geometry, notices = geometry_from_mapping(legacy_data)
    # This configuration enables the optional xraylib monochromator. The
    # source-parameter migration itself is independent of that runtime library.
    geometry.monochromator_enabled = False
    geometry.validate()
    assert geometry.beam_envelope_enabled is True
    # Preserve the explicit value in the currently shipped nominal JSON;
    # this test is a migration/round-trip contract, not a hard-coded beam preset.
    assert geometry.beam_input_width_mm == pytest.approx(legacy_data["beam_input_width_mm"])
    assert geometry.beam_input_height_mm == pytest.approx(legacy_data["beam_input_height_mm"])
    assert geometry.beam_observed_detector_dx_px == pytest.approx(17.0)
    if "support_plan_datum" in legacy_data:
        assert notices == ()
    else:
        assert len(notices) == 1 and "центре отверстия" in notices[0]
    assert geometry.incident_beam_height_above_omega_surface_mm == pytest.approx(
        legacy_data["incident_beam_height_above_omega_surface_mm"]
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {"beam_profile_azimuth_deg": 91.0},
        {"beam_profile_azimuth_deg": -91.0},
        {"beam_meridional_half_divergence_mrad": 20.01},
        {"beam_sagittal_half_divergence_mrad": -0.01},
    ],
)
def test_finite_beam_parameters_reject_out_of_domain_values(parameters):
    geometry = InstrumentGeometry(**parameters)
    with pytest.raises(ValueError):
        geometry.validate()


def test_asymmetry_edit_mode_is_backward_compatible_and_validated():
    from dataclasses import asdict

    legacy = asdict(InstrumentGeometry())
    legacy.pop("monochromator_asymmetry_mode")
    loaded = InstrumentGeometry(**legacy)
    assert loaded.monochromator_asymmetry_mode == "alpha"
    loaded.monochromator_asymmetry_mode = "b"
    loaded.validate()
    loaded.monochromator_asymmetry_mode = "unknown"
    with pytest.raises(ValueError, match="monochromator_asymmetry_mode"):
        loaded.validate()


def test_tube_takeoff_angle_is_validated_and_legacy_focus_dimensions_are_normalized():
    from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry

    geometry = InstrumentGeometry(
        tube_takeoff_angle_deg=3.0,
        monochromator_focus_short_mm=9.0,
        monochromator_focus_long_mm=17.0,
    )
    assert geometry.monochromator_focus_short_mm == pytest.approx(0.4)
    assert geometry.monochromator_focus_long_mm == pytest.approx(12.0)
    geometry.validate()
    for value in (0.0, -0.1, 90.0, 100.0):
        geometry.tube_takeoff_angle_deg = value
        with pytest.raises(ValueError, match="tube_takeoff_angle_deg"):
            geometry.validate()


def test_source_alpha_and_beta_are_validated_independently_of_legacy_three_degree_pitch():
    geometry = InstrumentGeometry(
        tube_takeoff_angle_deg=3.0,
        source_anode_takeoff_angle_deg=6.0,
        source_focus_beta_deg=90.0,
    )
    geometry.validate()
    geometry.source_anode_takeoff_angle_deg = 0.0
    with pytest.raises(ValueError, match="source_anode_takeoff_angle_deg"):
        geometry.validate()
    geometry.source_anode_takeoff_angle_deg = 6.0
    # Custom orientation is not limited to the old [0, 90] quadrant.
    geometry.source_focus_beta_deg = 91.0
    geometry.validate()
    geometry.source_focus_beta_deg = 180.0
    with pytest.raises(ValueError, match="source_focus_beta_deg"):
        geometry.validate()


def test_legacy_config_migration_adds_independent_source_alpha_beta_without_changing_other_geometry():
    from dataclasses import asdict
    from roc_mcs.diffraction_geometry.instrument_kinematics import (
        InstrumentGeometry, geometry_from_mapping,
    )

    payload = asdict(InstrumentGeometry())
    payload["lab_coordinate_system"] = "omega_scale_cylinder_top_surface_v1"
    payload.pop("tube_takeoff_angle_deg")
    payload.pop("source_anode_takeoff_angle_deg")
    payload.pop("source_focus_beta_deg")
    before = {key: value for key, value in payload.items() if key != "monochromator_focus_short_mm"}
    geometry, notices = geometry_from_mapping(payload)
    assert geometry.tube_takeoff_angle_deg == pytest.approx(3.0)
    assert geometry.source_anode_takeoff_angle_deg == pytest.approx(6.0)
    assert geometry.source_focus_beta_deg == pytest.approx(90.0)
    assert geometry.monochromator_focus_short_mm == pytest.approx(0.4)
    assert geometry.monochromator_focus_long_mm == pytest.approx(12.0)
    assert notices and any("reference prior" in notice for notice in notices)
    after = asdict(geometry)
    for key, value in before.items():
        if key in after:
            assert after[key] == value


def test_nominal_config_uses_omega_cylinder_top_as_lab_zero_and_144mm_beam_height():
    """The nominal preset contains the new mechanical datum chain and preserves motor pose."""
    import json
    from pathlib import Path

    from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping
    from roc_mcs.diffraction_geometry.instrument_support_geometry import (
        omega_stage_top_z, sample_seat_z_lab_mm, support_platform_top_z_lab_mm,
    )

    project_root = Path(__file__).resolve().parents[2]
    payload = json.loads(
        (project_root / "config" / "instrument_kinematics_nominal.json").read_text(
            encoding="utf-8"
        )
    )
    # This geometry test does not require the optional xraylib mono trace.
    payload["monochromator_enabled"] = False
    geometry, notices = geometry_from_mapping(payload)

    if "support_plan_datum" in payload:
        assert notices == ()
    else:
        assert len(notices) == 1
        assert "RING" in notices[0] and "центре отверстия" in notices[0]
    assert geometry.ring_coordinate_system == (
        "ring_front_hole_center_origin_xpsi_yjoint_zvertical_v2"
    )
    assert payload["lab_coordinate_system"] == "omega_scale_cylinder_top_surface_v1"
    assert geometry.incident_beam_height_above_omega_surface_mm == pytest.approx(144.0)
    assert incident_beam_point(geometry) == pytest.approx((0.0, 0.0, 144.0))
    assert omega_stage_top_z(geometry) == pytest.approx(0.0)
    assert support_platform_top_z_lab_mm(geometry) == pytest.approx(98.0)
    assert sample_seat_z_lab_mm(geometry) == pytest.approx(124.0)
    assert geometry.ring_face_to_omega_axis_mm == pytest.approx(61.0)
    assert geometry.ring_to_sample_mm == pytest.approx(77.75)
    assert geometry.psi_axis_height_mm == pytest.approx(161.0)
    assert geometry.plate_lower_bottom_above_omega_top_mm == pytest.approx(88.0)
    assert geometry.washer_lower_outer_radius_mm == pytest.approx(173.0 / (2.0 * math.pi))
    assert geometry.washer_upper_outer_radius_mm == pytest.approx(
        173.0 / (2.0 * math.pi) - 2.5
    )

    nominal = nominal_points(geometry)
    assert nominal["omega_axis_point"] == pytest.approx((0.0, 0.0, 0.0))
    assert nominal["omega_axis_direction"] == pytest.approx((0.0, 0.0, 1.0))

    # The mechanical recalibration must not silently rewrite the user's
    # previously stored motor pose or slide setting. Beam/sample alignment is
    # a separate subsequent kinematic calibration, not a plate-dimension input.
    assert geometry.psi_deg == pytest.approx(-17.65)
    assert geometry.omega_deg == pytest.approx(-11.35)
    assert geometry.carrier_transverse_offset_mm == pytest.approx(6.83)
    st = state(geometry)
    assert np.linalg.norm(st.sample_center - st.omega_axis_point) > 100.0
    assert np.linalg.norm(st.sample_center - incident_beam_point(geometry)) > 1.0


def test_source_beta_and_gamma_cover_full_anode_orientation_domain():
    from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry

    geometry = InstrumentGeometry(
        source_focus_beta_deg=120.0,
        monochromator_focus_azimuth_deg=135.0,
    )
    geometry.validate()
    with pytest.raises(ValueError, match="source_focus_beta_deg"):
        InstrumentGeometry(source_focus_beta_deg=180.0).validate()
    with pytest.raises(ValueError, match="monochromator_focus_azimuth_deg"):
        InstrumentGeometry(monochromator_focus_azimuth_deg=181.0).validate()
