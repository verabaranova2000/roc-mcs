"""Regression tests for the four-view instrument geometry."""
from __future__ import annotations

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    arm_endpoints,
    incident_beam_point,
    nominal_points,
    sample_vertices,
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


def test_sample_lower_face_coincides_with_table_top_after_motion():
    g = InstrumentGeometry(psi_bearing_deg=24.0, psi_deg=36.0, omega_deg=-52.0)
    st = state(g)
    sample = transform_points(sample_vertices(g), g)
    table = transform_points(table_vertices(g), g)
    normal = st.table_normal
    assert np.allclose((sample[:4] - st.sample_seat) @ normal, 0.0, atol=2e-9)
    assert np.allclose((table[[4, 5, 6, 7]] - st.sample_seat) @ normal, 0.0, atol=2e-9)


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
    g = InstrumentGeometry(specimen_y_mm=20.0, table_width_mm=18.0)
    with pytest.raises(ValueError, match="превышает ширину столика"):
        g.validate()


def test_full_internal_geometry_regression_matrix():
    # Includes the shared ROC-MCS motor-core composition check.
    self_test()


def test_specimen_base_must_fit_table_arm_length():
    g = InstrumentGeometry(ring_to_sample_mm=3.0, specimen_x_mm=8.0)
    with pytest.raises(ValueError, match="не помещается на длине столика"):
        g.validate()


def test_omega_housing_top_is_referenced_to_table_underside():
    g = InstrumentGeometry(
        psi_axis_height_mm=91.0,
        ring_radius_mm=67.0,
        table_thickness_mm=4.0,
        omega_stage_top_clearance_mm=2.5,
    )
    _, upper = omega_stage_bounds(g)
    expected_seat_z = g.psi_axis_height_mm - g.ring_radius_mm
    assert upper[2] == pytest.approx(expected_seat_z - 4.0 - 2.5)


def test_incident_beam_height_is_a_lab_fixed_offset_from_nominal_table_top():
    g = InstrumentGeometry(
        psi_axis_height_mm=91.0,
        ring_radius_mm=67.0,
        incident_beam_height_offset_mm=12.5,
        psi_deg=0.0,
        omega_deg=0.0,
    )
    expected_z = 91.0 - 67.0 + 12.5
    assert np.allclose(incident_beam_point(g), (0.0, 0.0, expected_z))

    # Motor motion changes the table/specimen pose, not the fixed incident beam.
    g.psi_deg = 38.0
    g.omega_deg = -27.0
    assert np.allclose(incident_beam_point(g), (0.0, 0.0, expected_z))


def test_incident_beam_height_offset_must_be_finite():
    g = InstrumentGeometry(incident_beam_height_offset_mm=float("nan"))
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
    }
    existing_defaults = [field.default for field in fields(InstrumentGeometry)
                         if field.name not in added_fields]
    geometry = InstrumentGeometry(*existing_defaults)
    assert geometry.incident_beam_height_offset_mm == 0.0
    assert geometry.monochromator_enabled is False
    assert geometry.monochromator_hkl == "400"
