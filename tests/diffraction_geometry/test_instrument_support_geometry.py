from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry, geometry_from_mapping,
)
from roc_mcs.diffraction_geometry.instrument_support_geometry import (
    CLEARANCE_SAFETY_MARGIN_MM,
    exact_minimum_omega_stage_top_clearance_mm,
    minimum_omega_stage_top_clearance_mm,
    omega_stage_top_z,
    recommended_omega_stage_top_clearance_mm,
    support_assembly_dimensions,
    plate_lower_outline_plan_mm, plate_upper_outline_plan_mm,
)
from roc_mcs.diffraction_geometry.kinematics import rotation_matrix


def test_default_support_reconstruction_is_stack_contiguous_and_minimum_is_analytic():
    geometry = InstrumentGeometry()
    dims = support_assembly_dimensions(geometry)

    assert dims.stack_depth_below_seat_mm == pytest.approx(
        geometry.plate_lower_thickness_mm + geometry.plate_upper_thickness_mm
        + geometry.washer_lower_thickness_mm + geometry.washer_upper_thickness_mm
    )
    assert dims.base_platform_length_mm == pytest.approx(106.0)
    assert dims.base_platform_width_mm == pytest.approx(106.0)
    assert dims.upper_platform_length_mm == pytest.approx(90.0)
    assert dims.upper_platform_width_mm == pytest.approx(90.0)
    assert dims.plate_thickness_mm == pytest.approx(10.0)
    assert dims.upper_plate_thickness_mm == pytest.approx(20.0)
    assert dims.ring_mount_width_mm == pytest.approx(106.0)
    assert dims.ring_mount_bottom_z_mm == pytest.approx(-26.0)
    assert dims.support_platform_top_below_psi_axis_mm == pytest.approx(63.0)
    assert dims.base_platform_width_mm > geometry.table_width_mm
    assert dims.upper_platform_width_mm < dims.base_platform_width_mm
    assert minimum_omega_stage_top_clearance_mm(geometry) == pytest.approx(18.5)
    assert recommended_omega_stage_top_clearance_mm(geometry) == pytest.approx(21.0)
    assert geometry.omega_stage_top_clearance_mm == pytest.approx(88.0)
    assert omega_stage_top_z(geometry) == pytest.approx(0.0)

    # Vertical sandwich from the bottom face of plate_lower.
    from roc_mcs.diffraction_geometry.instrument_support_geometry import (
        plate_lower_bottom_z_lab_mm, plate_lower_top_z_lab_mm,
        plate_upper_bottom_z_lab_mm, plate_upper_top_z_lab_mm, sample_seat_z_lab_mm,
    )
    assert plate_lower_bottom_z_lab_mm(geometry) == pytest.approx(88.0)
    assert plate_lower_top_z_lab_mm(geometry) == pytest.approx(98.0)
    assert plate_upper_bottom_z_lab_mm(geometry) == pytest.approx(98.0)
    assert plate_upper_top_z_lab_mm(geometry) == pytest.approx(118.0)
    assert sample_seat_z_lab_mm(geometry) == pytest.approx(124.0)
    assert geometry.psi_axis_height_mm == pytest.approx(161.0)
    assert geometry.ring_hole_diameter_mm == pytest.approx(62.0)
    assert geometry.ring_hole_center_above_joint_mm == pytest.approx(63.0)



def test_legacy_zero_clearance_config_is_migrated_to_explicit_bottom_plate_datum():
    payload = asdict(InstrumentGeometry())
    payload.pop("incident_beam_height_above_omega_surface_mm", None)
    payload.pop("incident_beam_height_offset_mm", None)
    payload.pop("lab_coordinate_system", None)
    payload["omega_stage_top_clearance_mm"] = 0.0
    migrated, notices = geometry_from_mapping(payload)
    assert migrated.plate_lower_bottom_above_omega_top_mm == pytest.approx(88.0)
    assert migrated.omega_stage_top_clearance_mm == pytest.approx(88.0)
    assert migrated.psi_axis_height_mm == pytest.approx(161.0)
    assert migrated.ring_lower_web_height_mm == pytest.approx(32.0)
    assert any("Система LAB перенесена" in notice for notice in notices)
    migrated.validate()




def test_previous_schematic_geometry_defaults_migrate_without_changing_motor_pose():
    # Build an actual pre-datum JSON payload rather than dataclasses.asdict()
    # of the new model, which carries different field defaults and semantics.
    legacy = asdict(InstrumentGeometry())
    legacy.pop("support_platform_top_below_psi_axis_mm")
    legacy.pop("incident_beam_height_above_omega_surface_mm")
    legacy.pop("incident_beam_height_offset_mm")
    legacy.pop("lab_coordinate_system", None)
    legacy.update({
        "ring_to_sample_mm": 120.0,
        "psi_axis_height_mm": 75.0,
        "ring_radius_mm": 75.0,
        "omega_stage_radius_mm": 96.0,
        "omega_stage_top_clearance_mm": 9.0,
        "ring_axial_thickness_mm": 5.0,
        "table_width_mm": 18.0,
        "table_thickness_mm": 3.0,
        "omega_deg": -11.35,
        "psi_deg": -17.65,
    })
    migrated, notices = geometry_from_mapping(legacy)
    assert migrated.ring_to_sample_mm == pytest.approx(77.75)
    assert migrated.support_platform_top_below_psi_axis_mm == pytest.approx(70.0)
    from roc_mcs.diffraction_geometry.instrument_support_geometry import sample_seat_z_lab_mm, support_platform_top_z_lab_mm
    assert sample_seat_z_lab_mm(migrated) == pytest.approx(55.5)
    assert support_platform_top_z_lab_mm(migrated) == pytest.approx(29.5)
    assert migrated.psi_axis_height_mm == pytest.approx(99.5)
    assert migrated.ring_radius_mm == pytest.approx(60.0)
    assert migrated.omega_stage_radius_mm == pytest.approx(130.0)
    assert migrated.ring_axial_thickness_mm == pytest.approx(33.5)
    assert migrated.table_width_mm == pytest.approx(90.0)
    assert migrated.table_thickness_mm == pytest.approx(20.0)
    assert migrated.omega_stage_top_clearance_mm == pytest.approx(19.5)
    # The beam is translated only by the LAB datum shift; the extra 11.5 mm
    # safety lift applies to the mechanical support/psi assembly, not to the
    # independently fixed laboratory beam.
    assert migrated.incident_beam_height_above_omega_surface_mm == pytest.approx(39.0)
    assert migrated.omega_deg == pytest.approx(-11.35)
    assert migrated.psi_deg == pytest.approx(-17.65)
    assert any("Схематические размеры прежней модели" in notice for notice in notices)
    migrated.validate()


def test_clearance_envelope_covers_a_full_psi_sweep_with_eccentric_axis():
    geometry = InstrumentGeometry(
        psi_bearing_deg=31.0,
        omega_eccentricity_x_mm=4.0,
        omega_eccentricity_y_mm=-2.5,
        omega_stage_top_clearance_mm=20.0,
    )
    dims = support_assembly_dimensions(geometry)
    beta = math.radians(geometry.psi_bearing_deg)
    u = np.asarray((math.cos(beta), math.sin(beta), 0.0))
    v = np.asarray((-math.sin(beta), math.cos(beta), 0.0))
    from roc_mcs.diffraction_geometry.instrument_support_geometry import sample_seat_z_lab_mm
    seat_z = sample_seat_z_lab_mm(geometry)
    psi_axis = np.asarray((geometry.ring_to_sample_mm * u[0],
                           geometry.ring_to_sample_mm * u[1],
                           geometry.psi_axis_height_mm))
    omega_axis = np.asarray((geometry.omega_eccentricity_x_mm,
                             geometry.omega_eccentricity_y_mm, seat_z))
    rotate = rotation_matrix(u, 0.0)
    lowest_inside_cylinder = math.inf
    # A dense boundary/interior grid over the bottom of the reconstructed
    # lower plate, evaluated at 721 psi poses. This independently samples the
    # same rigid-body transform used by transform_points().
    for x in np.linspace(-0.5 * dims.base_platform_length_mm,
                         +0.5 * dims.base_platform_length_mm, 25):
        for y in np.linspace(-0.5 * dims.base_platform_width_mm,
                             +0.5 * dims.base_platform_width_mm, 25):
            point0 = np.asarray((0.0, 0.0, seat_z)) + x*u + y*v
            point0[2] -= dims.stack_depth_below_seat_mm
            rel = point0 - psi_axis
            for psi in np.linspace(-180.0, 180.0, 721):
                r = rotation_matrix(u, float(psi))
                point = psi_axis + r @ rel
                radial_xy = np.linalg.norm(point[:2] - omega_axis[:2])
                if radial_xy <= geometry.omega_stage_radius_mm + 1.0e-9:
                    lowest_inside_cylinder = min(lowest_inside_cylinder, float(point[2]))
    assert math.isfinite(lowest_inside_cylinder)
    assert omega_stage_top_z(geometry) <= (
        lowest_inside_cylinder - CLEARANCE_SAFETY_MARGIN_MM + 1.0e-6
    )


def test_clearance_minimum_tracks_support_width_and_omega_radial_reach():
    narrow = InstrumentGeometry(plate_lower_attachment_edge_mm=106.0,
                                plate_lower_side_length_mm=100.0)
    wide = InstrumentGeometry(plate_lower_attachment_edge_mm=130.0,
                              plate_lower_side_length_mm=124.0)
    assert minimum_omega_stage_top_clearance_mm(wide) > minimum_omega_stage_top_clearance_mm(narrow)

    small_radius = InstrumentGeometry(
        omega_stage_radius_mm=18.0, omega_stage_top_clearance_mm=20.5,
    )
    assert math.isfinite(exact_minimum_omega_stage_top_clearance_mm(small_radius))
    small_radius.validate()


def test_ring_web_width_is_an_independent_editable_dimension():
    default = InstrumentGeometry()
    custom = InstrumentGeometry(ring_web_width_mm=42.0)
    assert support_assembly_dimensions(default).ring_web_width_mm == pytest.approx(33.5)
    assert support_assembly_dimensions(custom).ring_web_width_mm == pytest.approx(42.0)
    assert custom.ring_axial_thickness_mm == default.ring_axial_thickness_mm


def test_ring_front_face_hole_is_the_plan_origin_and_plate_edges_follow_drawing():
    from roc_mcs.diffraction_geometry.instrument_support_geometry import (
        plate_lower_outline_plan_mm, plate_upper_outline_plan_mm,
    )

    geometry = InstrumentGeometry()
    lower = np.asarray(plate_lower_outline_plan_mm(geometry))
    upper = np.asarray(plate_upper_outline_plan_mm(geometry))

    # P0=(u=0,v=0) is the centre of the hole in the receiving-ring front face.
    # The lower plate joins that face along u=0, while +u points away from it.
    assert np.min(lower[:, 0]) == pytest.approx(0.0)
    assert np.max(lower[:, 0]) == pytest.approx(106.0)
    assert np.max(np.abs(lower[:, 1])) == pytest.approx(53.0)
    assert np.allclose(lower[[0, 5], 0], 0.0)
    assert lower[0, 1] == pytest.approx(-53.0)
    assert lower[5, 1] == pytest.approx(53.0)

    # Measured straight edge lengths and 45-degree, 6x6 mm lower chamfers.
    assert lower[1, 0] - lower[0, 0] == pytest.approx(100.0)
    assert lower[2, 0] - lower[1, 0] == pytest.approx(6.0)
    assert abs(lower[2, 1] - lower[1, 1]) == pytest.approx(6.0)
    assert np.linalg.norm(lower[3] - lower[2]) == pytest.approx(94.0)
    assert lower[4, 0] - lower[3, 0] == pytest.approx(-6.0)

    # The upper plate is a chamfered 90 mm square, centred at u=61 mm.
    assert np.min(upper[:, 0]) == pytest.approx(16.0)
    assert np.max(upper[:, 0]) == pytest.approx(106.0)
    assert np.min(upper[:, 1]) == pytest.approx(-45.0)
    assert np.max(upper[:, 1]) == pytest.approx(45.0)
    assert geometry.ring_face_to_omega_axis_mm == pytest.approx(61.0)
    assert upper[2, 0] - upper[1, 0] == pytest.approx(78.0)
    assert abs(upper[1, 1] - upper[0, 1]) == pytest.approx(6.0)
    assert upper[1, 0] - upper[0, 0] == pytest.approx(6.0)

    # Rear edges are collinear at u=106; the 90 mm upper plate is inset by
    # 8 mm on either side of the lower plate's 94 mm rear straight edge.
    assert np.allclose(upper[[3, 4], 0], 106.0)
    assert np.allclose(lower[[2, 3], 0], 106.0)
    assert (upper[4, 1] - upper[3, 1]) == pytest.approx(78.0)
    assert (lower[3, 1] - lower[2, 1]) == pytest.approx(94.0)
    assert np.allclose(upper[[3, 4], 0], lower[[2, 3], 0])

    # The ψ axis passes through P0 on the ring front-face plane. The ring
    # centre is displaced by half its axial thickness; P0 itself is the hole.
    from roc_mcs.diffraction_geometry.instrument_kinematics import nominal_points
    q = nominal_points(geometry)
    p0 = q["ring_center"] - 0.5 * geometry.ring_axial_thickness_mm * q["psi_axis_direction"]
    assert p0 == pytest.approx((61.0, 0.0, 161.0))


def test_zero_pose_plate_upper_and_washers_are_concentric_with_omega_axis():
    from roc_mcs.diffraction_geometry.instrument_kinematics import nominal_points

    geometry = InstrumentGeometry(psi_deg=0.0, omega_deg=0.0,
                                  carrier_transverse_offset_mm=0.0)
    q = nominal_points(geometry)
    lower = np.asarray(plate_lower_outline_plan_mm(geometry))
    upper = np.asarray(plate_upper_outline_plan_mm(geometry))
    upper_center = upper.mean(axis=0)
    assert upper_center == pytest.approx((61.0, 0.0))
    assert q["omega_axis_point"][:2] == pytest.approx((0.0, 0.0))
    assert q["sample_seat"][:2] == pytest.approx((0.0, 0.0))
    # In the carrier frame the plan origin is at the ring-face side (x=+61),
    # and the washer/upper-plate centre is the sample/omega-axis projection.
    assert geometry.ring_face_to_omega_axis_mm == pytest.approx(61.0)
    lower_centroid_u = float(np.mean(lower[:, 0]))
    assert lower_centroid_u != pytest.approx(61.0)


def test_measured_washer_circumference_and_radius_step_are_synchronised():
    geometry = InstrumentGeometry()
    assert geometry.washer_lower_outer_radius_mm == pytest.approx(173.0 / (2.0 * math.pi))
    assert geometry.washer_upper_outer_radius_mm == pytest.approx(
        173.0 / (2.0 * math.pi) - 2.5
    )
    assert geometry.washer_lower_outer_diameter_mm == pytest.approx(
        173.0 / math.pi
    )
    assert geometry.washer_upper_outer_diameter_mm == pytest.approx(
        2.0 * (173.0 / (2.0 * math.pi) - 2.5)
    )


def test_changing_stack_thickness_keeps_lab_psi_and_ring_joint_datums_fixed():
    from roc_mcs.diffraction_geometry.instrument_support_geometry import sample_seat_z_lab_mm

    geometry = InstrumentGeometry()
    old_bottom = geometry.plate_lower_bottom_above_omega_top_mm
    old_seat = sample_seat_z_lab_mm(geometry)
    old_psi = geometry.psi_axis_height_mm
    old_joint = geometry.ring_joint_line_height_lab_mm
    geometry.plate_lower_thickness_mm = 21.0
    geometry.plate_upper_thickness_mm = 22.0
    geometry.washer_lower_thickness_mm = 3.5
    geometry.washer_upper_thickness_mm = 3.5
    geometry.sync_mechanical_datums()

    # hψ is a direct LAB measurement and does not follow stack thickness.
    assert geometry.psi_axis_height_mm == pytest.approx(old_psi)
    assert geometry.ring_joint_line_height_lab_mm == pytest.approx(old_joint)
    # The upper face of plate_lower is the seam; its bottom follows thickness.
    assert geometry.plate_lower_bottom_above_omega_top_mm == pytest.approx(
        old_bottom - 11.0
    )
    assert geometry.omega_stage_top_clearance_mm == pytest.approx(
        geometry.plate_lower_bottom_above_omega_top_mm
    )
    assert sample_seat_z_lab_mm(geometry) == pytest.approx(old_seat + 3.0)
    geometry.validate()


def test_ring_local_frame_is_right_handed_and_tracks_the_existing_motor_chain():
    from roc_mcs.diffraction_geometry.instrument_kinematics import (
        ring_frame_nominal_transform, ring_frame_lab_transform,
        ring_local_points_to_carrier, ring_local_points_to_lab,
        psi_axis_offset_vector_from_lab_x, transform_points, state,
    )

    geometry = InstrumentGeometry(
        psi_bearing_deg=0.0, psi_deg=0.0, omega_deg=0.0,
        carrier_transverse_offset_mm=0.0,
    )
    frame = ring_frame_nominal_transform(geometry)
    # The canonical RING origin is the physical hole centre on the psi axis.
    assert frame[:3, 3] == pytest.approx((61.0, 0.0, 161.0))
    assert frame[:3, 0] == pytest.approx((1.0, 0.0, 0.0))  # X' = psi axis
    assert frame[:3, 1] == pytest.approx((0.0, 1.0, 0.0))  # Y' parallel to seam
    assert frame[:3, 2] == pytest.approx((0.0, 0.0, 1.0))  # Z' = X' x Y'
    assert np.linalg.det(frame[:3, :3]) == pytest.approx(1.0)
    hole_centre = frame[:3, 3]
    seam_centre = hole_centre - geometry.ring_hole_center_above_joint_mm * frame[:3, 2]
    assert hole_centre == pytest.approx((61.0, 0.0, 161.0))
    assert seam_centre == pytest.approx((61.0, 0.0, 98.0))
    assert psi_axis_offset_vector_from_lab_x(geometry) == pytest.approx((0.0, 0.0, 161.0))

    for beta, psi, omega, slide in ((23.0, 17.0, -31.0, 4.7), (-45.0, -60.0, 90.0, -18.0)):
        moved = InstrumentGeometry(
            psi_bearing_deg=beta, psi_deg=psi, omega_deg=omega,
            carrier_transverse_offset_mm=slide,
        )
        local = np.asarray(((0.0, 0.0, -63.0), (0.0, 0.0, 0.0),
                            (0.0, 13.0, 35.0), (33.5, -10.0, 50.0)))
        direct_lab = ring_local_points_to_lab(local, moved)
        through_carrier = transform_points(ring_local_points_to_carrier(local, moved), moved)
        assert direct_lab == pytest.approx(through_carrier, abs=1.0e-9)
        current_frame = ring_frame_lab_transform(moved)
        assert direct_lab[0] == pytest.approx(
            state(moved).psi_axis_point - moved.ring_hole_center_above_joint_mm * current_frame[:3, 2],
            abs=1.0e-9,
        )
        assert direct_lab[1] == pytest.approx(state(moved).psi_axis_point, abs=1.0e-9)
        assert current_frame[:3, 3] == pytest.approx(state(moved).psi_axis_point, abs=1.0e-9)
        assert current_frame[:3, :3].T @ current_frame[:3, :3] == pytest.approx(np.eye(3), abs=1e-10)
        assert np.linalg.det(current_frame[:3, :3]) == pytest.approx(1.0, abs=1e-10)
