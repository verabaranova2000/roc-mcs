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
)
from roc_mcs.diffraction_geometry.kinematics import rotation_matrix


def test_default_support_reconstruction_is_stack_contiguous_and_minimum_is_analytic():
    geometry = InstrumentGeometry()
    dims = support_assembly_dimensions(geometry)

    assert dims.stack_depth_below_seat_mm == pytest.approx(
        geometry.washer_lower_thickness_mm + geometry.washer_upper_thickness_mm
        + geometry.table_thickness_mm + geometry.support_plate_thickness_mm
    )
    assert dims.base_platform_length_mm == pytest.approx(107.5)
    assert dims.base_platform_width_mm == pytest.approx(120.0)
    assert dims.upper_platform_length_mm == pytest.approx(100.0)
    assert dims.upper_platform_width_mm == pytest.approx(95.0)
    assert dims.ring_mount_width_mm == pytest.approx(120.0)
    assert dims.ring_mount_bottom_z_mm == pytest.approx(-20.0)
    assert dims.support_platform_top_below_psi_axis_mm == pytest.approx(80.0)
    assert dims.base_platform_width_mm > geometry.table_width_mm
    assert dims.upper_platform_width_mm < dims.base_platform_width_mm
    assert minimum_omega_stage_top_clearance_mm(geometry) == pytest.approx(18.0)
    assert recommended_omega_stage_top_clearance_mm(geometry) == pytest.approx(20.5)
    assert geometry.omega_stage_top_clearance_mm >= minimum_omega_stage_top_clearance_mm(geometry)
    assert omega_stage_top_z(geometry) == pytest.approx(0.0)
    assert omega_stage_top_z(geometry) == pytest.approx(
        geometry.omega_eccentricity_x_mm * 0.0
    )


def test_legacy_zero_clearance_config_is_lifted_to_a_safe_canonical_datum():
    payload = asdict(InstrumentGeometry())
    payload.pop("incident_beam_height_above_omega_surface_mm", None)
    payload.pop("incident_beam_height_offset_mm", None)
    payload.pop("lab_coordinate_system", None)
    payload["omega_stage_top_clearance_mm"] = 0.0
    migrated, notices = geometry_from_mapping(payload)
    assert migrated.omega_stage_top_clearance_mm == pytest.approx(20.5)
    assert any("LAB Z=0" in notice and "подняты" in notice for notice in notices)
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
    assert migrated.ring_to_sample_mm == pytest.approx(67.0)
    assert migrated.support_platform_top_below_psi_axis_mm == pytest.approx(80.0)
    from roc_mcs.diffraction_geometry.instrument_support_geometry import sample_seat_z_lab_mm, support_platform_top_z_lab_mm
    assert sample_seat_z_lab_mm(migrated) == pytest.approx(60.5)
    assert support_platform_top_z_lab_mm(migrated) == pytest.approx(40.5)
    assert migrated.psi_axis_height_mm == pytest.approx(120.5)
    assert migrated.ring_radius_mm == pytest.approx(60.0)
    assert migrated.omega_stage_radius_mm == pytest.approx(130.0)
    assert migrated.ring_axial_thickness_mm == pytest.approx(33.5)
    assert migrated.table_width_mm == pytest.approx(95.0)
    assert migrated.table_thickness_mm == pytest.approx(10.0)
    assert migrated.omega_stage_top_clearance_mm == pytest.approx(20.5)
    # The beam is translated only by the LAB datum shift; the extra 11.5 mm
    # safety lift applies to the mechanical support/psi assembly, not to the
    # independently fixed laboratory beam.
    assert migrated.incident_beam_height_above_omega_surface_mm == pytest.approx(49.0)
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
    narrow = InstrumentGeometry(omega_stage_top_clearance_mm=20.0, support_plate_width_mm=100.0)
    wide = InstrumentGeometry(omega_stage_top_clearance_mm=20.0, support_plate_width_mm=120.0)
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
