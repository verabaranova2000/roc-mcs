from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.diffracted_beam import (
    _unique_points,
    build_diffracted_beam_geometry,
    configured_incident_rays,
    detector_target_for_ray,
)
from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry, state
from roc_mcs.diffraction_geometry.instrument_diffraction import (
    calculate_instrument_reflection,
    current_reflection_exit_direction,
)


def test_detector_orbit_intersection_centres_ray_on_active_matrix():
    geometry = InstrumentGeometry(detector_distance_mm=200.0)
    azimuth = math.radians(30.0)
    direction = np.asarray((math.cos(azimuth), math.sin(azimuth), 0.1))
    direction /= np.linalg.norm(direction)
    source = np.asarray((0.0, 0.0, 145.0))
    target = detector_target_for_ray(geometry, source, direction)

    assert target.reachable
    assert target.detector_angle_deg == pytest.approx(30.0, abs=1.0e-10)
    expected_distance = 200.0 / float(np.linalg.norm(direction[:2]))
    assert target.ray_distance_mm == pytest.approx(expected_distance, abs=1.0e-9)
    assert target.hit_lab_mm == pytest.approx(source + expected_distance * direction, abs=1.0e-9)
    assert np.linalg.norm(target.hit_lab_mm[:2]) == pytest.approx(200.0, abs=1.0e-9)
    # Detector vertical offset is relative to the incident beam at Z=145 mm,
    # not an absolute LAB Z coordinate.
    assert target.detector_vertical_offset_mm == pytest.approx(target.hit_lab_mm[2] - 145.0)
    assert target.within_vertical_editor_range


def test_finite_incident_bundle_is_clipped_to_sample_and_detector_active_area():
    # Keep the specimen seat at Z=145 mm for this beam-clipping regression.
    # The current ring datum puts the joint at 137 mm for hψ=200 mm; with
    # 2 mm plate_upper and 6 mm of washers the specimen seat is exactly 145.
    # This synthetic thickness is test-only and isolates beam clipping from
    # the nominal installation's measured 20 mm upper plate.
    geometry = InstrumentGeometry(
        psi_axis_height_mm=200.0,
        plate_upper_thickness_mm=2.0,
        beam_envelope_enabled=True,
        beam_input_width_mm=4.0,
        beam_input_height_mm=4.0,
    )
    current = state(geometry)
    # A 3×3 uniform set of parallel rays crosses the interior of the specimen
    # at z=151 mm (the specimen base is z=145 mm in this synthetic setup).
    y_values = (-2.0, 0.0, 2.0)
    z_values = (14.0, 16.0, 18.0)
    origins = np.asarray([(
        -20.0, y, z + 135.0
    ) for y in y_values for z in z_values], dtype=float)
    directions = np.tile(np.asarray((1.0, 0.0, 0.0)), (len(origins), 1))
    profile = np.asarray((
        (-20.0, -2.0, 149.0), (-20.0, 2.0, 149.0),
        (-20.0, 2.0, 153.0), (-20.0, -2.0, 153.0),
    ), dtype=float)
    outgoing = np.asarray((math.cos(math.radians(30.0)),
                           math.sin(math.radians(30.0)), 0.0))

    result = build_diffracted_beam_geometry(
        geometry, outgoing,
        incident_profile_polygon_lab_mm=profile,
        incident_direction_lab=(1.0, 0.0, 0.0),
        incident_ray_origin_lab_mm=(-20.0, 0.0, 151.0),
        incident_rays=(origins, directions),
    )

    assert result.illuminated_volume_mm3 == pytest.approx(128.0, rel=1.0e-8)
    assert result.illuminated_centroid_lab_mm == pytest.approx((0.0, 0.0, 151.0), abs=1.0e-8)
    assert result.finite_footprint_used
    assert result.detector_target.reachable
    assert result.detector_target.detector_angle_deg == pytest.approx(30.0, abs=1.0e-8)
    # The synthetic incident bundle is centred at LAB Z=151 mm, whereas the
    # detector vertical editor remains referenced to the configured direct
    # incident-beam axis at Z=145 mm.  The resulting +6 mm offset is expected.
    assert result.detector_target.detector_vertical_offset_mm == pytest.approx(6.0, abs=1.0e-8)
    assert len(result.detector_active_intersection_lab_mm) >= 3
    assert len(result.outgoing_beam_side_faces_lab_mm) >= 3


def test_direct_beam_divergence_axes_follow_profile_azimuth():
    geometry = InstrumentGeometry(
        beam_envelope_enabled=True,
        beam_profile_azimuth_deg=90.0,
        beam_meridional_half_divergence_mrad=1.0,
        beam_sagittal_half_divergence_mrad=0.0,
    )
    _origins, directions = configured_incident_rays(geometry, geometry.diffraction_wavelength_A)
    assert directions.shape[0] > 1
    assert np.max(np.abs(directions[:, 2])) > 5.0e-4
    assert np.max(np.abs(directions[:, 1])) < 1.0e-12


def test_point_deduplication_accepts_lists_and_arrays():
    result = _unique_points([[0, 0, 0], [0, 0, 0], [1, 2, 3]], 1.0e-7)
    assert result.shape == (2, 3)


def test_current_diffracted_direction_requires_ewald_and_selected_surface_side():
    geometry = InstrumentGeometry(
        diffraction_h=0, diffraction_k=0, diffraction_l=3,
        diffraction_surface_h=1, diffraction_surface_k=1, diffraction_surface_l=0,
        diffraction_uvw_u=0, diffraction_uvw_v=0, diffraction_uvw_w=1,
        diffraction_in_plane_rotation_deg=17.56,
        diffraction_geometry_mode="laue_transmission",
    )
    assert current_reflection_exit_direction(geometry) is None

    target = calculate_instrument_reflection(geometry)
    aligned = InstrumentGeometry(**{**geometry.__dict__,
                                   "psi_deg": target.target_psi_deg,
                                   "omega_deg": target.target_omega_deg})
    exit_direction = current_reflection_exit_direction(aligned)
    assert exit_direction is not None
    assert np.linalg.norm(exit_direction) == pytest.approx(1.0, abs=1.0e-12)


def test_laue_beam_clips_to_sample_and_returns_detector_recommendation():
    geometry = InstrumentGeometry(
        diffraction_enabled=True,
        diffraction_h=0, diffraction_k=0, diffraction_l=3,
        diffraction_surface_h=1, diffraction_surface_k=1, diffraction_surface_l=0,
        diffraction_uvw_u=0, diffraction_uvw_v=0, diffraction_uvw_w=1,
        diffraction_in_plane_rotation_deg=17.56,
        diffraction_wavelength_A=0.7093,
        diffraction_geometry_mode="laue_transmission",
        beam_envelope_enabled=True,
        beam_input_width_mm=2.0,
        beam_input_height_mm=3.0,
        # Use the primary LAB beam-height datum rather than the removed legacy
        # offset relative to the old ring-radius/sample-seat convention.
        incident_beam_height_above_omega_surface_mm=145.0,
    )
    result = calculate_instrument_reflection(geometry)
    beam = result.diffracted_beam

    assert result.target_psi_deg == pytest.approx(17.56, abs=1.0e-8)
    assert result.surface_path.compatible
    assert beam is not None
    assert beam.finite_footprint_used
    assert beam.illuminated_volume_mm3 > 0.0
    assert "геометрическая огибающая" in beam.note
    assert beam.detector_target.reachable
    assert beam.detector_target.detector_angle_deg is not None
    assert beam.detector_target.detector_vertical_offset_mm is not None
    assert beam.detector_target.within_vertical_editor_range


def test_diffracted_beam_model_exposes_obstacle_contact_and_shadow_detector_patch():
    geometry = InstrumentGeometry(
        # For this test-only setup the specimen seat is Z=145 mm.
        psi_axis_height_mm=182.0,
        detector_enabled=True,
        detector_distance_mm=200.0,
        detector_angle_deg=30.0,
        detector_vertical_offset_mm=0.0,
        beam_envelope_enabled=True,
        beam_input_width_mm=4.0,
        beam_input_height_mm=4.0,
    )
    profile = np.asarray((
        (-20.0, -2.0, 143.0), (-20.0, +2.0, 143.0),
        (-20.0, +2.0, 147.0), (-20.0, -2.0, 147.0),
    ), dtype=float)
    direction = np.asarray((math.cos(math.radians(30.0)),
                            math.sin(math.radians(30.0)), 0.0))
    unblocked = build_diffracted_beam_geometry(
        geometry, direction, incident_profile_polygon_lab_mm=profile,
        incident_direction_lab=(1.0, 0.0, 0.0),
    )
    assert len(unblocked.outgoing_source_polygon_lab_mm) >= 3

    # A large opaque plane 20 mm downstream of the outgoing source polygon.
    reference = np.asarray((0.0, 0.0, 1.0))
    axis_u = np.cross(direction, reference)
    axis_u /= np.linalg.norm(axis_u)
    axis_v = np.cross(direction, axis_u)
    centre = unblocked.illuminated_centroid_lab_mm + 20.0 * direction
    blocker = np.asarray([
        centre - 100.0 * axis_u - 100.0 * axis_v,
        centre + 100.0 * axis_u - 100.0 * axis_v,
        centre + 100.0 * axis_u + 100.0 * axis_v,
        centre - 100.0 * axis_u + 100.0 * axis_v,
    ])
    blocked = build_diffracted_beam_geometry(
        geometry, direction, incident_profile_polygon_lab_mm=profile,
        incident_direction_lab=(1.0, 0.0, 0.0),
        occluder_polygons_lab_mm=(blocker,), occlusion_resolution=10,
    )

    assert blocked.shadowed_ray_fraction == pytest.approx(1.0, abs=1e-9)
    assert blocked.outgoing_beam_side_faces_lab_mm
    assert blocked.outgoing_shadow_beam_side_faces_lab_mm
    assert blocked.outgoing_shadow_contact_faces_lab_mm
    assert not blocked.detector_visible_polygons_lab_mm
    assert blocked.detector_shadow_polygons_lab_mm
    assert "площади геометрической огибающей" in blocked.note
