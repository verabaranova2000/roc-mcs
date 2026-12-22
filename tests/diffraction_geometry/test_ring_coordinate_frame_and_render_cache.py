from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    RING_COORDINATE_SYSTEM_ID,
    LEGACY_RING_COORDINATE_SYSTEM_ID,
    geometry_from_mapping,
    nominal_points,
    ring_frame_lab_transform,
    ring_frame_nominal_transform,
    ring_local_points_to_lab,
    ring_local_points_to_carrier,
    ring_surface_polygons,
    transform_points,
    sample_center_psi_locus,
    state,
)


def test_ring_frame_axes_intersect_at_hole_centre_and_joint_is_offset_line():
    g = InstrumentGeometry(psi_bearing_deg=0.0, psi_deg=0.0, omega_deg=0.0)
    frame = ring_frame_nominal_transform(g)

    origin = frame[:3, 3]
    basis = frame[:3, :3]
    assert origin == pytest.approx((61.0, 0.0, 161.0))
    assert basis[:, 0] == pytest.approx((1.0, 0.0, 0.0))  # X' / psi
    assert basis[:, 1] == pytest.approx((0.0, 1.0, 0.0))  # Y' parallel seam
    assert basis[:, 2] == pytest.approx((0.0, 0.0, 1.0))  # Z' upward
    assert basis.T @ basis == pytest.approx(np.eye(3), abs=1.0e-13)
    assert np.linalg.det(basis) == pytest.approx(1.0, abs=1.0e-13)

    # The origin itself lies on all three coordinate axes and on physical psi.
    axes = (basis[:, 0], basis[:, 1], basis[:, 2])
    for direction in axes:
        cross = np.cross(origin - origin, direction)
        assert np.linalg.norm(cross) == pytest.approx(0.0, abs=1.0e-14)
    q = nominal_points(g)
    assert origin == pytest.approx(q["psi_axis_point"])
    assert origin == pytest.approx(q["ring_hole_center"])

    # The actual seam is a distinct line parallel to Y', 63 mm below O_R.
    seam_center = origin - g.ring_hole_center_above_joint_mm * basis[:, 2]
    assert seam_center == pytest.approx(q["ring_joint_origin"])
    assert seam_center == pytest.approx((61.0, 0.0, 98.0))


def test_ring_frame_origin_tracks_the_existing_psi_slide_omega_motor_chain():
    for beta, psi, omega, slide in (
        (0.0, 0.0, 0.0, 0.0),
        (23.0, 17.0, -31.0, 4.7),
        (-45.0, -60.0, 90.0, -18.0),
        (12.5, 135.0, 42.0, 7.25),
    ):
        g = InstrumentGeometry(
            psi_bearing_deg=beta, psi_deg=psi, omega_deg=omega,
            carrier_transverse_offset_mm=slide,
        )
        frame = ring_frame_lab_transform(g)
        st = state(g)
        assert frame[:3, 3] == pytest.approx(st.psi_axis_point, abs=2.0e-10)
        assert frame[:3, 0] == pytest.approx(st.psi_axis_direction, abs=2.0e-10)
        assert frame[:3, :3].T @ frame[:3, :3] == pytest.approx(np.eye(3), abs=2.0e-10)
        assert np.linalg.det(frame[:3, :3]) == pytest.approx(1.0, abs=2.0e-10)

        origin = np.zeros((1, 3), dtype=float)
        assert ring_local_points_to_lab(origin, g)[0] == pytest.approx(
            st.psi_axis_point, abs=2.0e-10
        )
        local_landmarks = np.asarray((
            (0.0, 0.0, 0.0),       # hole centre / psi-axis point
            (0.0, 0.0, -63.0),    # physical joint line midpoint
            (33.5, 31.0, 53.0),   # rear/top outer crown landmark
        ))
        via_frame = ring_local_points_to_lab(local_landmarks, g)
        via_existing_motor_chain = transform_points(ring_local_points_to_carrier(local_landmarks, g), g)
        assert via_frame == pytest.approx(via_existing_motor_chain, abs=2.0e-10)


def test_ring_profile_mesh_is_expressed_about_hole_centre_not_joint_line():
    g = InstrumentGeometry()
    frame = ring_frame_nominal_transform(g)
    rotation = frame[:3, :3]
    origin = frame[:3, 3]
    polygons = ring_surface_polygons(g, samples=37)
    local = np.vstack([(np.asarray(poly) - origin) @ rotation for poly in polygons])

    assert np.min(local[:, 2]) == pytest.approx(-63.0)
    assert np.max(local[:, 2]) == pytest.approx(53.0)
    assert np.min(local[:, 0]) == pytest.approx(0.0)
    assert np.max(local[:, 0]) == pytest.approx(g.ring_axial_thickness_mm)
    # The circular bore is centred at local (Y', Z')=(0, 0), while the
    # material mesh intentionally leaves that opening empty.
    inner_radius = 0.5 * g.ring_hole_diameter_mm
    assert float(np.min(np.linalg.norm(local[:, 1:3], axis=1))) >= inner_radius - 1.0e-10


def test_vectorized_psi_locus_matches_full_state_transform_for_every_sample():
    g = InstrumentGeometry(
        psi_bearing_deg=27.0,
        omega_deg=-38.0,
        psi_deg=14.0,
        carrier_transverse_offset_mm=6.75,
        specimen_position_radius_mm=4.2,
        specimen_position_azimuth_deg=71.0,
        specimen_yaw_deg=19.0,
    )
    angles = np.linspace(-180.0, 180.0, 181)
    fast = sample_center_psi_locus(g, angles)
    exact = np.asarray([
        state(replace(g, psi_deg=float(angle))).sample_center for angle in angles
    ])
    assert fast.shape == (len(angles), 3)
    assert fast == pytest.approx(exact, abs=2.0e-10, rel=2.0e-12)


def test_nominal_point_cache_invalidates_for_any_geometry_value_change():
    g = InstrumentGeometry()
    first = nominal_points(g)
    first_hole = first["ring_hole_center"].copy()
    # Repeated access uses identical numerical values without exposing a mutable
    # cached mapping to callers.
    second = nominal_points(g)
    assert second["ring_hole_center"] == pytest.approx(first_hole)
    second["extra_user_key"] = np.asarray((1.0, 2.0, 3.0))
    assert "extra_user_key" not in nominal_points(g)

    g.psi_axis_height_mm += 2.25
    updated = nominal_points(g)
    assert updated["ring_hole_center"][2] == pytest.approx(first_hole[2] + 2.25)


def test_legacy_ring_frame_identifier_migrates_without_changing_lab_solid():
    g = InstrumentGeometry()
    # Simulate the former seam-origin transform. Its origin is the physical
    # joint centre; local profile vertices used z_old=0 at the seam.
    old_rotation = ring_frame_nominal_transform(g)[:3, :3]
    new_frame = ring_frame_nominal_transform(g)
    new_origin = new_frame[:3, 3]
    seam_offset = g.ring_hole_center_above_joint_mm
    old_origin = new_origin - seam_offset * old_rotation[:, 2]
    old_local = np.asarray((
        (0.0, -53.0, 0.0), (0.0, 0.0, 53.0),
        (33.5, 31.0, 0.0), (0.0, 0.0, -63.0),
    ))
    new_local = old_local - np.asarray((0.0, 0.0, seam_offset))
    old_lab = old_local @ old_rotation.T + old_origin
    new_lab = new_local @ new_frame[:3, :3].T + new_origin
    assert new_lab == pytest.approx(old_lab, abs=1.0e-12)

    from dataclasses import asdict
    payload = asdict(g)
    payload["monochromator_enabled"] = False
    payload["ring_coordinate_system"] = LEGACY_RING_COORDINATE_SYSTEM_ID
    migrated, notices = geometry_from_mapping(payload)
    assert migrated.ring_coordinate_system == RING_COORDINATE_SYSTEM_ID
    assert any("центре отверстия" in note for note in notices)
    assert ring_frame_nominal_transform(migrated) == pytest.approx(new_frame)


def test_runtime_caches_do_not_pollute_dataclass_dict_and_vectors_remain_writable():
    g = InstrumentGeometry()
    g.validate()
    cloned = InstrumentGeometry(**{**g.__dict__, "omega_deg": 12.0})
    assert cloned.omega_deg == pytest.approx(12.0)
    assert not any(key.startswith("_") for key in g.__dict__)

    points = nominal_points(g)
    points["omega_axis_direction"] /= np.linalg.norm(points["omega_axis_direction"])
    # A caller's in-place normalization must not mutate the cached template.
    again = nominal_points(g)
    assert again["omega_axis_direction"] == pytest.approx((0.0, 0.0, 1.0))
    assert again["omega_axis_direction"].flags.writeable


def test_validation_cache_does_not_conflate_bool_and_numeric_values():
    # bool compares equal to 1.0 in Python, but it is invalid for a length.
    valid = InstrumentGeometry(carrier_transverse_offset_mm=1.0)
    valid.validate()
    invalid = InstrumentGeometry(carrier_transverse_offset_mm=True)
    with pytest.raises(ValueError, match="carrier_transverse_offset_mm"):
        invalid.validate()
