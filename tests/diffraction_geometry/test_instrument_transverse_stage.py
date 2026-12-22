from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.detector_assembly import detector_assembly_geometry
from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    arm_endpoints,
    geometry_from_mapping,
    incident_beam_point,
    nominal_points,
    ring_paths,
    sample_transform_lab,
    sample_transform_reference,
    sample_vertices,
    state,
    table_vertices,
    transform_points,
    transverse_stage_axis,
)
from roc_mcs.diffraction_geometry.instrument_support_geometry import (
    minimum_omega_stage_top_clearance_mm,
)


@pytest.mark.parametrize(
    "bearing,omega,psi",
    [
        (-137.0, -121.0, -76.0),
        (-28.0, 0.0, 0.0),
        (0.0, 0.0, 89.0),
        (47.0, 73.0, 32.0),
        (151.0, 179.0, -43.0),
    ],
)
def test_slide_axis_is_horizontal_and_perpendicular_to_current_psi_axis(
    bearing, omega, psi,
):
    geometry = InstrumentGeometry(
        psi_bearing_deg=bearing,
        omega_deg=omega,
        psi_deg=psi,
        carrier_transverse_offset_mm=12.5,
    )
    st = state(geometry)
    point, direction = transverse_stage_axis(geometry)

    assert np.allclose(point, st.sample_seat, atol=1e-12)
    assert np.allclose(direction, st.transverse_stage_axis_direction, atol=1e-12)
    assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-12)
    assert direction[2] == pytest.approx(0.0, abs=1e-12)
    assert np.dot(direction, st.psi_axis_direction) == pytest.approx(0.0, abs=1e-12)
    expected_bearing = np.deg2rad(bearing + omega)
    expected_direction = np.asarray((-np.sin(expected_bearing), np.cos(expected_bearing), 0.0))
    assert np.allclose(direction, expected_direction, atol=2e-12)


def test_slide_direction_does_not_change_with_psi_but_co_rotates_with_outer_omega():
    base = InstrumentGeometry(psi_bearing_deg=31.0, omega_deg=-42.0, psi_deg=-70.0)
    other_psi = InstrumentGeometry(**{**asdict(base), "psi_deg": 83.0})
    other_omega = InstrumentGeometry(**{**asdict(base), "omega_deg": 18.0})

    d0 = state(base).transverse_stage_axis_direction
    d_psi = state(other_psi).transverse_stage_axis_direction
    d_omega = state(other_omega).transverse_stage_axis_direction
    assert np.allclose(d0, d_psi, atol=1e-12)
    assert not np.allclose(d0, d_omega, atol=1e-12)


def test_slide_is_one_rigid_translation_of_ring_table_and_specimen_only():
    base = InstrumentGeometry(
        psi_bearing_deg=-23.0,
        psi_deg=38.0,
        omega_deg=64.0,
        omega_eccentricity_x_mm=3.2,
        omega_eccentricity_y_mm=-1.7,
        specimen_position_radius_mm=4.0,
        specimen_position_azimuth_deg=12.0,
        specimen_yaw_deg=17.0,
        detector_enabled=True,
        detector_angle_deg=29.0,
    )
    offset_mm = -8.75
    shifted = InstrumentGeometry(**{
        **asdict(base),
        "carrier_transverse_offset_mm": offset_mm,
    })
    base_state, shifted_state = state(base), state(shifted)
    expected = offset_mm * shifted_state.transverse_stage_axis_direction

    refs = np.vstack((
        nominal_points(base)["sample_seat"],
        nominal_points(base)["ring_attachment"],
        nominal_points(base)["ring_center"],
        table_vertices(base),
        sample_vertices(base),
    ))
    moved_base = transform_points(refs, base)
    moved_slide = transform_points(refs, shifted)
    assert np.allclose(moved_slide - moved_base, expected[None, :], atol=2e-10)

    ring_base = [transform_points(path, base) for path in ring_paths(base)]
    ring_slide = [transform_points(path, shifted) for path in ring_paths(shifted)]
    for old_path, new_path in zip(ring_base, ring_slide):
        assert np.allclose(new_path - old_path, expected[None, :], atol=2e-10)

    assert np.allclose(
        shifted_state.sample_rotation, base_state.sample_rotation, atol=1e-12
    )
    assert np.allclose(
        shifted_state.sample_center - base_state.sample_center, expected, atol=2e-10
    )
    assert np.allclose(
        shifted_state.psi_axis_point - base_state.psi_axis_point, expected, atol=2e-10
    )
    assert np.allclose(
        shifted_state.psi_axis_direction, base_state.psi_axis_direction, atol=1e-12
    )
    assert np.allclose(
        shifted_state.omega_axis_point, base_state.omega_axis_point, atol=1e-12
    )
    assert np.allclose(
        arm_endpoints(shifted) - arm_endpoints(base), expected[None, :], atol=2e-10
    )

    # The independent detector, fixed beam and fixed omega stage are not part
    # of the translated carrier assembly.
    assert np.allclose(incident_beam_point(shifted), incident_beam_point(base), atol=1e-12)
    detector0 = detector_assembly_geometry(base)
    detector1 = detector_assembly_geometry(shifted)
    assert np.allclose(detector1.active_center, detector0.active_center, atol=1e-12)
    assert np.allclose(detector1.axis_point, detector0.axis_point, atol=1e-12)


def test_reference_and_lab_sample_transforms_include_translation_but_not_rotation():
    base = InstrumentGeometry(
        psi_bearing_deg=52.0, psi_deg=24.0, omega_deg=-61.0,
        specimen_position_radius_mm=3.5,
        specimen_position_azimuth_deg=22.0,
        specimen_yaw_deg=-14.0,
    )
    offset = 6.25
    shifted = InstrumentGeometry(**{
        **asdict(base), "carrier_transverse_offset_mm": offset,
    })
    ref0, ref1 = sample_transform_reference(base), sample_transform_reference(shifted)
    lab0, lab1 = sample_transform_lab(base), sample_transform_lab(shifted)
    ref_expected = offset * nominal_points(base)["table_width_axis"]
    lab_expected = offset * state(base).transverse_stage_axis_direction

    assert np.allclose(ref1[:3, :3], ref0[:3, :3], atol=1e-12)
    assert np.allclose(ref1[:3, 3] - ref0[:3, 3], ref_expected, atol=1e-12)
    assert np.allclose(lab1[:3, :3], lab0[:3, :3], atol=1e-12)
    assert np.allclose(lab1[:3, 3] - lab0[:3, 3], lab_expected, atol=1e-12)


def test_legacy_json_without_slide_field_loads_at_zero_and_saved_mapping_roundtrips():
    project_root = Path(__file__).resolve().parents[2]
    legacy_path = project_root / "config" / "instrument_kinematics_nominal.json"
    legacy_data = json.loads(legacy_path.read_text(encoding="utf-8"))
    legacy_data.pop("carrier_transverse_offset_mm", None)
    legacy_data["monochromator_enabled"] = False  # this test covers config migration, not xraylib optics
    loaded, notices = geometry_from_mapping(legacy_data)
    assert loaded.carrier_transverse_offset_mm == 0.0
    assert not any("попереч" in notice.lower() for notice in notices)

    payload = asdict(InstrumentGeometry(carrier_transverse_offset_mm=4.125))
    roundtrip, _ = geometry_from_mapping(payload)
    assert roundtrip.carrier_transverse_offset_mm == pytest.approx(4.125)


def test_slide_parameter_rejects_boolean_and_nonfinite_values():
    for value in (True, np.bool_(False), float("nan"), float("inf"), "3.0"):
        geometry = InstrumentGeometry(carrier_transverse_offset_mm=value)
        with pytest.raises(ValueError, match="carrier_transverse_offset_mm"):
            geometry.validate()


def test_offset_is_included_in_swept_clearance_relative_to_fixed_omega_housing():
    centred = InstrumentGeometry()
    displaced_far_enough = InstrumentGeometry(carrier_transverse_offset_mm=160.0)
    base_minimum = minimum_omega_stage_top_clearance_mm(centred)
    shifted_minimum = minimum_omega_stage_top_clearance_mm(displaced_far_enough)
    assert shifted_minimum <= base_minimum
    # At this lateral displacement the support envelope no longer reaches the
    # same central radial section of the fixed omega housing; the analytical
    # full-psi collision envelope must therefore respond to the slide.
    assert shifted_minimum < base_minimum
    # The clearance is derived from the primary psi-axis LAB height and ring
    # lower-web / hole geometry. Move that primary datum rather than assigning
    # to the read-only compatibility field.
    displaced_far_enough.psi_axis_height_mm = (
        shifted_minimum
        + displaced_far_enough.ring_hole_center_above_joint_mm
        + displaced_far_enough.plate_lower_thickness_mm
    )
    displaced_far_enough.sync_mechanical_datums()
    assert displaced_far_enough.omega_stage_top_clearance_mm == pytest.approx(shifted_minimum)
    displaced_far_enough.validate()


def test_fixed_optical_rays_are_reintersected_with_the_translated_specimen():
    from types import SimpleNamespace

    from roc_mcs.diffraction_geometry.beam_envelope import build_beam_envelope

    # A deterministic, synthetic +X pair of rays avoids an xraylib dependency;
    # this tests the geometric coupling to the current sample pose, not Si optics.
    trace = SimpleNamespace(
        reflection_point_kalpha1=np.asarray((-250.0, 0.0, 145.0)),
        reflection_point_kalpha2=np.asarray((-250.0, 0.0, 145.0)),
        exit_direction_kalpha1=np.asarray((1.0, 0.0, 0.0)),
        exit_direction_kalpha2=np.asarray((1.0, 0.0, 0.0)),
        asymmetry_factor_magnitude=1.0,
        asymmetry_factor_kalpha2_magnitude=1.0,
        dispersion_direction=np.asarray((0.0, 0.0, 1.0)),
    )
    base = InstrumentGeometry(
        beam_meridional_half_divergence_mrad=1.0,
        beam_sagittal_half_divergence_mrad=1.0,
    )
    shifted = InstrumentGeometry(**{
        **asdict(base), "carrier_transverse_offset_mm": 5.0,
    })
    envelope0 = build_beam_envelope(base, trace)
    envelope1 = build_beam_envelope(shifted, trace)

    for branch0, branch1 in zip(envelope0.branches, envelope1.branches):
        # Optical ray intersections with the fixed LAB sample plane are fixed;
        # the illuminated intersection with the moving sample face is not.
        assert np.allclose(branch1.sample_plane_points, branch0.sample_plane_points, atol=1e-12)
        assert not np.allclose(branch1.specimen_entry_points, branch0.specimen_entry_points)
        assert np.isfinite(branch1.specimen_entry_points).all()
