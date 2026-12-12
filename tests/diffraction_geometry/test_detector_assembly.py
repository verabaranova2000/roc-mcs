"""AdvaPIX detector support and housing geometry regression tests."""
from __future__ import annotations

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.detector_assembly import (
    detector_alignment_for_beam,
    detector_assembly_geometry,
)
from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    incident_beam_point,
    state,
)


def test_detector_is_optional_and_old_geometry_defaults_remain_unchanged():
    g = InstrumentGeometry()
    assert g.detector_enabled is False
    g.validate()
    # Old JSONs omit all detector keys; dataclass defaults preserve the old mode.
    old_payload = {
        "ring_to_sample_mm": 120.0,
        "psi_axis_height_mm": 75.0,
        "ring_radius_mm": 75.0,
        "psi_bearing_deg": 0.0,
        "omega_deg": 0.0,
        "psi_deg": 0.0,
    }
    loaded = InstrumentGeometry(**old_payload)
    loaded.validate()
    assert loaded.detector_enabled is False


def test_lower_detector_scale_is_coaxial_and_has_exactly_the_same_radius_as_omega_stage():
    g = InstrumentGeometry(detector_enabled=True)
    d = detector_assembly_geometry(g)
    assert np.allclose(d.axis_point, (g.omega_eccentricity_x_mm,
                                      g.omega_eccentricity_y_mm,
                                      g.psi_axis_height_mm-g.ring_radius_mm))
    assert d.scale_radius_mm == pytest.approx(g.omega_stage_radius_mm, abs=0.0)
    expected_stage_bottom = (g.psi_axis_height_mm-g.ring_radius_mm
                             -g.table_thickness_mm-g.omega_stage_top_clearance_mm
                             -g.omega_stage_height_mm)
    assert d.scale_top_z_mm == pytest.approx(expected_stage_bottom-g.detector_scale_gap_mm)
    assert d.scale_bottom_z_mm == pytest.approx(d.scale_top_z_mm-g.detector_scale_height_mm)


def test_horizontal_radial_beam_attaches_to_outer_side_of_lower_scale_then_rises():
    g = InstrumentGeometry(detector_enabled=True)
    d = detector_assembly_geometry(g)
    # The beam must start at the outside wall of the scale-side mounting shoe,
    # not at the common rotation axis. Its direction is purely radial.
    start_radius = float(np.dot(d.arm_start-d.axis_point, d.radial))
    expected_start_radius = (d.scale_radius_mm + g.detector_scale_mount_depth_mm
                             - g.detector_scale_mount_embed_mm)
    assert start_radius == pytest.approx(expected_start_radius)
    assert start_radius > d.scale_radius_mm
    assert d.arm_start[2] == pytest.approx(d.arm_elbow[2])
    arm = d.arm_elbow-d.arm_start
    assert np.dot(arm[:2], d.radial[:2]) > 0.0
    assert abs(float(arm[2])) < 1e-12
    assert abs(float(np.dot(arm[:2], d.tangent[:2]))) < 1e-9

    # The side mounting shoe overlaps the cylinder envelope by the configured
    # amount; its radial outer face touches the horizontal beam inner end.
    mount_radius = float(np.dot(d.scale_mount_center-d.axis_point, d.radial))
    half_depth = 0.5*g.detector_scale_mount_depth_mm
    assert mount_radius-half_depth == pytest.approx(
        d.scale_radius_mm-g.detector_scale_mount_embed_mm
    )
    assert mount_radius+half_depth == pytest.approx(start_radius)
    # Solid-face contact: the beam's inner radial face and the shoe's outer
    # radial face coincide numerically; the shoe's inner face penetrates the
    # cylinder envelope by the configured embed amount.
    beam_radii = (d.horizontal_arm_vertices-d.axis_point) @ d.radial
    shoe_radii = (d.scale_mount_vertices-d.axis_point) @ d.radial
    assert np.min(beam_radii) == pytest.approx(np.max(shoe_radii), abs=1e-10)
    assert np.min(shoe_radii) == pytest.approx(
        d.scale_radius_mm-g.detector_scale_mount_embed_mm, abs=1e-10
    )
    assert d.scale_mount_center[2] == pytest.approx(
        d.scale_center[2]+g.detector_arm_level_offset_mm
    )
    assert (d.scale_mount_center[2]-0.5*g.detector_scale_mount_height_mm
            >= d.scale_bottom_z_mm-1e-10)
    assert (d.scale_mount_center[2]+0.5*g.detector_scale_mount_height_mm
            <= d.scale_top_z_mm+1e-10)

    # Riser top is at the centre of the active matrix; it extends upward.
    assert np.allclose(d.riser_top[:2], d.arm_elbow[:2])
    assert d.riser_top[2] > d.arm_elbow[2]+0.5*g.detector_arm_section_height_mm
    assert d.riser_top[2] == pytest.approx(d.active_center[2])
    # The vertical riser sits behind the mounting plate, which itself touches
    # the detector rear face. It must not be embedded in the detector housing.
    rear_radius = float(np.dot(d.rear_center-d.axis_point, d.radial))
    riser_radius = float(np.dot(d.arm_elbow-d.axis_point, d.radial))
    plate_outer_radius = rear_radius + g.detector_mount_plate_thickness_mm
    riser_inner_radius = riser_radius - 0.5*g.detector_arm_section_depth_mm
    assert riser_inner_radius == pytest.approx(plate_outer_radius)


def test_side_mount_attachment_rotates_radially_with_detector_without_entering_drum():
    g = InstrumentGeometry(detector_enabled=True, detector_angle_deg=37.0)
    d = detector_assembly_geometry(g)
    expected_radial = np.array((np.cos(np.deg2rad(37.0)), np.sin(np.deg2rad(37.0)), 0.0))
    assert np.allclose(d.radial, expected_radial)
    start_vec = d.arm_start-d.axis_point
    assert start_vec[2] == pytest.approx(d.scale_mount_center[2]-d.axis_point[2])
    assert np.allclose(start_vec[:2]/np.linalg.norm(start_vec[:2]), expected_radial[:2])
    start_radius = np.linalg.norm(start_vec[:2])
    assert start_radius == pytest.approx(
        d.scale_radius_mm+g.detector_scale_mount_depth_mm-g.detector_scale_mount_embed_mm
    )


def test_sensor_active_area_is_14_point_08_mm_square_and_recessed_from_front_panel():
    g = InstrumentGeometry(detector_enabled=True)
    d = detector_assembly_geometry(g)
    side_u = np.linalg.norm(d.active_area_corners[1]-d.active_area_corners[0])
    side_v = np.linalg.norm(d.active_area_corners[2]-d.active_area_corners[1])
    assert side_u == pytest.approx(256*0.055)
    assert side_v == pytest.approx(256*0.055)
    assert np.linalg.norm(d.active_center-d.front_center) == pytest.approx(g.detector_matrix_recess_mm)


def test_sensor_window_upper_end_dimension_is_applied_to_housing_not_the_beam_target():
    g = InstrumentGeometry(detector_enabled=True)
    d = detector_assembly_geometry(g)
    body_top_z = d.body_center[2]+0.5*g.detector_body_height_mm
    assert body_top_z-d.active_center[2] == pytest.approx(g.detector_matrix_center_from_top_mm)
    assert d.active_center[2] == pytest.approx(incident_beam_point(g)[2]+g.detector_vertical_offset_mm)
    assert d.sample_to_active_distance_mm == pytest.approx(g.detector_distance_mm)


def test_auto_align_places_active_matrix_centre_on_the_central_beam_even_with_axis_y_eccentricity():
    g = InstrumentGeometry(detector_enabled=True,
                           omega_eccentricity_x_mm=7.0,
                           omega_eccentricity_y_mm=13.0)
    angle, vertical = detector_alignment_for_beam(g)
    g.detector_angle_deg = angle
    g.detector_vertical_offset_mm = vertical
    d = detector_assembly_geometry(g)
    assert d.active_center[1] == pytest.approx(0.0, abs=1e-9)
    assert d.active_center[2] == pytest.approx(incident_beam_point(g)[2], abs=1e-12)
    assert d.active_center[0] > 0.0


def test_detector_angle_is_independent_of_sample_motor_pose():
    g0 = InstrumentGeometry(detector_enabled=True, detector_angle_deg=24.0)
    g1 = InstrumentGeometry(**{**g0.__dict__, "omega_deg": 73.0, "psi_deg": -41.0})
    d0 = detector_assembly_geometry(g0)
    d1 = detector_assembly_geometry(g1)
    assert np.allclose(d0.active_center, d1.active_center)
    assert np.allclose(d0.scale_mount_center, d1.scale_mount_center)
    assert not np.allclose(state(g0).sample_center, state(g1).sample_center)


def test_cdte_sensor_thickness_is_separate_from_matrix_recess():
    g = InstrumentGeometry(detector_enabled=True)
    d = detector_assembly_geometry(g)
    thickness = np.linalg.norm(d.sensor_volume_vertices[4]-d.sensor_volume_vertices[0])
    assert thickness == pytest.approx(1.0)
    assert np.linalg.norm(d.active_center-d.front_center) == pytest.approx(1.5)


def test_auto_align_rejects_detector_that_would_land_behind_sample():
    g = InstrumentGeometry(detector_enabled=True,
                           omega_eccentricity_x_mm=-250.0,
                           omega_eccentricity_y_mm=0.0)
    with pytest.raises(ValueError, match=r"стороне \+X"):
        g.validate()


def test_invalid_recess_or_matrix_position_is_rejected_when_detector_is_enabled():
    g = InstrumentGeometry(detector_enabled=True, detector_matrix_recess_mm=40.0)
    with pytest.raises(ValueError, match="Заглубление матрицы"):
        g.validate()
    g = InstrumentGeometry(detector_enabled=True)
    g.detector_matrix_center_from_top_mm = 2.0
    with pytest.raises(ValueError, match="Окно матрицы с рамкой"):
        g.validate()
    g = InstrumentGeometry(detector_enabled=True)
    g.detector_sensor_thickness_mm = 40.0
    with pytest.raises(ValueError, match="сенсорного слоя"):
        g.validate()


def test_detector_off_does_not_validate_or_apply_detector_only_mechanical_dimensions():
    # OFF preserves the legacy instrument path; dormant drawing parameters do not
    # constrain unrelated sample geometry until the detector layer is enabled.
    g = InstrumentGeometry(detector_enabled=False, detector_body_depth_mm=-100.0)
    g.validate()



def test_service_panel_is_on_the_exterior_front_cover_not_inside_the_housing():
    g = InstrumentGeometry(detector_enabled=True)
    d = detector_assembly_geometry(g)
    service_center = np.asarray(d.service_panel_corners).mean(axis=0)
    front_radial = float(np.dot(d.front_panel_center, d.radial))
    service_radial = float(np.dot(service_center, d.radial))
    assert service_radial == pytest.approx(front_radial - 0.02, abs=1e-10)
    assert service_center[2] == pytest.approx(d.front_panel_center[2] - 25.0)


def test_detector_box_faces_use_simple_perimeter_quads():
    """Every detector cuboid face must be a planar, non-self-crossing quad.

    This guards the old vertex-order bug that made Poly3DCollection connect
    opposite corners and visually split boxes into crossed triangular faces.
    """
    from roc_mcs.gui.instrument_kinematics.plotting import BOX_FACES

    d = detector_assembly_geometry(InstrumentGeometry(detector_enabled=True))
    solids = (
        d.scale_mount_vertices, d.body_vertices, d.sensor_volume_vertices,
        d.horizontal_arm_vertices, d.vertical_arm_vertices, d.elbow_vertices,
        d.mount_plate_vertices, *d.connector_vertices,
    )
    for vertices in solids:
        for face in BOX_FACES:
            p = np.asarray(vertices[list(face)], dtype=float)
            edges = np.roll(p, -1, axis=0) - p
            normals = np.cross(edges, np.roll(edges, -1, axis=0))
            base = normals[0]
            assert np.linalg.norm(base) > 1e-8
            base /= np.linalg.norm(base)
            # All four successive turns must have the same orientation. A
            # bow-tie ordering has a zero/reversed turn at one of its corners.
            assert np.all(normals @ base > 1e-8)
            # The four vertices must lie in one plane.
            assert np.max(np.abs((p-p[0]) @ base)) < 1e-8

def test_recessed_matrix_aperture_is_contained_inside_full_front_panel():
    """The TPX3 sensor aperture must be a real opening inside the front cover."""
    g = InstrumentGeometry(detector_enabled=True)
    d = detector_assembly_geometry(g)
    panel = np.asarray(d.front_panel_corners, dtype=float)
    frame = np.asarray(d.window_frame_corners, dtype=float)

    panel_center = panel.mean(axis=0)
    tangent = d.tangent
    z_axis = np.array((0.0, 0.0, 1.0))
    panel_half_t = max(abs(float(np.dot(p-panel_center, tangent))) for p in panel)
    panel_half_z = max(abs(float(np.dot(p-panel_center, z_axis))) for p in panel)
    frame_half_t = max(abs(float(np.dot(p-panel_center, tangent))) for p in frame)
    frame_half_z = max(abs(float(np.dot(p-panel_center, z_axis))) for p in frame)

    assert panel_half_t == pytest.approx(g.detector_body_width_mm / 2.0)
    assert panel_half_z == pytest.approx(g.detector_body_height_mm / 2.0)
    assert frame_half_t < panel_half_t
    assert frame_half_z < panel_half_z
    assert np.allclose(panel[:, 0] * d.radial[0] + panel[:, 1] * d.radial[1],
                       np.dot(d.front_panel_center, d.radial))


def test_front_cover_strips_form_a_complete_non_overlapping_aperture_frame():
    from roc_mcs.gui.instrument_kinematics.plotting import _detector_front_panel_frame_faces

    g = InstrumentGeometry(detector_enabled=True)
    d = detector_assembly_geometry(g)
    strips = _detector_front_panel_frame_faces(d)

    def polygon_area(points):
        uv = np.column_stack((np.asarray(points) @ d.tangent,
                              np.asarray(points)[:, 2]))
        return 0.5*abs(float(np.sum(
            uv[:, 0]*np.roll(uv[:, 1], -1) - uv[:, 1]*np.roll(uv[:, 0], -1)
        )))

    total_area = sum(polygon_area(poly) for poly in strips)
    expected_area = (g.detector_body_width_mm*g.detector_body_height_mm
                     - (g.detector_matrix_size_mm + 2*g.detector_window_frame_mm)**2)
    assert len(strips) == 4
    assert total_area == pytest.approx(expected_area, rel=1e-10, abs=1e-8)
    assert all(polygon_area(poly) > 0.0 for poly in strips)


def test_detector_render_smoke_both_themes_and_four_views():
    pytest.importorskip("matplotlib")
    from roc_mcs.gui.instrument_kinematics.plotting import make_figure

    for theme in ("light", "dark"):
        fig = make_figure(InstrumentGeometry(detector_enabled=True), theme=theme)
        assert len(fig.axes) == 4
        assert all(ax is not None for ax in fig.axes)
        fig.clear()


def test_absolute_lab_heights_are_not_offset_twice_when_omega_axis_is_above_origin():
    # Exercise the non-special case H != R; the nominal test fixture often has
    # H == R, which would hide an accidental second addition of axis[2].
    g = InstrumentGeometry(
        detector_enabled=True,
        psi_axis_height_mm=110.0,
        ring_radius_mm=75.0,
        incident_beam_height_offset_mm=8.0,
    )
    d = detector_assembly_geometry(g)
    beam_z = incident_beam_point(g)[2]
    assert d.active_center[2] == pytest.approx(beam_z)
    assert d.riser_top[2] == pytest.approx(beam_z)
    assert d.scale_top_z_mm < g.psi_axis_height_mm-g.ring_radius_mm
    assert d.scale_center[2] == pytest.approx(
        0.5*(d.scale_bottom_z_mm+d.scale_top_z_mm)
    )
    assert d.scale_mount_center[2] == pytest.approx(d.scale_center[2])


def test_side_mount_must_fit_on_scale_side_and_have_a_positive_overlap():
    g = InstrumentGeometry(detector_enabled=True)
    g.detector_scale_mount_embed_mm = 9.0
    with pytest.raises(ValueError, match="меньше его радиальной толщины"):
        g.validate()
    g = InstrumentGeometry(detector_enabled=True, detector_scale_height_mm=18.0)
    g.detector_scale_mount_height_mm = 30.0
    with pytest.raises(ValueError, match="не помещается по высоте"):
        g.validate()


def test_legacy_tpx3_dimensions_are_normalized_on_load():
    """Old intermediate JSON values cannot silently select the 2026 enclosure."""
    g = InstrumentGeometry(
        detector_enabled=True,
        detector_body_height_mm=135.0,
        detector_body_width_mm=65.0,
        detector_body_depth_mm=24.0,
        detector_matrix_size_mm=14.0,
        detector_arm_section_width_mm=28.0,
    )
    assert g.detector_body_height_mm == pytest.approx(125.0)
    assert g.detector_body_width_mm == pytest.approx(79.0)
    assert g.detector_body_depth_mm == pytest.approx(30.5)
    assert g.detector_matrix_size_mm == pytest.approx(14.08)
    assert g.detector_arm_section_width_mm == pytest.approx(12.0)
    g.validate()
