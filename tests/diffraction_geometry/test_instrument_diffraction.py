from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_diffraction import (
    calculate_instrument_reflection,
    reflection_plane_sections,
)
from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    geometry_from_mapping,
    state,
)
from roc_mcs.diffraction_geometry.kinematics import build_cell_geometry, build_sample_orientation


def _crystal_to_lab(geometry: InstrumentGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Independent construction of the declared plate-to-body mounting map."""
    cell = build_cell_geometry(
        (geometry.diffraction_a_A, geometry.diffraction_b_A, geometry.diffraction_c_A),
        (geometry.diffraction_alpha_deg, geometry.diffraction_beta_deg, geometry.diffraction_gamma_deg),
    )
    cut = build_sample_orientation(
        cell,
        (geometry.diffraction_surface_h, geometry.diffraction_surface_k, geometry.diffraction_surface_l),
        (geometry.diffraction_uvw_u, geometry.diffraction_uvw_v, geometry.diffraction_uvw_w),
        geometry.diffraction_in_plane_rotation_deg,
        geometry.diffraction_miscut_angle_deg,
        geometry.diffraction_miscut_azimuth_deg,
    )
    # Plate +u,+v,+n -> mechanical block +Y,+Z,+X. This is a proper rotation.
    plate_to_body = np.array(((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    return state(geometry).sample_rotation @ plate_to_body @ cut.U_crystal_to_sample, cell.reciprocal_vector(
        (geometry.diffraction_h, geometry.diffraction_k, geometry.diffraction_l)
    )


def _angular_error(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.dot(a, b))))


def test_two_real_motors_hit_selected_bragg_vector_and_leave_other_coordinates_fixed():
    geometry = InstrumentGeometry(
        psi_deg=7.0,
        omega_deg=-11.0,
        specimen_position_radius_mm=1.5,
        specimen_position_azimuth_deg=23.0,
        specimen_yaw_deg=8.0,
        carrier_transverse_offset_mm=2.25,
    )
    original = asdict(geometry)
    result = calculate_instrument_reflection(geometry)

    target = InstrumentGeometry(**original)
    target.psi_deg = result.target_psi_deg
    target.omega_deg = result.target_omega_deg
    R_crystal_lab, G_crystal = _crystal_to_lab(target)
    q = result.geometry.q_lab_Ainv

    assert result.motor_solution.orientation_reachable
    assert _angular_error(R_crystal_lab @ G_crystal, q) <= 1.0e-7
    assert result.mechanical_composition_error_deg <= 1.0e-7
    assert result.motor_solution.orientation_error_deg <= 0.01
    assert result.target_psi_deg == pytest.approx(result.motor_solution.angles_deg[0])
    assert result.target_omega_deg == pytest.approx(result.motor_solution.angles_deg[1])
    assert result.delta_psi_deg == pytest.approx(result.target_psi_deg - geometry.psi_deg)
    assert result.delta_omega_deg == pytest.approx(result.target_omega_deg - geometry.omega_deg)

    # The solver is a pure recommendation: it must not change any field.
    assert asdict(geometry) == original
    assert target.specimen_position_radius_mm == geometry.specimen_position_radius_mm
    assert target.specimen_position_azimuth_deg == geometry.specimen_position_azimuth_deg
    assert target.specimen_yaw_deg == geometry.specimen_yaw_deg
    assert target.carrier_transverse_offset_mm == geometry.carrier_transverse_offset_mm


def test_transverse_slide_does_not_change_the_orientation_solution():
    left = InstrumentGeometry(carrier_transverse_offset_mm=-12.0)
    right = InstrumentGeometry(carrier_transverse_offset_mm=17.0)
    a = calculate_instrument_reflection(left)
    b = calculate_instrument_reflection(right)
    assert a.target_psi_deg == pytest.approx(b.target_psi_deg, abs=1.0e-8)
    assert a.target_omega_deg == pytest.approx(b.target_omega_deg, abs=1.0e-8)
    assert a.delta_transverse_offset_mm is None or b.delta_transverse_offset_mm is None or (
        a.delta_transverse_offset_mm != pytest.approx(b.delta_transverse_offset_mm)
    )


def test_general_triclinic_metric_and_miscut_are_used_in_the_target_orientation():
    geometry = InstrumentGeometry(
        diffraction_a_A=4.2,
        diffraction_b_A=5.1,
        diffraction_c_A=6.3,
        diffraction_alpha_deg=78.0,
        diffraction_beta_deg=103.0,
        diffraction_gamma_deg=111.0,
        diffraction_h=1,
        diffraction_k=1,
        diffraction_l=0,
        diffraction_surface_h=0,
        diffraction_surface_k=0,
        diffraction_surface_l=1,
        diffraction_uvw_u=1,
        diffraction_uvw_v=0,
        diffraction_uvw_w=0,
        diffraction_miscut_angle_deg=1.25,
        diffraction_miscut_azimuth_deg=38.0,
        diffraction_in_plane_rotation_deg=-12.0,
    )
    result = calculate_instrument_reflection(geometry)
    assert math.isfinite(result.geometry.d_A)
    assert result.geometry.d_A > 0.0
    assert result.mechanical_composition_error_deg < 1.0e-7


def test_reflection_planes_have_exact_reciprocal_spacing_and_stay_inside_specimen():
    geometry = InstrumentGeometry(diffraction_enabled=True)
    sections = reflection_plane_sections(geometry)
    assert sections.displayed_plane_count == len(sections.polygons_lab_mm)
    assert sections.displayed_plane_count >= 1
    assert sections.d_spacing_A == pytest.approx(
        build_cell_geometry(
            (geometry.diffraction_a_A, geometry.diffraction_b_A, geometry.diffraction_c_A),
            (geometry.diffraction_alpha_deg, geometry.diffraction_beta_deg, geometry.diffraction_gamma_deg),
        ).d_spacing_A((geometry.diffraction_h, geometry.diffraction_k, geometry.diffraction_l))
    )
    assert sections.display_spacing_A == pytest.approx(
        sections.d_spacing_A * sections.display_stride_planes
    )

    current = state(geometry)
    half = 0.5 * np.array((geometry.specimen_x_mm, geometry.specimen_y_mm, geometry.specimen_z_mm))
    for polygon in sections.polygons_lab_mm:
        local = (polygon - current.sample_center) @ current.sample_rotation
        assert np.all(np.abs(local) <= half + 1.0e-8)
        offsets_A = (polygon - current.sample_center) @ sections.normal_lab / 1.0e-7
        assert np.ptp(offsets_A) < 1.0e-5


def test_bad_hkl_cut_and_bragg_conditions_fail_explicitly():
    with pytest.raises(ValueError, match=r"\(000\)"):
        calculate_instrument_reflection(InstrumentGeometry(
            diffraction_h=0, diffraction_k=0, diffraction_l=0,
        ))

    with pytest.raises(ValueError, match=r"лежать в плоскости"):
        calculate_instrument_reflection(InstrumentGeometry(
            diffraction_surface_h=0,
            diffraction_surface_k=0,
            diffraction_surface_l=1,
            diffraction_uvw_u=0,
            diffraction_uvw_v=0,
            diffraction_uvw_w=1,
        ))

    with pytest.raises(ValueError, match="Условие Брэгга"):
        calculate_instrument_reflection(InstrumentGeometry(diffraction_wavelength_A=100.0))


def test_legacy_config_without_diffraction_keys_migrates_to_disabled_defaults():
    old_data = asdict(InstrumentGeometry())
    for key in tuple(old_data):
        if key.startswith("diffraction_"):
            old_data.pop(key)
    migrated, notices = geometry_from_mapping(old_data)
    assert migrated.diffraction_enabled is False
    assert (migrated.diffraction_h, migrated.diffraction_k, migrated.diffraction_l) == (1, 0, 1)
    assert migrated.diffraction_material_id == "alpha_quartz_metric"
    assert isinstance(notices, tuple)


def test_quartz_110_cut_laues_003_recovers_experimental_psi_offset():
    """The sketch is represented directly by c=[001] and a +17.56° in-plane twist."""
    geometry = InstrumentGeometry(
        diffraction_h=0, diffraction_k=0, diffraction_l=3,
        diffraction_surface_h=1, diffraction_surface_k=1, diffraction_surface_l=0,
        diffraction_uvw_u=0, diffraction_uvw_v=0, diffraction_uvw_w=1,
        diffraction_in_plane_rotation_deg=17.56,
        diffraction_wavelength_A=0.7093,
        diffraction_geometry_mode="laue_transmission",
    )
    result = calculate_instrument_reflection(geometry)

    assert result.geometry.d_A == pytest.approx(1.8015666667, abs=1.0e-9)
    assert result.geometry.theta_bragg_deg == pytest.approx(11.3531920839, abs=1.0e-8)
    assert result.target_psi_deg == pytest.approx(17.56, abs=1.0e-8)
    assert result.target_omega_deg == pytest.approx(11.3531920839, abs=1.0e-8)
    assert result.surface_path.mode == "transmission"
    assert result.surface_path.compatible
    assert result.surface_path.incident_normal_cosine < 0.0
    assert result.surface_path.exit_normal_cosine < 0.0


def test_legacy_diffraction_configuration_without_mode_keeps_bragg_semantics():
    legacy = asdict(InstrumentGeometry())
    legacy.pop("diffraction_geometry_mode")
    migrated, notices = geometry_from_mapping(legacy)

    assert migrated.diffraction_geometry_mode == "bragg_reflection"
    assert any("старой конфигурации дифракции" in item for item in notices)
