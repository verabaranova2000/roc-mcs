"""Invariant tests for the ideal-crystal rocking-imaging ray-bundle model."""
from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.ideal_beam_simulator import (
    BeamParameters,
    DetectorParameters,
    GoniometerParameters,
    SampleParameters,
    SimulationParameters,
    estimate_rotation_sensitivity,
    simulate_ideal_crystal_detector,
)
from roc_mcs.diffraction_geometry.kinematics import build_cell_geometry


@pytest.fixture(scope="module")
def quartz_cell():
    return build_cell_geometry(
        (4.9137, 4.9137, 5.4047),
        (90.0, 90.0, 120.0),
    )


def compact_parameters(**overrides):
    values = dict(
        wavelength_A=0.7093,
        hkl=(1, 0, 1),
        acceptance_fwhm_arcsec=20.0,
        beam=BeamParameters(
            divergence_h_fwhm_arcsec=30.0,
            divergence_v_fwhm_arcsec=30.0,
            width_fwhm_mm=3.0,
            height_fwhm_mm=3.0,
            angular_order=7,
            spatial_order=5,
            source_distance_mm=150.0,
        ),
        detector=DetectorParameters(
            distance_mm=350.0,
            pixels_x=64,
            pixels_y=64,
            pixel_size_mm=0.3,
            psf_sigma_pixels=0.0,
        ),
        goniometer=GoniometerParameters(
            omega_axis=(0.0, 0.0, 1.0),
            azimuth_axis=(1.0, 0.0, 0.0),
            omega_start_arcsec=-30.0,
            omega_stop_arcsec=30.0,
            omega_step_arcsec=10.0,
        ),
        sample=SampleParameters(
            surface_hkl=(0, 0, 1),
            in_plane_uvw=(1, 0, 0),
            width_mm=20.0,
            height_mm=20.0,
        ),
    )
    values.update(overrides)
    return SimulationParameters(**values)


def test_quartz_metric_d_spacing_and_bragg_angle(quartz_cell):
    assert quartz_cell.d_spacing_A((1, 0, 1)) == pytest.approx(3.343432362978386, rel=1e-12)
    params = compact_parameters()
    result = simulate_ideal_crystal_detector(quartz_cell, params)
    expected = math.degrees(math.asin(params.wavelength_A / (2.0 * quartz_cell.d_spacing_A(params.hkl))))
    assert result.diagnostics.bragg_theta_deg == pytest.approx(expected, abs=1e-12)


def test_stack_shape_coordinates_and_nonnegative_finite_weights(quartz_cell):
    params = compact_parameters()
    result = simulate_ideal_crystal_detector(quartz_cell, params)
    assert result.intensity.shape == (7, 64, 64)
    assert result.omega_arcsec.shape == (7,)
    assert result.detector_u_mm.shape == (64,)
    assert result.detector_v_mm.shape == (64,)
    assert np.isfinite(result.intensity).all()
    assert np.all(result.intensity >= 0.0)
    assert np.isfinite(result.integrated_intensity).all()
    assert result.integrated_intensity.max() > 0.0


def test_coplanar_omega_jacobian_is_unity(quartz_cell):
    params = compact_parameters()
    assert estimate_rotation_sensitivity(quartz_cell, params) == pytest.approx(1.0, abs=1e-7)


def test_rotation_order_changes_omega_theta_jacobian_as_expected(quartz_cell):
    base = compact_parameters()
    psi = 10.0
    from dataclasses import replace

    params_omega_outer = replace(
        base,
        goniometer=replace(base.goniometer, azimuth_deg=psi, rotation_order="omega_outer"),
    )
    params_azimuth_outer = replace(
        base,
        goniometer=replace(base.goniometer, azimuth_deg=psi, rotation_order="azimuth_outer"),
    )
    j_omega_outer = estimate_rotation_sensitivity(quartz_cell, params_omega_outer)
    j_azimuth_outer = estimate_rotation_sensitivity(quartz_cell, params_azimuth_outer)
    assert j_omega_outer == pytest.approx(math.cos(math.radians(psi)), abs=2e-6)
    assert j_azimuth_outer == pytest.approx(1.0, abs=2e-6)


def test_mount_roll_preserves_reciprocal_vector_but_rotates_surface(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    rolled = replace(base, sample=replace(base.sample, mount_roll_about_G_deg=23.0))
    result_a = simulate_ideal_crystal_detector(quartz_cell, base)
    result_b = simulate_ideal_crystal_detector(quartz_cell, rolled)
    R_a = np.asarray(result_a.metadata["initial_orientation_crystal_to_lab"])
    R_b = np.asarray(result_b.metadata["initial_orientation_crystal_to_lab"])
    g_cr = quartz_cell.reciprocal_vector(base.hkl)
    assert R_a @ g_cr == pytest.approx(R_b @ g_cr, rel=1e-11, abs=1e-11)
    assert not np.allclose(R_a, R_b, atol=1e-6)
    # The reflected reciprocal vector is unchanged by a roll around G.
    assert np.linalg.norm(result_a.intensity - result_b.intensity) > 0.0


def test_motor_frame_is_explicit_and_validated(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    invalid = replace(base, goniometer=replace(base.goniometer, omega_axis_frame="detector"))
    with pytest.raises(ValueError, match="[Сс]истема координат"):
        simulate_ideal_crystal_detector(quartz_cell, invalid)


def test_invalid_surface_direction_is_rejected(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    invalid = replace(base, sample=replace(base.sample, surface_hkl=(0, 0, 1), in_plane_uvw=(0, 0, 1)))
    with pytest.raises(ValueError, match="лежать в поверхности"):
        simulate_ideal_crystal_detector(quartz_cell, invalid)


def test_beam_reference_distance_is_recorded_and_changes_transport(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    near = replace(base, beam=replace(base.beam, source_distance_mm=50.0))
    far = replace(base, beam=replace(base.beam, source_distance_mm=500.0))
    result_near = simulate_ideal_crystal_detector(quartz_cell, near)
    result_far = simulate_ideal_crystal_detector(quartz_cell, far)
    assert result_near.metadata["rotation_convention"]["beam_reference_plane_lab"] == "x=-source_distance_mm; transverse coordinates are y,z in LAB"
    # With nonzero divergence and a finite surface, changing L changes the
    # ray/sample intersection and hence the detector distribution.
    assert not np.allclose(result_near.intensity, result_far.intensity, rtol=1e-8, atol=1e-12)


def test_rotation_sensitivity_is_evaluated_at_recorded_omega_zero(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    # This axis produces a changing local derivative along the rocking scan.
    shifted = replace(
        base,
        goniometer=replace(
            base.goniometer,
            omega_axis=(0.0, 1.0, 0.0),
            omega_zero_arcsec=36_000.0,  # 10 degrees
        ),
    )
    sensitivity_at_scan_zero = estimate_rotation_sensitivity(quartz_cell, shifted)
    unshifted = replace(
        shifted,
        goniometer=replace(shifted.goniometer, omega_zero_arcsec=0.0),
    )
    sensitivity_at_motor_zero = estimate_rotation_sensitivity(quartz_cell, unshifted)
    assert sensitivity_at_scan_zero > 1e-3
    assert sensitivity_at_scan_zero != pytest.approx(sensitivity_at_motor_zero, abs=1e-5)


def test_omega_grid_never_overshoots_requested_stop():
    params = GoniometerParameters(
        omega_start_arcsec=0.0,
        omega_stop_arcsec=14.0,
        omega_step_arcsec=6.0,
        omega_zero_arcsec=100.0,
    )
    values = params.omega_values_arcsec()
    assert values.tolist() == pytest.approx([100.0, 106.0, 112.0])
    assert values[-1] <= params.omega_zero_arcsec + params.omega_stop_arcsec


def test_fixed_azimuth_changes_detector_map_for_undeformed_crystal(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    rotated = replace(
        base,
        goniometer=replace(base.goniometer, azimuth_deg=5.0),
    )
    result_base = simulate_ideal_crystal_detector(quartz_cell, base)
    result_rotated = simulate_ideal_crystal_detector(quartz_cell, rotated)
    # G is spatially constant in both calculations. A changed map therefore
    # comes solely from changing the rigid initial sample orientation.
    G_a = np.asarray(result_base.metadata["initial_orientation_crystal_to_lab"]) @ quartz_cell.reciprocal_vector(base.hkl)
    G_b = np.asarray(result_rotated.metadata["initial_orientation_crystal_to_lab"]) @ quartz_cell.reciprocal_vector(rotated.hkl)
    assert np.linalg.norm(G_a) == pytest.approx(np.linalg.norm(G_b), rel=1e-12)
    assert not np.allclose(result_base.intensity, result_rotated.intensity, atol=1e-12)


def _weighted_correlation(x, y, weights):
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mx = float(np.sum(weights * x))
    my = float(np.sum(weights * y))
    dx = x - mx
    dy = y - my
    vx = float(np.sum(weights * dx * dx))
    vy = float(np.sum(weights * dy * dy))
    return float(np.sum(weights * dx * dy) / math.sqrt(vx * vy))


def test_gaussian_beam_phase_space_correlations_are_imposed(quartz_cell):
    from dataclasses import replace
    from roc_mcs.diffraction_geometry.ideal_beam_simulator import _build_beam_bundle

    base = compact_parameters().beam
    for rho_h, rho_v in ((0.0, 0.0), (0.65, -0.4), (-0.8, 0.7), (1.0, -1.0)):
        beam = replace(base, rho_y_alpha_h=rho_h, rho_z_alpha_v=rho_v)
        directions, origins, weights = _build_beam_bundle(beam)
        alpha_h_arcsec = np.arctan2(directions[:, 1], directions[:, 0]) * 180.0 / math.pi * 3600.0
        alpha_v_arcsec = np.arctan2(directions[:, 2], directions[:, 0]) * 180.0 / math.pi * 3600.0
        assert _weighted_correlation(origins[:, 1], alpha_h_arcsec, weights) == pytest.approx(rho_h, abs=1e-10)
        assert _weighted_correlation(origins[:, 2], alpha_v_arcsec, weights) == pytest.approx(rho_v, abs=1e-10)


def test_nonzero_phase_space_correlation_requires_gaussian_profiles():
    from dataclasses import replace

    beam = replace(
        compact_parameters().beam,
        angular_profile="uniform",
        rho_y_alpha_h=0.3,
    )
    with pytest.raises(ValueError, match="Gaussian-профилей"):
        beam.validate()


def test_phase_space_correlation_changes_ideal_crystal_detector_map(quartz_cell):
    from dataclasses import replace

    base = compact_parameters(
        acceptance_fwhm_arcsec=80.0,
        beam=BeamParameters(
            divergence_h_fwhm_arcsec=500.0,
            divergence_v_fwhm_arcsec=350.0,
            width_fwhm_mm=8.0,
            height_fwhm_mm=8.0,
            angular_order=11,
            spatial_order=9,
            source_distance_mm=150.0,
        ),
        detector=DetectorParameters(
            distance_mm=350.0,
            pixels_x=96,
            pixels_y=96,
            pixel_size_mm=0.25,
            psf_sigma_pixels=0.0,
        ),
    )
    correlated = replace(
        base,
        beam=replace(base.beam, rho_y_alpha_h=0.85, rho_z_alpha_v=-0.65),
    )
    uncorrelated_result = simulate_ideal_crystal_detector(quartz_cell, base)
    correlated_result = simulate_ideal_crystal_detector(quartz_cell, correlated)
    assert np.sum(uncorrelated_result.intensity) > 0.0
    assert np.sum(correlated_result.intensity) > 0.0
    assert not np.allclose(
        uncorrelated_result.intensity,
        correlated_result.intensity,
        rtol=1e-7,
        atol=1e-12,
    )


def test_quadrature_order_101_is_supported_and_resource_budget_is_enforced(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    high_order = replace(base, beam=replace(base.beam, angular_order=101, spatial_order=5))
    high_order.validate(quartz_cell)
    over_budget = replace(base, beam=replace(base.beam, angular_order=101, spatial_order=101))
    with pytest.raises(ValueError, match="2 млн лучей"):
        over_budget.validate(quartz_cell)


def test_sobol_qmc_is_reproducible_and_preserves_phase_space_correlation():
    pytest.importorskip("scipy.stats.qmc")
    from dataclasses import replace
    from roc_mcs.diffraction_geometry.ideal_beam_simulator import _build_beam_bundle

    base = replace(
        compact_parameters().beam,
        sampling_method="sobol_qmc",
        qmc_power=16,
        rho_y_alpha_h=0.55,
        rho_z_alpha_v=-0.35,
    )
    directions_a, origins_a, weights_a = _build_beam_bundle(base)
    directions_b, origins_b, weights_b = _build_beam_bundle(base)
    assert directions_a.shape == (2**16, 3)
    assert origins_a.shape == (2**16, 3)
    assert weights_a.sum() == pytest.approx(1.0, abs=1e-14)
    assert directions_a == pytest.approx(directions_b, abs=0.0)
    assert origins_a == pytest.approx(origins_b, abs=0.0)
    alpha_h = np.arctan2(directions_a[:, 1], directions_a[:, 0]) * 180.0 / math.pi * 3600.0
    alpha_v = np.arctan2(directions_a[:, 2], directions_a[:, 0]) * 180.0 / math.pi * 3600.0
    assert _weighted_correlation(origins_a[:, 1], alpha_h, weights_a) == pytest.approx(0.55, abs=0.025)
    assert _weighted_correlation(origins_a[:, 2], alpha_v, weights_a) == pytest.approx(-0.35, abs=0.025)


def test_sobol_qmc_simulation_exports_sampling_metadata(quartz_cell):
    pytest.importorskip("scipy.stats.qmc")
    from dataclasses import replace

    base = compact_parameters()
    beam = replace(base.beam, sampling_method="sobol_qmc", qmc_power=15, qmc_seed=91)
    params = replace(base, beam=beam)
    result = simulate_ideal_crystal_detector(quartz_cell, params)
    assert result.diagnostics.incident_rays_per_frame == 2**15
    assert result.metadata["beam_phase_space"]["sampling_method"] == "sobol_qmc"
    assert result.metadata["beam_phase_space"]["qmc_power"] == 15
    assert result.metadata["beam_phase_space"]["qmc_seed"] == 91
    assert np.isfinite(result.intensity).all()
    assert result.intensity.sum() > 0.0


def test_ideal_crystal_sobol_map_contains_a_continuous_bragg_band(quartz_cell):
    pytest.importorskip("scipy.stats.qmc")
    from scipy.ndimage import label
    from dataclasses import replace

    base = compact_parameters(
        detector=DetectorParameters(
            distance_mm=350.0,
            pixels_x=128,
            pixels_y=128,
            pixel_size_mm=0.3,
            psf_sigma_pixels=0.0,
        ),
        goniometer=GoniometerParameters(
            omega_axis=(0.0, 0.0, 1.0),
            azimuth_axis=(1.0, 0.0, 0.0),
            omega_start_arcsec=-20.0,
            omega_stop_arcsec=20.0,
            omega_step_arcsec=5.0,
        ),
    )
    params = replace(base, beam=replace(base.beam, sampling_method="sobol_qmc", qmc_power=16))
    result = simulate_ideal_crystal_detector(quartz_cell, params)
    image = result.intensity[len(result.omega_arcsec) // 2]
    mask = image > image.max() * 0.03
    components, n_components = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    component_sizes = np.bincount(components.ravel())
    component_sizes[0] = 0
    assert int(mask.sum()) > 100
    assert n_components >= 1
    assert int(component_sizes.max()) / int(mask.sum()) > 0.95


def test_invalid_beam_profile_is_rejected_for_qmc(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    beam = replace(base.beam, sampling_method="sobol_qmc", qmc_power=15, angular_profile="triangular")
    with pytest.raises(ValueError, match="Угловой профиль"):
        replace(base, beam=beam).validate(quartz_cell)


def test_thickness_is_inert_when_finite_volume_mode_is_disabled(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    thicker_but_disabled = replace(
        base, sample=replace(base.sample, thickness_mm=4.0, finite_thickness_enabled=False)
    )
    result_base = simulate_ideal_crystal_detector(quartz_cell, base)
    result_thicker = simulate_ideal_crystal_detector(quartz_cell, thicker_but_disabled)
    # The disabled code path is the legacy surface-intersection model. The new
    # thickness field must have no numerical effect until the explicit toggle is on.
    np.testing.assert_array_equal(result_base.intensity, result_thicker.intensity)
    assert result_base.diagnostics.accepted_weight_sum == result_thicker.diagnostics.accepted_weight_sum
    assert result_base.metadata["sample_volume_model"]["enabled"] is False


def test_finite_volume_mode_uses_seven_depth_nodes_and_reports_assumptions(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    sample = replace(
        base.sample, width_mm=200.0, height_mm=200.0, thickness_mm=0.1,
        finite_thickness_enabled=True,
    )
    result = simulate_ideal_crystal_detector(
        quartz_cell, replace(base, sample=sample)
    )
    model = result.metadata["sample_volume_model"]
    assert model["enabled"] is True
    assert model["depth_quadrature_order"] == 7
    assert model["event_weight_unit"] == "relative_weight·mm"
    assert "no absorption" in " ".join(model["assumptions"])
    assert np.isfinite(result.intensity).all()
    assert np.all(result.intensity >= 0.0)
    assert result.intensity.sum() > 0.0


def test_finite_volume_integrated_weight_scales_with_thickness_in_unclipped_limit(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    # Oversize the sample so every ray traverses both broad faces rather than
    # being clipped by a side wall. With constant local acceptance and no
    # attenuation, the geometric path integral must then be linear in thickness.
    base_sample = replace(
        base.sample, width_mm=200.0, height_mm=200.0, finite_thickness_enabled=True
    )
    thin = replace(base, sample=replace(base_sample, thickness_mm=0.1))
    thick = replace(base, sample=replace(base_sample, thickness_mm=0.2))
    result_thin = simulate_ideal_crystal_detector(quartz_cell, thin)
    result_thick = simulate_ideal_crystal_detector(quartz_cell, thick)
    ratio = sum(result_thick.diagnostics.accepted_weight_sum) / sum(
        result_thin.diagnostics.accepted_weight_sum
    )
    assert ratio == pytest.approx(2.0, rel=1e-12)
    assert not np.allclose(result_thin.intensity, result_thick.intensity)


def test_in_plane_twist_changes_plate_frame_without_changing_lattice_orientation(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    twisted = replace(
        base, sample=replace(base.sample, in_plane_rotation_deg=21.0),
    )
    result_base = simulate_ideal_crystal_detector(quartz_cell, base)
    result_twisted = simulate_ideal_crystal_detector(quartz_cell, twisted)
    assert result_twisted.orientations_crystal_to_lab == pytest.approx(
        result_base.orientations_crystal_to_lab, abs=1e-11
    )
    assert result_twisted.metadata["initial_surface_normal_lab"] == pytest.approx(
        result_base.metadata["initial_surface_normal_lab"], abs=1e-11
    )
    assert not np.allclose(
        result_twisted.metadata["initial_surface_u_lab"],
        result_base.metadata["initial_surface_u_lab"], atol=1e-6,
    )
    assert result_twisted.metadata["sample_cut_orientation"]["in_plane_rotation_deg"] == 21.0


def test_miscut_is_recorded_separately_from_twist_and_mount_roll(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    miscut = replace(
        base, sample=replace(
            base.sample, in_plane_rotation_deg=21.0,
            miscut_angle_deg=1.5, miscut_azimuth_deg=35.0,
        ),
    )
    result = simulate_ideal_crystal_detector(quartz_cell, miscut)
    convention = result.metadata["sample_cut_orientation"]
    assert convention["in_plane_rotation_deg"] == 21.0
    assert convention["miscut_angle_deg"] == 1.5
    assert convention["miscut_azimuth_deg"] == 35.0
    assert "R_miscut" in convention["composition"]
    assert result.metadata["parameters"]["sample"]["mount_roll_about_G_deg"] == 0.0
    assert np.linalg.det(np.asarray(result.metadata["sample_basis_crystal"])) == pytest.approx(1.0)


def test_sample_orientation_rejects_nonfinite_and_out_of_range_miscut(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    with pytest.raises(ValueError, match="miscut"):
        invalid = replace(base, sample=replace(base.sample, miscut_angle_deg=90.0))
        invalid.validate(quartz_cell)
    with pytest.raises(ValueError, match="конечными"):
        invalid = replace(base, sample=replace(base.sample, miscut_azimuth_deg=float("nan")))
        invalid.validate(quartz_cell)


def test_simulation_metadata_exports_canonical_orientation_and_inverse(quartz_cell):
    result = simulate_ideal_crystal_detector(quartz_cell, compact_parameters())
    metadata = result.metadata
    transform = metadata["sample_orientation_transform"]
    U_0 = np.asarray(transform["U_nominal_sample_to_crystal"], dtype=np.float64)
    R_0a = np.asarray(transform["R_nominal_to_actual"], dtype=np.float64)
    U_sc = np.asarray(transform["U_sample_to_crystal"], dtype=np.float64)
    U_cs = np.asarray(transform["U_crystal_to_sample"], dtype=np.float64)
    sample_basis = np.asarray(metadata["sample_basis_crystal"], dtype=np.float64)
    R0 = np.asarray(metadata["initial_orientation_crystal_to_lab"], dtype=np.float64)
    R0_sample = np.asarray(metadata["initial_orientation_sample_to_lab"], dtype=np.float64)

    assert transform["matrix_name"] == "U_sample_to_crystal"
    assert U_sc == pytest.approx(sample_basis, abs=1e-14)
    assert U_sc == pytest.approx(R_0a @ U_0, abs=1e-12)
    assert U_cs == pytest.approx(U_sc.T, abs=1e-14)
    assert U_0.T @ U_0 == pytest.approx(np.eye(3), abs=1e-12)
    assert R_0a.T @ R_0a == pytest.approx(np.eye(3), abs=1e-12)
    assert U_cs @ U_sc == pytest.approx(np.eye(3), abs=1e-12)
    assert U_sc.T @ U_sc == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(U_sc) == pytest.approx(1.0, abs=1e-12)
    assert R0_sample == pytest.approx(R0 @ U_sc, abs=1e-12)
    assert transform["sample_to_crystal_mapping"].startswith("r_crystal =")
    assert transform["crystal_to_sample_mapping"].startswith("r_sample =")
    assert np.asarray(metadata["scan_reference_orientation_sample_to_lab"]) == pytest.approx(
        np.asarray(metadata["scan_reference_orientation_crystal_to_lab"]) @ U_sc,
        abs=1e-12,
    )


def test_wide_rectangular_beam_uses_full_dimensions_and_uniform_half_ranges():
    from roc_mcs.diffraction_geometry.ideal_beam_simulator import _build_beam_bundle

    beam = BeamParameters(
        beam_model="wide_rectangular",
        wide_width_mm=10.0,
        wide_height_mm=6.0,
        wide_half_divergence_h_mrad=1.0,
        wide_half_divergence_v_mrad=0.5,
        wide_spatial_profile_h="uniform",
        wide_spatial_profile_v="uniform",
        angular_order=3,
        spatial_order=3,
        source_distance_mm=200.0,
    )
    beam.validate()
    directions, origins, weights = _build_beam_bundle(beam)
    assert directions.shape == origins.shape == (3**4, 3)
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-14)
    assert np.all(weights > 0.0)
    assert np.max(np.abs(origins[:, 1])) == pytest.approx(
        0.5 * beam.wide_width_mm * math.sqrt(3.0 / 5.0)
    )
    assert np.max(np.abs(origins[:, 2])) == pytest.approx(
        0.5 * beam.wide_height_mm * math.sqrt(3.0 / 5.0)
    )
    alpha_h = np.rad2deg(np.arctan2(directions[:, 1], directions[:, 0])) * 3600.0
    alpha_v = np.rad2deg(np.arctan2(directions[:, 2], directions[:, 0])) * 3600.0
    expected_node = math.sqrt(3.0 / 5.0)
    arcsec_per_mrad = 180.0 * 3600.0 / math.pi / 1000.0
    assert np.max(np.abs(alpha_h)) == pytest.approx(expected_node * arcsec_per_mrad, rel=1e-10)
    assert np.max(np.abs(alpha_v)) == pytest.approx(0.5 * expected_node * arcsec_per_mrad, rel=1e-10)


def test_wide_rectangular_beam_azimuth_rotates_positions_and_slopes_consistently():
    from dataclasses import replace
    from roc_mcs.diffraction_geometry.ideal_beam_simulator import _build_beam_bundle

    base = BeamParameters(
        beam_model="wide_rectangular", wide_width_mm=8.0, wide_height_mm=4.0,
        wide_half_divergence_h_mrad=0.3, wide_half_divergence_v_mrad=0.1,
        angular_order=3, spatial_order=3,
    )
    d0, o0, w0 = _build_beam_bundle(base)
    d90, o90, w90 = _build_beam_bundle(replace(base, wide_profile_azimuth_deg=90.0))
    np.testing.assert_allclose(o90[:, 1], -o0[:, 2], atol=2e-12)
    np.testing.assert_allclose(o90[:, 2], o0[:, 1], atol=2e-12)
    np.testing.assert_allclose(d90[:, 1], -d0[:, 2], atol=2e-12)
    np.testing.assert_allclose(d90[:, 2], d0[:, 1], atol=2e-12)
    np.testing.assert_allclose(w90, w0, atol=1e-15)


def test_wide_rectangular_beam_sobol_is_bounded_deterministic_and_normalized():
    from roc_mcs.diffraction_geometry.ideal_beam_simulator import _build_beam_bundle

    beam = BeamParameters(
        beam_model="wide_rectangular", wide_width_mm=9.0, wide_height_mm=5.0,
        wide_half_divergence_h_mrad=0.8, wide_half_divergence_v_mrad=0.4,
        wide_spatial_profile_h="uniform", wide_spatial_profile_v="uniform",
        wide_profile_azimuth_deg=27.0, sampling_method="sobol_qmc",
        qmc_power=12, qmc_seed=19,
    )
    first = _build_beam_bundle(beam)
    second = _build_beam_bundle(beam)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    directions, origins, weights = first
    assert directions.shape == origins.shape == (4096, 3)
    assert np.sum(weights) == pytest.approx(1.0, abs=1e-14)
    # The rotated rectangular support is contained inside the rotated corner radius.
    transverse_radius = np.hypot(origins[:, 1], origins[:, 2])
    assert transverse_radius.max() <= math.hypot(beam.wide_width_mm / 2, beam.wide_height_mm / 2)
    angular_h = np.rad2deg(np.arctan2(directions[:, 1], directions[:, 0])) * 3600.0
    angular_v = np.rad2deg(np.arctan2(directions[:, 2], directions[:, 0])) * 3600.0
    assert np.isfinite(angular_h).all() and np.isfinite(angular_v).all()


def test_wide_beam_sobol_samples_mixed_gaussian_and_super_gaussian_intensity_profiles():
    from roc_mcs.diffraction_geometry.ideal_beam_simulator import _build_beam_bundle

    beam = BeamParameters(
        beam_model="wide_rectangular",
        wide_width_mm=4.0,
        wide_height_mm=8.0,
        wide_spatial_profile_h="gaussian",
        wide_spatial_profile_v="super_gaussian",
        wide_super_gaussian_order_v=6.0,
        wide_half_divergence_h_mrad=0.2,
        wide_half_divergence_v_mrad=0.1,
        sampling_method="sobol_qmc",
        qmc_power=14,
        qmc_seed=42,
    )
    first = _build_beam_bundle(beam)
    second = _build_beam_bundle(beam)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)
    directions, origins, weights = first
    assert directions.shape == origins.shape == (2**14, 3)
    assert weights.sum() == pytest.approx(1.0, abs=2e-14)
    # Equal-weight QMC samples approximate the intended zero-centred spatial
    # marginals; no hard rectangular clipping is applied to smooth profiles.
    np.testing.assert_allclose(np.average(origins[:, 1:3], axis=0, weights=weights), 0.0, atol=0.025)
    assert np.quantile(np.abs(origins[:, 1]), 0.99) > beam.wide_width_mm / 2.0
    assert np.quantile(np.abs(origins[:, 2]), 0.99) > beam.wide_height_mm / 2.0


def test_wide_beam_validation_rejects_invalid_width_divergence_and_model():
    with pytest.raises(ValueError, match="Модель пучка д"):
        BeamParameters(beam_model="elliptic").validate()
    with pytest.raises(ValueError, match="положительными"):
        BeamParameters(beam_model="wide_rectangular", wide_width_mm=0.0).validate()
    with pytest.raises(ValueError, match="неотрицательными"):
        BeamParameters(beam_model="wide_rectangular", wide_half_divergence_v_mrad=-0.1).validate()


def test_wide_beam_is_used_by_the_full_simulation_pipeline(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    wide = replace(base, beam=replace(
        base.beam,
        beam_model="wide_rectangular",
        wide_width_mm=3.0,
        wide_height_mm=2.0,
        wide_half_divergence_h_mrad=0.04,
        wide_half_divergence_v_mrad=0.04,
    ))
    result = simulate_ideal_crystal_detector(quartz_cell, wide)
    assert result.intensity.shape == (7, 64, 64)
    assert np.isfinite(result.intensity).all()
    assert np.all(result.intensity >= 0.0)
    assert result.integrated_intensity.max() > 0.0
    assert result.metadata["parameters"]["beam"]["beam_model"] == "wide_rectangular"


@pytest.mark.parametrize("profile, exponent", [
    ("gaussian", 4.0),
    ("super_gaussian", 4.0),
    ("uniform", 4.0),
])
def test_wide_beam_accepts_independent_spatial_profiles_per_axis(profile, exponent):
    from roc_mcs.diffraction_geometry.ideal_beam_simulator import _build_beam_bundle

    beam = BeamParameters(
        beam_model="wide_rectangular",
        wide_width_mm=4.0,
        wide_height_mm=12.0,
        wide_spatial_profile_h=profile,
        wide_spatial_profile_v="uniform",
        wide_super_gaussian_order_h=exponent,
        spatial_order=21,
        angular_order=3,
    )
    directions, origins, weights = _build_beam_bundle(beam)
    assert directions.shape == origins.shape == (21 * 21, 3)  # zero angular spread collapses both angular axes
    assert np.sum(weights) == pytest.approx(1.0, abs=2e-14)
    assert np.isfinite(origins).all() and np.isfinite(directions).all()
    assert np.allclose(np.linalg.norm(directions, axis=1), 1.0, atol=2e-14)
    assert np.max(np.abs(origins[:, 2])) < beam.wide_height_mm / 2.0
    if profile == "uniform":
        assert np.max(np.abs(origins[:, 1])) < beam.wide_width_mm / 2.0
        assert np.max(np.abs(origins[:, 1])) > 0.95 * beam.wide_width_mm / 2.0
    else:
        # Smooth profiles have tails and are not clipped at the FWHM.
        assert np.max(np.abs(origins[:, 1])) > beam.wide_width_mm / 2.0


def test_wide_beam_profile_order_and_shape_are_serialized_in_result_metadata(quartz_cell):
    from dataclasses import replace

    base = compact_parameters()
    params = replace(base, beam=replace(
        base.beam,
        beam_model="wide_rectangular",
        wide_spatial_profile_h="super_gaussian",
        wide_spatial_profile_v="gaussian",
        wide_super_gaussian_order_h=6.0,
        wide_width_mm=3.0,
        wide_height_mm=2.0,
    ))
    result = simulate_ideal_crystal_detector(quartz_cell, params)
    beam_meta = result.metadata["parameters"]["beam"]
    assert beam_meta["wide_spatial_profile_h"] == "super_gaussian"
    assert beam_meta["wide_spatial_profile_v"] == "gaussian"
    assert beam_meta["wide_super_gaussian_order_h"] == 6.0
