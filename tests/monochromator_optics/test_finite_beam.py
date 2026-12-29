from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.monochromator_optics.finite_beam import (
    darwin_halfwidth_rad,
    darwin_reflectivity,
)
from roc_mcs.monochromator_optics.model import MonochromatorOpticsConfig, calculate_optics


def test_darwin_halfwidth_scales_with_structure_factor_asymmetry_and_polarization():
    common = dict(
        wavelength_angstrom=0.7093187,
        theta_bragg_rad=math.radians(22.5),
        structure_factor_h=80.0 + 1.0j,
        structure_factor_minus_h=80.0 - 1.0j,
        unit_cell_volume_angstrom3=5.431020511 ** 3,
    )
    sigma = darwin_halfwidth_rad(asymmetry_factor_magnitude=0.5, polarization="sigma", **common)
    pi = darwin_halfwidth_rad(asymmetry_factor_magnitude=0.5, polarization="pi", **common)
    b_quarter = darwin_halfwidth_rad(asymmetry_factor_magnitude=0.25, polarization="sigma", **common)
    assert sigma > 0.0
    assert pi == pytest.approx(sigma * abs(math.cos(2.0 * common["theta_bragg_rad"])))
    assert b_quarter == pytest.approx(sigma * math.sqrt(2.0))


def test_darwin_halfwidth_rejects_bad_inputs():
    with pytest.raises(ValueError, match="Недопустимые"):
        darwin_halfwidth_rad(
            0.7, math.radians(20), 0.5, 80 + 0j, 80 + 0j,
            unit_cell_volume_angstrom3=0.0,
        )
    with pytest.raises(ValueError, match="polarization"):
        darwin_halfwidth_rad(
            0.7, math.radians(20), 0.5, 80 + 0j, 80 + 0j,
            unit_cell_volume_angstrom3=160.0, polarization="unknown",
        )


def test_darwin_reflectivity_is_even_bounded_and_has_correct_tails():
    eta = np.array([-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0])
    r = darwin_reflectivity(eta)
    assert np.all((r >= 0.0) & (r <= 1.0))
    assert r[0] == pytest.approx(r[-1])
    assert r[1] == pytest.approx(r[-2])
    assert r[2:5] == pytest.approx((1.0, 1.0, 1.0))
    assert r[1] > r[0]
    assert r[3] == pytest.approx(1.0)


def test_default_finite_bundle_uses_finite_source_and_finite_crystal():
    result = calculate_optics(MonochromatorOpticsConfig())
    finite = result.finite_beam
    assert finite is not None
    assert len(finite.bundles) == 2
    expected_rays = (2 ** 14) * 16
    assert finite.phase_space_power == 14
    assert finite.phase_space_replicates == 16
    for bundle in finite.bundles:
        assert bundle.ray_count == expected_rays
        assert np.sum(bundle.weights) == pytest.approx(1.0)
        for replicate in range(bundle.replicate_count):
            assert np.sum(bundle.weights[bundle.replicate_ids == replicate]) == pytest.approx(1.0 / 16.0)
        assert bundle.crystal_interception_fraction == pytest.approx(1.0, abs=1e-10)
        assert bundle.darwin_sigma_halfwidth_arcsec > 0.0
        assert bundle.darwin_pi_halfwidth_arcsec > 0.0
        assert np.all(bundle.reflectivity >= 0.0)
        assert np.all(bundle.reflectivity <= 1.0)
        assert np.isfinite(bundle.bragg_deviation_arcsec).all()
        assert np.isfinite(bundle.exit_directions).all()


def test_finite_bundle_resolves_default_slit_and_two_spectral_components_separately():
    result = calculate_optics(MonochromatorOpticsConfig())
    ka1, ka2 = result.finite_beam.bundles
    assert ka1.reflected_fraction_of_local_window > 0.0
    assert ka1.fraction_of_reflected_after_slit > 0.0
    assert ka2.reflected_fraction_of_local_window > 0.0
    # The drawing-defined 10×27 mm port is intentionally much wider than the
    # old hypothetical 0.5×0.5 mm stop; both reflected bundles now clear it.
    assert ka1.fraction_of_reflected_after_slit == pytest.approx(1.0)
    assert ka2.fraction_of_reflected_after_slit == pytest.approx(1.0)
    assert ka2.output_fraction_of_local_window <= ka2.reflected_fraction_of_local_window


def test_wider_slit_cannot_reduce_finite_bundle_transmission():
    narrow = calculate_optics(MonochromatorOpticsConfig(
        slit_opening_y_mm=0.5, slit_opening_z_mm=0.5,
    ))
    wide = calculate_optics(MonochromatorOpticsConfig(
        slit_opening_y_mm=20.0, slit_opening_z_mm=27.0,
    ))
    for n, w in zip(narrow.finite_beam.bundles, wide.finite_beam.bundles):
        assert w.fraction_of_reflected_after_slit >= n.fraction_of_reflected_after_slit


def test_narrower_crystal_width_reduces_geometric_interception():
    full = calculate_optics(MonochromatorOpticsConfig(crystal_width_mm=20.0))
    narrow = calculate_optics(MonochromatorOpticsConfig(crystal_width_mm=2.0))
    for full_bundle, narrow_bundle in zip(full.finite_beam.bundles, narrow.finite_beam.bundles):
        assert narrow_bundle.crystal_interception_fraction < full_bundle.crystal_interception_fraction


def test_gaussian_source_profile_changes_quadrature_without_changing_normalization():
    result = calculate_optics(MonochromatorOpticsConfig(source_spot_profile="gaussian"))
    assert result.finite_beam.source_profile == "gaussian"
    for bundle in result.finite_beam.bundles:
        assert np.sum(bundle.weights) == pytest.approx(1.0)


def test_finite_beam_can_be_disabled_without_changing_central_ray_solution():
    enabled = calculate_optics(MonochromatorOpticsConfig(finite_beam_enabled=True))
    disabled = calculate_optics(MonochromatorOpticsConfig(finite_beam_enabled=False))
    assert disabled.finite_beam is None
    for left, right in zip(enabled.rays, disabled.rays):
        assert left.direction == pytest.approx(right.direction)
        assert left.slit_point == pytest.approx(right.slit_point)


def test_config_validates_finite_beam_parameters():
    with pytest.raises(ValueError, match="диапазоне"):
        MonochromatorOpticsConfig(darwin_span=2.0)
    with pytest.raises(ValueError, match="диапазоне"):
        MonochromatorOpticsConfig(darwin_span=100.1)
    with pytest.raises(ValueError, match="целым числом"):
        MonochromatorOpticsConfig(phase_space_power=12.5)
    with pytest.raises(ValueError, match="phase_space_replicates"):
        MonochromatorOpticsConfig(phase_space_replicates=1)
    with pytest.raises(ValueError, match="polarization"):
        MonochromatorOpticsConfig(polarization="random")


def test_sobol_sampling_is_reproducible_and_reports_replicate_error():
    config = MonochromatorOpticsConfig(phase_space_power=9, phase_space_replicates=4, phase_space_seed=12345)
    left = calculate_optics(config).finite_beam
    right = calculate_optics(config).finite_beam
    for lb, rb in zip(left.bundles, right.bundles):
        assert np.array_equal(lb.source_points, rb.source_points)
        assert np.array_equal(lb.incident_directions, rb.incident_directions)
        assert lb.reflected_fraction_standard_error >= 0.0
        assert lb.fraction_of_reflected_after_slit_standard_error >= 0.0
        assert lb.fraction_of_reflected_after_system_standard_error >= 0.0
        assert lb.output_fraction_standard_error >= 0.0


def test_spatial_source_samples_follow_physical_anode_support_and_project_exactly():
    result = calculate_optics(MonochromatorOpticsConfig(
        source_long_profile_kind="uniform", source_short_profile_kind="uniform",
        phase_space_power=9, phase_space_replicates=2,
    ))
    finite = result.finite_beam
    assert finite.source_coordinates_are_anode_physical
    assert np.max(np.abs(finite.source_short_samples_mm)) <= 0.4 / 2.0
    assert np.max(np.abs(finite.source_long_samples_mm)) <= 12.0 / 2.0
    # Current installed-profile preset is Line focus (beta=90°): the short
    # anode edge is foreshortened by sin(alpha), long edge remains 12 mm.
    projected = finite.source_screen_samples_mm
    assert np.max(np.abs(projected[:, 0])) <= result.focal_spot_short_mm / 2.0 + 1e-12
    assert np.max(np.abs(projected[:, 1])) <= result.focal_spot_long_mm / 2.0 + 1e-12
    assert result.focal_spot_short_mm == pytest.approx(0.4 * np.sin(np.deg2rad(6.0)))
    assert result.focal_spot_long_mm == pytest.approx(12.0)


def test_tangent_plane_solid_angle_jacobian_is_exact_and_normalized_at_origin():
    from roc_mcs.monochromator_optics.finite_beam import _solid_angle_jacobian

    u = np.array([0.0, 0.1, 0.0])
    v = np.array([0.0, 0.0, 0.2])
    actual = _solid_angle_jacobian(u, v)
    expected = (1.0 + u * u + v * v) ** -1.5
    assert actual == pytest.approx(expected)
    assert actual[0] == pytest.approx(1.0)
    assert actual[1] == pytest.approx((1.01) ** -1.5)
    assert actual[2] == pytest.approx((1.04) ** -1.5)


def test_angular_sampling_is_uniform_in_tangent_slopes_used_by_solid_angle_jacobian():
    from roc_mcs.monochromator_optics.finite_beam import _sample_angular_directions

    q = np.array(((0.0, 0.0), (0.25, 0.75), (0.5, 0.5), (1.0, 1.0)))
    central = np.array((1.0, 0.0, 0.0))
    meridional = np.array((0.0, 1.0, 0.0))
    sagittal = np.array((0.0, 0.0, 1.0))
    half_m, half_s = 0.1, 0.2
    directions, jacobian, u, v = _sample_angular_directions(
        q, central, meridional, sagittal, half_m, half_s,
    )

    expected_u = (2.0 * q[:, 0] - 1.0) * np.tan(half_m)
    expected_v = (2.0 * q[:, 1] - 1.0) * np.tan(half_s)
    assert u == pytest.approx(expected_u)
    assert v == pytest.approx(expected_v)
    assert directions[:, 1] / directions[:, 0] == pytest.approx(u)
    assert directions[:, 2] / directions[:, 0] == pytest.approx(v)
    assert jacobian == pytest.approx((1.0 + u * u + v * v) ** -1.5)
    assert np.linalg.norm(directions, axis=1) == pytest.approx(np.ones(len(q)))


def test_tangent_plane_jacobian_rejects_nonfinite_or_mismatched_arrays():
    from roc_mcs.monochromator_optics.finite_beam import _solid_angle_jacobian

    with pytest.raises(ValueError, match="одинаковой формы"):
        _solid_angle_jacobian(np.array([0.0]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="конечными"):
        _solid_angle_jacobian(np.array([np.nan]), np.array([0.0]))


def test_central_directions_are_exact_bragg_and_specular_reference_for_both_lines():
    result = calculate_optics(MonochromatorOpticsConfig(phase_space_power=8, phase_space_replicates=2))
    trace = result.bragg_trace
    normal = np.asarray(trace.incident_direction_kalpha1) - np.asarray(trace.exit_direction_kalpha1)
    normal = normal / np.linalg.norm(normal)
    branches = (
        (trace.incident_direction_kalpha1, trace.exit_direction_kalpha1, trace.theta_kalpha1_deg),
        (trace.incident_direction_kalpha2, trace.exit_direction_kalpha2, trace.theta_kalpha2_deg),
    )
    for incoming, expected_exit, theta_deg in branches:
        incoming = np.asarray(incoming, dtype=float)
        expected_exit = np.asarray(expected_exit, dtype=float)
        deviation = math.asin(abs(float(np.dot(incoming, normal)))) - math.radians(theta_deg)
        assert deviation == pytest.approx(0.0, abs=1.0e-12)
        reflected = incoming - 2.0 * float(np.dot(incoming, normal)) * normal
        reflected /= np.linalg.norm(reflected)
        assert reflected == pytest.approx(expected_exit, abs=1.0e-12)


def test_installed_line_focus_is_projected_from_existing_tube_profile():
    result = calculate_optics(MonochromatorOpticsConfig(
        takeoff_angle_deg=3.0, finite_beam_enabled=False,
    ))
    assert result.focal_spot_short_mm == pytest.approx(0.4 * math.sin(math.radians(3.0)))
    assert result.focal_spot_long_mm == pytest.approx(12.0)


def test_source_angular_law_and_self_absorption_are_included_in_finite_beam_weights():
    baseline = calculate_optics(MonochromatorOpticsConfig(
        phase_space_power=8, phase_space_replicates=2,
    )).finite_beam
    cosine = calculate_optics(MonochromatorOpticsConfig(
        source_angular_law="cosine_power", source_angular_power=4.0,
        source_self_absorption_tau=0.25,
        phase_space_power=8, phase_space_replicates=2,
    )).finite_beam
    for a, b in zip(baseline.bundles, cosine.bundles):
        assert np.all(np.isfinite(b.weights))
        assert np.all(b.weights >= 0.0)
        assert np.sum(b.weights) == pytest.approx(1.0)
        assert np.sum(a.weights) == pytest.approx(1.0)
        assert not np.allclose(a.weights, b.weights)
