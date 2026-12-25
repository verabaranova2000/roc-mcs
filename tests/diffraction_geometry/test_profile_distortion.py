from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping
from roc_mcs.diffraction_geometry.theta_omega import (
    IncidentBeamComponent,
    calculate_theta_omega,
)
from roc_mcs.diffraction_geometry.profile_distortion import (
    calculate_profile_distortion,
    pseudo_voigt_profile,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _analysis(*, zero=0.0, sign=1):
    payload = json.loads(
        (PROJECT_ROOT / "config/instrument_kinematics_nominal.json").read_text(encoding="utf-8")
    )
    # Geometry model is validated without xraylib in this test fixture.  The
    # monochromator outputs are injected from the accompanying calculation
    # CSV, so these tests target profile mapping rather than Si ray tracing.
    payload["monochromator_enabled"] = False
    geometry, _ = geometry_from_mapping(payload)
    beams = (
        IncidentBeamComponent(
            "Mo Kα₁", 0.7093187, (1.0, 0.0, 0.0), (0.0, 0.0, 144.0),
        ),
        IncidentBeamComponent(
            "Mo Kα₂", 0.713609,
            (0.9999971066117009, 0.002405570249739809, -1.472986953233978e-19),
            (0.0, 7.355683254612387, 144.0),
        ),
    )
    return calculate_theta_omega(
        geometry,
        hkl=(0, 0, -3),
        omega_start_deg=-25.88,
        omega_stop_deg=-15.88,
        sample_count=1001,
        omega_zero_readout_deg=zero,
        encoder_sign=sign,
        beam_components=beams,
    )


@pytest.mark.parametrize("eta", [0.0, 0.25, 0.5, 1.0])
def test_pseudo_voigt_has_requested_fwhm_for_every_mixture(eta):
    fwhm = 180.0
    values = pseudo_voigt_profile(
        np.array([-fwhm / 2, 0.0, fwhm / 2]),
        fwhm_arcsec=fwhm,
        lorentz_fraction=eta,
    )
    assert values[0] == pytest.approx(0.5)
    assert values[1] == pytest.approx(1.0)
    assert values[2] == pytest.approx(0.5)


def test_nominal_configuration_is_near_unit_theta_omega_scale():
    result = calculate_profile_distortion(_analysis(), fwhm_true_arcsec=120.0)
    assert result.dtheta_domega_at_peak == pytest.approx(-1.0, abs=2e-5)
    assert result.width_ratio_naive_to_true == pytest.approx(1.0, abs=3e-5)
    assert result.fwhm_corrected_arcsec == pytest.approx(120.0, abs=0.02)
    assert abs(result.asymmetry_percent) < 1e-3


def test_normal_tilt_moves_current_setup_toward_and_then_away_from_ideal_scale():
    analysis = _analysis()
    baseline = calculate_profile_distortion(analysis, fwhm_true_arcsec=120.0)
    # The configured normal has epsilon_n ≈ -0.2515°.  Adding the opposite
    # perturbation brings it almost exactly into the plane perpendicular to ω.
    corrected = calculate_profile_distortion(
        analysis, fwhm_true_arcsec=120.0,
        normal_out_of_plane_delta_deg=-baseline.epsilon_normal_deg,
    )
    degraded = calculate_profile_distortion(
        analysis, fwhm_true_arcsec=120.0,
        normal_out_of_plane_delta_deg=5.0,
    )
    assert abs(corrected.width_ratio_naive_to_true - 1.0) < abs(
        baseline.width_ratio_naive_to_true - 1.0
    )
    assert degraded.width_ratio_naive_to_true > 1.001
    assert degraded.fwhm_naive_arcsec > baseline.fwhm_naive_arcsec


def test_beam_and_axis_tilts_are_applied_as_independent_geometric_perturbations():
    analysis = _analysis()
    baseline = calculate_profile_distortion(analysis)
    beam_tilted = calculate_profile_distortion(
        analysis, beam_out_of_plane_delta_deg=4.0,
    )
    axis_tilted = calculate_profile_distortion(
        analysis, omega_axis_tilt_x_deg=3.0, omega_axis_tilt_y_deg=-2.0,
    )
    assert beam_tilted.epsilon_beam_deg == pytest.approx(4.0, abs=1e-8)
    assert axis_tilted.epsilon_axis_x_deg == pytest.approx(3.0)
    assert axis_tilted.epsilon_axis_y_deg == pytest.approx(-2.0)
    assert (
        abs(beam_tilted.projection_offset_A - baseline.projection_offset_A) > 1e-5
        or abs(beam_tilted.width_ratio_naive_to_true - baseline.width_ratio_naive_to_true) > 1e-5
    )
    assert (
        abs(axis_tilted.projection_offset_A - baseline.projection_offset_A) > 1e-5
        or abs(axis_tilted.width_ratio_naive_to_true - baseline.width_ratio_naive_to_true) > 1e-5
    )


def test_encoder_zero_shifts_peak_motor_coordinate_but_not_profile_width():
    base = calculate_profile_distortion(_analysis(zero=0.0), fwhm_true_arcsec=120.0)
    shifted = calculate_profile_distortion(_analysis(zero=0.25), fwhm_true_arcsec=120.0)
    assert shifted.omega_bragg_readout_deg - base.omega_bragg_readout_deg == pytest.approx(0.25, abs=1e-9)
    assert shifted.width_ratio_naive_to_true == pytest.approx(
        base.width_ratio_naive_to_true, abs=1e-10,
    )


def test_encoder_sign_reverses_motor_coordinate_without_changing_physical_width():
    positive = calculate_profile_distortion(_analysis(sign=1), fwhm_true_arcsec=120.0)
    negative = calculate_profile_distortion(_analysis(sign=-1), fwhm_true_arcsec=120.0)
    assert negative.dtheta_domega_at_peak == pytest.approx(
        -positive.dtheta_domega_at_peak, abs=1e-10,
    )
    assert negative.width_ratio_naive_to_true == pytest.approx(
        positive.width_ratio_naive_to_true, abs=1e-9,
    )


def test_profile_result_arrays_are_read_only():
    result = calculate_profile_distortion(_analysis())
    with pytest.raises(ValueError):
        result.intensity[0] = 0.0


def test_invalid_profile_inputs_are_rejected():
    with pytest.raises(ValueError):
        calculate_profile_distortion(_analysis(), fwhm_true_arcsec=0.0)
    with pytest.raises(ValueError):
        calculate_profile_distortion(_analysis(), lorentz_fraction=1.5)
    with pytest.raises(ValueError):
        calculate_profile_distortion(_analysis(), branch_index=9)


def test_exact_geometric_symmetry_gives_unit_scale_and_zero_curvature():
    analysis = _analysis()
    baseline = calculate_profile_distortion(analysis, fwhm_true_arcsec=120.0)
    result = calculate_profile_distortion(
        analysis,
        fwhm_true_arcsec=120.0,
        normal_out_of_plane_delta_deg=-baseline.epsilon_normal_deg,
    )
    assert result.epsilon_normal_deg == pytest.approx(0.0, abs=1e-10)
    assert result.epsilon_beam_deg == pytest.approx(0.0, abs=1e-10)
    assert result.projection_offset_A == pytest.approx(0.0, abs=1e-12)
    assert result.harmonic_amplitude_C == pytest.approx(1.0, abs=1e-12)
    assert abs(result.dtheta_domega_at_peak) == pytest.approx(1.0, abs=1e-12)
    assert result.d2theta_domega2_at_peak_per_deg == pytest.approx(0.0, abs=1e-12)
    assert result.width_ratio_naive_to_true == pytest.approx(1.0, abs=1e-9)


def test_encoder_scale_error_is_separate_from_geometry_and_changes_width():
    analysis = _analysis()
    baseline = calculate_profile_distortion(analysis, fwhm_true_arcsec=120.0)
    perturbed = calculate_profile_distortion(
        analysis, fwhm_true_arcsec=120.0, encoder_scale_error_ppm=100.0,
    )
    assert perturbed.epsilon_normal_deg == pytest.approx(baseline.epsilon_normal_deg)
    assert perturbed.epsilon_beam_deg == pytest.approx(baseline.epsilon_beam_deg)
    assert perturbed.encoder_scale_factor == pytest.approx(1.0001)
    assert abs(perturbed.dtheta_domega_at_peak) > abs(baseline.dtheta_domega_at_peak)
    assert perturbed.width_ratio_naive_to_true < baseline.width_ratio_naive_to_true


def test_second_derivative_is_finite_and_nonzero_for_asymmetric_scenario():
    result = calculate_profile_distortion(
        _analysis(), fwhm_true_arcsec=120.0, normal_out_of_plane_delta_deg=5.0,
    )
    assert np.isfinite(result.d2theta_domega2_at_peak_per_deg)
    assert abs(result.d2theta_domega2_at_peak_per_deg) > 1e-7
