from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping
from roc_mcs.diffraction_geometry.theta_omega import (
    IncidentBeamComponent,
    calculate_theta_omega,
    pair_spectral_bragg_roots,
)
from roc_mcs.diffraction_geometry.spectral_separation import (
    SEPARATION_PARAMETERS,
    calculate_spectral_separation_pairs,
    calculate_spectral_separation_sweep,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _analysis(*, zero: float = 0.0, sign: int = 1, scan=(-25.88, -15.88)):
    payload = json.loads(
        (PROJECT_ROOT / "config/instrument_kinematics_nominal.json").read_text(encoding="utf-8")
    )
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
        omega_start_deg=scan[0],
        omega_stop_deg=scan[1],
        sample_count=1001,
        omega_zero_readout_deg=zero,
        encoder_sign=sign,
        beam_components=beams,
    )


def _measured_pair(analysis):
    pair = next(pair for pair in calculate_spectral_separation_pairs(analysis) if pair.projection_sign == -1)
    assert pair.first_root_in_scan and pair.second_root_in_scan
    return pair


def test_nominal_two_line_roots_match_existing_theta_omega_pairing_exactly():
    analysis = _analysis()
    expected = next(pair for pair in pair_spectral_bragg_roots(analysis) if pair.projection_sign == -1)
    actual = _measured_pair(analysis)
    assert actual.omega_first_readout_deg == pytest.approx(expected.omega_first_readout_deg, abs=2e-11)
    assert actual.omega_second_readout_deg == pytest.approx(expected.omega_second_readout_deg, abs=2e-11)
    assert actual.delta_omega_signed_arcsec == pytest.approx(
        expected.delta_omega_second_minus_first_arcsec, abs=1e-8,
    )


def test_encoder_zero_error_moves_both_roots_equally_and_cancels_from_separation():
    analysis = _analysis()
    nominal = _measured_pair(analysis)
    shifted = _measured_pair_with(analysis, encoder_zero_error_arcsec=173.25)
    assert shifted.omega_first_readout_deg - nominal.omega_first_readout_deg == pytest.approx(173.25 / 3600.0)
    assert shifted.omega_second_readout_deg - nominal.omega_second_readout_deg == pytest.approx(173.25 / 3600.0)
    assert shifted.separation_arcsec == pytest.approx(nominal.separation_arcsec, abs=2e-10)


def _measured_pair_with(analysis, **kwargs):
    pair = next(
        pair for pair in calculate_spectral_separation_pairs(analysis, **kwargs)
        if pair.projection_sign == -1
    )
    return pair


def test_encoder_scale_error_scales_doublet_spacing_by_exact_inverse_factor():
    analysis = _analysis()
    nominal = _measured_pair(analysis)
    ppm = 250.0
    perturbed = _measured_pair_with(analysis, encoder_scale_error_ppm=ppm)
    expected = nominal.separation_arcsec / (1.0 + ppm * 1.0e-6)
    assert perturbed.separation_arcsec == pytest.approx(expected, rel=2e-12)


def test_geometry_errors_change_doublet_separation_by_recomputing_both_roots():
    analysis = _analysis()
    nominal = _measured_pair(analysis)
    cases = (
        {"normal_tilt_deg": 2.0},
        {"beam_tilt_deg": 2.0},
        {"axis_tilt_x_deg": 2.0},
        {"axis_tilt_y_deg": 2.0},
        {"monochromator_roll_delta_deg": 2.0},
    )
    for kwargs in cases:
        changed = _measured_pair_with(analysis, **kwargs)
        assert abs(changed.separation_arcsec - nominal.separation_arcsec) > 1e-7


def test_sweep_reports_one_factor_sensitivity_and_current_scan_family_only():
    analysis = _analysis()
    result = calculate_spectral_separation_sweep(
        analysis, parameter_key="normal_tilt", minimum=-1.0, maximum=1.0,
        sample_count=41,
    )
    assert result.hkl == (0, 0, -3)
    assert len(result.series) == 1
    series = result.series[0]
    assert series.projection_sign == -1
    assert series.nominal_separation_arcsec == pytest.approx(_measured_pair(analysis).separation_arcsec)
    assert np.all(series.first_root_in_scan & series.second_root_in_scan)
    assert series.sensitivity_at_zero_arcsec_per_unit == pytest.approx(
        (series.separation_arcsec[21] - series.separation_arcsec[19]) / 0.1,
        rel=2e-3,
    )
    with pytest.raises(ValueError):
        result.parameter_values[0] = 999.0


def test_zero_offset_sweep_is_flat_and_scale_sweep_matches_inverse_scale_law():
    analysis = _analysis()
    zero = calculate_spectral_separation_sweep(
        analysis, parameter_key="encoder_zero", minimum=-250.0,
        maximum=250.0, sample_count=51,
    ).series[0]
    assert np.ptp(zero.separation_arcsec) < 1e-9
    assert zero.sensitivity_at_zero_arcsec_per_unit == pytest.approx(0.0, abs=1e-8)

    scale_result = calculate_spectral_separation_sweep(
        analysis, parameter_key="encoder_scale", minimum=-1000.0,
        maximum=1000.0, sample_count=41,
    )
    scale = scale_result.series[0]
    nominal = scale.nominal_separation_arcsec
    expected = nominal / (1.0 + scale_result.parameter_values * 1.0e-6)
    assert scale.separation_arcsec == pytest.approx(expected, abs=2e-9)


def test_invalid_sweeps_and_scans_without_a_complete_pair_are_rejected():
    analysis = _analysis()
    with pytest.raises(ValueError):
        calculate_spectral_separation_sweep(
            analysis, parameter_key="normal_tilt", minimum=-20.0, maximum=20.0,
        )
    with pytest.raises(ValueError):
        calculate_spectral_separation_sweep(
            analysis, parameter_key="normal_tilt", sample_count=10,
        )
    with pytest.raises(ValueError, match="нет пары корней"):
        calculate_spectral_separation_sweep(
            _analysis(scan=(30.0, 35.0)), parameter_key="normal_tilt",
        )


def test_all_declared_error_parameters_have_unique_keys_and_physical_units():
    keys = [item.key for item in SEPARATION_PARAMETERS]
    assert len(keys) == len(set(keys))
    assert {item.unit for item in SEPARATION_PARAMETERS} == {"°", "ppm", "″"}


def test_encoder_sign_reverses_signed_spacing_but_not_absolute_spacing():
    positive = _measured_pair(_analysis(sign=1))
    # Reversing the encoder sign mirrors the readout coordinates around zero;
    # the mirrored roots can therefore lie outside the original scan interval.
    # Compare the mathematical pair itself, not the in-scan convenience helper.
    negative = _measured_pair_with(_analysis(sign=-1))
    assert negative.delta_omega_signed_arcsec == pytest.approx(
        -positive.delta_omega_signed_arcsec, abs=1e-8,
    )
    assert negative.separation_arcsec == pytest.approx(
        positive.separation_arcsec, abs=1e-8,
    )


def test_nominal_spacing_agrees_with_ideal_two_crystal_first_order_reference():
    import math

    from roc_mcs.diffraction_geometry.silicon_monochromator import (
        SI_LATTICE_PARAMETER_ANGSTROM,
    )

    analysis = _analysis()
    pair = _measured_pair(analysis)
    wavelength_1 = analysis.branches[0].wavelength_A
    wavelength_2 = analysis.branches[1].wavelength_A
    wavelength_mean = 0.5 * (wavelength_1 + wavelength_2)
    d_mono_440 = SI_LATTICE_PARAMETER_ANGSTROM / math.sqrt(4**2 + 4**2)
    theta_mono = math.asin(wavelength_mean / (2.0 * d_mono_440))
    theta_sample = math.asin(wavelength_mean / (2.0 * analysis.d_spacing_A))
    reference_rad = (
        (wavelength_2 - wavelength_1) / wavelength_mean
        * (math.tan(theta_mono) - math.tan(theta_sample))
    )
    reference_arcsec = math.degrees(reference_rad) * 3600.0
    # The book expression is a first-order ideal (+,-) two-crystal limit;
    # the implementation solves the two actual central-ray roots exactly.
    assert pair.separation_arcsec == pytest.approx(reference_arcsec, abs=0.01)
