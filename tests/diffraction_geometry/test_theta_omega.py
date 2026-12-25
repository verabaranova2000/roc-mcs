from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_diffraction import crystal_to_lab_matrix
from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping
from roc_mcs.diffraction_geometry.kinematics import build_cell_geometry
from roc_mcs.diffraction_geometry.theta_omega import (
    IncidentBeamComponent,
    calculate_theta_omega,
    pair_spectral_bragg_roots,
    theta_omega_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _geometry(*, monochromator: bool = False):
    payload = json.loads(
        (PROJECT_ROOT / "config" / "instrument_kinematics_nominal.json").read_text(encoding="utf-8")
    )
    payload["monochromator_enabled"] = monochromator
    geometry, _ = geometry_from_mapping(payload)
    return geometry


def _cell_normal(geometry, hkl):
    cell = build_cell_geometry(
        (geometry.diffraction_a_A, geometry.diffraction_b_A, geometry.diffraction_c_A),
        (geometry.diffraction_alpha_deg, geometry.diffraction_beta_deg, geometry.diffraction_gamma_deg),
    )
    return cell, cell.plane_normal(hkl)


def test_theta_omega_projection_matches_authoritative_full_instrument_transform():
    geometry = _geometry()
    hkl = (0, 0, -3)
    result = calculate_theta_omega(
        geometry, hkl=hkl, omega_start_deg=-30.0, omega_stop_deg=-10.0, sample_count=11,
    )
    cell, normal_crystal = _cell_normal(geometry, hkl)
    branch = result.branches[0]

    for index, omega in enumerate(result.omega_readout_deg):
        pose = replace(geometry, omega_deg=float(omega))
        normal_lab = crystal_to_lab_matrix(pose) @ normal_crystal
        normal_lab /= np.linalg.norm(normal_lab)
        expected_projection = float(np.dot((1.0, 0.0, 0.0), normal_lab))
        assert branch.signed_projection[index] == pytest.approx(expected_projection, abs=2e-12)
        expected_theta = np.degrees(np.arcsin(abs(expected_projection)))
        assert branch.theta_geom_deg[index] == pytest.approx(expected_theta, abs=2e-11)
    assert result.d_spacing_A == pytest.approx(cell.d_spacing_A(hkl))


def test_rodrigues_coefficients_reconstruct_projection_for_general_nonperpendicular_beam():
    geometry = _geometry()
    direction = (0.6, 0.0, 0.8)
    beam = IncidentBeamComponent("наклонный тестовый луч", 0.7093187, direction)
    result = calculate_theta_omega(
        geometry,
        hkl=(1, 0, 1),
        omega_start_deg=-40.0,
        omega_stop_deg=25.0,
        sample_count=37,
        beam_components=(beam,),
    )
    branch = result.branches[0]
    assert abs(branch.projection_offset_A) > 1e-4
    omega = np.deg2rad(result.omega_model_deg)
    reconstructed = (
        branch.projection_offset_A
        + branch.projection_cos_coefficient_B * np.cos(omega)
        + branch.projection_sin_coefficient_D * np.sin(omega)
    )
    assert np.allclose(reconstructed, branch.signed_projection, atol=2e-13)


def test_horizontal_beam_perpendicular_to_vertical_omega_axis_has_zero_offset_A():
    geometry = _geometry()
    result = calculate_theta_omega(
        geometry,
        omega_start_deg=-30.0,
        omega_stop_deg=0.0,
        sample_count=101,
    )
    branch = result.branches[0]
    assert branch.projection_offset_A == pytest.approx(0.0, abs=1e-14)
    assert branch.phase_gamma_model_deg is not None
    assert branch.harmonic_amplitude_C <= 1.0 + 1e-12


def test_bragg_roots_satisfy_exact_unsigned_condition_and_mark_signed_ewald_branch():
    geometry = _geometry()
    result = calculate_theta_omega(
        geometry,
        omega_start_deg=-180.0,
        omega_stop_deg=180.0,
        sample_count=721,
    )
    branch = result.branches[0]
    assert branch.theta_bragg_deg is not None
    target = np.sin(np.deg2rad(branch.theta_bragg_deg))
    assert len(branch.roots) >= 2
    for root in branch.roots:
        model_rad = np.deg2rad(root.omega_model_deg)
        projection = (
            branch.projection_offset_A
            + branch.projection_cos_coefficient_B * np.cos(model_rad)
            + branch.projection_sin_coefficient_D * np.sin(model_rad)
        )
        assert abs(projection) == pytest.approx(target, abs=2e-12)
        assert root.signed_ewald_for_positive_hkl is (root.projection_sign == -1)


def test_analytic_sensitivity_matches_central_finite_difference():
    geometry = _geometry()
    result = calculate_theta_omega(
        geometry,
        omega_start_deg=-27.0,
        omega_stop_deg=-15.0,
        sample_count=1201,
    )
    branch = result.branches[0]
    index = 617
    step = result.omega_readout_deg[1] - result.omega_readout_deg[0]
    finite_difference = (
        branch.theta_geom_deg[index + 1] - branch.theta_geom_deg[index - 1]
    ) / (2.0 * step)
    assert branch.dtheta_domega[index] == pytest.approx(finite_difference, rel=2e-6, abs=2e-8)
    assert branch.domega_dtheta[index] == pytest.approx(1.0 / branch.dtheta_domega[index])


def test_encoder_zero_and_sign_are_applied_explicitly_to_model_angles_and_roots():
    geometry = _geometry()
    zero = 12.5
    result = calculate_theta_omega(
        geometry,
        omega_start_deg=10.0,
        omega_stop_deg=15.0,
        sample_count=11,
        omega_zero_readout_deg=zero,
        encoder_sign=-1,
    )
    assert result.omega_model_deg == pytest.approx(-(result.omega_readout_deg - zero))
    branch = result.branches[0]
    for root in branch.roots:
        assert root.omega_model_deg == pytest.approx(-(root.omega_readout_deg - zero))


def test_two_monochromator_lines_keep_individual_wavelengths_and_incident_directions(monkeypatch):
    from roc_mcs.diffraction_geometry import silicon_monochromator

    def fake_trace(**kwargs):
        assert kwargs["hkl"] == "440"
        return SimpleNamespace(
            wavelength_kalpha1_angstrom=0.7093187,
            wavelength_kalpha2_angstrom=0.713609,
            exit_direction_kalpha1=np.array((1.0, 0.0, 0.0)),
            exit_direction_kalpha2=np.array((np.cos(0.01), np.sin(0.01), 0.0)),
            exit_endpoint_kalpha1=np.array((0.0, 0.0, 144.0)),
            exit_endpoint_kalpha2=np.array((0.0, 0.5, 144.0)),
        )

    monkeypatch.setattr(silicon_monochromator, "trace_silicon_bragg_monochromator", fake_trace)
    geometry = _geometry(monochromator=True)
    result = calculate_theta_omega(
        geometry,
        omega_start_deg=-30.0,
        omega_stop_deg=-10.0,
        sample_count=101,
    )
    assert result.used_monochromator_trace is True
    assert [branch.name for branch in result.branches] == ["Mo Kα₁", "Mo Kα₂"]
    assert result.branches[0].wavelength_A != result.branches[1].wavelength_A
    assert not np.allclose(result.branches[0].direction_lab, result.branches[1].direction_lab)
    assert result.branches[0].phase_gamma_model_deg != pytest.approx(
        result.branches[1].phase_gamma_model_deg, abs=1e-5,
    )
    assert result.branches[0].sample_intercept_lab_mm == pytest.approx((0.0, 0.0, 144.0))
    assert result.branches[1].sample_intercept_lab_mm == pytest.approx((0.0, 0.5, 144.0))
    root_pairs = pair_spectral_bragg_roots(result)
    assert root_pairs
    assert "Δω(" in theta_omega_summary(result)
    assert "d·C=" in theta_omega_summary(result)
    for pair in root_pairs:
        assert pair.first_branch_name == "Mo Kα₁"
        assert pair.second_branch_name == "Mo Kα₂"
        assert pair.delta_omega_second_minus_first_arcsec == pytest.approx(
            (pair.omega_second_readout_deg - pair.omega_first_readout_deg) * 3600.0
        )


def test_unreachable_first_order_bragg_condition_is_reported_without_fake_roots():
    geometry = _geometry()
    impossible = IncidentBeamComponent("слишком длинная λ", 5.0, (1.0, 0.0, 0.0))
    result = calculate_theta_omega(
        geometry,
        omega_start_deg=-30.0,
        omega_stop_deg=-10.0,
        sample_count=51,
        beam_components=(impossible,),
    )
    branch = result.branches[0]
    assert branch.theta_bragg_deg is None
    assert branch.bragg_reachable is False
    assert branch.roots == ()
    assert np.isnan(branch.detuning_arcsec).all()



def test_lambda_equal_two_d_has_limiting_ninety_degree_bragg_angle():
    geometry = _geometry()
    cell, _normal = _cell_normal(geometry, (0, 0, -3))
    limiting_component = IncidentBeamComponent(
        "предельный случай θB=90°",
        2.0 * cell.d_spacing_A((0, 0, -3)),
        (1.0, 0.0, 0.0),
    )
    result = calculate_theta_omega(
        geometry,
        hkl=(0, 0, -3),
        omega_start_deg=-30.0,
        omega_stop_deg=-10.0,
        beam_components=(limiting_component,),
    )
    branch = result.branches[0]
    assert branch.bragg_reachable is True
    assert branch.theta_bragg_deg == pytest.approx(90.0)


def test_invalid_ranges_hkl_sign_and_sample_count_are_rejected():
    geometry = _geometry()
    with pytest.raises(ValueError):
        calculate_theta_omega(geometry, hkl=(0, 0, 0), omega_start_deg=-1, omega_stop_deg=1)
    with pytest.raises(ValueError):
        calculate_theta_omega(geometry, omega_start_deg=1, omega_stop_deg=1)
    with pytest.raises(ValueError):
        calculate_theta_omega(geometry, omega_start_deg=-1, omega_stop_deg=1, encoder_sign=0)
    with pytest.raises(ValueError):
        calculate_theta_omega(geometry, omega_start_deg=-1, omega_stop_deg=1, sample_count=2)


def test_calculated_arrays_are_immutable_snapshots():
    geometry = _geometry()
    result = calculate_theta_omega(geometry, omega_start_deg=-25, omega_stop_deg=-15)
    with pytest.raises(ValueError):
        result.omega_readout_deg[0] = 123.0
    with pytest.raises(ValueError):
        result.branches[0].theta_geom_deg[0] = 123.0
