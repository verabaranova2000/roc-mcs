from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from roc_mcs.mechanics.self_aligning_platen import (
    PlatenParameters,
    solve_self_aligning_platen,
)


def test_zero_tilt_has_uniform_pressure_and_balanced_force_and_moment():
    p = PlatenParameters(
        load_N=300.0,
        crystal_x_mm=10.0,
        crystal_y_mm=10.0,
        initial_tilt_x_deg=0.0,
        initial_tilt_y_deg=0.0,
        bearing_friction_coefficient=0.0,
    )
    result = solve_self_aligning_platen(p)

    assert result.converged
    assert result.status == "STATIC_EQUILIBRIUM"
    assert result.mean_pressure_MPa == pytest.approx(3.0, rel=1e-12)
    assert result.max_pressure_MPa == pytest.approx(3.0, rel=2e-9)
    assert result.active_contact_fraction == pytest.approx(1.0, abs=1e-12)
    assert result.force_balance_error_N < 1e-9
    assert result.moment_residual_Nmm < 1e-5
    assert np.all(result.pressure_MPa >= 0.0)


def test_ideal_spherical_joint_aligns_small_initial_misalignment():
    p = PlatenParameters(
        initial_tilt_x_deg=1.0,
        initial_tilt_y_deg=-0.5,
        bearing_friction_coefficient=0.0,
    )
    result = solve_self_aligning_platen(p)

    assert result.converged
    assert abs(result.final_tilt_x_deg) < 1e-7
    assert abs(result.final_tilt_y_deg) < 1e-7
    assert result.moment_residual_Nmm < 1e-5


def test_off_centre_spherical_pivot_moves_pressure_centre_towards_pivot():
    p = PlatenParameters(
        initial_tilt_x_deg=0.0,
        initial_tilt_y_deg=0.0,
        pivot_offset_x_mm=0.3,
        pivot_offset_y_mm=-0.2,
        bearing_friction_coefficient=0.0,
    )
    result = solve_self_aligning_platen(p)

    assert result.converged
    assert result.centre_of_pressure_x_mm == pytest.approx(0.3, abs=2e-5)
    assert result.centre_of_pressure_y_mm == pytest.approx(-0.2, abs=2e-5)
    assert result.moment_residual_Nmm < 1e-5


def test_bearing_friction_holds_at_coulomb_boundary():
    p = PlatenParameters(
        initial_tilt_x_deg=0.8,
        initial_tilt_y_deg=-0.4,
        bearing_friction_coefficient=0.01,
    )
    result = solve_self_aligning_platen(p)

    assert result.converged
    assert result.bearing_friction_used_Nmm <= result.bearing_friction_limit_Nmm + 1e-5
    assert result.bearing_friction_used_Nmm == pytest.approx(
        result.bearing_friction_limit_Nmm, rel=2e-6,
    )


def test_sufficient_bearing_friction_can_hold_initial_orientation():
    p = PlatenParameters(
        initial_tilt_x_deg=0.8,
        initial_tilt_y_deg=-0.4,
        bearing_friction_coefficient=1.0,
    )
    result = solve_self_aligning_platen(p)

    assert result.converged
    assert result.bearing_stuck
    assert result.final_tilt_x_deg == pytest.approx(0.8)
    assert result.final_tilt_y_deg == pytest.approx(-0.4)
    assert "PARTIAL_CONTACT" in result.status


def test_specimen_coulomb_violation_is_not_reported_as_static_equilibrium():
    p = PlatenParameters(
        load_tilt_x_deg=10.0,
        specimen_friction_coefficient=0.1,
    )
    result = solve_self_aligning_platen(p)

    assert result.specimen_slip
    assert not result.converged
    assert "SLIP_AT_SPECIMEN" in result.status
    assert np.all(result.pressure_MPa >= 0.0)


def test_angle_stop_prevents_false_equilibrium():
    p = PlatenParameters(
        initial_tilt_x_deg=0.1,
        initial_tilt_y_deg=0.0,
        pivot_offset_x_mm=10.0,
        bearing_angle_limit_deg=0.5,
        bearing_friction_coefficient=0.0,
    )
    result = solve_self_aligning_platen(p)

    assert result.angular_stop_active
    assert not result.converged
    assert "BEARING_ANGLE_LIMIT_ACTIVE" in result.status


def test_initial_orientation_beyond_configured_bearing_stop_is_rejected():
    p = PlatenParameters(
        initial_tilt_x_deg=1.0,
        initial_tilt_y_deg=0.0,
        bearing_angle_limit_deg=0.5,
    )
    with pytest.raises(ValueError, match="exceeds the configured GAC 30S angle limit"):
        p.validate()


def test_partial_contact_can_be_a_valid_reduced_order_static_equilibrium():
    p = PlatenParameters(
        initial_tilt_x_deg=0.1,
        initial_tilt_y_deg=0.0,
        pivot_offset_x_mm=2.0,
        bearing_angle_limit_deg=0.5,
        bearing_friction_coefficient=0.0,
    )
    result = solve_self_aligning_platen(p)

    assert result.converged
    assert "PARTIAL_CONTACT" in result.status
    assert 0.0 < result.active_contact_fraction < 1.0
    assert np.all(result.pressure_MPa >= 0.0)


def test_pressure_scales_linearly_with_load_in_full_contact():
    p1 = PlatenParameters(
        load_N=200.0,
        initial_tilt_x_deg=0.0,
        initial_tilt_y_deg=0.0,
    )
    p2 = replace(p1, load_N=500.0)
    r1 = solve_self_aligning_platen(p1)
    r2 = solve_self_aligning_platen(p2)

    assert r1.converged and r2.converged
    assert r2.mean_pressure_MPa / r1.mean_pressure_MPa == pytest.approx(2.5)
    assert r2.max_pressure_MPa / r1.max_pressure_MPa == pytest.approx(2.5, rel=2e-9)


def test_invalid_nonpositive_or_inconsistent_geometry_is_rejected():
    with pytest.raises(ValueError):
        PlatenParameters(load_N=0.0).validate()
    with pytest.raises(ValueError):
        PlatenParameters(upper_washer_inner_diameter_mm=60.0).validate()


def test_nonfinite_washer_dimensions_and_fractional_quadrature_order_are_rejected():
    with pytest.raises(ValueError, match="upper washer inner diameter"):
        PlatenParameters(upper_washer_inner_diameter_mm=float("nan")).validate()
    with pytest.raises(ValueError, match="quadrature_order must be an integer"):
        PlatenParameters(quadrature_order=16.5).validate()


def test_finite_large_pivot_offset_is_not_misclassified_as_an_angle():
    # Position offsets are lengths; validation must not apply the 80-degree
    # guard used for angular coordinates to a length-valued parameter.
    p = PlatenParameters(pivot_offset_x_mm=125.0, initial_tilt_x_deg=0.0, initial_tilt_y_deg=0.0)
    p.validate()


def test_default_parameters_use_explicit_solid_upper_contact_assumption():
    from roc_mcs.mechanics.self_aligning_platen import default_parameters
    p = default_parameters()
    assert p.bearing_bore_mm == pytest.approx(30.0)
    assert p.bearing_outer_diameter_mm == pytest.approx(55.0)
    assert p.upper_washer_inner_diameter_mm == pytest.approx(0.0)
    p.validate()


def test_solver_refuses_annular_upper_support_instead_of_faking_full_area_pressure():
    from roc_mcs.mechanics.self_aligning_platen import PlatenParameters, solve_self_aligning_platen
    p = PlatenParameters(upper_washer_inner_diameter_mm=30.0)
    with pytest.raises(ValueError, match="requires a solid upper contact face"):
        solve_self_aligning_platen(p)


def test_default_contact_solution_is_finite_and_force_balanced():
    from roc_mcs.mechanics.self_aligning_platen import default_parameters, solve_self_aligning_platen
    result = solve_self_aligning_platen(default_parameters())
    assert result.converged
    assert result.mean_pressure_MPa == pytest.approx(3.0, rel=1e-8)
    assert result.max_pressure_MPa == pytest.approx(3.0, rel=1e-8)
    assert np.isfinite(result.pressure_MPa).all()
    assert result.force_balance_error_N < 1e-7
