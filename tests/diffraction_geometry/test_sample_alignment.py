from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from roc_mcs.diffraction_geometry import sample_alignment as alignment
from roc_mcs.diffraction_geometry import silicon_monochromator as mono_module
from roc_mcs.diffraction_geometry.beam_envelope import sample_beam_phase_space_rays
from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    state,
)


def _install_fake_trace(monkeypatch):
    """Provide a deterministic Si-ray contract without requiring xraylib."""

    def fake_trace(**kwargs):
        beam_point = np.asarray(kwargs["beam_point"], dtype=float)
        reflection = beam_point + np.asarray((-250.0, 0.0, 0.0))
        return SimpleNamespace(
            reflection_point_kalpha1=reflection.copy(),
            reflection_point_kalpha2=reflection.copy(),
            exit_direction_kalpha1=np.asarray((1.0, 0.0, 0.0)),
            exit_direction_kalpha2=np.asarray((1.0, 0.0, 0.0)),
            dispersion_direction=np.asarray((0.0, 0.0, 1.0)),
            asymmetry_factor_magnitude=1.0,
            asymmetry_factor_kalpha2_magnitude=1.0,
        )

    monkeypatch.setattr(alignment, "trace_silicon_bragg_monochromator", fake_trace)
    monkeypatch.setattr(mono_module, "trace_silicon_bragg_monochromator", fake_trace)
    return fake_trace


def test_central_ray_autocenter_selects_transverse_offset_and_maximal_chord():
    geometry = InstrumentGeometry(
        psi_deg=30.0,
        incident_beam_height_above_omega_surface_mm=137.6173141,
        carrier_transverse_offset_mm=0.0,
    )
    result = alignment.auto_center_transverse_offset(geometry)

    assert result.success
    assert result.mode == "central_ray"
    assert result.offset_mm == pytest.approx(-float(state(geometry).sample_center[1]), abs=0.03)
    assert result.mean_chord_mm == pytest.approx(geometry.specimen_x_mm, abs=1e-8)
    assert result.chord_fraction == pytest.approx(1.0, abs=1e-8)
    # A proposal is pure: the input object is never mutated by the optimizer.
    assert geometry.carrier_transverse_offset_mm == pytest.approx(0.0)
    assert "Конечная ширина" in result.details


def test_central_ray_grazing_the_sample_base_is_not_counted_as_illumination():
    # With the nominal height the +X line lies exactly in the lower sample/table
    # contact plane. A zero-volume tangency must not be reported as an 8 mm chord.
    geometry = InstrumentGeometry(psi_deg=0.0, incident_beam_height_above_omega_surface_mm=124.0)
    result = alignment.auto_center_transverse_offset(geometry)

    assert not result.success
    assert result.offset_mm is None
    assert result.mean_chord_mm == pytest.approx(0.0)
    assert geometry.carrier_transverse_offset_mm == pytest.approx(0.0)
    assert "не изменено" in result.details


def test_transverse_motion_cannot_repair_a_vertical_miss_after_psi_rotation():
    geometry = InstrumentGeometry(
        psi_deg=30.0,
        incident_beam_height_above_omega_surface_mm=124.0,
        carrier_transverse_offset_mm=7.25,
    )
    before = state(geometry).sample_center.copy()
    result = alignment.auto_center_transverse_offset(geometry)

    assert not result.success
    assert result.offset_mm is None
    assert result.beam_fraction == pytest.approx(0.0)
    assert geometry.carrier_transverse_offset_mm == pytest.approx(7.25)
    assert np.allclose(state(geometry).sample_center, before, atol=1e-12)
    assert "Текущее значение" in result.details


def test_axis_parallel_to_beam_reports_already_centered_without_fabricating_a_move():
    geometry = InstrumentGeometry(
        psi_bearing_deg=90.0,
        incident_beam_height_above_omega_surface_mm=134.0,
        carrier_transverse_offset_mm=25.0,
    )
    result = alignment.auto_center_transverse_offset(geometry)

    assert result.success
    assert result.offset_mm == pytest.approx(25.0)
    assert result.search_interval_mm is None
    assert "уже проходит" in result.message.lower()


def test_axis_parallel_to_beam_fails_when_sample_is_not_intersected():
    geometry = InstrumentGeometry(
        psi_bearing_deg=90.0,
        incident_beam_height_above_omega_surface_mm=164.0,
        carrier_transverse_offset_mm=25.0,
    )
    result = alignment.auto_center_transverse_offset(geometry)

    assert not result.success
    assert result.offset_mm is None
    assert "параллельно" in result.details.lower()
    assert geometry.carrier_transverse_offset_mm == pytest.approx(25.0)


def test_search_interval_is_clipped_to_editor_limits_and_never_changes_input():
    geometry = InstrumentGeometry(psi_deg=30.0, specimen_y_mm=0.1, incident_beam_height_above_omega_surface_mm=137.6173141)
    result = alignment.auto_center_transverse_offset(
        geometry, offset_limits_mm=(-10.0, 10.0)
    )

    assert not result.success
    assert result.offset_mm is None
    assert result.search_interval_mm is not None
    assert result.search_interval_mm[0] >= -10.0 - 1.0e-9
    assert result.search_interval_mm[1] <= 10.0 + 1.0e-9
    assert "Текущее значение" in result.details
    assert geometry.carrier_transverse_offset_mm == pytest.approx(0.0)


def test_invalid_search_limits_and_steps_are_rejected():
    geometry = InstrumentGeometry()
    with pytest.raises(ValueError, match="offset_limits_mm"):
        alignment.auto_center_transverse_offset(geometry, offset_limits_mm=(1.0, 1.0))
    with pytest.raises(ValueError, match="Шаги поиска"):
        alignment.auto_center_transverse_offset(geometry, coarse_step_mm=0.0)


def test_finite_beam_fraction_is_exact_spatial_aperture_overlap(monkeypatch):
    fake_trace = _install_fake_trace(monkeypatch)
    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        beam_envelope_enabled=True,
        incident_beam_height_above_omega_surface_mm=134.0,
    )
    trace = fake_trace(beam_point=(0.0, 0.0, 10.0))
    result = alignment.auto_center_transverse_offset(geometry)

    expected_fraction = geometry.specimen_y_mm / geometry.beam_input_height_mm
    assert result.success
    assert result.mode == "finite_phase_space"
    assert result.offset_mm == pytest.approx(0.0, abs=0.02)
    assert result.beam_fraction == pytest.approx(expected_fraction, abs=1e-10)
    assert result.branch_fractions == pytest.approx((expected_fraction, expected_fraction), abs=1e-10)
    assert "Равные веса Kα₁/Kα₂" in result.details


def test_finite_beam_centering_accounts_for_tilt_and_can_reject_vertical_miss(monkeypatch):
    _install_fake_trace(monkeypatch)
    geometry = InstrumentGeometry(
        psi_deg=30.0,
        monochromator_enabled=True,
        beam_envelope_enabled=True,
        incident_beam_height_above_omega_surface_mm=137.6173141,
    )
    result = alignment.auto_center_transverse_offset(geometry)
    assert result.success
    # The required lateral correction is the negative of the current sample
    # centre's transverse coordinate in the new mechanical datum.
    assert result.offset_mm == pytest.approx(-13.5, abs=0.1)
    assert result.beam_fraction >= 0.20
    assert len(result.branch_fractions) == 2

    impossible = InstrumentGeometry(
        psi_deg=30.0,
        monochromator_enabled=True,
        beam_envelope_enabled=True,
        incident_beam_height_above_omega_surface_mm=110.0,
        carrier_transverse_offset_mm=4.0,
    )
    rejected = alignment.auto_center_transverse_offset(impossible)
    assert not rejected.success
    assert rejected.offset_mm is None
    assert rejected.beam_fraction == pytest.approx(0.0)
    assert impossible.carrier_transverse_offset_mm == pytest.approx(4.0)


def test_finite_mode_rejects_edge_only_fraction_below_quality_threshold(monkeypatch):
    _install_fake_trace(monkeypatch)
    geometry = InstrumentGeometry(
        specimen_y_mm=1.0,
        specimen_z_mm=1.0,
        monochromator_enabled=True,
        beam_envelope_enabled=True,
        incident_beam_height_above_omega_surface_mm=124.5,
    )
    result = alignment.auto_center_transverse_offset(geometry)

    assert not result.success
    assert result.offset_mm is None
    assert 0.0 < result.beam_fraction < 0.20
    assert "при пороге 20%" in result.details
    assert geometry.carrier_transverse_offset_mm == pytest.approx(0.0)


def test_beam_phase_space_sampler_uses_equal_probability_cells(monkeypatch):
    _install_fake_trace(monkeypatch)
    geometry = InstrumentGeometry(
        beam_meridional_half_divergence_mrad=0.8,
        beam_sagittal_half_divergence_mrad=0.4,
    )
    trace = SimpleNamespace(
        reflection_point_kalpha1=np.asarray((-250.0, 0.0, 10.0)),
        reflection_point_kalpha2=np.asarray((-250.0, 0.0, 10.0)),
        exit_direction_kalpha1=np.asarray((1.0, 0.0, 0.0)),
        exit_direction_kalpha2=np.asarray((1.0, 0.0, 0.0)),
        dispersion_direction=np.asarray((0.0, 0.0, 1.0)),
        asymmetry_factor_magnitude=1.0,
        asymmetry_factor_kalpha2_magnitude=1.0,
    )
    branches = sample_beam_phase_space_rays(
        geometry, trace, spatial_order=7, angular_order=3
    )

    for branch in branches:
        assert len(branch.origins) == 7 * 7 * 3 * 3
        assert len(branch.angular_directions) == 9
        assert branch.weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert branch.angular_weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.all(branch.weights > 0.0)
        assert np.all(np.isfinite(branch.origins))
        assert np.all(np.isfinite(branch.directions))


def test_zero_divergence_collapses_to_one_exact_angular_state():
    geometry = InstrumentGeometry()
    trace = SimpleNamespace(
        reflection_point_kalpha1=np.asarray((-250.0, 0.0, 10.0)),
        reflection_point_kalpha2=np.asarray((-250.0, 0.0, 10.0)),
        exit_direction_kalpha1=np.asarray((1.0, 0.0, 0.0)),
        exit_direction_kalpha2=np.asarray((1.0, 0.0, 0.0)),
        dispersion_direction=np.asarray((0.0, 0.0, 1.0)),
        asymmetry_factor_magnitude=1.0,
        asymmetry_factor_kalpha2_magnitude=1.0,
    )
    branches = sample_beam_phase_space_rays(
        geometry, trace, spatial_order=9, angular_order=5
    )
    for branch in branches:
        assert len(branch.origins) == 9 * 9
        assert branch.angular_directions.shape == (1, 3)
        assert np.allclose(branch.directions, branch.angular_directions[0], atol=1e-12)


def test_ideal_ray_starts_upstream_of_every_candidate_in_the_full_search_interval():
    # A large current carrier offset can partially cancel the nominal sample X
    # coordinate. The ray origin must nevertheless precede the furthest-upstream
    # candidate in the complete allowed interval, not just the current pose.
    geometry = InstrumentGeometry(
        ring_radius_mm=1000.0,
        psi_axis_height_mm=2000.0,
        psi_bearing_deg=-90.0,
        psi_deg=-90.0,
        carrier_transverse_offset_mm=500.0,
    )
    geometry.validate()
    current = state(geometry)
    rays = alignment._build_ray_set(geometry, None, (-500.0, 500.0))
    slide = current.transverse_stage_axis_direction
    base_center = current.sample_center - geometry.carrier_transverse_offset_mm * slide
    half_sizes = 0.5 * np.asarray((
        geometry.specimen_x_mm, geometry.specimen_y_mm, geometry.specimen_z_mm
    ))
    sample_extent_x = float(np.sum(half_sizes * np.abs(current.sample_rotation[0, :])))
    min_candidate_x = (
        base_center[0] - max(abs(-500.0 * slide[0]), abs(500.0 * slide[0]))
        - sample_extent_x
    )
    assert rays.origins[0, 0] < min_candidate_x


def test_central_ray_autocenter_rejects_a_range_without_any_candidate():
    geometry = InstrumentGeometry(
        psi_deg=30.0,
        incident_beam_height_above_omega_surface_mm=137.6173141,
        carrier_transverse_offset_mm=0.0,
    )
    result = alignment.auto_center_transverse_offset(
        geometry, offset_limits_mm=(-1.0, 1.0)
    )
    assert not result.success
    assert result.offset_mm is None
    assert result.search_interval_mm is None
    assert "не пересекается" in result.details
