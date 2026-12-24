from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_diffraction import (
    calculate_instrument_reflection,
    calculate_reflection_motor_guidance,
)
from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping
from roc_mcs.diffraction_geometry.kinematics import build_cell_geometry
from roc_mcs.diffraction_geometry.reciprocal_space import (
    SCENE_EWALD_RELATIVE_TOLERANCE,
    build_reciprocal_space_snapshot,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _nominal_geometry():
    payload = json.loads(
        (PROJECT_ROOT / "config" / "instrument_kinematics_nominal.json").read_text(
            encoding="utf-8"
        )
    )
    # The optional Si monochromator is covered by its dedicated xraylib tests.
    # This layer tests the crystal/beam reciprocal-space geometry only.
    payload["monochromator_enabled"] = False
    geometry, _notices = geometry_from_mapping(payload)
    return geometry


def _find_node(snapshot, hkl):
    return next(node for node in snapshot.nodes if node.hkl == tuple(hkl))


def test_nominal_selected_reflection_is_the_configured_geometric_ewald_node():
    geometry = _nominal_geometry()
    snapshot = build_reciprocal_space_snapshot(geometry)
    selected = snapshot.selected_node

    assert selected is not None
    assert selected.hkl == (0, 0, -3)
    assert selected.is_configured_reflection
    assert selected.is_on_ewald_with_scene_tolerance
    assert abs(selected.ewald_relative_residual) <= SCENE_EWALD_RELATIVE_TOLERANCE
    assert selected.d_spacing_A == pytest.approx(5.4047 / 3.0, rel=1e-10)
    assert snapshot.wave_number_Ainv == pytest.approx(2.0 * np.pi / 0.7093187)
    assert snapshot.ewald_center_Ainv == pytest.approx((-snapshot.wave_number_Ainv, 0.0, 0.0))
    assert snapshot.ewald_radius_Ainv == pytest.approx(snapshot.wave_number_Ainv)


def test_ewald_sphere_is_fixed_in_lab_while_reciprocal_nodes_rotate_with_motors():
    geometry_a = _nominal_geometry()
    geometry_b = deepcopy(geometry_a)
    geometry_b.psi_deg += 7.0
    geometry_b.omega_deg -= 11.0

    a = build_reciprocal_space_snapshot(geometry_a)
    b = build_reciprocal_space_snapshot(geometry_b)

    assert a.incident_wavevector_lab_Ainv == pytest.approx(b.incident_wavevector_lab_Ainv)
    assert a.ewald_center_Ainv == pytest.approx(b.ewald_center_Ainv)
    assert a.ewald_radius_Ainv == pytest.approx(b.ewald_radius_Ainv)
    assert not np.allclose(a.crystal_to_lab, b.crystal_to_lab, atol=1e-9)
    assert _find_node(a, (0, 0, -3)).g_lab_Ainv != pytest.approx(
        _find_node(b, (0, 0, -3)).g_lab_Ainv, abs=1e-8
    )


def test_nodes_follow_reciprocal_metric_and_elastic_accessibility_bound():
    geometry = _nominal_geometry()
    snapshot = build_reciprocal_space_snapshot(geometry, index_limit=7)
    cell = build_cell_geometry(
        (geometry.diffraction_a_A, geometry.diffraction_b_A, geometry.diffraction_c_A),
        (
            geometry.diffraction_alpha_deg,
            geometry.diffraction_beta_deg,
            geometry.diffraction_gamma_deg,
        ),
    )
    k = snapshot.wave_number_Ainv

    assert snapshot.nodes
    for node in snapshot.nodes:
        g_expected = cell.reciprocal_vector(node.hkl)
        assert node.g_magnitude_Ainv == pytest.approx(np.linalg.norm(g_expected), rel=1e-10)
        assert node.d_spacing_A == pytest.approx(2.0 * np.pi / node.g_magnitude_Ainv)
        assert node.g_magnitude_Ainv <= 2.0 * k * (1.0 + 1e-12)

    # The requested index domain is a display crop; physically inaccessible
    # reciprocal shells are excluded independently by the elastic |G| ≤ 2k bound.
    assert len(snapshot.nodes) < (2 * 7 + 1) ** 3 - 1


def test_snapshot_validation_and_input_geometry_are_unchanged():
    geometry = _nominal_geometry()
    original_psi, original_omega = geometry.psi_deg, geometry.omega_deg
    original_wavelength = geometry.diffraction_wavelength_A

    with pytest.raises(ValueError):
        build_reciprocal_space_snapshot(geometry, index_limit=0)
    with pytest.raises(ValueError):
        build_reciprocal_space_snapshot(geometry, index_limit=13)

    build_reciprocal_space_snapshot(geometry)
    assert geometry.psi_deg == original_psi
    assert geometry.omega_deg == original_omega
    assert geometry.diffraction_wavelength_A == original_wavelength


def test_motor_hover_guidance_reuses_real_motor_solver_and_is_read_only():
    geometry = _nominal_geometry()
    original = deepcopy(vars(geometry))
    guidance = calculate_reflection_motor_guidance(geometry, (0, 0, -3))

    assert guidance.hkl == (0, 0, -3)
    assert guidance.orientation_reachable
    assert guidance.surface_path_compatible
    assert guidance.orientation_error_deg <= 1e-7
    assert guidance.target_psi_deg == pytest.approx(-17.9050149819, abs=1e-6)
    assert guidance.target_omega_deg == pytest.approx(-20.8782630445, abs=1e-6)
    assert guidance.delta_psi_deg == pytest.approx(guidance.target_psi_deg - geometry.psi_deg)
    assert guidance.delta_omega_deg == pytest.approx(guidance.target_omega_deg - geometry.omega_deg)

    # The hover path must reproduce the established full instrument solver's
    # target motors and surface-path decision, not a second kinematic solution.
    full = calculate_instrument_reflection(geometry)
    assert guidance.target_psi_deg == pytest.approx(full.target_psi_deg, abs=1e-10)
    assert guidance.target_omega_deg == pytest.approx(full.target_omega_deg, abs=1e-10)
    assert guidance.orientation_reachable is full.motor_solution.orientation_reachable
    assert guidance.surface_path_compatible is full.surface_path.compatible
    assert vars(geometry) == original
