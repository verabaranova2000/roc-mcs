"""The installation bearing beta_psi and motor angle psi are independent DOFs."""
from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    nominal_points,
    ring_paths,
    sample_vertices,
    state,
    table_vertices,
    transform_points,
)


def _wrapped_deg(value: float) -> float:
    return (value + 180.0) % 360.0 - 180.0


@pytest.mark.parametrize("beta", [-123.0, -31.0, 0.0, 28.0, 141.0])
def test_beta_is_installation_bearing_not_motor_sweep(beta):
    reference = InstrumentGeometry(psi_bearing_deg=0.0, psi_deg=0.0, omega_deg=0.0)
    changed = InstrumentGeometry(psi_bearing_deg=beta, psi_deg=0.0, omega_deg=0.0)
    ref_state = state(reference)
    changed_state = state(changed)

    # Beta turns the horizontal axis/baseline in the XY plan.
    expected_direction = np.array((math.cos(math.radians(beta)), math.sin(math.radians(beta)), 0.0))
    assert np.allclose(changed_state.psi_axis_direction, expected_direction, atol=1e-12)
    assert not np.allclose(changed_state.psi_axis_direction, ref_state.psi_axis_direction, atol=1e-8) or beta == 0.0

    # It does NOT actuate the psi rotation: at psi=0 the sample seat is unchanged
    # and the table remains level.
    assert np.allclose(changed_state.sample_seat, ref_state.sample_seat, atol=1e-10)
    assert np.allclose(changed_state.table_normal, (0.0, 0.0, 1.0), atol=1e-10)


def test_psi_motor_moves_sample_on_circle_but_keeps_psi_axis_fixed():
    beta, omega, psi = 37.0, -22.0, 34.0
    base = InstrumentGeometry(psi_bearing_deg=beta, omega_deg=omega, psi_deg=0.0)
    moved = InstrumentGeometry(psi_bearing_deg=beta, omega_deg=omega, psi_deg=psi)
    s0, s1 = state(base), state(moved)

    # The motor psi rotates the carrier about a fixed axis: the axis line's
    # direction and point are invariant under psi itself.
    assert np.allclose(s1.psi_axis_direction, s0.psi_axis_direction, atol=1e-12)
    assert np.allclose(s1.psi_axis_point, s0.psi_axis_point, atol=1e-10)

    # The sample seat moves and the table normal tilts; beta alone cannot do this.
    assert not np.allclose(s1.sample_seat, s0.sample_seat, atol=1e-8)
    assert not np.allclose(s1.table_normal, s0.table_normal, atol=1e-8)

    # Exact D3-radius circular-motion relation for the current model.
    b = math.radians(beta)
    w = math.radians(omega)
    p = math.radians(psi)
    u = np.array((math.cos(b), math.sin(b), 0.0))
    v = np.cross(np.array((0.0, 0.0, 1.0)), u)
    rz = np.array(((math.cos(w), -math.sin(w), 0.0),
                   (math.sin(w), math.cos(w), 0.0),
                   (0.0, 0.0, 1.0)))
    sample_seat_radius = (
        moved.support_platform_top_below_psi_axis_mm
        - moved.table_thickness_mm
        - moved.washer_lower_thickness_mm
        - moved.washer_upper_thickness_mm
    )
    expected_delta = sample_seat_radius * (
        rz @ (math.sin(p) * v + (1.0 - math.cos(p)) * np.array((0.0, 0.0, 1.0)))
    )
    assert np.allclose(s1.sample_seat - s0.sample_seat, expected_delta, atol=2e-9)

    # Perpendicular distance from the sample seat to the psi-axis line is D3.
    rel = s1.sample_seat - s1.psi_axis_point
    axis = s1.psi_axis_direction
    perpendicular = rel - float(rel @ axis) * axis
    assert np.linalg.norm(perpendicular) == pytest.approx(sample_seat_radius, abs=2e-9)


def test_equal_numeric_beta_and_psi_do_not_make_equal_geometries():
    beta_only = InstrumentGeometry(psi_bearing_deg=36.0, psi_deg=0.0)
    psi_only = InstrumentGeometry(psi_bearing_deg=0.0, psi_deg=36.0)
    a, b = state(beta_only), state(psi_only)

    # beta changes the horizontal bearing but leaves the table level;
    # psi keeps the axis at +X but moves/tilts the specimen support.
    assert not np.allclose(a.psi_axis_direction, b.psi_axis_direction, atol=1e-8)
    assert not np.allclose(a.sample_seat, b.sample_seat, atol=1e-8)
    assert not np.allclose(a.table_normal, b.table_normal, atol=1e-8)
    assert np.allclose(a.table_normal, (0.0, 0.0, 1.0), atol=1e-10)


def test_current_lab_axis_bearing_is_beta_plus_outer_omega_and_independent_of_psi():
    beta, omega = 41.0, -17.0
    bearings = []
    for psi in (-88.0, -25.0, 0.0, 47.0, 151.0):
        g = InstrumentGeometry(psi_bearing_deg=beta, omega_deg=omega, psi_deg=psi)
        axis = state(g).psi_axis_direction
        bearings.append(_wrapped_deg(math.degrees(math.atan2(axis[1], axis[0]))))
    expected = _wrapped_deg(beta + omega)
    assert bearings == pytest.approx([expected] * len(bearings), abs=1e-10)


def test_beta_and_omega_are_snapshot_degenerate_only_for_zero_omega_eccentricity():
    """Document a separate identifiability issue; beta is not equivalent to psi."""
    beta, psi = 29.0, 43.0
    a = InstrumentGeometry(psi_bearing_deg=beta, psi_deg=psi)
    b = InstrumentGeometry(omega_deg=beta, psi_deg=psi)
    def visible_geometry(g):
        q = nominal_points(g)
        references = np.vstack((
            q["sample_seat"], q["ring_center"], q["ring_attachment"],
            table_vertices(g), sample_vertices(g), *ring_paths(g),
        ))
        return transform_points(references, g)

    # Compare all rendered hardware points, not only one landmark.  With the
    # ideal concentric omega axis, install bearing beta and outer motor omega
    # produce the same static global pose (the calibrated zero keeps them distinct).
    assert np.allclose(visible_geometry(a), visible_geometry(b), atol=2e-8)
    # This degeneracy concerns beta versus omega, never beta versus psi.
    psi_only = InstrumentGeometry(psi_deg=psi)
    assert not np.allclose(visible_geometry(a), visible_geometry(psi_only), atol=1e-7)


def test_nonzero_omega_eccentricity_breaks_beta_omega_static_equivalence():
    beta, psi = 29.0, 43.0
    a = InstrumentGeometry(
        psi_bearing_deg=beta, psi_deg=psi,
        omega_eccentricity_x_mm=2.0, omega_eccentricity_y_mm=-1.4,
    )
    b = InstrumentGeometry(
        omega_deg=beta, psi_deg=psi,
        omega_eccentricity_x_mm=2.0, omega_eccentricity_y_mm=-1.4,
    )

    def visible_geometry(g):
        q = nominal_points(g)
        refs = np.vstack((q["sample_seat"], q["ring_center"], q["ring_attachment"],
                          table_vertices(g), sample_vertices(g), *ring_paths(g)))
        return transform_points(refs, g)

    assert not np.allclose(visible_geometry(a), visible_geometry(b), atol=1e-7)
