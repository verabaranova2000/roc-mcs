"""Numerical tests for exact ray/slab intersections and depth quadrature."""
from __future__ import annotations

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.sample_volume import (
    gauss_legendre_path_quadrature,
    intersect_rays_with_sample_slab,
)


def test_normal_incidence_intersects_exact_front_and_back_faces():
    origins = np.array([[0.0, 0.0, 2.0]])
    directions = np.array([[0.0, 0.0, -1.0]])
    entry, exit_, hit = intersect_rays_with_sample_slab(
        origins, directions, np.eye(3), width_mm=4.0, height_mm=6.0, thickness_mm=3.0
    )
    assert hit.tolist() == [True]
    assert entry.tolist() == pytest.approx([2.0])
    assert exit_.tolist() == pytest.approx([5.0])


def test_ray_can_enter_through_side_face_and_parallel_miss_is_rejected():
    origins = np.array([[2.0, 0.0, -1.0], [2.0, 2.5, -1.0]])
    directions = np.array([[-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    entry, exit_, hit = intersect_rays_with_sample_slab(
        origins, directions, np.eye(3), width_mm=2.0, height_mm=4.0, thickness_mm=2.0
    )
    assert hit.tolist() == [True, False]
    assert entry[0] == pytest.approx(1.0)
    assert exit_[0] == pytest.approx(3.0)
    assert np.isnan(entry[1]) and np.isnan(exit_[1])


def test_ray_starting_inside_slab_has_zero_entry_distance():
    origins = np.array([[0.0, 0.0, -1.0]])
    directions = np.array([[0.0, 0.0, -1.0]])
    entry, exit_, hit = intersect_rays_with_sample_slab(
        origins, directions, np.eye(3), width_mm=2.0, height_mm=2.0, thickness_mm=2.0
    )
    assert hit.tolist() == [True]
    assert entry[0] == pytest.approx(0.0)
    assert exit_[0] == pytest.approx(1.0)


def test_depth_quadrature_weights_sum_to_physical_path_length():
    entry = np.array([0.0, 2.0])
    exit_ = np.array([1.25, 5.5])
    nodes, weights = gauss_legendre_path_quadrature(entry, exit_, order=7)
    assert nodes.shape == (2, 7)
    assert weights.shape == (2, 7)
    assert np.sum(weights, axis=1) == pytest.approx(exit_ - entry, rel=1e-13, abs=1e-13)


def test_seven_point_rule_integrates_a_degree_thirteen_polynomial():
    nodes, weights = np.polynomial.legendre.leggauss(7)
    # The 7-point Gauss-Legendre rule is exact through polynomial degree 13.
    assert float(np.sum(weights * nodes**12)) == pytest.approx(2.0 / 13.0, abs=1e-14)


def test_invalid_basis_or_nonunit_ray_direction_is_rejected():
    with pytest.raises(ValueError, match="right-handed"):
        intersect_rays_with_sample_slab(
            np.zeros((1, 3)), np.array([[0.0, 0.0, -1.0]]),
            np.diag([1.0, 1.0, -1.0]), 2.0, 2.0, 1.0,
        )
    with pytest.raises(ValueError, match="unit vectors"):
        intersect_rays_with_sample_slab(
            np.array([[0.0, 0.0, 2.0]]), np.array([[0.0, 0.0, -2.0]]),
            np.eye(3), 2.0, 2.0, 1.0,
        )


def test_ray_running_exactly_along_sample_face_is_not_counted_as_volume():
    origins = np.array([[0.0, 0.0, 0.0]])
    directions = np.array([[1.0, 0.0, 0.0]])
    entry, exit_, hit = intersect_rays_with_sample_slab(
        origins, directions, np.eye(3), width_mm=4.0, height_mm=4.0, thickness_mm=1.0
    )
    assert hit.tolist() == [False]
    assert np.isnan(entry[0]) and np.isnan(exit_[0])
