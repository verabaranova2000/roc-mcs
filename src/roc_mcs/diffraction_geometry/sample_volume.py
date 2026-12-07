"""Exact straight-ray intersection and depth quadrature for a rectangular sample.

Coordinates are local to an orthonormal sample basis with columns (u, v, n):
    -width/2 <= u <= width/2,
    -height/2 <= v <= height/2,
    -thickness <= n <= 0.
The illuminated surface is n=0 and the material lies at negative n.
"""
from __future__ import annotations

import math

import numpy as np

_EPS = 1.0e-12


def intersect_rays_with_sample_slab(
    origins_lab: np.ndarray,
    directions_lab: np.ndarray,
    sample_basis_lab: np.ndarray,
    width_mm: float,
    height_mm: float,
    thickness_mm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersect forward rays with a finite rectangular sample volume.

    Parameters
    ----------
    origins_lab, directions_lab:
        Arrays of shape ``(N, 3)``. Directions must be unit vectors so the
        returned ray parameters are physical distances in millimetres.
    sample_basis_lab:
        Right-handed orthonormal 3x3 matrix whose *columns* are sample u, v,
        and outward surface normal n in LAB coordinates.
    width_mm, height_mm, thickness_mm:
        Full sample dimensions. The volume is centred at u=v=0 and occupies
        ``-thickness_mm <= n <= 0``.

    Returns
    -------
    entry_mm, exit_mm, hit_mask:
        Forward entry/exit distances and a Boolean mask. Misses have NaN
        distances. Rays tangent to a face with zero interior path are misses.
    """
    origins = np.asarray(origins_lab, dtype=np.float64)
    directions = np.asarray(directions_lab, dtype=np.float64)
    basis = np.asarray(sample_basis_lab, dtype=np.float64)
    if origins.ndim != 2 or origins.shape[1:] != (3,):
        raise ValueError("origins_lab must have shape (N, 3)")
    if directions.shape != origins.shape:
        raise ValueError("directions_lab must have the same shape as origins_lab")
    if basis.shape != (3, 3) or not np.isfinite(basis).all():
        raise ValueError("sample_basis_lab must be a finite 3x3 matrix")
    if not np.isfinite(origins).all() or not np.isfinite(directions).all():
        raise ValueError("Ray origins and directions must be finite")
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1.0e-8, rtol=0.0):
        raise ValueError("Sample basis must be orthonormal")
    if float(np.linalg.det(basis)) < 1.0 - 1.0e-8:
        raise ValueError("Sample basis must be right-handed")
    dimensions = (float(width_mm), float(height_mm), float(thickness_mm))
    if not all(math.isfinite(value) and value > 0.0 for value in dimensions):
        raise ValueError("Sample width, height and thickness must be positive and finite")
    if origins.shape[0] == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy(), np.empty(0, dtype=bool)

    direction_norms = np.linalg.norm(directions, axis=1)
    if np.any(direction_norms <= _EPS) or not np.allclose(
        direction_norms, 1.0, atol=1.0e-8, rtol=1.0e-8
    ):
        raise ValueError("Ray directions must be unit vectors")

    # Row vectors are projected onto the basis columns.
    origins_local = origins @ basis
    directions_local = directions @ basis
    lower = np.array([-0.5 * dimensions[0], -0.5 * dimensions[1], -dimensions[2]])
    upper = np.array([0.5 * dimensions[0], 0.5 * dimensions[1], 0.0])

    t_near = np.full(origins.shape[0], -np.inf, dtype=np.float64)
    t_far = np.full(origins.shape[0], np.inf, dtype=np.float64)
    possible = np.ones(origins.shape[0], dtype=bool)

    for axis in range(3):
        component = directions_local[:, axis]
        coordinate = origins_local[:, axis]
        parallel = np.abs(component) <= _EPS
        # A ray parallel to and exactly on a face has zero interior path;
        # reject it rather than counting a measure-zero tangent contact.
        outside_parallel_slab = (
            (coordinate <= lower[axis] + _EPS)
            | (coordinate >= upper[axis] - _EPS)
        )
        possible &= ~(parallel & outside_parallel_slab)
        moving = ~parallel
        t0 = np.full(origins.shape[0], -np.inf, dtype=np.float64)
        t1 = np.full(origins.shape[0], np.inf, dtype=np.float64)
        t0[moving] = (lower[axis] - coordinate[moving]) / component[moving]
        t1[moving] = (upper[axis] - coordinate[moving]) / component[moving]
        near = np.minimum(t0, t1)
        far = np.maximum(t0, t1)
        t_near = np.maximum(t_near, near)
        t_far = np.minimum(t_far, far)

    entry = np.maximum(t_near, 0.0)
    # Scale the degeneracy tolerance to the segment length without introducing
    # an arbitrary geometric cutoff for ordinary micron/mm sample dimensions.
    path_length = t_far - entry
    hit = possible & np.isfinite(entry) & np.isfinite(t_far) & (path_length > _EPS)
    entry_out = np.full(origins.shape[0], np.nan, dtype=np.float64)
    exit_out = np.full(origins.shape[0], np.nan, dtype=np.float64)
    entry_out[hit] = entry[hit]
    exit_out[hit] = t_far[hit]
    return entry_out, exit_out, hit


def gauss_legendre_path_quadrature(
    entry_mm: np.ndarray,
    exit_mm: np.ndarray,
    order: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss–Legendre event depths and path-length weights.

    The output arrays have shape ``(N, order)``. For each ray, the weights sum
    to ``exit_mm - entry_mm``. An ``n``-point Gauss–Legendre rule exactly
    integrates polynomials through degree ``2*n - 1`` on each uninterrupted
    segment. The detector pixel map remains a sampled, bilinearly splatted
    representation of the continuous path, not an exact pixel-area integral.
    """
    entry = np.asarray(entry_mm, dtype=np.float64).reshape(-1)
    exit_ = np.asarray(exit_mm, dtype=np.float64).reshape(-1)
    if entry.shape != exit_.shape:
        raise ValueError("entry_mm and exit_mm must have the same shape")
    if isinstance(order, bool) or int(order) != order or not 1 <= int(order) <= 16:
        raise ValueError("Quadrature order must be an integer in [1, 16]")
    if not np.isfinite(entry).all() or not np.isfinite(exit_).all() or np.any(exit_ <= entry):
        raise ValueError("Every path segment must have finite exit > entry")
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    midpoint = 0.5 * (entry + exit_)
    half_length = 0.5 * (exit_ - entry)
    positions = midpoint[:, None] + half_length[:, None] * nodes[None, :]
    path_weights = half_length[:, None] * weights[None, :]
    return positions, path_weights
