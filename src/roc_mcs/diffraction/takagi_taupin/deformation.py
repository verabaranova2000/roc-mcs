"""Deformation coupling W_psi from a displacement gradient.

Carvalho--Epelboin use h in cycles per unit length in exp(i*2*pi*h.u).
CrystalPy's public vectorH() is H=2*pi*h in rad/m. This module accepts the
latter and therefore must NOT multiply by another 2*pi.
"""
from __future__ import annotations

import numpy as np
from .grid import CharacteristicGrid


def _unit_vector(value, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    norm = float(np.linalg.norm(vector))
    if not np.isclose(norm, 1.0, rtol=1e-8, atol=1e-10):
        raise ValueError(f"{name} must be a unit vector; norm={norm:.12g}")
    return vector


def w_psi_from_gradients(
    grad_u_current: np.ndarray,
    grad_u_entrance: np.ndarray,
    H_angular_per_m: np.ndarray,
    direction_s0: np.ndarray,
) -> np.ndarray:
    """Compute W=-i[(H.grad(u).s0)_current-(...)_entrance].

    ``grad_u[..., i, j] = partial u_i / partial x_j``; H is angular
    reciprocal vector in rad/m and s0 is a unit propagation direction.
    The output has unit m^-1.
    """
    J = np.asarray(grad_u_current, dtype=np.float64)
    J0 = np.asarray(grad_u_entrance, dtype=np.float64)
    if J.shape != J0.shape or J.shape[-2:] != (3, 3):
        raise ValueError("both displacement-gradient arrays must have matching (...,3,3) shapes")
    if not np.isfinite(J).all() or not np.isfinite(J0).all():
        raise ValueError("displacement gradients must be finite")
    H = np.asarray(H_angular_per_m, dtype=np.float64)
    if H.shape != (3,) or not np.isfinite(H).all() or np.linalg.norm(H) == 0.0:
        raise ValueError("H_angular_per_m must be a finite nonzero 3-vector")
    s0 = _unit_vector(direction_s0, "direction_s0")
    current = np.einsum("i,...ij,j->...", H, J, s0, optimize=True)
    entrance = np.einsum("i,...ij,j->...", H, J0, s0, optimize=True)
    return -1j * (current - entrance)


def build_w_psi_cells(
    grid: CharacteristicGrid,
    *,
    origin_m: np.ndarray,
    direction_s0: np.ndarray,
    direction_sh: np.ndarray,
    H_angular_per_m: np.ndarray,
    sample_gradient,
    return_mask: bool = False,
) -> np.ndarray:
    """Sample FEM grad(u) at cell centres and at the sh=0 reference points.

    ``sample_gradient(points_m)`` returns shape ``(N,3,3)`` in the same
    Cartesian frame as H, s0 and the point coordinates. It may also return
    ``(gradients, valid_mask)``; invalid cells receive W=0 and are flagged in
    the optional returned mask. FEM field points and
    displacement components must both be in metres before differentiation;
    their gradient is dimensionless.
    """
    origin = np.asarray(origin_m, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin_m must be a finite 3-vector")
    s0 = _unit_vector(direction_s0, "direction_s0")
    sh = _unit_vector(direction_sh, "direction_sh")
    H = np.asarray(H_angular_per_m, dtype=np.float64)
    if H.shape != (3,) or not np.isfinite(H).all() or np.linalg.norm(H) == 0.0:
        raise ValueError("H_angular_per_m must be a finite nonzero 3-vector")

    S0, SH = np.meshgrid(grid.s0_centers, grid.sh_centers, indexing="ij")
    points = origin + S0[..., None] * s0 + SH[..., None] * sh
    entrance_points = origin + S0[..., None] * s0

    current_shape = points.shape[:-1]
    J_current = sample_gradient(points.reshape(-1, 3))
    J_entrance = sample_gradient(entrance_points.reshape(-1, 3))
    expected = (grid.n_s0 * grid.n_sh, 3, 3)
    expected_entrance = (grid.n_s0 * grid.n_sh, 3, 3)
    if isinstance(J_current, tuple):
        J_current, valid_current = J_current
        valid_current = np.asarray(valid_current, dtype=bool)
    else:
        valid_current = np.ones(grid.n_s0 * grid.n_sh, dtype=bool)
    if isinstance(J_entrance, tuple):
        J_entrance, valid_entrance = J_entrance
        valid_entrance = np.asarray(valid_entrance, dtype=bool)
    else:
        valid_entrance = np.ones(grid.n_s0 * grid.n_sh, dtype=bool)
    J_current = np.asarray(J_current, dtype=np.float64)
    J_entrance = np.asarray(J_entrance, dtype=np.float64)
    if J_current.shape != expected or J_entrance.shape != expected_entrance:
        raise ValueError(
            f"sample_gradient must return {expected} for both query sets; "
            f"got {J_current.shape} and {J_entrance.shape}"
        )
    if valid_current.shape != (expected[0],) or valid_entrance.shape != (expected[0],):
        raise ValueError("validity masks from sample_gradient must have shape (N,)")
    valid = valid_current & valid_entrance
    W_flat = np.zeros(expected[0], dtype=np.complex128)
    if valid.any():
        W_flat[valid] = w_psi_from_gradients(
            J_current[valid], J_entrance[valid], H, s0
        )
    W_cells = W_flat.reshape(current_shape)
    return (W_cells, valid.reshape(current_shape)) if return_mask else W_cells
