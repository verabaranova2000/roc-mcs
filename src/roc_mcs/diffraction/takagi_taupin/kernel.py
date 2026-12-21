"""Carvalho--Epelboin (1993) four-point Riemann-function recurrence.

The JIT kernel is intentionally small and pure: no CrystalPy, VTK, SfePy or
GUI objects cross this boundary. ``W_cells[i-1, j-1]`` is sampled at the
centre of the cell whose new node is ``(i, j)``.
"""
from __future__ import annotations

import numpy as np

try:  # Numba is an acceleration, never a correctness dependency.
    from numba import njit
except Exception:  # pragma: no cover - optional dependency
    njit = None


def _solve_riemann_python(
    n_s0: int,
    n_sh: int,
    p: float,
    q: float,
    coupling_G: complex,
    W_cells: np.ndarray,
) -> np.ndarray:
    psi = np.empty((n_s0 + 1, n_sh + 1), dtype=np.complex128)
    psi[:, 0] = 1.0 + 0.0j
    psi[0, :] = 1.0 + 0.0j
    g = (p * q / 4.0) * coupling_G
    for i in range(1, n_s0 + 1):
        for j in range(1, n_sh + 1):
            w = (p / 2.0) * W_cells[i - 1, j - 1]
            Q = 1.0 - w
            Q_star = 1.0 + w
            psi_1 = psi[i - 1, j - 1]
            psi_2 = psi[i, j - 1]
            psi_3 = psi[i - 1, j]
            denominator = Q_star + g
            psi[i, j] = (
                (Q - g) * psi_3
                - (Q + g) * (psi_2 + psi_1)
                + 2.0 * psi_2
            ) / denominator
    return psi


if njit is not None:
    _solve_riemann_numba = njit(cache=True)(_solve_riemann_python)
else:  # pragma: no cover - environment without numba
    _solve_riemann_numba = None


def numba_available() -> bool:
    return _solve_riemann_numba is not None


def solve_riemann_kernel(
    n_s0: int,
    n_sh: int,
    p: float,
    q: float,
    coupling_G: complex,
    W_cells: np.ndarray,
    *,
    use_jit: bool = True,
) -> np.ndarray:
    """Solve the Riemann-function PDE on a rectangular characteristic grid.

    Parameters use SI units: p,q in metres, W in m⁻¹, G in m⁻². The PDE
    coefficients enter only through the dimensionless products p*W and p*q*G.
    """
    W = np.ascontiguousarray(W_cells, dtype=np.complex128)
    if W.shape != (n_s0, n_sh):
        raise ValueError(
            f"W_cells must be cell-centred with shape {(n_s0, n_sh)}, got {W.shape}"
        )
    if not np.isfinite(W.real).all() or not np.isfinite(W.imag).all():
        raise ValueError("W_cells contains NaN or infinity")
    if not np.isfinite(complex(coupling_G).real) or not np.isfinite(complex(coupling_G).imag):
        raise ValueError("coupling_G must be finite")
    if n_s0 < 1 or n_sh < 1 or p <= 0.0 or q <= 0.0:
        raise ValueError("grid dimensions and steps must be positive")

    g = (p * q / 4.0) * complex(coupling_G)
    denom = 1.0 + (p / 2.0) * W + g
    scale = np.maximum(1.0, np.abs(1.0 + (p / 2.0) * W) + abs(g))
    if np.any(np.abs(denom) <= 64.0 * np.finfo(np.float64).eps * scale):
        raise ZeroDivisionError("Carvalho--Epelboin recurrence has a near-zero cell denominator")

    if use_jit and _solve_riemann_numba is not None:
        result = _solve_riemann_numba(n_s0, n_sh, p, q, complex(coupling_G), W)
    else:
        result = _solve_riemann_python(n_s0, n_sh, p, q, complex(coupling_G), W)
    if not np.isfinite(result.real).all() or not np.isfinite(result.imag).all():
        raise FloatingPointError("Riemann solver produced NaN or infinity")
    return np.asarray(result, dtype=np.complex128)
