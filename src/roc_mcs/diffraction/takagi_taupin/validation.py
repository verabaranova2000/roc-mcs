"""Independent numerical checks for the Carvalho--Epelboin psi recurrence."""
from __future__ import annotations

import numpy as np
from scipy.special import j0


def constant_coefficient_riemann_exact(s0_m, sh_m, coupling_G_per_m2):
    """Analytic ideal-crystal Riemann function for constant real G >= 0."""
    G = complex(coupling_G_per_m2)
    if abs(G.imag) > 1e-14 or G.real < 0.0:
        raise ValueError("closed-form J0 reference requires real nonnegative G")
    s0 = np.asarray(s0_m, dtype=np.float64)
    sh = np.asarray(sh_m, dtype=np.float64)
    return j0(2.0 * np.sqrt(G.real * s0 * sh))


def recurrence_cell_balance_residual(
    psi1: complex,
    psi2: complex,
    psi3: complex,
    psi4: complex,
    p: float,
    q: float,
    W_cell: complex,
    coupling_G: complex,
) -> complex:
    """Evaluate the cell-integrated PDE balance used to derive Eq. (13).

    The mixed derivative contributes psi4 - psi3 - psi2 + psi1. This
    explicit residual fixes the sign convention for psi1 and is independent
    of the algebraically factorized JIT expression.
    """
    w = 0.5 * p * W_cell
    g = 0.25 * p * q * coupling_G
    mixed = psi4 - psi3 - psi2 + psi1
    deformation = w * (psi4 + psi3 - psi2 - psi1)
    coupling = g * (psi4 + psi3 + psi2 + psi1)
    return mixed + deformation + coupling


def propagate_characteristic_validity(
    valid_cells: np.ndarray,
    valid_boundary_nodes: np.ndarray,
) -> np.ndarray:
    """Propagate FEM-domain validity through the Eq. (13) dependency stencil.

    A Riemann node (i,j) is usable only if the cell coefficient and all three
    predecessor nodes used by its recurrence are valid. Merely probing the
    node itself is insufficient: an invalid upstream cell contaminates every
    descendant that depends on it.
    """
    cells = np.asarray(valid_cells, dtype=bool)
    boundary = np.asarray(valid_boundary_nodes, dtype=bool)
    if cells.ndim != 2 or min(cells.shape) < 1:
        raise ValueError("valid_cells must be a non-empty 2D boolean array")
    n0, nh = cells.shape
    if boundary.shape != (n0 + 1, nh + 1):
        raise ValueError(
            f"valid_boundary_nodes must have shape {(n0 + 1, nh + 1)}, "
            f"got {boundary.shape}"
        )
    valid = np.zeros((n0 + 1, nh + 1), dtype=bool)
    # The two characteristic edges carry prescribed Riemann boundary values,
    # but those values are physically usable only where the FEM domain exists.
    valid[:, 0] = boundary[:, 0]
    valid[0, :] = boundary[0, :]
    for i in range(1, n0 + 1):
        for j in range(1, nh + 1):
            valid[i, j] = (
                cells[i - 1, j - 1]
                and boundary[i, j]
                and valid[i - 1, j]
                and valid[i, j - 1]
                and valid[i - 1, j - 1]
            )
    return valid
