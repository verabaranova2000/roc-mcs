import numpy as np
import pytest
from scipy.special import j0

from roc_mcs.diffraction.takagi_taupin.grid import CharacteristicGrid
from roc_mcs.diffraction.takagi_taupin.kernel import (
    numba_available, solve_riemann_kernel,
)


def _solve(n, G=2.3):
    grid = CharacteristicGrid(n_s0=n, n_sh=n, p=1.0/n, q=1.0/n)
    W = np.zeros(grid.shape_cells, dtype=np.complex128)
    result = solve_riemann_kernel(n, n, grid.p, grid.q, G, W, use_jit=False)
    s0, sh = np.meshgrid(grid.s0_nodes, grid.sh_nodes, indexing="ij")
    exact = j0(2.0 * np.sqrt(G * s0 * sh))
    return np.max(np.abs(result - exact))


def test_zero_coupling_and_zero_deformation_give_unit_riemann_function():
    grid = CharacteristicGrid(7, 5, 0.2, 0.3)
    got = solve_riemann_kernel(7, 5, 0.2, 0.3, 0.0, np.zeros(grid.shape_cells), use_jit=False)
    np.testing.assert_allclose(got, 1.0 + 0.0j, atol=1e-14)


def test_cell_recurrence_matches_integrated_pde_coefficients():
    # The algebraically expanded update is a direct unit test of every sign.
    p, q, G = 0.17, 0.23, 3.1 + 0.4j
    W = np.array([[0.7 - 0.2j]], dtype=np.complex128)
    got = solve_riemann_kernel(1, 1, p, q, G, W, use_jit=False)[1, 1]
    psi1 = psi2 = psi3 = 1.0 + 0.0j
    w = p * W[0, 0] / 2.0
    g = p * q * G / 4.0
    expected = ((1-w-g)*psi3 + (1+w-g)*psi2 + (-1+w-g)*psi1) / (1+w+g)
    np.testing.assert_allclose(got, expected, rtol=1e-14, atol=1e-14)


def test_riemann_solver_is_second_order_for_constant_coupling():
    errors = [_solve(n) for n in (20, 40, 80)]
    assert errors[0] / errors[1] > 3.8
    assert errors[1] / errors[2] > 3.8


def test_numba_and_python_kernels_agree():
    grid = CharacteristicGrid(5, 4, 1e-4, 2e-4)
    W = np.arange(20, dtype=float).reshape(grid.shape_cells) * (1e3 - 1j*2e2)
    py = solve_riemann_kernel(5, 4, grid.p, grid.q, 2e8 + 1e7j, W, use_jit=False)
    if not numba_available():
        pytest.skip("Numba is optional and not installed")
    jit = solve_riemann_kernel(5, 4, grid.p, grid.q, 2e8 + 1e7j, W, use_jit=True)
    np.testing.assert_allclose(jit, py, rtol=1e-13, atol=1e-13)


def test_rejects_bad_cell_centered_shape_and_nonfinite_values():
    with pytest.raises(ValueError, match="cell-centred"):
        solve_riemann_kernel(2, 3, 1.0, 1.0, 1.0, np.zeros((3, 4)))
    bad = np.zeros((2, 3)); bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        solve_riemann_kernel(2, 3, 1.0, 1.0, 1.0, bad)


def test_cell_centred_layout_is_identical_to_notebook_padded_w_layout():
    """The refactor must preserve the user's JIT cell-centre indexing exactly."""
    rng = np.random.default_rng(20261221)
    n_s0, n_sh = 6, 5
    p, q = 2.3e-5, 1.7e-5
    coupling = 3.2e8 - 1.1e7j
    W_cells = rng.normal(size=(n_s0, n_sh)) * 1.2e4
    W_cells = W_cells + 1j * rng.normal(size=(n_s0, n_sh)) * 3.0e3

    # Original notebook convention: W is padded with a zero boundary row/col,
    # cell-centred values occupy [1:, 1:], and the JIT loop reads W[i,j].
    W_padded = np.zeros((n_s0 + 1, n_sh + 1), dtype=np.complex128)
    W_padded[1:, 1:] = W_cells
    legacy = np.ones((n_s0 + 1, n_sh + 1), dtype=np.complex128)
    g = (p * q / 4.0) * coupling
    for i in range(1, n_s0 + 1):
        for j in range(1, n_sh + 1):
            w = (p / 2.0) * W_padded[i, j]
            Q = 1.0 - w
            Q_star = 1.0 + w
            psi1 = legacy[i - 1, j - 1]
            psi2 = legacy[i, j - 1]
            psi3 = legacy[i - 1, j]
            legacy[i, j] = (
                (Q - g) * psi3 - (Q + g) * (psi2 + psi1) + 2.0 * psi2
            ) / (Q_star + g)

    ported = solve_riemann_kernel(
        n_s0, n_sh, p, q, coupling, W_cells, use_jit=False
    )
    np.testing.assert_allclose(ported, legacy, rtol=2e-14, atol=2e-14)
