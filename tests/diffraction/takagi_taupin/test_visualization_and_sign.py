import numpy as np
from scipy.special import j0

from roc_mcs.diffraction.takagi_taupin.grid import CharacteristicGrid
from roc_mcs.diffraction.takagi_taupin.kernel import solve_riemann_kernel
from roc_mcs.diffraction.takagi_taupin.result import RiemannResult
from roc_mcs.diffraction.takagi_taupin.validation import (
    constant_coefficient_riemann_exact, recurrence_cell_balance_residual,
)
from roc_mcs.diffraction.takagi_taupin.visualization import save_riemann_diagnostic_map


def test_eq13_cell_update_satisfies_integrated_pde_with_minus_psi1_corner_term():
    p, q = 0.11, 0.17
    W = 0.23 - 0.09j
    G = 2.7 + 0.31j
    psi1, psi2, psi3 = 0.7+0.2j, -0.3+0.8j, 0.9-0.1j
    w = 0.5*p*W
    g = 0.25*p*q*G
    psi4 = ((1-w-g)*psi3 + (1+w-g)*psi2 + (-1+w-g)*psi1) / (1+w+g)
    residual = recurrence_cell_balance_residual(psi1, psi2, psi3, psi4, p, q, W, G)
    np.testing.assert_allclose(residual, 0.0, atol=2e-15)


def test_constant_coefficient_analytic_reference_matches_bessel():
    s0 = np.linspace(0.0, 0.2, 17)[:, None]
    sh = np.linspace(0.0, 0.3, 19)[None, :]
    got = constant_coefficient_riemann_exact(s0, sh, 4.2)
    np.testing.assert_allclose(got, j0(2*np.sqrt(4.2*s0*sh)))


def test_riemann_diagnostic_map_saved_with_unambiguous_name(tmp_path):
    import pytest
    pytest.importorskip("matplotlib")
    grid = CharacteristicGrid(8, 7, 0.1, 0.15)
    W = np.zeros(grid.shape_cells, dtype=np.complex128)
    values = solve_riemann_kernel(8, 7, grid.p, grid.q, 2.0, W, use_jit=False)
    result = RiemannResult(grid, values, W, 2.0, {})
    path = save_riemann_diagnostic_map(result, tmp_path / "riemann.png")
    assert path.is_file() and path.stat().st_size > 1000


def test_fem_validity_is_propagated_through_recurrence_dependency_stencil():
    from roc_mcs.diffraction.takagi_taupin.validation import propagate_characteristic_validity

    cells = np.ones((4, 4), dtype=bool)
    boundary = np.ones((5, 5), dtype=bool)
    # One invalid cell makes the node at (1,2) invalid and propagates to every
    # descendant whose recurrence uses that node, not merely to that cell.
    cells[0, 1] = False
    valid = propagate_characteristic_validity(cells, boundary)
    assert not valid[1, 2]
    assert not valid[2, 2]
    assert not valid[3, 3]
    # The opposite characteristic row/column and unaffected region remain usable.
    assert valid[1, 0]
    assert valid[0, 4]
    assert valid[1, 1]


def test_fem_validity_respects_invalid_boundary_nodes():
    from roc_mcs.diffraction.takagi_taupin.validation import propagate_characteristic_validity

    cells = np.ones((2, 2), dtype=bool)
    boundary = np.ones((3, 3), dtype=bool)
    boundary[0, 1] = False
    valid = propagate_characteristic_validity(cells, boundary)
    assert not valid[0, 1]
    assert not valid[1, 1]
    assert not valid[2, 2]
