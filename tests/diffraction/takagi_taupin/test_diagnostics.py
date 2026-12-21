import numpy as np
from scipy.special import j0

from roc_mcs.diffraction.takagi_taupin.diagnostics import (
    assess_bragg_geometry,
    assess_riemann_resolution,
)
from roc_mcs.diffraction.takagi_taupin.grid import CharacteristicGrid
from roc_mcs.diffraction.takagi_taupin.kernel import solve_riemann_kernel


def test_adequate_small_constant_coefficient_grid_passes_exact_reference():
    grid = CharacteristicGrid.from_extents(0.01, 0.01, 100, 100)
    G = 2.0e3
    W = np.zeros(grid.shape_cells, dtype=np.complex128)
    values = solve_riemann_kernel(grid.n_s0, grid.n_sh, grid.p, grid.q, G, W, use_jit=False)
    mask = np.ones(grid.shape_nodes, dtype=bool)
    report = assess_riemann_resolution(grid, G, W, values, mask)
    assert report.analytic_reference["available"]
    assert report.analytic_reference["passed"]
    assert report.status == "PASS_IDEAL_REFERENCE"


def test_underresolved_run_is_flagged_against_exact_bessel_reference():
    grid = CharacteristicGrid.from_extents(0.002, 0.002, 200, 200)
    G = 196163015217.93906
    W = np.zeros(grid.shape_cells, dtype=np.complex128)
    values = solve_riemann_kernel(grid.n_s0, grid.n_sh, grid.p, grid.q, G, W, use_jit=False)
    mask = np.ones(grid.shape_nodes, dtype=bool)
    report = assess_riemann_resolution(grid, G, W, values, mask)
    assert report.status == "FAIL_ANALYTIC_REFERENCE"
    assert report.analytic_reference["max_abs_error"] > 1.0
    assert report.coupling["cell_coupling_abs_G_p_q_over_4"] > 1.0


def test_non_negligible_deformation_does_not_claim_ideal_reference():
    grid = CharacteristicGrid(3, 3, 1e-4, 1e-4)
    W = np.full(grid.shape_cells, 1e3j, dtype=np.complex128)
    values = solve_riemann_kernel(3, 3, grid.p, grid.q, 2e4, W, use_jit=False)
    report = assess_riemann_resolution(grid, 2e4, W, values, np.ones(grid.shape_nodes, bool))
    assert not report.analytic_reference["available"]
    assert report.status == "NOT_FULLY_ASSESSED" or report.status == "WARNING_REFINEMENT_REQUIRED"


def test_bragg_geometry_consistency_accepts_wavevector_closure():
    energy = 17479.34
    theta = 0.2
    lam = 6.62607015e-34 * 299792458.0 / (1.602176634e-19 * energy)
    k = 2 * np.pi / lam
    s0 = np.array([0.0, 0.0, 1.0])
    sh = np.array([np.sin(2*theta), 0.0, np.cos(2*theta)])
    H = k * (sh - s0)
    report = assess_bragg_geometry(
        energy_eV=energy,
        direction_s0=s0,
        direction_sh=sh,
        H_angular_per_m=H,
        theta_bragg_rad=theta,
    )
    assert report.status == "PASS"
    assert report.abs_direction_cosine > 1 - 1e-12
    assert abs(report.H_norm_ratio - 1.0) < 1e-12


def test_example_placeholder_bragg_geometry_is_flagged():
    report = assess_bragg_geometry(
        energy_eV=17479.34,
        direction_s0=np.array([0.0, 0.0, 1.0]),
        direction_sh=np.array([0.6, 0.0, 0.8]),
        H_angular_per_m=np.array([0.0, 0.0, 2.0e10]),
        theta_bragg_rad=0.2,
    )
    assert report.status == "WARNING_INCONSISTENT"
    assert report.theta_difference_rad > 0.1
    assert report.abs_direction_cosine < 0.5


def test_near_axis_scale_uses_valid_fem_backed_extent_not_configured_grid_extent():
    grid = CharacteristicGrid.from_extents(0.002, 0.002, 2000, 2000)
    G = 1.9616301521793906e11
    W = np.zeros(grid.shape_cells, dtype=np.complex128)
    values = np.ones(grid.shape_nodes, dtype=np.complex128)
    # Mimic a FEM body that covers all s0 but only the first 1.25 mm in sh.
    mask = np.zeros(grid.shape_nodes, dtype=bool)
    n_valid_sh = int(round(0.00125 / grid.q))
    mask[:, :n_valid_sh + 1] = True
    report = assess_riemann_resolution(grid, G, W, values, mask)
    assert np.isclose(report.grid["max_valid_s0_m"], 0.002)
    assert np.isclose(report.grid["max_valid_sh_m"], 0.00125)
    expected_s0_scale = 1.0 / (G * 0.00125)
    expected_sh_scale = 1.0 / (G * 0.002)
    assert np.isclose(report.coupling["near_axis_scale_s0_m"], expected_s0_scale)
    assert np.isclose(report.coupling["near_axis_scale_sh_m"], expected_sh_scale)
    assert report.coupling["near_axis_scale_s0_m"] > report.coupling["configured_near_axis_scale_s0_m"]


def test_analytic_reference_reports_error_quantiles_and_location():
    grid = CharacteristicGrid.from_extents(0.002, 0.002, 200, 200)
    G = 196163015217.93906
    W = np.zeros(grid.shape_cells, dtype=np.complex128)
    values = solve_riemann_kernel(grid.n_s0, grid.n_sh, grid.p, grid.q, G, W, use_jit=False)
    mask = np.ones(grid.shape_nodes, dtype=bool)
    report = assess_riemann_resolution(grid, G, W, values, mask)
    analytic = report.analytic_reference
    assert len(analytic["abs_error_percentiles_p50_p90_p95_p99"]) == 4
    assert 0.0 <= analytic["fraction_nodes_error_gt_tolerance"] <= 1.0
    assert {"s0_m", "sh_m", "numeric_re", "reference"} <= set(analytic["max_error_location"])
