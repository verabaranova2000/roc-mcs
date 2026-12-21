"""Numerical-resolution and Bragg-geometry diagnostics for TT runs.

These diagnostics do not replace grid-convergence studies. They expose
nondimensional parameters and, when W is negligible, compare the computed
Riemann kernel against the exact constant-coefficient Bessel solution.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import numpy as np
from scipy.constants import c, e, h as PLANCK_CONSTANT
from scipy.special import j0

from .grid import CharacteristicGrid


@dataclass(frozen=True, slots=True)
class RiemannResolutionDiagnostics:
    status: str
    grid: dict[str, Any]
    coupling: dict[str, Any]
    deformation: dict[str, float]
    analytic_reference: dict[str, Any]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _last_valid_coordinate(nodes: np.ndarray, valid: np.ndarray) -> float | None:
    indices = np.flatnonzero(valid)
    return float(nodes[indices[-1]]) if indices.size else None


def assess_riemann_resolution(
    grid: CharacteristicGrid,
    coupling_G_per_m2: complex,
    W_cells: np.ndarray,
    values: np.ndarray,
    valid_nodes_mask: np.ndarray,
    *,
    negligible_dimensionless_W: float = 1.0e-10,
    analytic_max_abs_tolerance: float = 1.0e-2,
) -> RiemannResolutionDiagnostics:
    """Assess a run using local mesh indicators and an exact ideal-limit test.

    The near-axis scales are based on the *valid FEM-backed portion* of the
    first interior row/column, not on configured coordinates outside the FEM
    body. The J0 comparison is enabled only for real nonnegative G and
    negligible dimensionless deformation coefficient.

    ``analytic_max_abs_tolerance`` is a diagnostic acceptance target, not a
    universal accuracy guarantee for general deformed-crystal cases.
    """
    W = np.asarray(W_cells, dtype=np.complex128)
    v = np.asarray(values, dtype=np.complex128)
    mask = np.asarray(valid_nodes_mask, dtype=bool)
    if not (np.isfinite(W.real).all() and np.isfinite(W.imag).all()):
        raise ValueError("W_cells must be finite")
    if not (np.isfinite(v.real).all() and np.isfinite(v.imag).all()):
        raise ValueError("Riemann values must be finite")
    if not math.isfinite(negligible_dimensionless_W) or negligible_dimensionless_W < 0.0:
        raise ValueError("negligible_dimensionless_W must be finite and nonnegative")
    if not math.isfinite(analytic_max_abs_tolerance) or analytic_max_abs_tolerance <= 0.0:
        raise ValueError("analytic_max_abs_tolerance must be finite and positive")
    if W.shape != grid.shape_cells:
        raise ValueError(f"W_cells must have shape {grid.shape_cells}")
    if v.shape != grid.shape_nodes or mask.shape != grid.shape_nodes:
        raise ValueError("values and valid_nodes_mask must match grid.shape_nodes")
    if not mask.any():
        raise ValueError("no valid Riemann nodes are available for diagnostics")

    G = complex(coupling_G_per_m2)
    if not (math.isfinite(G.real) and math.isfinite(G.imag)):
        raise ValueError("coupling_G_per_m2 must be finite")

    abs_G = abs(G)
    coupling_length = (1.0 / math.sqrt(abs_G)) if abs_G > 0.0 else None
    max_W = float(np.max(np.abs(W))) if W.size else 0.0
    max_dimensionless_W = float(np.max(np.abs(0.5 * grid.p * W))) if W.size else 0.0
    g_cell = abs_G * grid.p * grid.q / 4.0
    p_over_ell = grid.p / coupling_length if coupling_length else None
    q_over_ell = grid.q / coupling_length if coupling_length else None

    # Bounding extent of the recursively valid FEM-backed node region.
    valid_s0_rows = np.flatnonzero(mask.any(axis=1))
    valid_sh_cols = np.flatnonzero(mask.any(axis=0))
    max_valid_s0 = float(grid.s0_nodes[valid_s0_rows[-1]])
    max_valid_sh = float(grid.sh_nodes[valid_sh_cols[-1]])

    # For the near-axis scale, use the actual first interior characteristic
    # row/column, since the validity mask may truncate the FEM-backed domain.
    first_s0_row = 1 if grid.n_s0 >= 1 else 0
    first_sh_col = 1 if grid.n_sh >= 1 else 0
    sh_on_first_s0 = _last_valid_coordinate(
        grid.sh_nodes, mask[first_s0_row, :]
    )
    s0_on_first_sh = _last_valid_coordinate(
        grid.s0_nodes, mask[:, first_sh_col]
    )
    near_axis_s0 = (
        1.0 / (abs_G * sh_on_first_s0)
        if abs_G > 0.0 and sh_on_first_s0 and sh_on_first_s0 > 0.0
        else None
    )
    near_axis_sh = (
        1.0 / (abs_G * s0_on_first_sh)
        if abs_G > 0.0 and s0_on_first_sh and s0_on_first_sh > 0.0
        else None
    )

    # Also retain the configured-domain estimates for transparency.
    configured_near_axis_s0 = (
        1.0 / (abs_G * grid.max_sh) if abs_G > 0.0 and grid.max_sh > 0.0 else None
    )
    configured_near_axis_sh = (
        1.0 / (abs_G * grid.max_s0) if abs_G > 0.0 and grid.max_s0 > 0.0 else None
    )

    warnings: list[str] = []
    if g_cell >= 0.25:
        warnings.append(
            "Large dimensionless cell coupling |G| p q / 4; the uniform grid is too coarse for a reliable recurrence."
        )
    elif g_cell >= 0.05:
        warnings.append(
            "The dimensionless cell coupling |G| p q / 4 is not small; perform a systematic grid-refinement study."
        )
    if coupling_length is not None and (grid.p > coupling_length or grid.q > coupling_length):
        warnings.append(
            "At least one characteristic step exceeds the coupling length 1/sqrt(|G|)."
        )
    if near_axis_s0 is not None and grid.p > near_axis_s0:
        warnings.append(
            "The first s0 cell is wider than the near-axis scale computed from the valid FEM-backed first s0 row."
        )
    if near_axis_sh is not None and grid.q > near_axis_sh:
        warnings.append(
            "The first sh cell is wider than the near-axis scale computed from the valid FEM-backed first sh column."
        )

    analytic: dict[str, Any] = {
        "available": False,
        "reason": "Exact J0 reference requires real nonnegative G and negligible dimensionless deformation coefficient.",
        "max_abs_error": None,
        "rms_abs_error": None,
        "relative_l2_error": None,
        "max_abs_numeric": float(np.max(np.abs(v[mask]))),
        "max_abs_reference": None,
        "tolerance_abs": float(analytic_max_abs_tolerance),
        "passed": None,
    }
    negligible_W = max_dimensionless_W <= negligible_dimensionless_W
    real_nonnegative_G = abs(G.imag) <= 1e-12 * max(1.0, abs_G) and G.real >= 0.0
    if negligible_W and real_nonnegative_G:
        S0, SH = np.meshgrid(grid.s0_nodes, grid.sh_nodes, indexing="ij")
        reference = j0(2.0 * np.sqrt(G.real * S0 * SH))
        difference = v - reference
        err = np.abs(difference[mask])
        ref_values = reference[mask]
        max_flat = int(np.argmax(err))
        valid_indices = np.argwhere(mask)
        max_index = valid_indices[max_flat]
        max_i, max_j = int(max_index[0]), int(max_index[1])
        denominator = float(np.linalg.norm(ref_values))
        percentiles = np.quantile(err, [0.50, 0.90, 0.95, 0.99])
        passed = float(np.max(err)) <= analytic_max_abs_tolerance
        analytic = {
            "available": True,
            "reason": "W is negligible; exact ideal-crystal Riemann function is J0(2*sqrt(G*s0*sh)).",
            "dimensionless_W_max": max_dimensionless_W,
            "valid_node_count": int(err.size),
            "max_abs_error": float(np.max(err)),
            "rms_abs_error": float(np.sqrt(np.mean(err**2))),
            "relative_l2_error": (
                float(np.linalg.norm(difference[mask]) / denominator)
                if denominator else float("inf")
            ),
            "abs_error_percentiles_p50_p90_p95_p99": [float(x) for x in percentiles],
            "fraction_nodes_error_gt_tolerance": float(np.mean(err > analytic_max_abs_tolerance)),
            "max_error_location": {
                "i_s0": max_i,
                "j_sh": max_j,
                "s0_m": float(grid.s0_nodes[max_i]),
                "sh_m": float(grid.sh_nodes[max_j]),
                "numeric_re": float(v[max_i, max_j].real),
                "numeric_im": float(v[max_i, max_j].imag),
                "reference": float(reference[max_i, max_j]),
            },
            "max_abs_numeric": float(np.max(np.abs(v[mask]))),
            "max_abs_reference": float(np.max(np.abs(ref_values))),
            "tolerance_abs": float(analytic_max_abs_tolerance),
            "passed": bool(passed),
        }
        if not passed:
            warnings.append(
                "The numerical Riemann map fails the exact constant-coefficient J0 reference; do not interpret this run quantitatively."
            )

    if analytic.get("available") and analytic.get("passed") is False:
        status = "FAIL_ANALYTIC_REFERENCE"
    elif warnings:
        status = "WARNING_REFINEMENT_REQUIRED"
    elif analytic.get("available"):
        status = "PASS_IDEAL_REFERENCE"
    else:
        status = "NOT_FULLY_ASSESSED"

    return RiemannResolutionDiagnostics(
        status=status,
        grid={
            "n_s0": grid.n_s0,
            "n_sh": grid.n_sh,
            "p_m": grid.p,
            "q_m": grid.q,
            "max_s0_m": grid.max_s0,
            "max_sh_m": grid.max_sh,
            "max_valid_s0_m": max_valid_s0,
            "max_valid_sh_m": max_valid_sh,
            "valid_node_fraction": float(mask.mean()),
        },
        coupling={
            "abs_G_per_m2": float(abs_G),
            "coupling_length_m": coupling_length,
            "cell_coupling_abs_G_p_q_over_4": float(g_cell),
            "p_over_coupling_length": p_over_ell,
            "q_over_coupling_length": q_over_ell,
            "near_axis_scale_s0_m": near_axis_s0,
            "near_axis_scale_sh_m": near_axis_sh,
            "p_over_near_axis_scale_s0": (grid.p / near_axis_s0 if near_axis_s0 else None),
            "q_over_near_axis_scale_sh": (grid.q / near_axis_sh if near_axis_sh else None),
            "configured_near_axis_scale_s0_m": configured_near_axis_s0,
            "configured_near_axis_scale_sh_m": configured_near_axis_sh,
            "first_s0_row_max_valid_sh_m": sh_on_first_s0,
            "first_sh_column_max_valid_s0_m": s0_on_first_sh,
        },
        deformation={
            "max_abs_W_per_m": max_W,
            "max_abs_p_W_over_2": max_dimensionless_W,
            "negligible_W_threshold": negligible_dimensionless_W,
            "treated_as_negligible_for_analytic_reference": bool(negligible_W),
        },
        analytic_reference=analytic,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True, slots=True)
class BraggGeometryDiagnostics:
    status: str
    theta_from_beam_directions_rad: float
    theta_config_rad: float
    theta_difference_rad: float
    expected_H_angular_per_m: tuple[float, float, float]
    configured_H_angular_per_m: tuple[float, float, float]
    H_norm_ratio: float
    abs_direction_cosine: float
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess_bragg_geometry(
    *,
    energy_eV: float,
    direction_s0: np.ndarray,
    direction_sh: np.ndarray,
    H_angular_per_m: np.ndarray,
    theta_bragg_rad: float,
    angle_tolerance_rad: float = math.radians(0.05),
    relative_H_tolerance: float = 1e-3,
    direction_cosine_tolerance: float = 1e-3,
) -> BraggGeometryDiagnostics:
    """Check Laue/Bragg vector closure H = k_ang * (s_h - s_0), up to sign.

    The beam directions and H must be expressed in the same Cartesian frame.
    A sign reversal of H is allowed because reflection-index conventions may
    choose +h or -h; the norm and collinearity are still checked.
    """
    s0 = np.asarray(direction_s0, dtype=np.float64)
    sh = np.asarray(direction_sh, dtype=np.float64)
    H = np.asarray(H_angular_per_m, dtype=np.float64)
    if s0.shape != (3,) or sh.shape != (3,) or H.shape != (3,):
        raise ValueError("s0, sh and H must be 3-vectors")
    if not (np.isfinite(s0).all() and np.isfinite(sh).all() and np.isfinite(H).all()):
        raise ValueError("s0, sh and H must be finite")
    if not math.isfinite(float(energy_eV)) or energy_eV <= 0.0:
        raise ValueError("energy_eV must be finite and positive")
    if not math.isfinite(float(theta_bragg_rad)) or not 0.0 < theta_bragg_rad < math.pi / 2.0:
        raise ValueError("theta_bragg_rad must lie strictly between 0 and pi/2")
    if not math.isfinite(angle_tolerance_rad) or angle_tolerance_rad < 0.0:
        raise ValueError("angle_tolerance_rad must be finite and nonnegative")
    if not math.isfinite(relative_H_tolerance) or relative_H_tolerance < 0.0:
        raise ValueError("relative_H_tolerance must be finite and nonnegative")
    if not math.isfinite(direction_cosine_tolerance) or direction_cosine_tolerance < 0.0:
        raise ValueError("direction_cosine_tolerance must be finite and nonnegative")
    ns0, nsh, nH = np.linalg.norm(s0), np.linalg.norm(sh), np.linalg.norm(H)
    if not np.isclose(ns0, 1.0, atol=1e-8) or not np.isclose(nsh, 1.0, atol=1e-8):
        raise ValueError("beam directions must be unit vectors")
    if nH == 0.0 or energy_eV <= 0.0:
        raise ValueError("H and energy must be positive/nonzero")

    wavelength = PLANCK_CONSTANT * c / (e * energy_eV)
    k_angular = 2.0 * math.pi / wavelength
    expected_H = k_angular * (sh - s0)
    expected_norm = float(np.linalg.norm(expected_H))
    cosine = float(abs(np.dot(H, expected_H)) / (nH * expected_norm)) if expected_norm else 0.0
    norm_ratio = float(nH / expected_norm) if expected_norm else float("inf")
    cos_angle = float(np.clip(np.dot(s0, sh), -1.0, 1.0))
    theta_geom = 0.5 * math.acos(cos_angle)
    theta_diff = abs(theta_geom - float(theta_bragg_rad))

    warnings: list[str] = []
    if theta_diff > angle_tolerance_rad:
        warnings.append(
            "Configured Bragg angle is inconsistent with half the angle between the two propagation directions."
        )
    if abs(norm_ratio - 1.0) > relative_H_tolerance:
        warnings.append(
            "Configured |H| is inconsistent with the wavevector difference k*(s_h-s_0)."
        )
    if 1.0 - cosine > direction_cosine_tolerance:
        warnings.append(
            "Configured H direction is not collinear (up to sign) with k*(s_h-s_0)."
        )
    return BraggGeometryDiagnostics(
        status="WARNING_INCONSISTENT" if warnings else "PASS",
        theta_from_beam_directions_rad=theta_geom,
        theta_config_rad=float(theta_bragg_rad),
        theta_difference_rad=theta_diff,
        expected_H_angular_per_m=tuple(float(x) for x in expected_H),
        configured_H_angular_per_m=tuple(float(x) for x in H),
        H_norm_ratio=norm_ratio,
        abs_direction_cosine=cosine,
        warnings=tuple(warnings),
    )
