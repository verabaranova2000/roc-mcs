#!/usr/bin/env python
"""Run the Carvalho--Epelboin Riemann solver on an existing FEM VTK result.

This produces a Riemann-function diagnostic map and, optionally, a single
point-source Laue exit-surface profile. It does NOT claim to produce an
extended-source detector topograph.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from roc_mcs.diffraction.takagi_taupin import (
    CharacteristicGrid,
    RiemannSolver,
    TTBeamGeometry,
    TTPhysics,
    VTKDisplacementFieldSampler,
    crystal_vectors_to_body,
    build_w_psi_cells,
    extract_laue_point_source_exit_profile,
    save_point_source_exit_profile,
    save_riemann_diagnostic_map,
    propagate_characteristic_validity,
)
from roc_mcs.diffraction.takagi_taupin.diagnostics import (
    assess_bragg_geometry, assess_riemann_resolution,
)
from roc_mcs.diffraction.takagi_taupin.visualization import (
    save_riemann_reference_comparison,
)


def _resolve(base: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _load_legacy_vtk(path: Path):
    try:
        from vtkmodules.vtkIOLegacy import vtkDataSetReader
    except ImportError as exc:  # pragma: no cover - optional runtime dep
        raise RuntimeError("Reading FEM VTK requires VTK") from exc
    reader = vtkDataSetReader()
    reader.SetFileName(str(path))
    reader.ReadAllScalarsOn()
    reader.ReadAllVectorsOn()
    reader.Update()
    dataset = reader.GetOutput()
    if dataset is None or dataset.GetNumberOfPoints() == 0:
        raise ValueError(f"VTK file contains no usable points: {path}")
    return dataset


def run_config(config_path: Path) -> dict[str, str]:
    config_path = config_path.resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("schema") != "roc_mcs.takagi_taupin.v1":
        raise ValueError("Unsupported or missing config schema; expected roc_mcs.takagi_taupin.v1")
    base = config_path.parent

    input_vtk = _resolve(base, cfg["input_vtk"])
    if not input_vtk.is_file():
        raise FileNotFoundError(f"FEM VTK file not found: {input_vtk}")
    output_dir = _resolve(base, cfg.get("output_dir", "tt_results"))
    output_dir.mkdir(parents=True, exist_ok=True)

    geometry = cfg["geometry"]
    U = np.asarray(geometry["body_to_crystal"], dtype=np.float64)
    beam = TTBeamGeometry(
        direction_s0=np.asarray(geometry["direction_s0_crystal"], dtype=float),
        direction_sh=np.asarray(geometry["direction_sh_crystal"], dtype=float),
        H_angular_per_m=np.asarray(geometry["H_angular_per_m_crystal"], dtype=float),
        frame="crystal",
    )
    # Crystal vectors are rotated into the Body frame used by the FEM mesh.
    beam = crystal_vectors_to_body(
        beam.direction_s0, beam.direction_sh, beam.H_angular_per_m, U
    )

    physics_cfg = cfg["physics"]
    physics = TTPhysics(
        energy_eV=float(physics_cfg["energy_eV"]),
        chi_h=complex(*physics_cfg["chi_h_re_im"]),
        chi_minus_h=complex(*physics_cfg["chi_minus_h_re_im"]),
        theta_bragg_rad=float(physics_cfg["theta_bragg_rad"]),
        polarization=str(physics_cfg.get("polarization", "sigma")),
    )
    bragg_geometry = assess_bragg_geometry(
        energy_eV=physics.energy_eV,
        direction_s0=beam.direction_s0,
        direction_sh=beam.direction_sh,
        H_angular_per_m=beam.H_angular_per_m,
        theta_bragg_rad=physics.theta_bragg_rad,
    )
    grid_cfg = cfg["grid"]
    grid = CharacteristicGrid.from_extents(
        float(grid_cfg["max_s0_m"]), float(grid_cfg["max_sh_m"]),
        int(grid_cfg["n_s0"]), int(grid_cfg["n_sh"]),
    )

    dataset = _load_legacy_vtk(input_vtk)
    sampler = VTKDisplacementFieldSampler.from_dataset(
        dataset, displacement_name=cfg.get("displacement_array", "u")
    )
    W_cells, valid_cells = build_w_psi_cells(
        grid,
        origin_m=np.asarray(geometry["source_origin_body_m"], dtype=float),
        direction_s0=beam.direction_s0,
        direction_sh=beam.direction_sh,
        H_angular_per_m=beam.H_angular_per_m,
        sample_gradient=sampler.sample_gradient_with_mask,
        return_mask=True,
    )
    S0n, SHn = np.meshgrid(grid.s0_nodes, grid.sh_nodes, indexing="ij")
    node_points = (np.asarray(geometry["source_origin_body_m"], dtype=float)
                   + S0n[..., None] * beam.direction_s0
                   + SHn[..., None] * beam.direction_sh)
    probed_nodes = sampler.sample_valid_mask(node_points.reshape(-1, 3)).reshape(grid.shape_nodes)
    # The recurrence at (i,j) depends on all three predecessor nodes and its
    # cell coefficient. Propagate FEM validity through that dependency stencil
    # so a node is never shown as valid if any upstream characteristic cell
    # used a placeholder coefficient outside the FEM domain.
    valid_nodes = propagate_characteristic_validity(valid_cells, probed_nodes)
    metadata = {
        "input_vtk": str(input_vtk),
        "frame": "body",
        "beam_s0_body": beam.direction_s0.tolist(),
        "beam_sh_body": beam.direction_sh.tolist(),
        "H_angular_per_m_body": beam.H_angular_per_m.tolist(),
        "body_to_crystal": U.tolist(),
        "physics": {
            "energy_eV": physics.energy_eV,
            "chi_h": [physics.chi_h.real, physics.chi_h.imag],
            "chi_minus_h": [physics.chi_minus_h.real, physics.chi_minus_h.imag],
            "theta_bragg_rad": physics.theta_bragg_rad,
            "polarization": physics.polarization,
        },
        "method": "Carvalho--Epelboin psi-method, Eq. (13), cell-centred W_psi",
        "detector_topograph": False,
        "valid_cell_fraction": float(np.mean(valid_cells)),
        "valid_node_fraction": float(np.mean(valid_nodes)),
        "validity_note": (
            "valid nodes are recursively restricted to the region whose full "
            "Carvalho--Epelboin recurrence dependency stencil lies inside the FEM mesh"
        ),
    }
    result = RiemannSolver(grid, physics.coupling_G_per_m2).solve(
        W_cells, metadata=metadata, valid_cells_mask=valid_cells, valid_nodes_mask=valid_nodes
    )
    resolution = assess_riemann_resolution(
        result.grid, result.coupling_G_per_m2, result.W_cells,
        result.values, result.valid_nodes_mask,
    )
    numerical_diagnostics_path = output_dir / "numerical_diagnostics.json"
    numerical_diagnostics_path.write_text(
        json.dumps({
            "resolution": resolution.to_dict(),
            "bragg_geometry": bragg_geometry.to_dict(),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    npz_path = result.save_npz(output_dir / "riemann_result.npz")
    map_path = save_riemann_diagnostic_map(result, output_dir / "riemann_diagnostics.png")
    outputs = {
        "riemann_npz": str(npz_path),
        "riemann_map": str(map_path),
        "numerical_diagnostics": str(numerical_diagnostics_path),
    }
    if resolution.analytic_reference.get("available"):
        reference_png = save_riemann_reference_comparison(
            result, output_dir / "riemann_vs_ideal_reference.png"
        )
        outputs["ideal_reference_comparison"] = str(reference_png)

    exit_cfg = cfg.get("point_source_exit_profile", {})
    exit_profile_requested = bool(exit_cfg.get("enabled", False))
    # Do not publish a downstream physical-looking profile when its upstream
    # numerical kernel or Bragg geometry has already failed an explicit check.
    # Keep the Riemann result and diagnostics for debugging, but block this
    # dependent stage to prevent accidental quantitative interpretation.
    exit_profile_blockers: list[str] = []
    if resolution.status == "FAIL_ANALYTIC_REFERENCE":
        exit_profile_blockers.append(
            "The Riemann kernel failed its exact constant-coefficient J0 reference."
        )
    if bragg_geometry.status != "PASS":
        exit_profile_blockers.append(
            "The configured beam directions, reciprocal vector and Bragg angle are inconsistent."
        )

    exit_profile_skipped = exit_profile_requested and bool(exit_profile_blockers)
    if exit_profile_requested and not exit_profile_skipped:
        profile = extract_laue_point_source_exit_profile(
            result,
            thickness_m=float(exit_cfg["thickness_m"]),
            source_origin_m=np.asarray(geometry["source_origin_body_m"], dtype=float),
            direction_s0=beam.direction_s0,
            direction_sh=beam.direction_sh,
            inward_surface_normal=np.asarray(exit_cfg["inward_surface_normal_body"], dtype=float),
            H_angular_per_m=beam.H_angular_per_m,
            physics=physics,
            sample_field=sampler,
            profile_axis=np.asarray(exit_cfg["profile_axis_body"], dtype=float),
            n_points=int(exit_cfg.get("n_points", 1024)),
        )
        profile_npz = output_dir / "point_source_exit_profile.npz"
        np.savez_compressed(
            profile_npz,
            coordinate_m=profile.coordinate_m,
            s0_m=profile.s0_m,
            sh_m=profile.sh_m,
            points_body_m=profile.points_body_m,
            riemann_v=profile.riemann_v,
            complex_amplitude=profile.complex_amplitude,
            relative_intensity=profile.relative_intensity,
            metadata_json=np.asarray(json.dumps(profile.metadata, ensure_ascii=False)),
        )
        profile_png = save_point_source_exit_profile(
            profile, output_dir / "point_source_exit_profile.png"
        )
        outputs.update({"exit_profile_npz": str(profile_npz), "exit_profile_map": str(profile_png)})

    warning_messages = list(resolution.warnings) + list(bragg_geometry.warnings)
    if exit_profile_skipped:
        warning_messages.append(
            "Point-source exit-surface reconstruction was skipped because upstream checks failed: "
            + " ".join(exit_profile_blockers)
        )
    provenance = cfg.get("provenance", {})
    provenance_class = str(provenance.get("classification", "UNSPECIFIED"))
    if provenance_class.upper() == "DEMONSTRATION_ONLY":
        warning_messages.append(
            "Configuration is explicitly marked DEMONSTRATION_ONLY; its geometry/material values must not be used as experimental parameters."
        )
    if not exit_cfg.get("enabled", False):
        warning_messages.append(
            "Point-source exit-surface reconstruction is disabled; only the Riemann kernel was calculated."
        )
    warning_messages.append(
        "No finite/extended-source integration, detector propagation or pixel response was calculated."
    )
    run_status = "completed" if not warning_messages else "completed_with_warnings"
    quantitative_kernel_checks_pass = (
        resolution.status == "PASS_IDEAL_REFERENCE"
        and bragg_geometry.status == "PASS"
        and provenance_class.upper() != "DEMONSTRATION_ONLY"
    )
    summary = output_dir / "run_summary.json"
    summary.write_text(json.dumps({
        "status": run_status,
        "outputs": outputs,
        "numerical_status": resolution.status,
        "bragg_geometry_status": bragg_geometry.status,
        "configuration_provenance": provenance_class,
        "scientific_assessment": {
            "kernel_numerical_and_geometry_checks_pass": bool(quantitative_kernel_checks_pass),
            "detector_topograph_available": False,
            "point_source_exit_profile_requested": exit_profile_requested,
            "point_source_exit_profile_skipped": exit_profile_skipped,
            "quantitative_experimental_interpretation_allowed": False,
            "note": (
                "Passing the built-in ideal-limit and geometry checks is necessary but not sufficient "
                "for experimental validation. Crystal susceptibilities, FEM field accuracy, source, "
                "detector and boundary conditions require independent validation."
            ),
        },
        "warnings": warning_messages,
        "interpretation": (
            "The Riemann-function output is an intermediate TT kernel, not a detector intensity topograph. "
            "Use numerical_diagnostics.json and the scientific_assessment before interpreting its map."
        ),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    outputs["summary"] = str(summary)
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="JSON config for one FEM VTK + TT run")
    args = parser.parse_args(argv)
    outputs = run_config(args.config)
    print("Takagi--Taupin calculation completed (inspect numerical diagnostics before interpretation).")
    for key, value in outputs.items():
        print(f"{key}: {value}")
    summary_path = Path(outputs["summary"])
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for warning in summary.get("warnings", []):
        print(f"WARNING: {warning}")
    print(f"Numerical status: {summary.get('numerical_status', 'unknown')}")
    print(f"Bragg geometry status: {summary.get('bragg_geometry_status', 'unknown')}")
    assessment = summary.get("scientific_assessment", {})
    print(
        "Kernel numerical+geometry checks: "
        + ("PASS" if assessment.get("kernel_numerical_and_geometry_checks_pass") else "NOT PASSED")
    )
    print("Detector topograph available: no (not implemented in this run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
