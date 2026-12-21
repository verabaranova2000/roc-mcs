#!/usr/bin/env python
"""Run the Carvalho--Epelboin Riemann solver on an existing FEM VTK result.

This produces a Riemann-function diagnostic map and, optionally, a single
point-source Laue exit-surface profile. It does NOT claim to produce an
extended-source detector topograph.
"""
from __future__ import annotations

import argparse
import json
import math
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
    derive_tt_geometry_from_instrument_kinematics,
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


def _load_json_object(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {label} JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} JSON root must be an object: {path}")
    return value


def _resolve_instrument_geometry(cfg: dict, config_base: Path, input_vtk: Path):
    """Resolve legacy explicit vectors or the authoritative IK↔FEM bridge."""
    geometry_cfg = cfg["geometry"]
    physics_cfg = cfg["physics"]
    source_cfg = cfg.get("geometry_source")

    if source_cfg is None:
        # Backwards compatibility for older standalone TT configurations.
        U = np.asarray(geometry_cfg["body_to_crystal"], dtype=np.float64)
        beam_crystal = TTBeamGeometry(
            direction_s0=np.asarray(geometry_cfg["direction_s0_crystal"], dtype=float),
            direction_sh=np.asarray(geometry_cfg["direction_sh_crystal"], dtype=float),
            H_angular_per_m=np.asarray(geometry_cfg["H_angular_per_m_crystal"], dtype=float),
            frame="crystal",
        )
        return U, beam_crystal, float(physics_cfg["energy_eV"]), float(
            physics_cfg["theta_bragg_rad"]
        ), None

    if not isinstance(source_cfg, dict):
        raise ValueError("geometry_source must be a JSON object")
    source_type = str(source_cfg.get("type", "")).strip().lower()
    if source_type != "instrument_kinematics":
        raise ValueError(
            "Unsupported geometry_source.type; expected 'instrument_kinematics'"
        )

    instrument_value = source_cfg.get("instrument_kinematics_config")
    if not instrument_value:
        raise ValueError(
            "geometry_source.instrument_kinematics_config is required for "
            "Instrument Kinematics geometry"
        )
    instrument_path = _resolve(config_base, str(instrument_value))
    if not instrument_path.is_file():
        raise FileNotFoundError(
            f"Instrument Kinematics configuration not found: {instrument_path}"
        )

    fem_metadata_value = source_cfg.get("fem_metadata")
    fem_metadata_path = (
        _resolve(config_base, str(fem_metadata_value))
        if fem_metadata_value
        else input_vtk.parent / "model_metadata.json"
    ).resolve()
    if not fem_metadata_path.is_file():
        raise FileNotFoundError(
            "FEM metadata is required to bind TT to the exact FEM orientation. "
            f"Expected model_metadata.json at: {fem_metadata_path}. "
            "The pipeline will not fall back to an identity/config-only matrix."
        )

    instrument_mapping = _load_json_object(instrument_path, "Instrument Kinematics")
    fem_metadata = _load_json_object(fem_metadata_path, "FEM metadata")
    fem_matrix = fem_metadata.get("body_to_crystal")
    if fem_matrix is None:
        raise ValueError(
            f"FEM metadata {fem_metadata_path} does not contain top-level 'body_to_crystal'"
        )

    imported = derive_tt_geometry_from_instrument_kinematics(
        instrument_mapping,
        fem_matrix,
        orientation_tolerance=float(source_cfg.get("orientation_tolerance", 2.0e-8)),
    )

    # The monochromator and detector settings do not define the selected
    # specimen Bragg reflection; the wavelength/hkl/azimuth in Instrument
    # Kinematics do.  Refuse a stale independent TT energy or theta value.
    energy_from_config = physics_cfg.get("energy_eV")
    energy_tolerance = float(source_cfg.get("energy_match_relative_tolerance", 1.0e-5))
    if not math.isfinite(energy_tolerance) or energy_tolerance <= 0.0:
        raise ValueError("energy_match_relative_tolerance must be finite and positive")
    if energy_from_config is not None:
        energy_from_config = float(energy_from_config)
        if not math.isfinite(energy_from_config) or energy_from_config <= 0.0:
            raise ValueError("physics.energy_eV must be finite and positive when provided")
        relative_energy_delta = abs(energy_from_config - imported.energy_eV) / imported.energy_eV
        if relative_energy_delta > energy_tolerance:
            raise ValueError(
                "TT physics.energy_eV disagrees with Instrument Kinematics wavelength: "
                f"relative difference={relative_energy_delta:.6g} > {energy_tolerance:.6g}. "
                "Update diffraction_wavelength_A in the Instrument Kinematics config "
                "or remove the independent TT energy value."
            )

    theta_from_config = physics_cfg.get("theta_bragg_rad")
    theta_tolerance = float(source_cfg.get("theta_match_tolerance_rad", 1.0e-7))
    if not math.isfinite(theta_tolerance) or theta_tolerance <= 0.0:
        raise ValueError("theta_match_tolerance_rad must be finite and positive")
    if theta_from_config is not None:
        theta_from_config = float(theta_from_config)
        if not math.isfinite(theta_from_config):
            raise ValueError("physics.theta_bragg_rad must be finite when provided")
        theta_delta = abs(theta_from_config - imported.theta_bragg_rad)
        if theta_delta > theta_tolerance:
            raise ValueError(
                "TT physics.theta_bragg_rad disagrees with the Bragg angle derived "
                f"from Instrument Kinematics by {theta_delta:.6g} rad. Remove the "
                "manual theta value; the imported reflection is authoritative."
            )

    # Stale manual vectors are a common source of mixed-frame geometry.  When
    # the automatic source is enabled, those values must not coexist with it.
    forbidden_manual = (
        "direction_s0_crystal", "direction_sh_crystal", "H_angular_per_m_crystal",
    )
    present_manual = [name for name in forbidden_manual if name in geometry_cfg]
    if present_manual:
        raise ValueError(
            "Do not combine geometry_source.type='instrument_kinematics' with "
            "manual geometry vectors: " + ", ".join(present_manual)
        )
    if "body_to_crystal" in geometry_cfg:
        configured_U = np.asarray(geometry_cfg["body_to_crystal"], dtype=np.float64)
        if configured_U.shape != (3, 3) or not np.allclose(
            configured_U, imported.body_to_crystal, atol=2.0e-8, rtol=0.0
        ):
            raise ValueError(
                "geometry.body_to_crystal conflicts with FEM/Instrument Kinematics. "
                "Remove this stale matrix; FEM metadata is authoritative."
            )

    beam_crystal = TTBeamGeometry(
        direction_s0=imported.direction_s0_crystal,
        direction_sh=imported.direction_sh_crystal,
        H_angular_per_m=imported.H_angular_per_m_crystal,
        frame="crystal",
    )
    source_details = {
        "type": "instrument_kinematics",
        "frame_convention": {
            "vector_convention": "column vectors",
            "body_to_crystal": "crystal_components = body_to_crystal @ body_components",
            "crystal_to_lab": "lab_components = crystal_to_lab @ crystal_components",
            "body_to_lab": "body_to_lab = crystal_to_lab @ body_to_crystal",
            "crystal_to_body_transform": "body_components = body_to_crystal.T @ crystal_components",
        },
        "units": {
            "beam_directions": "dimensionless unit vectors",
            "H_angular_per_m": "rad/m (magnitude 2*pi/d)",
            "wavelength": "angstrom",
            "d_spacing": "angstrom",
            "energy": "eV",
            "theta_bragg": "radian and degree",
        },
        "instrument_kinematics_config": str(instrument_path),
        "fem_metadata": str(fem_metadata_path),
        "orientation_source": "FEM model_metadata.json, cross-checked against Instrument Kinematics",
        "orientation_max_abs_difference": imported.orientation_max_abs_difference,
        "body_to_crystal": imported.body_to_crystal.tolist(),
        "crystal_to_lab": imported.crystal_to_lab.tolist(),
        "body_to_lab": imported.body_to_lab.tolist(),
        "hkl": list(imported.hkl),
        "wavelength_A": imported.wavelength_A,
        "energy_eV": imported.energy_eV,
        "d_spacing_A": imported.d_spacing_A,
        "theta_bragg_rad": imported.theta_bragg_rad,
        "theta_bragg_deg": math.degrees(imported.theta_bragg_rad),
        "detector_azimuth_deg": imported.detector_azimuth_deg,
        "diffraction_mode": imported.diffraction_mode,
        "direction_s0_crystal": imported.direction_s0_crystal.tolist(),
        "direction_sh_crystal": imported.direction_sh_crystal.tolist(),
        "H_angular_per_m_crystal": imported.H_angular_per_m_crystal.tolist(),
        # Persist both representations explicitly.  This makes it possible to
        # audit the exact frame transform without reconstructing the run.
        "direction_s0_body": (imported.body_to_crystal.T @ imported.direction_s0_crystal).tolist(),
        "direction_sh_body": (imported.body_to_crystal.T @ imported.direction_sh_crystal).tolist(),
        "H_angular_per_m_body": (
            imported.body_to_crystal.T @ imported.H_angular_per_m_crystal
        ).tolist(),
        "orientation_tolerance": float(source_cfg.get("orientation_tolerance", 2.0e-8)),
        "energy_match_relative_tolerance": energy_tolerance,
        "theta_match_tolerance_rad": theta_tolerance,
    }
    return (
        imported.body_to_crystal,
        beam_crystal,
        imported.energy_eV,
        imported.theta_bragg_rad,
        source_details,
    )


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
    physics_cfg = cfg["physics"]
    U, beam_crystal, energy_eV, theta_bragg_rad, geometry_source_details = (
        _resolve_instrument_geometry(cfg, base, input_vtk)
    )
    # Crystal vectors are rotated into the Body frame used by the FEM mesh.
    # This is the one and only point where the imported Body→Crystal matrix is
    # inverted: crystal columns become FEM Body components through U.T.
    beam = crystal_vectors_to_body(
        beam_crystal.direction_s0,
        beam_crystal.direction_sh,
        beam_crystal.H_angular_per_m,
        U,
    )

    physics = TTPhysics(
        energy_eV=float(energy_eV),
        chi_h=complex(*physics_cfg["chi_h_re_im"]),
        chi_minus_h=complex(*physics_cfg["chi_minus_h_re_im"]),
        theta_bragg_rad=float(theta_bragg_rad),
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
        "beam_s0_crystal": beam_crystal.direction_s0.tolist(),
        "beam_sh_crystal": beam_crystal.direction_sh.tolist(),
        "H_angular_per_m_crystal": beam_crystal.H_angular_per_m.tolist(),
        "beam_s0_body": beam.direction_s0.tolist(),
        "beam_sh_body": beam.direction_sh.tolist(),
        "H_angular_per_m_body": beam.H_angular_per_m.tolist(),
        "body_to_crystal": U.tolist(),
        "geometry_source": geometry_source_details,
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
    if geometry_source_details is not None:
        instrument_geometry_path = output_dir / "instrument_geometry.json"
        instrument_geometry_path.write_text(
            json.dumps(geometry_source_details, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        outputs["instrument_geometry"] = str(instrument_geometry_path)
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
        "geometry_source": geometry_source_details,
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
