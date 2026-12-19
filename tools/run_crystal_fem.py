from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from roc_mcs.mechanics.linear_elasticity import load_config_json  # noqa: E402
from roc_mcs.mechanics.sfepy_backend import solve_block_compression  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Solve a 3-D anisotropic crystal block under uniform face pressure (SfePy)."
    )
    parser.add_argument(
        "--config", type=Path,
        default=ROOT / "config" / "crystal_mechanics_default.json",
        help="Path to model JSON configuration.",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "crystal_mechanics",
        help="Directory for VTK and metadata outputs.",
    )
    parser.add_argument(
        "--linear-solver",
        choices=("ls.scipy_superlu", "ls.auto_direct", "ls.scipy_umfpack", "ls.mumps"),
        default=None,
        help="SfePy linear solver backend (overrides the solver stored in the JSON configuration).",
    )
    parser.add_argument("--open", action="store_true", help="Open the result in ParaView after solving.")
    parser.add_argument("--paraview", type=Path, default=None, help="Explicit path to paraview.exe / paraview executable.")
    args = parser.parse_args(argv)

    try:
        config_payload = json.loads(args.config.read_text(encoding="utf-8-sig"))
        config = load_config_json(args.config)
        configured_solver = config_payload.get("solver", {}).get("linear", "ls.scipy_superlu")
        linear_solver = args.linear_solver or configured_solver
        if linear_solver not in {"ls.scipy_superlu", "ls.auto_direct", "ls.scipy_umfpack", "ls.mumps"}:
            raise ValueError(f"Unsupported linear solver in configuration: {linear_solver!r}")
        output_dir = args.output.resolve()
        print("Validated FEM configuration:")
        print(json.dumps(config.to_metadata(), ensure_ascii=False, indent=2))
        vtk_path = solve_block_compression(config, output_dir, verbose=True, linear_solver=linear_solver)
        metadata_path = output_dir / "model_metadata.json"
        metadata = config.to_metadata()
        metadata["provenance"] = config_payload.get("provenance", {})
        metadata["boundary_conditions"] = config_payload.get("boundary_conditions", {})
        metadata["solver"] = {"linear": linear_solver}
        metadata["configuration_file"] = str(args.config.resolve())
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nFEM result: {vtk_path}")
        print(f"Metadata:   {metadata_path}")
    except Exception as exc:
        print(f"FEM calculation failed: {exc}", file=sys.stderr)
        print("Full Python traceback:", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 2

    if args.open:
        from launch_fem_viewer import open_vtk_file
        try:
            open_vtk_file(vtk_path, explicit_executable=args.paraview)
        except Exception as exc:
            print(f"Result was calculated, but ParaView could not be launched: {exc}", file=sys.stderr)
            print(f"Open this file manually: {vtk_path}", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
