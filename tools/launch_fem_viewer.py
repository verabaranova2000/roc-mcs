from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def _find_paraview(explicit: Path | None = None) -> str | None:
    if explicit is not None:
        candidate = explicit.expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"ParaView executable does not exist: {candidate}")
        return str(candidate)

    found = shutil.which("paraview") or shutil.which("paraview.exe")
    if found:
        return found

    if os.name == "nt":
        roots = (Path(os.environ.get("ProgramFiles", r"C:\Program Files")),
                 Path(os.environ.get("ProgramW6432", r"C:\Program Files")))
        candidates = []
        for root in roots:
            candidates.extend(root.glob("ParaView*/bin/paraview.exe"))
            candidates.extend(root.glob("Kitware/ParaView*/bin/paraview.exe"))
        if candidates:
            return str(sorted(set(candidates), key=lambda p: p.stat().st_mtime, reverse=True)[0])
    return None


def open_vtk_file(path: Path | str, explicit_executable: Path | None = None) -> None:
    vtk_path = Path(path).expanduser().resolve()
    if not vtk_path.is_file():
        raise FileNotFoundError(f"VTK result file not found: {vtk_path}")
    if vtk_path.suffix.lower() not in {".vtk", ".vtu", ".vtp", ".vts", ".vtr"}:
        raise ValueError(f"Unsupported VTK file extension: {vtk_path.suffix}")

    executable = _find_paraview(explicit_executable)
    if executable:
        subprocess.Popen([executable, str(vtk_path)])
        return

    if os.name == "nt" and hasattr(os, "startfile"):
        os.startfile(str(vtk_path))  # type: ignore[attr-defined]
        return

    raise RuntimeError(
        "ParaView executable was not found. Add its bin directory to PATH or pass "
        "--paraview /path/to/paraview."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Open an FEM VTK result in ParaView.")
    parser.add_argument("file", nargs="?", type=Path, help="VTK file to open")
    parser.add_argument("--latest", type=Path, help="Open the newest .vtk file under this directory")
    parser.add_argument("--paraview", type=Path, default=None, help="Explicit ParaView executable")
    args = parser.parse_args(argv)

    if (args.file is None) == (args.latest is None):
        parser.error("provide exactly one VTK file or --latest directory")
    path = args.file
    if args.latest is not None:
        if not args.latest.is_dir():
            parser.error(f"not a directory: {args.latest}")
        files = sorted(args.latest.rglob("*.vtk"), key=lambda item: item.stat().st_mtime)
        if not files:
            parser.error(f"no .vtk results found under {args.latest}")
        path = files[-1]
    try:
        open_vtk_file(path, args.paraview)
    except Exception as exc:
        print(f"Could not open VTK result: {exc}", file=sys.stderr)
        return 2
    print(f"Opened: {path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
