from __future__ import annotations

"""Standalone entry point for the θ(ω) geometry analysis workbench."""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("QT_API", "pyqt6")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping  # noqa: E402
from roc_mcs.diffraction_geometry.theta_omega import (  # noqa: E402
    calculate_theta_omega,
    pair_spectral_bragg_roots,
    theta_omega_summary,
)

DEFAULT_CONFIG = ROOT / "config" / "instrument_kinematics_nominal.json"


def _read_mapping(path: Path) -> dict:
    payload = json.loads(path.expanduser().read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Конфигурация должна содержать JSON-объект")
    return payload


def _load_geometry(path: Path, *, disable_monochromator: bool = False):
    payload = _read_mapping(path)
    if disable_monochromator:
        payload["monochromator_enabled"] = False
    geometry, notices = geometry_from_mapping(payload)
    return geometry, notices


def _write_csv(path: Path, analysis) -> None:
    columns = ["omega_readout_deg", "omega_model_deg"]
    arrays = [analysis.omega_readout_deg, analysis.omega_model_deg]
    for index, branch in enumerate(analysis.branches, start=1):
        prefix = f"line{index}_{branch.name.replace(' ', '_')}"
        columns.extend((
            f"{prefix}_theta_geom_deg", f"{prefix}_theta_bragg_deg",
            f"{prefix}_detuning_arcsec", f"{prefix}_dtheta_domega",
            f"{prefix}_domega_dtheta", f"{prefix}_signed_projection",
        ))
        theta_b = (
            [branch.theta_bragg_deg] * len(analysis.omega_readout_deg)
            if branch.theta_bragg_deg is not None
            else [float("nan")] * len(analysis.omega_readout_deg)
        )
        arrays.extend((
            branch.theta_geom_deg, theta_b, branch.detuning_arcsec,
            branch.dtheta_domega, branch.domega_dtheta, branch.signed_projection,
        ))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        handle.write(f"# hkl={analysis.hkl}; d_A={analysis.d_spacing_A:.12g}\n")
        handle.write(
            f"# omega_zero_readout_deg={analysis.omega_zero_readout_deg}; "
            f"encoder_sign={analysis.encoder_sign}\n"
        )
        for index, branch in enumerate(analysis.branches, start=1):
            handle.write(
                f"# line{index}={branch.name}; lambda_A={branch.wavelength_A:.12g}; "
                f"thetaB_deg={branch.theta_bragg_deg}; direction_LAB={branch.direction_lab}; "
                f"A={branch.projection_offset_A:.12g}; "
                f"B={branch.projection_cos_coefficient_B:.12g}; "
                f"D={branch.projection_sin_coefficient_D:.12g}; "
                f"C={branch.harmonic_amplitude_C:.12g}; "
                f"Gamma_omega_deg={branch.phase_gamma_model_deg}; "
                f"sample_intercept_LAB_mm={branch.sample_intercept_lab_mm}\n"
            )
        for pair in pair_spectral_bragg_roots(analysis):
            handle.write(
                f"# doublet_root_pair: sign={pair.projection_sign}; "
                f"first={pair.first_branch_name}@{pair.omega_first_readout_deg:.12g}deg; "
                f"second={pair.second_branch_name}@{pair.omega_second_readout_deg:.12g}deg; "
                f"delta_second_minus_first_arcsec={pair.delta_omega_second_minus_first_arcsec:.12g}\n"
            )
        writer = csv.writer(handle, delimiter=";")
        writer.writerow(columns)
        writer.writerows(zip(*arrays))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Строгий расчёт геометрического угла Брэгга θ как функции энкодера ω"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="JSON-конфигурация ROC-MCS (по умолчанию nominal)")
    parser.add_argument("--self-test", action="store_true",
                        help="Проверить математическое ядро с одним прямым пучком LAB +X")
    parser.add_argument("--check-config", action="store_true",
                        help="Проверить конфигурацию, включая трассировку Si-монохроматора")
    parser.add_argument("--export-csv", type=Path, default=None,
                        help="Выполнить расчёт без GUI и записать таблицу CSV")
    args = parser.parse_args(argv)

    try:
        if args.self_test:
            geometry, _ = _load_geometry(args.config, disable_monochromator=True)
            analysis = calculate_theta_omega(
                geometry,
                omega_start_deg=float(geometry.omega_deg) - 5.0,
                omega_stop_deg=float(geometry.omega_deg) + 5.0,
                sample_count=1001,
            )
            if len(analysis.branches) != 1:
                raise RuntimeError("Self-test ожидал один монохроматический луч")
            branch = analysis.branches[0]
            if not all(map(lambda value: value == value, branch.theta_geom_deg[::100])):
                raise RuntimeError("θgeom содержит неконечные значения")
            print("OK: theta(omega) core; один LAB +X луч; массивы и метрики конечны.")
            print(theta_omega_summary(analysis))
            return 0

        geometry, notices = _load_geometry(args.config)
        if notices:
            for notice in notices:
                print(f"NOTICE: {notice}")
        omega_start = float(geometry.omega_deg) - 5.0
        omega_stop = float(geometry.omega_deg) + 5.0
        analysis = calculate_theta_omega(
            geometry,
            omega_start_deg=omega_start,
            omega_stop_deg=omega_stop,
            sample_count=1001,
        )
        if args.check_config:
            print(f"OK: конфигурация {args.config} валидна; геометрия входных лучей рассчитана.")
            print(theta_omega_summary(analysis))
            return 0
        if args.export_csv is not None:
            _write_csv(args.export_csv.expanduser(), analysis)
            print(f"CSV создан: {args.export_csv.expanduser()}")
            print(theta_omega_summary(analysis))
            return 0

        from roc_mcs.gui.theta_omega_analysis.window import run_window
        return int(run_window(args.config))
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
