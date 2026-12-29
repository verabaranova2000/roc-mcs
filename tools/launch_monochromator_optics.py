from __future__ import annotations

"""Standalone entry point for the monochromator optics workbench."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("QT_API", "pyqt6")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

from roc_mcs.monochromator_optics.model import (  # noqa: E402
    MonochromatorOpticsConfig,
    calculate_optics,
    config_from_installation_mappings,
)
from roc_mcs.monochromator_optics.plotting import export_optics_png  # noqa: E402

DEFAULT_CONFIG = ROOT / "config" / "monochromator_optics_nominal.json"
INSTALLATION_CONFIG = ROOT / "config" / "instrument_kinematics_nominal.json"


def load_config(path: Path) -> MonochromatorOpticsConfig:
    data = json.loads(path.expanduser().read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Файл конфигурации должен содержать JSON-объект")
    installation_data = json.loads(INSTALLATION_CONFIG.read_text(encoding="utf-8-sig"))
    if not isinstance(installation_data, dict):
        raise ValueError("Файл фиксированной геометрии должен содержать JSON-объект")
    return config_from_installation_mappings(data, installation_data)


def self_test(config: MonochromatorOpticsConfig) -> None:
    result = calculate_optics(config)
    trace = result.bragg_trace
    if not np.allclose(trace.exit_direction_kalpha1, (1.0, 0.0, 0.0), atol=1e-10):
        raise RuntimeError("Опорный луч Kα₁ должен выходить строго по LAB +X")
    if not np.allclose(trace.reflection_point_kalpha1, (0.0, 0.0, 0.0), atol=1e-10):
        raise RuntimeError("Внутренний оптический datum отражения Kα₁ потерял начало координат")
    for ray in result.rays:
        for name in ("source_point", "crystal_point", "direction", "slit_point", "reference_point"):
            value = np.asarray(getattr(ray, name), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise RuntimeError(f"{ray.name}: поле {name} содержит некорректные координаты")
        if abs(float(np.linalg.norm(ray.direction)) - 1.0) > 1e-10:
            raise RuntimeError(f"{ray.name}: направление луча не нормировано")
        if not np.isfinite(ray.tube_clearance_mm):
            raise RuntimeError(f"{ray.name}: зазор в коллиматоре не является конечным")
    if not math_is_positive(result.focal_spot_short_mm, result.focal_spot_long_mm):
        raise RuntimeError("Проекция фокального пятна должна иметь положительные размеры")
    if config.roll_deg == 90.0:
        separation = np.asarray(result.sample_plane_separation_mm)
        if abs(float(separation[2])) > 1e-7:
            raise RuntimeError("При roll=+90° дисперсия должна находиться в плоскости X–Y")
    print("OK: конфигурация валидна; центральная геометрия Si Bragg завершена.")
    print(f"OK: Si{trace.hkl} · θB(Kα₁)={trace.theta_kalpha1_deg:.8f}° · "
          f"θB(Kα₂)={trace.theta_kalpha2_deg:.8f}°.")
    print(f"OK: Δθ(Kα₂−Kα₁)={result.angular_separation_arcsec:.4f} arcsec; "
          f"ΔR на опорной плоскости={np.linalg.norm(result.sample_plane_separation_mm):.6f} мм.")
    for ray in result.rays:
        print(f"OK: {ray.name}: щель={ray.passes_slit}, коллиматор={ray.passes_collimator}, "
              f"зазор={ray.tube_clearance_mm:.4f} мм.")
    if result.finite_beam is not None:
        print("OK: конечный фокус и Darwin-модель рассчитаны для обеих линий.")
        for bundle in result.finite_beam.bundles:
            if not np.isfinite(bundle.weights).all() or np.any(bundle.weights < 0.0):
                raise RuntimeError(f"{bundle.name}: некорректные веса Sobol-выборки")
            if not np.isclose(float(np.sum(bundle.weights)), 1.0, atol=1e-10):
                raise RuntimeError(f"{bundle.name}: веса локального углового окна не нормированы")
            if not np.isfinite(bundle.exit_directions).all():
                raise RuntimeError(f"{bundle.name}: конечная трассировка содержит NaN/Inf")
            print(f"OK: {bundle.name}: Darwin σ/π = "
                  f"{bundle.darwin_sigma_halfwidth_arcsec:.4f}/"
                  f"{bundle.darwin_pi_halfwidth_arcsec:.4f} arcsec; "
                  f"после щели = {bundle.fraction_of_reflected_after_slit:.4%} "
                  f"± {bundle.fraction_of_reflected_after_slit_standard_error:.3%}; "
                  f"после системы = {bundle.fraction_of_reflected_after_system:.4%} "
                  f"± {bundle.fraction_of_reflected_after_system_standard_error:.3%}.")
    print("NOTE: throughput is relative to the configured local angular window, not absolute tube flux.")
    print("NOTE: ± values are replicate-based randomized-QMC standard errors, not total physical uncertainty.")


def math_is_positive(*values: float) -> bool:
    return all(float(value) > 0.0 and np.isfinite(float(value)) for value in values)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Отдельная модель монохроматора ROC-MCS: конечный фокус, Darwin-отражение, щель и выходной коллиматор Mo Kα"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="JSON-конфигурация оптической и механической модели")
    parser.add_argument("--self-test", action="store_true",
                        help="Проверить численные инварианты без запуска GUI")
    parser.add_argument("--export-png", type=Path, default=None,
                        help="Сохранить три ортогональные проекции A/B/C в PNG без запуска GUI")
    parser.add_argument("--check-config", action="store_true",
                        help="Проверить JSON/параметры без запуска GUI и расчёта xraylib")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
        if args.check_config:
            print(f"OK: {args.config} · параметры и геометрические ограничения валидны.")
            return 0
        if args.self_test:
            self_test(config)
            return 0
        if args.export_png is not None:
            result = calculate_optics(config)
            args.export_png.expanduser().parent.mkdir(parents=True, exist_ok=True)
            export_optics_png(result, str(args.export_png.expanduser()))
            print(f"PNG создан: {args.export_png.expanduser()}")
            return 0

        from roc_mcs.gui.monochromator_optics.window import run_window
        return int(run_window(config))
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
