from __future__ import annotations

"""CLI entry point for the ROC-MCS instrument-kinematics workbench."""

import argparse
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

from roc_mcs.diffraction_geometry.instrument_kinematics import (  # noqa: E402
    InstrumentGeometry,
    self_test,
)
from roc_mcs.diffraction_geometry.silicon_monochromator import (  # noqa: E402
    trace_silicon_bragg_monochromator,
)

DEFAULT_CONFIG = ROOT / "config" / "instrument_kinematics_nominal.json"


def _load_config(path: Path) -> InstrumentGeometry:
    data = json.loads(path.expanduser().read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Файл конфигурации должен содержать JSON-объект с параметрами геометрии.")
    geometry = InstrumentGeometry(**data)
    geometry.validate()
    return geometry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Параметрическая геометрия установки ROC-MCS: четыре независимых вида A/B/C/3D"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="JSON-конфигурация геометрии")
    parser.add_argument("--export-png", type=Path, default=None,
                        help="Экспортировать компоновку A/B/C/3D в PNG без запуска GUI")
    parser.add_argument("--self-test", action="store_true",
                        help="Проверить геометрические инварианты без запуска GUI")
    args = parser.parse_args(argv)

    try:
        if args.self_test:
            self_test()
            mono = trace_silicon_bragg_monochromator(beam_point=(0.0, 0.0, 0.0), hkl="400")
            if not all(abs(a - b) < 1e-10 for a, b in zip(
                mono.exit_direction_kalpha1, (1.0, 0.0, 0.0)
            )):
                raise RuntimeError("Kα₁ монохроматора Si(400) не совпадает с LAB +X")
            if abs(mono.exit_endpoint_kalpha1[2]) > 1e-10:
                raise RuntimeError("Kα₁ не приходит в прежнюю опорную точку X=0")
            if not mono.exit_separation_arcsec < 0.0:
                raise RuntimeError("Знак углового расхождения Kα₂ не соответствует конвенции X–Z")
            print("OK: ось столика остаётся горизонтальной при ψ и ω; ΔZ=0.")
            print("OK: нижняя грань образца совпадает с верхней плоскостью столика.")
            print("OK: кольцо, столик и образец сохраняют взаимные расстояния как одно жёсткое тело.")
            print("OK: матрицы вращения ортогональны; det(R)=+1.")
            print(
                "OK: Si(400), Mo Kα — "
                f"θB1={mono.theta_kalpha1_deg:.8f}°, "
                f"θB2={mono.theta_kalpha2_deg:.8f}°, "
                f"Kα₂−Kα₁={mono.exit_separation_arcsec:.4f}″."
            )
            return 0

        geometry = _load_config(args.config)
        if args.export_png is not None:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from roc_mcs.gui.app_settings import load_settings
            from roc_mcs.gui.instrument_kinematics.plotting import make_figure

            theme = str(load_settings().get("theme", "dark")).strip().lower()
            if theme not in {"light", "dark"}:
                theme = "dark"
            target = args.export_png.expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            figure = make_figure(geometry, theme=theme)
            FigureCanvasAgg(figure)
            figure.savefig(target, dpi=180, facecolor=figure.get_facecolor())
            figure.clear()
            print(f"Схема записана: {target}")
            return 0

        try:
            from roc_mcs.gui.instrument_kinematics.window import run_window
        except ImportError as exc:
            print(
                "Для интерактивного окна требуются PyQt6 и Matplotlib.\n"
                f"Подробности: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 2
        return run_window(geometry, args.config, argv=sys.argv[:1])

    except Exception as exc:
        print(f"Ошибка геометрии установки: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
