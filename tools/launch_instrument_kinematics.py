from __future__ import annotations

"""CLI entry point for the ROC-MCS instrument-kinematics workbench."""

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

from roc_mcs.diffraction_geometry.instrument_kinematics import (  # noqa: E402
    InstrumentGeometry,
    geometry_from_mapping,
    incident_beam_point,
    self_test,
)
from roc_mcs.diffraction_geometry.silicon_monochromator import (  # noqa: E402
    trace_silicon_bragg_monochromator,
)
from roc_mcs.diffraction_geometry.detector_assembly import (  # noqa: E402
    detector_alignment_for_beam,
    detector_assembly_geometry,
)

DEFAULT_CONFIG = ROOT / "config" / "instrument_kinematics_nominal.json"


def _load_config(path: Path, *, with_notices: bool = False):
    data = json.loads(path.expanduser().read_text(encoding="utf-8-sig"))
    geometry, notices = geometry_from_mapping(data)
    return (geometry, notices) if with_notices else geometry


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
            mono_reference = InstrumentGeometry()
            beam_reference = incident_beam_point(mono_reference)
            mono = trace_silicon_bragg_monochromator(beam_point=beam_reference, hkl="400")
            if not all(abs(a - b) < 1e-10 for a, b in zip(
                mono.exit_direction_kalpha1, (1.0, 0.0, 0.0)
            )):
                raise RuntimeError("Kα₁ монохроматора Si(400) не совпадает с LAB +X")
            if abs(mono.exit_endpoint_kalpha1[2] - beam_reference[2]) > 1e-10:
                raise RuntimeError("Kα₁ не сохраняет высоту центральной линии пучка в LAB")
            if not mono.exit_separation_arcsec < 0.0:
                raise RuntimeError("Знак углового расхождения Kα₂ не соответствует конвенции X–Z")
            mono_rolled = trace_silicon_bragg_monochromator(
                beam_point=beam_reference, hkl="400", roll_deg=90.0,
            )
            if not np.allclose(mono_rolled.exit_direction_kalpha1, (1.0, 0.0, 0.0), atol=1e-11):
                raise RuntimeError("Поворот монохроматора изменил опорное направление Kα₁")
            if not (mono_rolled.sample_plane_separation_mm[1] > 0.0
                    and abs(mono_rolled.sample_plane_separation_mm[2]) < 1e-9):
                raise RuntimeError("Поворот +90° не перенёс дисперсию Kα₂ в горизонтальную координату Y")
            if np.allclose(mono_rolled.source_point, mono.source_point, atol=1e-10):
                raise RuntimeError("При повороте монохроматора источник не был согласованно перемещён")
            print("OK: LAB Z=0 проходит по верхней поверхности цилиндра ω; падающий пучок задан на высоте hω.")
            print("OK: ось столика остаётся горизонтальной при ψ и ω; ΔZ=0.")
            print("OK: геометрия Si и углы Брэгга рассчитаны через xraylib.")
            print("OK: roll=+90° сохраняет Kα₁ вдоль +X, переводит Kα₂-смещение в +Y и согласованно перемещает источник.")
            print("OK: нижняя грань образца совпадает с верхней плоскостью верхней шайбы.")
            print("OK: кольцо, связь, столик, шайбы и образец сохраняют взаимные расстояния как одно жёсткое тело.")
            print("OK: поперечный ход s⊥ переносит весь носитель без изменения ориентации; ось хода горизонтальна и перпендикулярна оси ψ.")
            print("OK: LAB-пучок, вертикальная ось ω через центр цилиндра и независимый детектор не следуют за поперечным ходом.")
            print("OK: матрицы вращения ортогональны; det(R)=+1.")
            print(
                "OK: Si(400), Mo Kα — "
                f"θB1={mono.theta_kalpha1_deg:.8f}°, "
                f"θB2={mono.theta_kalpha2_deg:.8f}°, "
                f"Kα₂−Kα₁={mono.exit_separation_arcsec:.4f}″; "
                f"a(Si)={mono.lattice_parameter_angstrom:.9f} Å ({mono.cell_source})."
            )

            detector = InstrumentGeometry(detector_enabled=True)
            detector.validate()
            detector_parts = detector_assembly_geometry(detector)
            if abs(detector_parts.scale_radius_mm-detector.omega_stage_radius_mm) > 1e-12:
                raise RuntimeError("Радиус нижней шкалы детектора не совпадает с радиусом ступени ω")
            if not all(abs(a-b) < 1e-12 for a, b in zip(
                detector_parts.axis_point,
                (detector.omega_eccentricity_x_mm, detector.omega_eccentricity_y_mm,
                 0.0),
            )):
                raise RuntimeError("Ось детектора не совпадает с LAB-осью aω")
            if abs(detector_parts.riser_top[2]-detector_parts.active_center[2]) > 1e-12:
                raise RuntimeError("Вертикальная стойка не доходит до центра матрицы")
            arm_start_radius = float(np.dot(
                detector_parts.arm_start-detector_parts.axis_point,
                detector_parts.radial,
            ))
            expected_arm_start_radius = (
                detector_parts.scale_radius_mm
                + detector.detector_scale_mount_depth_mm
                - detector.detector_scale_mount_embed_mm
            )
            if abs(arm_start_radius-expected_arm_start_radius) > 1e-10:
                raise RuntimeError(
                    "Горизонтальная балка должна начинаться на наружной грани бокового крепления шкального цилиндра"
                )
            if arm_start_radius <= detector_parts.scale_radius_mm:
                raise RuntimeError("Горизонтальная балка ошибочно начинается внутри шкального цилиндра")
            detector_gamma, detector_dz = detector_alignment_for_beam(detector)
            detector.detector_angle_deg = detector_gamma
            detector.detector_vertical_offset_mm = detector_dz
            aligned = detector_assembly_geometry(detector)
            if abs(aligned.active_center[1]) > 1e-9 or abs(
                aligned.active_center[2] - incident_beam_point(detector)[2]
            ) > 1e-9:
                raise RuntimeError("Автовыравнивание детектора не совмещает центр матрицы с центральным пучком")
            detector_moved = InstrumentGeometry(**{
                **detector.__dict__, "omega_deg": 71.0, "psi_deg": -33.0,
            })
            moved_parts = detector_assembly_geometry(detector_moved)
            if not all(abs(a-b) < 1e-12 for a, b in zip(
                aligned.active_center, moved_parts.active_center,
            )):
                raise RuntimeError("Детектор ошибочно зависит от углов ω или ψ")
            print("OK: детектор — отдельная сборка с осью, совпадающей с aω; привод независим от ω/ψ.")
            print("OK: радиальная балка соединена с наружной боковой поверхностью нижней шкалы через монтажный башмак.")
            print("OK: Г-образная опора доходит до центра матрицы; вертикальная стойка остаётся над балкой.")
            print("OK: геометрическое автоцентрирование матрицы на LAB-луче выполнено.")
            return 0

        geometry, config_notices = _load_config(args.config, with_notices=True)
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
        return run_window(
            geometry, args.config, argv=sys.argv[:1],
            startup_notice="\n".join(config_notices) if config_notices else None,
        )

    except Exception as exc:
        print(f"Ошибка геометрии установки: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
