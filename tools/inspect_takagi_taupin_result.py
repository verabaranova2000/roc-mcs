#!/usr/bin/env python
"""Inspect an existing riemann_result.npz and write numerical-quality diagnostics."""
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

from roc_mcs.diffraction.takagi_taupin.diagnostics import (
    assess_bragg_geometry,
    assess_riemann_resolution,
)
from roc_mcs.diffraction.takagi_taupin.grid import CharacteristicGrid
from roc_mcs.diffraction.takagi_taupin.visualization import save_riemann_reference_comparison


def inspect(npz_path: Path, output_dir: Path) -> dict:
    with np.load(npz_path, allow_pickle=False) as data:
        s0 = np.asarray(data["s0_nodes_m"], dtype=np.float64)
        sh = np.asarray(data["sh_nodes_m"], dtype=np.float64)
        values = np.asarray(data["riemann"], dtype=np.complex128)
        W = np.asarray(data["W_cells"], dtype=np.complex128)
        valid_nodes = np.asarray(data["valid_nodes_mask"], dtype=bool)
        metadata = json.loads(str(data["metadata_json"].item()))
    if len(s0) < 2 or len(sh) < 2:
        raise ValueError("NPZ characteristic coordinate arrays must have at least two nodes")
    if not np.allclose(np.diff(s0), np.diff(s0)[0], rtol=1e-10, atol=1e-15):
        raise ValueError("This inspector expects a uniform s0 grid")
    if not np.allclose(np.diff(sh), np.diff(sh)[0], rtol=1e-10, atol=1e-15):
        raise ValueError("This inspector expects a uniform sh grid")
    grid = CharacteristicGrid(len(s0)-1, len(sh)-1, float(s0[1]-s0[0]), float(sh[1]-sh[0]))
    G_data = metadata.get("coupling_G_per_m2")
    if not isinstance(G_data, list) or len(G_data) != 2:
        raise ValueError("NPZ metadata does not contain coupling_G_per_m2 [real, imag]")
    G = complex(float(G_data[0]), float(G_data[1]))
    resolution = assess_riemann_resolution(grid, G, W, values, valid_nodes)

    geometry = None
    physics = metadata.get("physics", {})
    if all(key in metadata for key in ("beam_s0_body", "beam_sh_body", "H_angular_per_m_body")):
        geometry = assess_bragg_geometry(
            energy_eV=float(physics["energy_eV"]),
            direction_s0=np.asarray(metadata["beam_s0_body"], dtype=float),
            direction_sh=np.asarray(metadata["beam_sh_body"], dtype=float),
            H_angular_per_m=np.asarray(metadata["H_angular_per_m_body"], dtype=float),
            theta_bragg_rad=float(physics["theta_bragg_rad"]),
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_npz": str(npz_path.resolve()),
        "result_kind": metadata.get("result_kind", "unknown"),
        "resolution": resolution.to_dict(),
        "bragg_geometry": geometry.to_dict() if geometry else None,
        "source_metadata": metadata,
    }
    (output_dir / "result_analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if resolution.analytic_reference.get("available"):
        # Lightweight object adapter expected by the plotting helper.
        from types import SimpleNamespace
        adapter = SimpleNamespace(
            coupling_G_per_m2=G,
            grid=grid,
            W_cells=W,
            values=values,
            valid_nodes_mask=valid_nodes,
        )
        save_riemann_reference_comparison(adapter, output_dir / "riemann_vs_ideal_reference.png")

    coupling_length = resolution.coupling["coupling_length_m"]
    coupling_length_text = "не определена (G=0)" if coupling_length is None else f"{coupling_length:.6g} м"
    lines = [
        "# Анализ результата Takagi–Taupin",
        "",
        f"Исходный NPZ: `{npz_path}`",
        "",
        f"**Численный статус:** `{resolution.status}`",
        "",
        "## Сетка и связь",
        "",
        f"- Узлов: {grid.n_s0 + 1} × {grid.n_sh + 1}; ячеек: {grid.n_s0} × {grid.n_sh}.",
        f"- Шаги: p = {grid.p:.6g} м, q = {grid.q:.6g} м.",
        f"- |G| = {abs(G):.6g} м⁻².",
        f"- G̃_cell = |G|pq/4 = {resolution.coupling['cell_coupling_abs_G_p_q_over_4']:.6g}.",
        f"- Длина связи 1/√|G| = {coupling_length_text}.",
        f"- Доля валидных узлов: {valid_nodes.mean():.3%}.",
        f"- Реальная валидная область FEM: s0 ≤ {resolution.grid['max_valid_s0_m']:.6g} м; sh ≤ {resolution.grid['max_valid_sh_m']:.6g} м.",
        f"- Масштаб при оси s0 по первой валидной строке: {resolution.coupling['near_axis_scale_s0_m']:.6g} м (p / scale = {resolution.coupling['p_over_near_axis_scale_s0']:.6g}).",
        f"- Масштаб при оси sh по первой валидной колонке: {resolution.coupling['near_axis_scale_sh_m']:.6g} м (q / scale = {resolution.coupling['q_over_near_axis_scale_sh']:.6g}).",
        "",
        "## Деформационный коэффициент",
        "",
        f"- max |Wψ| = {resolution.deformation['max_abs_W_per_m']:.6g} м⁻¹.",
        f"- max |p Wψ/2| = {resolution.deformation['max_abs_p_W_over_2']:.6g}.",
        f"- Считать W пренебрежимо малым для аналитического теста: {resolution.deformation['treated_as_negligible_for_analytic_reference']}.",
        "",
        "## Аналитическая проверка идеального предела",
        "",
    ]
    if resolution.analytic_reference.get("available"):
        ar = resolution.analytic_reference
        lines += [
            "Для практически нулевого W сравнение выполнено с `J0(2√(G s0 sh))`:",
            f"- max ошибка: {ar['max_abs_error']:.6g}.",
            f"- RMS ошибка: {ar['rms_abs_error']:.6g}.",
            f"- относительная L2 ошибка: {ar['relative_l2_error']:.6g}.",
            f"- max |v| (численно): {ar['max_abs_numeric']:.6g}.",
            f"- max |J0| (в валидной области): {ar['max_abs_reference']:.6g}.",
            f"- квантили |ошибки| (p50/p90/p95/p99): {ar['abs_error_percentiles_p50_p90_p95_p99']}.",
            f"- доля узлов с |ошибкой| > допуска: {ar['fraction_nodes_error_gt_tolerance']:.3%}.",
            f"- точка максимальной ошибки: s0={ar['max_error_location']['s0_m']:.6g} м, sh={ar['max_error_location']['sh_m']:.6g} м.",
            f"- численное/аналитическое значение в этой точке: {ar['max_error_location']['numeric_re']:.6g}+{ar['max_error_location']['numeric_im']:.6g}i / {ar['max_error_location']['reference']:.6g}.",
            f"- критерий max ошибки ≤ {ar['tolerance_abs']}: **{'ПРОЙДЕН' if ar['passed'] else 'НЕ ПРОЙДЕН'}**.",
        ]
        lines += ["", "Сравнение: `riemann_vs_ideal_reference.png`."]
    else:
        lines.append("Аналитическое сравнение недоступно: W не мал или G не является вещественным неотрицательным.")
    lines += ["", "## Проверка согласованности геометрии Брэгга", ""]
    if geometry:
        gd = geometry.to_dict()
        lines += [
            f"- Статус: `{gd['status']}`.",
            f"- θ из направлений лучей: {gd['theta_from_beam_directions_rad']:.8g} рад.",
            f"- θ из конфигурации: {gd['theta_config_rad']:.8g} рад.",
            f"- |H_config| / |k(s_h−s_0)|: {gd['H_norm_ratio']:.8g}.",
            f"- |cos(angle(H, Δk))|: {gd['abs_direction_cosine']:.8g}.",
        ]
    else:
        lines.append("В NPZ отсутствуют сведения о направлениях и H.")
    lines += ["", "## Автоматические предупреждения", ""]
    warnings = list(resolution.warnings) + (list(geometry.warnings) if geometry else [])
    if warnings:
        lines += [f"- {warning}" for warning in warnings]
    else:
        lines.append("Предупреждений по встроенным диагностическим критериям нет.")
    lines += [
        "",
        "## Правильная интерпретация",
        "",
        "Этот NPZ содержит функцию Римана Carvalho–Epelboin `v(P,Q)` и коэффициент `Wψ`. Он **не содержит** интенсивность на детекторе.",
        "Даже при успешном завершении процесса численное решение нельзя считать количественно достоверным, если аналитический предел не пройден или геометрия Брэгга не согласована.",
        "",
    ]
    (output_dir / "result_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path, help="Path to riemann_result.npz")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    source = args.npz.expanduser().resolve()
    out = args.output_dir.expanduser().resolve() if args.output_dir else source.parent / "analysis"
    payload = inspect(source, out)
    print(f"Analysis written to: {out}")
    print(f"Numerical status: {payload['resolution']['status']}")
    if payload["bragg_geometry"]:
        print(f"Bragg geometry status: {payload['bragg_geometry']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
