"""Matplotlib figures for the standalone θ(ω) analysis workbench."""
from __future__ import annotations

import math
import numpy as np

from matplotlib.figure import Figure

from roc_mcs.diffraction_geometry.theta_omega import ThetaOmegaAnalysis
from roc_mcs.diffraction_geometry.profile_distortion import pseudo_voigt_profile

_LINE_COLORS = ("#187E9C", "#C47A35", "#7A67A8", "#4E8B62")


def _base_figure(title: str) -> tuple[Figure, object]:
    figure = Figure(figsize=(7.2, 4.8), dpi=100, constrained_layout=True)
    axis = figure.add_subplot(111)
    axis.set_title(title, fontsize=11, pad=10)
    axis.grid(True, which="major", alpha=0.25, linewidth=0.7)
    axis.grid(True, which="minor", alpha=0.12, linewidth=0.45)
    axis.minorticks_on()
    axis.set_xlabel("Показание энкодера ω, °")
    return figure, axis


def make_theta_omega_figures(analysis: ThetaOmegaAnalysis) -> dict[str, Figure]:
    """Return the three complementary views: angle, detuning, and sensitivity."""
    theta_figure, theta_axis = _base_figure("Геометрический угол падения θgeom(ω)")
    theta_axis.set_ylabel("Угол между падающим лучом и плоскостями (hkl), °")

    detune_figure, detune_axis = _base_figure("Отклонение от условия Брэгга")
    detune_axis.set_ylabel("θgeom − θB, угл. секунды")
    detune_axis.axhline(0.0, color="#333333", linewidth=1.0, linestyle="--", alpha=0.75)

    sensitivity_figure, sensitivity_axis = _base_figure("Локальная чувствительность преобразования")
    sensitivity_axis.set_ylabel("dθgeom / dωencoder, °/°")
    inverse_axis = sensitivity_axis.twinx()
    inverse_axis.set_ylabel("dωencoder / dθgeom, °/°", color="#666666")
    inverse_axis.tick_params(axis="y", colors="#666666")
    sensitivity_axis.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--", alpha=0.55)

    for index, branch in enumerate(analysis.branches):
        color = _LINE_COLORS[index % len(_LINE_COLORS)]
        label = f"{branch.name} · λ={branch.wavelength_A:.7f} Å"
        theta_axis.plot(
            analysis.omega_readout_deg, branch.theta_geom_deg,
            color=color, linewidth=1.9, label=f"θgeom · {label}",
        )
        detune_axis.plot(
            analysis.omega_readout_deg, branch.detuning_arcsec,
            color=color, linewidth=1.9, label=label,
        )
        sensitivity_axis.plot(
            analysis.omega_readout_deg, branch.dtheta_domega,
            color=color, linewidth=1.9, label=f"dθ/dω · {branch.name}",
        )
        inverse_axis.plot(
            analysis.omega_readout_deg, branch.domega_dtheta,
            color=color, linewidth=1.1, linestyle=":", alpha=0.8,
            label=f"dω/dθ · {branch.name}",
        )
        if branch.theta_bragg_deg is not None:
            theta_axis.axhline(
                branch.theta_bragg_deg, color=color, linewidth=1.15,
                linestyle="--", alpha=0.8,
                label=f"θB · {branch.name} = {branch.theta_bragg_deg:.5f}°",
            )
            for root in branch.roots:
                marker = "o" if root.signed_ewald_for_positive_hkl else "x"
                theta_axis.scatter(
                    [root.omega_readout_deg], [branch.theta_bragg_deg],
                    marker=marker, s=48, facecolors="none" if marker == "o" else color,
                    edgecolors=color if marker == "o" else None,
                    linewidths=1.5, zorder=5,
                )
                detune_axis.axvline(
                    root.omega_readout_deg, color=color, linewidth=0.85,
                    linestyle=":" if marker == "o" else "-.", alpha=0.55,
                )

    for axis in (theta_axis, detune_axis, sensitivity_axis):
        axis.axvline(
            analysis.current_omega_readout_deg, color="#777777",
            linewidth=1.0, linestyle="--", alpha=0.65,
            label=f"ω конфигурации = {analysis.current_omega_readout_deg:.3f}°",
        )
        axis.legend(loc="best", fontsize=8, framealpha=0.88)

    inverse_axis.legend(loc="upper right", fontsize=8, framealpha=0.88)
    theta_axis.set_title(
        f"θgeom(ω) и уровень Брэгга · hkl={analysis.hkl} · d={analysis.d_spacing_A:.6f} Å",
        fontsize=10.5,
    )
    return {
        "theta": theta_figure,
        "detuning": detune_figure,
        "sensitivity": sensitivity_figure,
    }


def make_profile_distortion_figure(result, reference_result=None) -> Figure:
    """Compare intrinsic profile, current geometry and a perturbed geometry."""
    figure = Figure(figsize=(8.0, 6.0), dpi=100, constrained_layout=True)
    grid = figure.add_gridspec(2, 1, height_ratios=(3.0, 1.0))
    axis = figure.add_subplot(grid[0, 0])
    residual_axis = figure.add_subplot(grid[1, 0], sharex=axis)

    axis.set_title(
        f"Синтетическая КДО · hkl={result.hkl} · {result.branch_name} · псевдо-Фойгт",
        fontsize=10.5,
    )
    axis.set_ylabel("Нормированная интенсивность · синтетическая модель")
    axis.grid(True, which="major", alpha=0.25, linewidth=0.7)
    axis.grid(True, which="minor", alpha=0.12, linewidth=0.45)
    axis.minorticks_on()

    naive_order = result.naive_theta_detuning_arcsec.argsort()
    corrected_order = result.true_theta_detuning_arcsec.argsort()
    axis.plot(
        result.ideal_theta_arcsec,
        result.ideal_intensity,
        color="#263746",
        linewidth=2.0,
        linestyle="--",
        label="Исходный профиль P(Δθ)",
        zorder=4,
    )
    axis.plot(
        result.naive_theta_detuning_arcsec[naive_order],
        result.intensity[naive_order],
        color="#C47A35",
        linewidth=2.0,
        label="I(ω) · ошибочная разметка θapp = ±Δω (1:1)",
        zorder=3,
    )
    axis.plot(
        result.true_theta_detuning_arcsec[corrected_order],
        result.intensity[corrected_order],
        color="#187E9C",
        linewidth=1.5,
        linestyle="-.",
        label="Те же данные после точной разметки θgeom(ω)",
        zorder=2,
    )

    residual = result.intensity - pseudo_voigt_profile(
        result.naive_theta_detuning_arcsec,
        fwhm_arcsec=result.fwhm_true_arcsec,
        lorentz_fraction=result.lorentz_fraction,
    )
    residual_axis.plot(
        result.naive_theta_detuning_arcsec[naive_order],
        residual[naive_order],
        color="#C47A35",
        linewidth=1.3,
        label="I(ω) − P(Δω) при ошибочной разметке 1:1",
    )

    if reference_result is not None:
        ref_order = reference_result.naive_theta_detuning_arcsec.argsort()
        axis.plot(
            reference_result.naive_theta_detuning_arcsec[ref_order],
            reference_result.intensity[ref_order],
            color="#4E8B62",
            linewidth=1.5,
            linestyle=":",
            label="Номинальная геометрия JSON · I(ω), разметка 1:1",
            zorder=1,
        )
        ref_residual = reference_result.intensity - pseudo_voigt_profile(
            reference_result.naive_theta_detuning_arcsec,
            fwhm_arcsec=reference_result.fwhm_true_arcsec,
            lorentz_fraction=reference_result.lorentz_fraction,
        )
        residual_axis.plot(
            reference_result.naive_theta_detuning_arcsec[ref_order],
            ref_residual[ref_order],
            color="#4E8B62",
            linewidth=1.0,
            linestyle=":",
            label="Номинальная геометрия JSON − P(Δω)",
        )

    axis.axvline(0.0, color="#555555", linewidth=0.9, linestyle=":", alpha=0.75)
    residual_axis.axhline(0.0, color="#555555", linewidth=0.8, linestyle="--", alpha=0.75)
    axis.set_xlim(
        -4.7 * result.fwhm_true_arcsec,
        +4.7 * result.fwhm_true_arcsec,
    )
    axis.set_ylim(bottom=-0.025, top=1.08)
    residual_axis.set_xlabel(
        "Условная координата Δθapp = sgn(dθ/dω)·(ω−ωBragg), угл. секунды "
        "(предполагается |dθ/dω| = 1)"
    )
    residual_axis.set_ylabel("ΔI")
    residual_axis.grid(True, which="major", alpha=0.25, linewidth=0.7)
    residual_axis.grid(True, which="minor", alpha=0.12, linewidth=0.45)
    residual_axis.minorticks_on()

    width_error = 100.0 * (result.width_ratio_naive_to_true - 1.0)
    reference_shift = 0.0
    if reference_result is not None:
        reference_shift = (
            result.omega_bragg_readout_deg - reference_result.omega_bragg_readout_deg
        ) * 3600.0
    metrics = (
        f"ωBragg = {result.omega_bragg_readout_deg:+.7f}°"
        + (f"  ·  Δω к JSON = {reference_shift:+.2f}″" if reference_result is not None else "")
        + f"\ndθ/dω = {result.dtheta_domega_at_peak:+.8f}"
        + f"  ·  d²θ/dω² = {result.d2theta_domega2_at_peak_per_deg:+.3e} °⁻¹"
        + f"\nFWHM: истинная {result.fwhm_true_arcsec:.3f}″"
        + f"  ·  при 1:1 {result.fwhm_naive_arcsec:.3f}″ ({width_error:+.5f}%)"
        + f"\nАсимметрия полуширин = {result.asymmetry_percent:+.5f}%"
        + f"\nεn = {result.epsilon_normal_deg:+.4f}°, εb = {result.epsilon_beam_deg:+.4f}°"
    )
    axis.text(
        0.02, 0.98, metrics,
        transform=axis.transAxes,
        ha="left", va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "white", "alpha": 0.86, "edgecolor": "#aab4bd"},
    )
    axis.legend(loc="lower center", fontsize=7.6, framealpha=0.9, ncol=1)
    residual_axis.legend(loc="best", fontsize=7.4, framealpha=0.88)
    return figure


def make_spectral_separation_figure(result) -> Figure:
    """Show Kα1/Kα2 root shifts, their spacing and the spacing error."""
    figure = Figure(figsize=(8.4, 7.4), dpi=100, constrained_layout=True)
    grid = figure.add_gridspec(3, 1, height_ratios=(1.1, 1.0, 0.8))
    root_axis = figure.add_subplot(grid[0, 0])
    separation_axis = figure.add_subplot(grid[1, 0], sharex=root_axis)
    change_axis = figure.add_subplot(grid[2, 0], sharex=root_axis)

    parameter = result.parameter
    x = np.asarray(result.parameter_values, dtype=float)
    nominal_spacing = result.series[0].nominal_separation_arcsec
    root_axis.set_title(
        f"Два корня Брэгга и разделение Kα₁–Kα₂ · hkl={result.hkl} · "
        f"номинальное |Δω|={nominal_spacing:.4f}″",
        fontsize=10.5,
    )
    root_axis.set_ylabel("Смещение корня от номинала, ″")
    separation_axis.set_ylabel("|Δω(Kα₂ − Kα₁)|, ″")
    change_axis.set_ylabel("Изменение к номиналу, ″")
    change_axis.set_xlabel(f"{parameter.label}, {parameter.unit}")

    family_colors = ("#187E9C", "#7A67A8")
    for index, series in enumerate(result.series):
        family_color = family_colors[index % len(family_colors)]
        first_color = "#187E9C" if index == 0 else family_color
        second_color = "#C47A35" if index == 0 else "#4E8B62"
        omega_first = np.asarray(series.omega_first_readout_deg, dtype=float)
        omega_second = np.asarray(series.omega_second_readout_deg, dtype=float)
        separation = np.asarray(series.separation_arcsec, dtype=float)
        change = np.asarray(series.change_from_nominal_arcsec, dtype=float)
        valid = np.isfinite(separation) & np.isfinite(omega_first) & np.isfinite(omega_second)
        in_scan = (
            np.asarray(series.first_root_in_scan, dtype=bool)
            & np.asarray(series.second_root_in_scan, dtype=bool)
            & valid
        )
        outside_scan = valid & ~in_scan
        linestyle_family = "-" if index == 0 else "--"
        nominal = next(
            (pair for pair in result.nominal_root_pairs if pair.projection_sign == series.projection_sign),
            None,
        )
        if nominal is not None:
            first_shift = (omega_first - nominal.omega_first_readout_deg) * 3600.0
            second_shift = (omega_second - nominal.omega_second_readout_deg) * 3600.0
        else:
            first_shift = np.full_like(omega_first, np.nan)
            second_shift = np.full_like(omega_second, np.nan)

        for values, color, branch_label in (
            (first_shift, first_color, result.first_branch_name),
            (second_shift, second_color, result.second_branch_name),
        ):
            root_axis.plot(
                x, np.where(in_scan, values, np.nan), color=color,
                linewidth=1.8, linestyle=linestyle_family,
                label=f"{branch_label}, {series.label}: оба корня в скане",
            )
            if np.any(outside_scan):
                root_axis.plot(
                    x, np.where(outside_scan, values, np.nan), color=color,
                    linewidth=1.4, linestyle=":", alpha=0.65,
                    label=f"{branch_label}, вне диапазона скана",
                )

        separation_axis.plot(
            x, np.where(in_scan, separation, np.nan), color=family_color,
            linewidth=2.0, linestyle=linestyle_family,
            label=f"{series.label}: оба корня в скане",
        )
        if np.any(outside_scan):
            separation_axis.plot(
                x, np.where(outside_scan, separation, np.nan), color=family_color,
                linewidth=1.5, linestyle=":", alpha=0.7,
                label=f"{series.label}: корень вне скана",
            )
        change_axis.plot(
            x, np.where(in_scan, change, np.nan), color=family_color,
            linewidth=1.9, linestyle=linestyle_family,
            label=f"{series.label}: оба корня в скане",
        )
        if np.any(outside_scan):
            change_axis.plot(
                x, np.where(outside_scan, change, np.nan), color=family_color,
                linewidth=1.4, linestyle=":", alpha=0.7,
                label=f"{series.label}: корень вне скана",
            )
        separation_axis.axhline(
            series.nominal_separation_arcsec, color=family_color,
            linewidth=0.9, linestyle=":", alpha=0.7,
        )

    root_axis.axhline(0.0, color="#555555", linewidth=0.9, linestyle=":", alpha=0.8)
    change_axis.axhline(0.0, color="#555555", linewidth=0.9, linestyle=":", alpha=0.8)
    for axis in (root_axis, separation_axis, change_axis):
        axis.axvline(0.0, color="#555555", linewidth=0.85, linestyle="--", alpha=0.7)
        axis.grid(True, which="major", alpha=0.25, linewidth=0.7)
        axis.grid(True, which="minor", alpha=0.12, linewidth=0.45)
        axis.minorticks_on()
        axis.legend(loc="best", fontsize=7.1, framealpha=0.9)
    return figure

