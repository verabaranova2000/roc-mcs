from __future__ import annotations

"""Matplotlib views for direct-beam measurements and detector-plane modelling."""

import numpy as np


def make_detector_figure(decomposition, *, geometric_maps=None, figure=None):
    """Create a four-panel diagnostic figure.

    Top row: raw measured Event map and measurement-constrained Kα component
    reconstruction. Bottom row: the aligned transverse profile and the ideal
    uncalibrated finite-ray prediction.  The figure does not imply the latter
    is an absolute detector count prediction.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, TwoSlopeNorm

    if figure is None:
        figure = plt.figure(figsize=(13.2, 8.6), constrained_layout=True)
    else:
        figure.clear()
    grid = figure.subplots(2, 2)
    ax_measured, ax_components, ax_profile, ax_geometric = grid.ravel()
    analysis = decomposition.analysis
    fit = decomposition.fit
    measured = np.asarray(analysis.signal_map, dtype=float)
    positive = measured[measured > 0.0]
    vmax = float(np.percentile(positive, 99.8)) if positive.size else 1.0
    ax_measured.imshow(
        measured, origin="upper", interpolation="nearest", cmap="gray_r",
        norm=LogNorm(vmin=1.0, vmax=max(vmax, 2.0)),
        extent=(-0.5, measured.shape[1] - 0.5, measured.shape[0] - 0.5, -0.5),
        aspect="equal",
    )
    ax_measured.set_title("Измерение Timepix3 · Event · логарифмическая шкала")
    ax_measured.set_xlabel("Колонка, пиксель")
    ax_measured.set_ylabel("Строка, пиксель")
    row = np.arange(measured.shape[0], dtype=float)
    centreline = fit.center_column_px + analysis.centerline_slope_col_per_row * (
        row - analysis.centerline_reference_row_px
    )
    ax_measured.plot(centreline, row, color="#f0c419", linewidth=1.0, alpha=0.9, label="Ось измеренной полосы")
    ax_measured.legend(loc="upper right", fontsize=8)

    k1 = np.asarray(decomposition.kalpha1_map, dtype=float)
    k2 = np.asarray(decomposition.kalpha2_map, dtype=float)
    # Relative component intensities are mapped to RGB. Red and blue add to
    # violet where the two estimated spectral components overlap.
    scale = max(float(np.percentile((k1 + k2)[(k1 + k2) > 0.0], 99.8)), 1.0) if np.any(k1 + k2 > 0) else 1.0
    red = np.clip(np.sqrt(k1 / scale), 0.0, 1.0)
    blue = np.clip(np.sqrt(k2 / scale), 0.0, 1.0)
    rgb = np.stack((red, np.zeros_like(red), blue), axis=-1)
    ax_components.imshow(rgb, origin="upper", interpolation="nearest", aspect="equal")
    ax_components.set_title("Реконструкция компонентов · Kα₁ красный / Kα₂ синий")
    ax_components.set_xlabel("Колонка, пиксель")
    ax_components.set_ylabel("Строка, пиксель")
    ax_components.text(
        0.02, 0.02,
        "Форма поперечного профиля подогнана по Event;\nразнос центров задан геометрией Брэгга.",
        transform=ax_components.transAxes, fontsize=8, color="white",
        bbox={"facecolor": "black", "alpha": 0.55, "pad": 4},
    )

    x = np.asarray(analysis.cross_profile_axis_px, dtype=float)
    observed = np.asarray(analysis.cross_profile_aligned, dtype=float)
    ax_profile.plot(x, observed, color="#202020", linewidth=1.35, label="Измеренный профиль")
    ax_profile.plot(x, decomposition.kalpha1_profile, color="#c74355", linewidth=1.4, label="Kα₁ · компонент")
    ax_profile.plot(x, decomposition.kalpha2_profile, color="#267ba5", linewidth=1.4, label="Kα₂ · компонент")
    ax_profile.plot(x, decomposition.fitted_profile, color="#e4a11b", linewidth=1.5, linestyle="--", label="Сумма fit")
    c1 = fit.center_column_px - 0.5 * fit.line_separation_column_px
    c2 = fit.center_column_px + 0.5 * fit.line_separation_column_px
    ax_profile.axvline(c1, color="#c74355", linewidth=0.9, alpha=0.6)
    ax_profile.axvline(c2, color="#267ba5", linewidth=0.9, alpha=0.6)
    ax_profile.set_title("Поперечный профиль после выравнивания наклона")
    ax_profile.set_xlabel("Поперечная координата, пиксель")
    ax_profile.set_ylabel("Сумма Event по строкам")
    ax_profile.grid(True, alpha=0.22)
    ax_profile.legend(fontsize=8, ncol=2)

    if geometric_maps is not None:
        g1, g2 = (np.asarray(item, dtype=float) for item in geometric_maps)
        geometric = g1 + g2
    else:
        geometric = np.zeros_like(measured)
    if np.any(geometric > 0.0):
        ray_vmax = float(np.percentile(geometric[geometric > 0.0], 99.8))
        ax_geometric.imshow(
            geometric, origin="upper", interpolation="nearest", cmap="magma",
            norm=LogNorm(vmin=max(float(np.min(geometric[geometric > 0])), 1.0e-12),
                         vmax=max(ray_vmax, 1.0e-11)), aspect="equal",
        )
        ax_geometric.set_title("Идеальная геометрическая проекция Sobol/Darwin")
        footnote = "Нормированная геометрическая выборка;\nбез эмпирического уширения/отклика сенсора."
    else:
        # When the optional finite-ray calculation is disabled, use the
        # residual as a meaningful calibration diagnostic instead of a blank
        # panel.  The residual is not a stochastic uncertainty map.
        residual = np.asarray(decomposition.residual_map, dtype=float)
        finite = np.abs(residual[np.isfinite(residual)])
        limit = float(np.percentile(finite, 99.5)) if finite.size else 1.0
        limit = max(limit, 1.0)
        ax_geometric.imshow(
            residual, origin="upper", interpolation="nearest", cmap="coolwarm",
            norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit), aspect="equal",
        )
        ax_geometric.set_title("Остаток: измерение − реконструкция")
        footnote = "Остаток эмпирической двухкомпонентной реконструкции;\nне статистическая ошибка и не физическая неопределённость."
    ax_geometric.set_xlabel("Колонка, пиксель")
    ax_geometric.set_ylabel("Строка, пиксель")
    ax_geometric.text(
        0.02, 0.02, footnote,
        transform=ax_geometric.transAxes, fontsize=8, color="white",
        bbox={"facecolor": "black", "alpha": 0.55, "pad": 4},
    )
    return figure
