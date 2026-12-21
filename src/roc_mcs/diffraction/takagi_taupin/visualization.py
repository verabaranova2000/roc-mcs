"""Diagnostic plots for Riemann and point-source exit-surface results.

These plots deliberately carry explicit labels: a Riemann-function map or a
single-source exit profile is not a finite-source detector topograph.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_riemann_diagnostic_map(result, path: str | Path, *, dpi: int = 180) -> Path:
    """Save a 2x2 PNG of |v|, phase(v), Re(v) and |W_psi| on (s0, sh)."""
    try:
        import matplotlib
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError as exc:  # pragma: no cover - optional plotting extra
        raise RuntimeError("Diagnostic maps require matplotlib") from exc

    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    s0_mm = result.grid.s0_nodes * 1.0e3
    sh_mm = result.grid.sh_nodes * 1.0e3
    v = np.ma.array(np.asarray(result.values), mask=~result.valid_nodes_mask)
    W = np.ma.array(np.asarray(result.W_cells), mask=~result.valid_cells_mask)
    extent = (sh_mm[0], sh_mm[-1], s0_mm[0], s0_mm[-1])

    fig = Figure(figsize=(14, 8), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    panels = (
        (axes[0, 0], np.abs(v), "Riemann function |v(P,Q)|", "|v|", "viridis"),
        (axes[0, 1], np.abs(v) ** 2, "Riemann-kernel modulus squared", "|v|² (not detector intensity)", "magma"),
        (axes[0, 2], np.angle(v), "Riemann phase arg(v)", "phase, rad", "twilight"),
        (axes[1, 0], v.real, "Real part Re(v)", "Re(v)", "coolwarm"),
    )
    for ax, data, title, label, cmap in panels:
        cmap_obj = matplotlib.colormaps[cmap].copy()
        cmap_obj.set_bad(color="#b8b8b8", alpha=0.55)
        im = ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap=cmap_obj)
        ax.set_title(title)
        ax.set_xlabel("$s_h$ (mm)")
        ax.set_ylabel("$s_0$ (mm)")
        fig.colorbar(im, ax=ax, label=label)

    ax = axes[1, 1]
    # W is cell-centred, so use centre coordinates rather than node extents.
    w_extent = (
        result.grid.sh_centers[0] * 1e3,
        result.grid.sh_centers[-1] * 1e3,
        result.grid.s0_centers[0] * 1e3,
        result.grid.s0_centers[-1] * 1e3,
    )
    w_cmap = matplotlib.colormaps["magma"].copy()
    w_cmap.set_bad(color="#b8b8b8", alpha=0.55)
    im = ax.imshow(np.abs(W), origin="lower", aspect="auto", extent=w_extent, cmap=w_cmap)
    ax.set_title(r"Deformation coefficient $|W_\psi|$")
    ax.set_xlabel("$s_h$ (mm)")
    ax.set_ylabel("$s_0$ (mm)")
    fig.colorbar(im, ax=ax, label="m$^{-1}$")
    axes[1, 2].axis("off")
    fig.suptitle("Carvalho–Epelboin Riemann solver diagnostics\nNot a detector intensity topograph")
    fig.savefig(target, dpi=dpi)
    fig.clear()
    return target


def save_point_source_exit_profile(profile, path: str | Path, *, dpi: int = 180) -> Path:
    """Save amplitude/phase/intensity profiles at a Laue exit surface."""
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Diagnostic maps require matplotlib") from exc
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    x_mm = np.asarray(profile.coordinate_m) * 1e3
    amp = np.asarray(profile.complex_amplitude)
    fig = Figure(figsize=(10, 8), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 1, sharex=True)
    axes[0].plot(x_mm, profile.relative_intensity, lw=1.5)
    axes[0].set_ylabel("Relative intensity")
    axes[0].set_title("Single point-source Laue exit-surface response")
    axes[1].plot(x_mm, amp.real, label="Re(A)")
    axes[1].plot(x_mm, amp.imag, label="Im(A)")
    axes[1].set_ylabel("Amplitude")
    axes[1].legend()
    axes[2].plot(x_mm, np.unwrap(np.angle(amp)), lw=1.2)
    axes[2].set_ylabel("Phase (rad)")
    axes[2].set_xlabel("Exit-surface coordinate (mm)")
    fig.suptitle("Point-source exit profile — not propagated to detector")
    fig.savefig(target, dpi=dpi)
    fig.clear()
    return target


def save_riemann_reference_comparison(result, path: str | Path, *, dpi: int = 180) -> Path:
    """Plot the computed Riemann kernel against the exact ideal-crystal J0 limit.

    This plot is available only when the caller has established that W is
    negligible and G is real/nonnegative. It is a numerical verification
    diagnostic, not a physical detector image.
    """
    try:
        import matplotlib
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from scipy.special import j0
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Reference comparison requires matplotlib and scipy") from exc

    G = complex(result.coupling_G_per_m2)
    W_effect = float(np.max(np.abs(0.5 * result.grid.p * result.W_cells)))
    if abs(G.imag) > 1e-12 * max(1.0, abs(G)) or G.real < 0.0 or W_effect > 1e-10:
        raise ValueError("Exact J0 comparison is valid only for real nonnegative G and negligible W")

    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    s0_mm = result.grid.s0_nodes * 1.0e3
    sh_mm = result.grid.sh_nodes * 1.0e3
    S0, SH = np.meshgrid(result.grid.s0_nodes, result.grid.sh_nodes, indexing="ij")
    reference = j0(2.0 * np.sqrt(G.real * S0 * SH))
    numeric = np.asarray(result.values)
    error = np.abs(numeric - reference)
    mask = ~np.asarray(result.valid_nodes_mask, dtype=bool)
    numeric_m = np.ma.array(np.abs(numeric), mask=mask)
    reference_m = np.ma.array(np.abs(reference), mask=mask)
    error_m = np.ma.array(error, mask=mask)
    extent = (sh_mm[0], sh_mm[-1], s0_mm[0], s0_mm[-1])

    fig = Figure(figsize=(15, 5), constrained_layout=True)
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 3)
    entries = (
        (axes[0], numeric_m, "Computed |v|", "|v|", "viridis"),
        (axes[1], reference_m, "Exact ideal reference |J₀|", "|J₀|", "viridis"),
        (axes[2], error_m, "Absolute error |v − J₀|", "absolute error", "magma"),
    )
    for ax, data, title, label, cmap in entries:
        cmap_obj = matplotlib.colormaps[cmap].copy()
        cmap_obj.set_bad(color="#b8b8b8", alpha=0.55)
        im = ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap=cmap_obj)
        ax.set_title(title)
        ax.set_xlabel("$s_h$ (mm)")
        ax.set_ylabel("$s_0$ (mm)")
        fig.colorbar(im, ax=ax, label=label)
    fig.suptitle("Numerical verification: constant-coefficient Riemann kernel\nNot a detector intensity topograph")
    fig.savefig(target, dpi=dpi)
    fig.clear()
    return target
