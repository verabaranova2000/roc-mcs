from __future__ import annotations

"""Matplotlib projections for the standalone monochromator-optics workbench."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Rectangle

from .model import MonochromatorOpticsResult, OpticalRay

RAY_STYLES = {
    "Kα₁": {"color": "#d1495b", "label": "Mo Kα₁"},
    "Kα₂": {"color": "#277da1", "label": "Mo Kα₂"},
}


def _plane_point(ray: OpticalRay, x_mm: float) -> np.ndarray:
    dx = float(ray.direction[0])
    if abs(dx) < 1.0e-12:
        return np.full(3, np.nan)
    t = (float(x_mm) - float(ray.crystal_point[0])) / dx
    return ray.crystal_point + t * ray.direction


def _configure_axes(ax, *, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=10, pad=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.set_aspect("equal", adjustable="box")
    ax.tick_params(labelsize=8)


def make_panel_figure(result: MonochromatorOpticsResult, panel_key: str) -> Figure:
    """Build A/B/C drawings from the same immutable ray result used by VTK."""
    if panel_key not in {"a", "b", "c"}:
        raise ValueError(f"Неизвестная проекция монохроматора: {panel_key!r}")

    cfg = result.config
    fig = Figure(figsize=(7.4, 5.2), dpi=100, constrained_layout=True)
    ax = fig.add_subplot(111)
    tube_outlet = cfg.collimator_start_x_mm + cfg.collimator_length_mm
    x_right = max(tube_outlet + 80.0, cfg.crystal_to_reference_mm,
                  *(float(ray.crystal_point[0]) + 80.0 for ray in result.rays))
    housing_r = cfg.housing_outer_diameter_mm / 2.0
    bore_r = cfg.collimator_bore_diameter_mm / 2.0
    tube_r = cfg.collimator_outer_diameter_mm / 2.0
    tube_start = cfg.collimator_start_x_mm
    slit_x = cfg.slit_position_x_mm
    outlet_x = tube_start + cfg.collimator_length_mm

    if panel_key == "a":
        # Side view in the unrolled vertical section. With roll=90 degrees the
        # spectral split lies in Y and therefore overlaps in this projection.
        z_half = max(cfg.housing_height_mm / 2.0 + 8.0, 20.0)
        _configure_axes(ax, title="A · СБОКУ · X–Z", xlabel="X, мм (+X — влево на чертеже)", ylabel="Z, мм")
        ax.add_patch(Rectangle((-housing_r, -cfg.housing_height_mm / 2.0),
                               2.0 * housing_r, cfg.housing_height_mm,
                               facecolor="#b7c8d6", edgecolor="#526575", alpha=0.23,
                               linewidth=1.1, label="Корпус · габарит"))
        ax.add_patch(Rectangle((tube_start, -tube_r), outlet_x - tube_start, 2.0 * tube_r,
                               facecolor="#90a4ae", edgecolor="#455a64", alpha=0.35,
                               linewidth=1.0, label="Трубка · наружный Ø"))
        ax.add_patch(Rectangle((tube_start, -bore_r), outlet_x - tube_start, 2.0 * bore_r,
                               facecolor="#ffffff", edgecolor="#607d8b", alpha=0.65,
                               linewidth=0.8, linestyle="--", label="Проход Ø отверстия"))
        crystal = np.asarray(result.bragg_trace.crystal_vertices, dtype=float)
        if crystal.shape == (8, 3):
            for i, j in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
                         (0, 4), (1, 5), (2, 6), (3, 7)):
                ax.plot((crystal[i, 0] + cfg.crystal_offset_x_mm,
                         crystal[j, 0] + cfg.crystal_offset_x_mm),
                        (crystal[i, 2] + cfg.crystal_offset_z_mm,
                         crystal[j, 2] + cfg.crystal_offset_z_mm),
                        color="#8d6e63", linewidth=1.1)
        slit_z = cfg.slit_center_z_mm
        ax.plot((slit_x, slit_x), (slit_z - 7, slit_z + 7), color="#202020", linewidth=1.0,
                linestyle=":", label="Плоскость щели")
        for ray in result.rays:
            style = RAY_STYLES[ray.name]
            source = ray.source_point
            crystal_point = ray.crystal_point
            end = _plane_point(ray, x_right)
            status_ls = "-" if ray.passes_system else "--"
            ax.plot((source[0], crystal_point[0]), (source[2], crystal_point[2]),
                    color=style["color"], linewidth=1.0, alpha=0.65, linestyle=":")
            ax.plot((crystal_point[0], end[0]), (crystal_point[2], end[2]),
                    color=style["color"], linewidth=1.8, linestyle=status_ls,
                    label=f"{style['label']} · {'проходит' if ray.passes_system else 'отсечён'}")
            ax.scatter((crystal_point[0],), (crystal_point[2],), color=style["color"], s=18, zorder=5)
        ax.set_xlim(x_right, -housing_r - 12.0)
        ax.set_ylim(-z_half, z_half)
        ax.legend(loc="upper right", fontsize=7, framealpha=0.9)

    elif panel_key == "b":
        # Cross-section normal to +X at the user-defined aperture plane.
        _configure_axes(ax, title=f"B · СЕЧЕНИЕ ЩЕЛИ · Y–Z при X={slit_x:.2f} мм",
                        xlabel="Y, мм", ylabel="Z, мм")
        # The default slit datum (X=30 mm) lies before the output tube's
        # independently configured start datum. Do not draw the
        # tube bore in that plane: it would imply a physical channel where the
        # assembly drawing provides no such section.
        if slit_x >= tube_start:
            ax.add_patch(Circle((0.0, 0.0), bore_r, facecolor="#dbe7ee", edgecolor="#455a64",
                                alpha=0.38, linewidth=1.4, label="Отверстие коллиматора Ø18*"))
        slit_cy = cfg.slit_center_y_mm
        slit_cz = cfg.slit_center_z_mm
        ax.add_patch(Rectangle((slit_cy - cfg.slit_opening_y_mm / 2.0,
                                slit_cz - cfg.slit_opening_z_mm / 2.0),
                               cfg.slit_opening_y_mm, cfg.slit_opening_z_mm,
                               facecolor="#f9c74f", edgecolor="#b7791f", alpha=0.8,
                               linewidth=1.2, label="Условная щель (допущение)"))
        for ray in result.rays:
            style = RAY_STYLES[ray.name]
            marker = "o" if ray.passes_system else "X"
            ax.scatter((ray.slit_point[1],), (ray.slit_point[2],),
                       color=style["color"], s=65, marker=marker, zorder=5,
                       label=f"{style['label']}: ({ray.slit_point[1]:.3f}; {ray.slit_point[2]:.3f})")
            ax.annotate(ray.name, (ray.slit_point[1], ray.slit_point[2]),
                        xytext=(5, 5), textcoords="offset points", fontsize=8,
                        color=style["color"])
        reach = max(
            bore_r * 1.15 if slit_x >= tube_start else 1.0,
            abs(cfg.slit_center_y_mm) + cfg.slit_opening_y_mm / 2.0,
            abs(cfg.slit_center_z_mm) + cfg.slit_opening_z_mm / 2.0,
            1.0,
        )
        for ray in result.rays:
            reach = max(reach, abs(float(ray.slit_point[1])) * 1.15,
                        abs(float(ray.slit_point[2])) * 1.15)
        ax.set_xlim(-reach, reach)
        ax.set_ylim(-reach, reach)
        ax.legend(loc="upper right", fontsize=7, framealpha=0.9)

    else:
        # Top view shows the separation of Kα1/Kα2 for the inherited 90° roll.
        y_span = max(housing_r + 8.0, tube_r * 2.0 + 8.0, 15.0)
        _configure_axes(ax, title="C · СВЕРХУ · X–Y", xlabel="X, мм (+X — влево на чертеже)", ylabel="Y, мм")
        ax.add_patch(Circle((0.0, 0.0), housing_r,
                            facecolor="#b7c8d6", edgecolor="#526575", alpha=0.18,
                            linewidth=1.0, label="Габарит корпуса Ø103*"))
        ax.add_patch(Rectangle((tube_start, -tube_r), outlet_x - tube_start, 2.0 * tube_r,
                               facecolor="#90a4ae", edgecolor="#455a64", alpha=0.32,
                               linewidth=1.0, label="Наружный Ø24"))
        ax.add_patch(Rectangle((tube_start, -bore_r), outlet_x - tube_start, 2.0 * bore_r,
                               facecolor="#ffffff", edgecolor="#607d8b", alpha=0.75,
                               linewidth=0.8, linestyle="--", label="Проход Ø18"))
        ax.axvline(slit_x, color="#7f6000", linewidth=0.9, linestyle=":", label="Плоскость щели")
        for ray in result.rays:
            style = RAY_STYLES[ray.name]
            source = ray.source_point
            crystal_point = ray.crystal_point
            end = _plane_point(ray, x_right)
            ax.plot((source[0], crystal_point[0]), (source[1], crystal_point[1]),
                    color=style["color"], linewidth=1.0, alpha=0.65, linestyle=":")
            ax.plot((crystal_point[0], end[0]), (crystal_point[1], end[1]),
                    color=style["color"], linewidth=1.8,
                    linestyle="-" if ray.passes_system else "--",
                    label=f"{style['label']} · {'проходит' if ray.passes_system else 'отсечён'}")
            ax.scatter((ray.crystal_point[0],), (ray.crystal_point[1],),
                       color=style["color"], s=18, zorder=5)
        ax.set_xlim(x_right, -housing_r - 12.0)
        ax.set_ylim(-y_span, y_span)
        ax.legend(loc="upper right", fontsize=7, framealpha=0.9)

    ax.text(0.01, 0.01,
            "Пунктир = рассчитанная центральная траектория, не прошедшая апертуру. "
            "Размер щели и положение кристалла внутри корпуса пока условные.",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=7,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8, "edgecolor": "#999999"})
    return fig


def export_optics_png(result: MonochromatorOpticsResult, path: str) -> None:
    """Export the three 2D views to one high-resolution PNG for reports."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig = Figure(figsize=(15.0, 5.3), dpi=180, constrained_layout=True)
    canvas = FigureCanvasAgg(fig)
    for index, key in enumerate(("a", "b", "c"), start=1):
        ax = fig.add_subplot(1, 3, index)
        _draw_projection_on_axes(result, key, ax)
    canvas.print_png(path)


def _draw_projection_on_axes(result: MonochromatorOpticsResult, panel_key: str, ax) -> None:
    """Compact three-view rendering for report export."""
    cfg = result.config
    tube_outlet = cfg.collimator_start_x_mm + cfg.collimator_length_mm
    x_right = max(tube_outlet + 80.0, cfg.crystal_to_reference_mm,
                  *(float(ray.crystal_point[0]) + 80.0 for ray in result.rays))
    housing_r = cfg.housing_outer_diameter_mm / 2.0
    tube_r = cfg.collimator_outer_diameter_mm / 2.0
    bore_r = cfg.collimator_bore_diameter_mm / 2.0
    tube_start = cfg.collimator_start_x_mm
    outlet = tube_start + cfg.collimator_length_mm
    slit_x = cfg.slit_position_x_mm

    if panel_key == "a":
        _configure_axes(ax, title="A · СБОКУ · X–Z", xlabel="X, мм", ylabel="Z, мм")
        ax.add_patch(Rectangle((-housing_r, -cfg.housing_height_mm / 2), 2*housing_r,
                               cfg.housing_height_mm, alpha=0.2, color="#b7c8d6"))
        ax.add_patch(Rectangle((tube_start, -tube_r), outlet-tube_start, 2*tube_r,
                               alpha=0.3, color="#90a4ae"))
        for ray in result.rays:
            st = RAY_STYLES[ray.name]
            end = _plane_point(ray, x_right)
            ax.plot((ray.crystal_point[0], end[0]), (ray.crystal_point[2], end[2]),
                    color=st["color"], linestyle="-" if ray.passes_system else "--",
                    label=f"{st['label']} ({'да' if ray.passes_system else 'нет'})")
        ax.set_xlim(x_right, -housing_r-12)
    elif panel_key == "b":
        _configure_axes(ax, title=f"B · СЕЧЕНИЕ · X={slit_x:.2f} мм", xlabel="Y, мм", ylabel="Z, мм")
        if slit_x >= tube_start:
            ax.add_patch(Circle((0,0), bore_r, alpha=0.3, color="#90a4ae"))
        ax.add_patch(Rectangle((cfg.slit_center_y_mm-cfg.slit_opening_y_mm/2,
                                cfg.slit_center_z_mm-cfg.slit_opening_z_mm/2),
                               cfg.slit_opening_y_mm, cfg.slit_opening_z_mm,
                               alpha=0.65, color="#f9c74f"))
        for ray in result.rays:
            st = RAY_STYLES[ray.name]
            ax.scatter(ray.slit_point[1], ray.slit_point[2], color=st["color"], s=35,
                       marker="o" if ray.passes_system else "X", label=st["label"])
        lim = max(
            bore_r * 1.1 if slit_x >= tube_start else 1.0,
            abs(cfg.slit_center_y_mm) + cfg.slit_opening_y_mm / 2.0,
            abs(cfg.slit_center_z_mm) + cfg.slit_opening_z_mm / 2.0,
            1.0,
            *(abs(float(r.slit_point[1])) * 1.15 for r in result.rays),
            *(abs(float(r.slit_point[2])) * 1.15 for r in result.rays),
        )
        ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
    else:
        _configure_axes(ax, title="C · СВЕРХУ · X–Y", xlabel="X, мм", ylabel="Y, мм")
        ax.add_patch(Circle((0.0, 0.0), housing_r, alpha=0.15, color="#b7c8d6"))
        ax.add_patch(Rectangle((tube_start,-tube_r),outlet-tube_start,2*tube_r,alpha=0.3,color="#90a4ae"))
        for ray in result.rays:
            st = RAY_STYLES[ray.name]
            end = _plane_point(ray, x_right)
            ax.plot((ray.crystal_point[0],end[0]),(ray.crystal_point[1],end[1]),
                    color=st["color"],linestyle="-" if ray.passes_system else "--",label=st["label"])
        ax.set_xlim(x_right,-housing_r-12)
    ax.legend(fontsize=7, loc="best")
