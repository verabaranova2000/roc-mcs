from __future__ import annotations

"""Matplotlib projections for the standalone monochromator-optics workbench."""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from .model import MonochromatorOpticsResult, OpticalRay
from .finite_beam import darwin_reflectivity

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
    """Build orthographic projections or finite-focus/Darwin diagnostics."""
    if panel_key not in {"a", "b", "c", "e"}:
        raise ValueError(f"Неизвестная проекция монохроматора: {panel_key!r}")
    if panel_key == "e":
        return _make_finite_diagnostics_figure(result)

    cfg = result.config
    # The long instrument axis makes the true-scale side/top views naturally
    # shallow. Reserve a right-hand legend column and a separate footer instead
    # of distorting the geometry or laying annotations over the drawing.
    fig = Figure(figsize=(11.0, 6.0), dpi=100, constrained_layout=False)
    ax = fig.add_axes((0.08, 0.20, 0.64, 0.70))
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
        ax.add_patch(Rectangle((slit_x - 1.0, -31.5), 2.0, 63.0,
                               facecolor="#b0bec5", edgecolor="#455a64", alpha=0.45,
                               linewidth=1.0, label="Переходный адаптер 27×63"))
        ax.add_patch(Rectangle((tube_start, -tube_r), outlet_x - tube_start, 2.0 * tube_r,
                               facecolor="#90a4ae", edgecolor="#455a64", alpha=0.35,
                               linewidth=1.0, label="Круглая труба · наружный Ø24"))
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
        _draw_source_patch_projection(result, ax, "a")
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
        _draw_bundle_projection(result, "a", ax, x_right)
        ax.set_xlim(x_right, -housing_r - 12.0)
        ax.set_ylim(-z_half, z_half)
        ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1.0), borderaxespad=0.0, fontsize=8, framealpha=0.94)

    elif panel_key == "b":
        # Cross-section normal to +X at the user-defined aperture plane.
        _configure_axes(ax, title=f"B · КАПСУЛЬНОЕ ОКНО · Y–Z при X={slit_x:.2f} мм",
                        xlabel="Y, мм", ylabel="Z, мм")
        # The window is in the transition adapter at X≈95 mm. The round tube
        # begins at X≈96 mm, so its Ø18 bore is not drawn in this section.
        if slit_x >= tube_start:
            ax.add_patch(Circle((0.0, 0.0), bore_r, facecolor="#dbe7ee", edgecolor="#455a64",
                                alpha=0.38, linewidth=1.4, label="Проход коллиматора Ø18"))
        slit_cy = cfg.slit_center_y_mm
        slit_cz = cfg.slit_center_z_mm
        ax.add_patch(FancyBboxPatch(
            (slit_cy - cfg.slit_opening_y_mm / 2.0,
             slit_cz - cfg.slit_opening_z_mm / 2.0),
            cfg.slit_opening_y_mm, cfg.slit_opening_z_mm,
            boxstyle=f"round,pad=0,rounding_size={cfg.slit_opening_y_mm / 2.0}",
            facecolor="#f9c74f", edgecolor="#b7791f", alpha=0.8,
            linewidth=1.2, label="Капсульное окно 10×27 по чертежу"))
        _draw_bundle_slit_footprint(result, ax, maximum=650)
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
        if result.finite_beam is not None:
            for bundle in result.finite_beam.bundles:
                visible = bundle.hit_crystal & np.isfinite(bundle.slit_points).all(axis=1)
                visible &= bundle.reflectivity > 1.0e-8
                if np.any(visible):
                    finite_points = bundle.slit_points[visible]
                    reach = max(reach, float(np.max(np.abs(finite_points[:, 1]))) * 1.15,
                                float(np.max(np.abs(finite_points[:, 2]))) * 1.15)
        ax.set_xlim(-reach, reach)
        ax.set_ylim(-reach, reach)
        ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1.0), borderaxespad=0.0, fontsize=8, framealpha=0.94)

    else:
        # Top view shows the separation of Kα1/Kα2 for the inherited 90° roll.
        y_span = max(housing_r + 8.0, tube_r * 2.0 + 8.0, 15.0)
        _configure_axes(ax, title="C · СВЕРХУ · X–Y", xlabel="X, мм (+X — влево на чертеже)", ylabel="Y, мм")
        ax.add_patch(Circle((0.0, 0.0), housing_r,
                            facecolor="#b7c8d6", edgecolor="#526575", alpha=0.18,
                            linewidth=1.0, label="Габарит корпуса Ø103*"))
        ax.add_patch(Rectangle((slit_x - 1.0, -13.5), 2.0, 27.0,
                               facecolor="#b0bec5", edgecolor="#455a64", alpha=0.45,
                               linewidth=1.0, label="Адаптер 27×63"))
        ax.add_patch(Rectangle((tube_start, -tube_r), outlet_x - tube_start, 2.0 * tube_r,
                               facecolor="#90a4ae", edgecolor="#455a64", alpha=0.32,
                               linewidth=1.0, label="Наружный Ø24 круглой трубы"))
        ax.add_patch(Rectangle((tube_start, -bore_r), outlet_x - tube_start, 2.0 * bore_r,
                               facecolor="#ffffff", edgecolor="#607d8b", alpha=0.75,
                               linewidth=0.8, linestyle="--", label="Проход Ø18"))
        ax.axvline(slit_x, color="#7f6000", linewidth=0.9, linestyle=":", label="Плоскость щели")
        _draw_source_patch_projection(result, ax, "c")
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
        _draw_bundle_projection(result, "c", ax, x_right)
        ax.set_xlim(x_right, -housing_r - 12.0)
        ax.set_ylim(-y_span, y_span)
        ax.legend(loc="upper left", bbox_to_anchor=(1.015, 1.0), borderaxespad=0.0, fontsize=8, framealpha=0.94)

    fig.text(
        0.08, 0.055,
        "Пунктир — центральная траектория, не прошедшая апертуру. "
        "Размер щели и положение кристалла внутри корпуса пока условные.",
        ha="left", va="bottom", fontsize=8, color="#444444",
    )
    return fig



def _representative_bundle_indices(bundle, maximum: int = 48) -> np.ndarray:
    candidates = np.flatnonzero(
        bundle.hit_crystal & np.isfinite(bundle.crystal_points).all(axis=1)
        & (bundle.reflectivity > 1.0e-8)
    )
    if candidates.size == 0:
        return candidates
    # Select a deterministic spatially distributed sample, not only the most
    # reflective central rays; this preserves the finite-footprint envelope.
    coordinate = bundle.slit_points[candidates, 1]
    finite = np.isfinite(coordinate)
    candidates = candidates[finite]
    if candidates.size == 0:
        return candidates
    candidates = candidates[np.argsort(bundle.slit_points[candidates, 1])]
    if candidates.size > maximum:
        positions = np.linspace(0, candidates.size - 1, maximum).round().astype(int)
        candidates = candidates[positions]
    return candidates


def _draw_source_patch_projection(result: MonochromatorOpticsResult, ax, plane: str) -> None:
    """Draw the actual 3-D anode rectangle in an orthographic LAB projection."""
    corners = result.source_patch_corners_world_mm
    if corners is None:
        return
    corners = np.asarray(corners, dtype=float)
    if corners.shape != (4, 3) or not np.isfinite(corners).all():
        return
    if plane == "a":
        coordinates = corners[:, (0, 2)]
    elif plane == "c":
        coordinates = corners[:, (0, 1)]
    else:
        return
    ax.add_patch(Polygon(
        coordinates, closed=True, fill=True,
        facecolor="#d18b2c", edgecolor="#8c5518",
        linewidth=1.2, alpha=0.28, zorder=5,
        label="Физическое пятно на аноде",
    ))


def _draw_bundle_projection(result: MonochromatorOpticsResult, plane: str, ax, x_right: float) -> None:
    if result.finite_beam is None:
        return
    for bundle in result.finite_beam.bundles:
        style = RAY_STYLES[bundle.name]
        for index in _representative_bundle_indices(bundle, maximum=48):
            point = bundle.crystal_points[index]
            direction = bundle.exit_directions[index]
            dx = float(direction[0])
            if dx <= 1.0e-12:
                continue
            end = point + (x_right - float(point[0])) / dx * direction
            alpha = 0.18 + 0.52 * math_sqrt_safe(float(bundle.reflectivity[index]))
            if not bool(bundle.passes_system[index]):
                alpha *= 0.5
            if plane == "a":
                ax.plot((point[0], end[0]), (point[2], end[2]), color=style["color"],
                        linewidth=0.65, alpha=alpha)
            else:
                ax.plot((point[0], end[0]), (point[1], end[1]), color=style["color"],
                        linewidth=0.65, alpha=alpha)


def math_sqrt_safe(value: float) -> float:
    return float(np.sqrt(max(0.0, value)))


def _draw_bundle_slit_footprint(result: MonochromatorOpticsResult, ax, maximum: int = 650) -> None:
    if result.finite_beam is None:
        return
    for bundle in result.finite_beam.bundles:
        style = RAY_STYLES[bundle.name]
        candidates = np.flatnonzero(
            bundle.hit_crystal & np.isfinite(bundle.slit_points).all(axis=1)
            & (bundle.reflectivity > 1.0e-6)
        )
        if candidates.size == 0:
            continue
        if candidates.size > maximum:
            candidates = candidates[np.linspace(0, candidates.size - 1, maximum).round().astype(int)]
        weights = bundle.weights[candidates] * bundle.reflectivity[candidates]
        scale = weights / max(float(np.max(weights)), 1.0e-30)
        ax.scatter(bundle.slit_points[candidates, 1], bundle.slit_points[candidates, 2],
                   s=3.0 + 10.0 * scale, color=style["color"], alpha=0.22,
                   edgecolors="none", label=f"{style['label']} · finite focus")


def _make_finite_diagnostics_figure(result: MonochromatorOpticsResult) -> Figure:
    fig = Figure(figsize=(13.2, 4.8), dpi=100, constrained_layout=True)
    if result.finite_beam is None:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Конечный фокус отключён", ha="center", va="center")
        ax.set_axis_off()
        return fig

    finite = result.finite_beam
    axes = fig.subplots(1, 3)
    source_ax, rocking_ax, slit_ax = axes
    # Show the true anode patch projected onto the plane normal to the central
    # source ray. The screen axes are the source-frame meridional/sagittal axes;
    # for custom β the outline is a parallelogram, not an assumed rectangle.
    if finite.source_coordinates_are_anode_physical:
        screen = finite.source_screen_samples_mm
        source_ax.scatter(screen[:, 1], screen[:, 0], s=5, alpha=0.42, color="#264653")
        corners = finite.source_projected_corners_uv_mm[[0, 1, 3, 2]]
        source_ax.add_patch(Polygon(
            np.column_stack((corners[:, 1], corners[:, 0])),
            closed=True, fill=False, edgecolor="#264653", linewidth=1.2,
        ))
        coordinate_note = "координаты на аноде → геометрическая проекция"
    else:
        # Explicit migration view for old saved Gaussian configurations.
        source_ax.scatter(
            finite.source_long_samples_mm, finite.source_short_samples_mm,
            s=5, alpha=0.42, color="#264653",
        )
        source_ax.add_patch(Rectangle(
            (-result.focal_spot_long_mm / 2.0, -result.focal_spot_short_mm / 2.0),
            result.focal_spot_long_mm, result.focal_spot_short_mm,
            fill=False, edgecolor="#264653", linewidth=1.0,
        ))
        coordinate_note = "legacy Gaussian: старые координаты в плоскости проекции"
    source_ax.set_title("Проекция пятна источника", fontsize=10)
    source_ax.set_xlabel("Экранная координата v · сагиттальная, мм")
    source_ax.set_ylabel("Экранная координата u · меридиональная, мм")
    source_ax.grid(True, alpha=0.25)
    source_ax.set_aspect("equal", adjustable="datalim")
    # The projected footprint above remains at a single true physical scale.
    # A separate, explicitly labelled schematic makes a very slender line-focus
    # anode patch legible without distorting the projection itself.
    cfg = result.config.source_model_config()
    anode_ax = source_ax.inset_axes([0.63, 0.59, 0.32, 0.31])
    anode_ax.add_patch(Rectangle(
        (-0.5 * cfg.focal_long_mm, -0.5 * cfg.focal_short_mm),
        cfg.focal_long_mm, cfg.focal_short_mm,
        facecolor="#d18b2c", edgecolor="#8c5518", linewidth=1.0, alpha=0.55,
    ))
    anode_ax.set_xlim(-0.55 * cfg.focal_long_mm, 0.55 * cfg.focal_long_mm)
    anode_ax.set_ylim(-0.70 * cfg.focal_short_mm, 0.70 * cfg.focal_short_mm)
    anode_ax.set_aspect("auto")
    anode_ax.set_title("Пятно на аноде · схематично", fontsize=7, pad=2)
    anode_ax.tick_params(labelsize=6, length=2)
    anode_ax.grid(False)
    anode_ax.set_facecolor((1.0, 1.0, 1.0, 0.88))
    for spine in anode_ax.spines.values():
        spine.set_linewidth(0.6)
    source_ax.text(
        0.02, 0.02,
        f"Проекции граней: {result.focal_spot_short_mm:.5f} × {result.focal_spot_long_mm:.3f} мм\n"
        f"{coordinate_note}; γ={finite.source_focus_azimuth_deg:.2f}°",
        transform=source_ax.transAxes, fontsize=8, va="bottom",
    )

    for bundle in finite.bundles:
        style = RAY_STYLES[bundle.name]
        halfwidth = max(bundle.darwin_sigma_halfwidth_arcsec, bundle.darwin_pi_halfwidth_arcsec)
        deviations = np.linspace(-8.0 * halfwidth, 8.0 * halfwidth, 1001)
        sigma = darwin_reflectivity(deviations / max(bundle.darwin_sigma_halfwidth_arcsec, 1e-30))
        pi = darwin_reflectivity(deviations / max(bundle.darwin_pi_halfwidth_arcsec, 1e-30))
        if finite.polarization == "sigma":
            total = sigma
        elif finite.polarization == "pi":
            total = pi
        else:
            total = 0.5 * (sigma + pi)
        rocking_ax.plot(deviations, total, color=style["color"], linewidth=1.7,
                        label=f"{style['label']} · R({finite.polarization})")
        rocking_ax.axvline(bundle.darwin_sigma_halfwidth_arcsec, color=style["color"],
                           linestyle=":", linewidth=0.7, alpha=0.7)
        rocking_ax.axvline(-bundle.darwin_sigma_halfwidth_arcsec, color=style["color"],
                           linestyle=":", linewidth=0.7, alpha=0.7)
        rocking_ax.axvline(bundle.darwin_pi_halfwidth_arcsec, color=style["color"],
                           linestyle="--", linewidth=0.6, alpha=0.35)
        rocking_ax.axvline(-bundle.darwin_pi_halfwidth_arcsec, color=style["color"],
                           linestyle="--", linewidth=0.6, alpha=0.35)
    rocking_ax.set_title("Darwin / rocking curve", fontsize=10)
    rocking_ax.set_xlabel("Отклонение от Брэгга, arcsec")
    rocking_ax.set_ylabel("Относительная отражательная способность R")
    rocking_ax.set_ylim(-0.02, 1.04)
    rocking_ax.grid(True, alpha=0.25)
    rocking_ax.legend(fontsize=7)

    cfg = result.config
    slit_ax.add_patch(Rectangle(
        (cfg.slit_center_y_mm - cfg.slit_opening_y_mm / 2.0,
         cfg.slit_center_z_mm - cfg.slit_opening_z_mm / 2.0),
        cfg.slit_opening_y_mm, cfg.slit_opening_z_mm,
        facecolor="#f9c74f", edgecolor="#b7791f", alpha=0.45,
        label="условная щель",
    ))
    for bundle in finite.bundles:
        style = RAY_STYLES[bundle.name]
        candidates = np.flatnonzero(
            bundle.hit_crystal & np.isfinite(bundle.slit_points).all(axis=1)
            & (bundle.reflectivity > 1.0e-6)
        )
        if candidates.size > 700:
            candidates = candidates[np.linspace(0, candidates.size - 1, 700).round().astype(int)]
        if candidates.size:
            ax_weight = bundle.weights[candidates] * bundle.reflectivity[candidates]
            size = 4.0 + 22.0 * ax_weight / max(float(ax_weight.max()), 1e-30)
            slit_ax.scatter(bundle.slit_points[candidates, 1], bundle.slit_points[candidates, 2],
                            s=size, color=style["color"], alpha=0.3,
                            edgecolors="none", label=f"{style['label']} · bundle")
    for ray in result.rays:
        style = RAY_STYLES[ray.name]
        slit_ax.scatter(ray.slit_point[1], ray.slit_point[2], color=style["color"],
                        marker="x", s=48, linewidths=1.4, label=f"{style['label']} · центральный")
    slit_ax.set_title("Фокус в плоскости щели", fontsize=10)
    slit_ax.set_xlabel("Y, мм")
    slit_ax.set_ylabel("Z, мм")
    slit_ax.grid(True, alpha=0.25)
    slit_ax.set_aspect("equal", adjustable="datalim")
    slit_ax.legend(fontsize=6, loc="best")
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
        ax.add_patch(Rectangle((slit_x-1.0, -31.5), 2.0, 63.0,
                               alpha=0.45, color="#b0bec5"))
        ax.add_patch(Rectangle((tube_start, -tube_r), outlet-tube_start, 2*tube_r,
                               alpha=0.3, color="#90a4ae"))
        for ray in result.rays:
            st = RAY_STYLES[ray.name]
            end = _plane_point(ray, x_right)
            ax.plot((ray.crystal_point[0], end[0]), (ray.crystal_point[2], end[2]),
                    color=st["color"], linestyle="-" if ray.passes_system else "--",
                    label=f"{st['label']} ({'да' if ray.passes_system else 'нет'})")
        _draw_bundle_projection(result, "a", ax, x_right)
        ax.set_xlim(x_right, -housing_r-12)
    elif panel_key == "b":
        _configure_axes(ax, title=f"B · СЕЧЕНИЕ · X={slit_x:.2f} мм", xlabel="Y, мм", ylabel="Z, мм")
        if slit_x >= tube_start:
            ax.add_patch(Circle((0,0), bore_r, alpha=0.3, color="#90a4ae"))
        ax.add_patch(FancyBboxPatch(
            (cfg.slit_center_y_mm-cfg.slit_opening_y_mm/2,
             cfg.slit_center_z_mm-cfg.slit_opening_z_mm/2),
            cfg.slit_opening_y_mm, cfg.slit_opening_z_mm,
            boxstyle=f"round,pad=0,rounding_size={cfg.slit_opening_y_mm/2}",
            alpha=0.65, color="#f9c74f"))
        _draw_bundle_slit_footprint(result, ax, maximum=800)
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
        if result.finite_beam is not None:
            for bundle in result.finite_beam.bundles:
                visible = bundle.hit_crystal & np.isfinite(bundle.slit_points).all(axis=1)
                visible &= bundle.reflectivity > 1.0e-8
                if np.any(visible):
                    finite_points = bundle.slit_points[visible]
                    lim = max(lim, float(np.max(np.abs(finite_points[:, 1]))) * 1.15,
                              float(np.max(np.abs(finite_points[:, 2]))) * 1.15)
        ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
    else:
        _configure_axes(ax, title="C · СВЕРХУ · X–Y", xlabel="X, мм", ylabel="Y, мм")
        ax.add_patch(Circle((0.0, 0.0), housing_r, alpha=0.15, color="#b7c8d6"))
        ax.add_patch(Rectangle((slit_x-1.0,-13.5),2.0,27.0,alpha=0.45,color="#b0bec5"))
        ax.add_patch(Rectangle((tube_start,-tube_r),outlet-tube_start,2*tube_r,alpha=0.3,color="#90a4ae"))
        for ray in result.rays:
            st = RAY_STYLES[ray.name]
            end = _plane_point(ray, x_right)
            ax.plot((ray.crystal_point[0],end[0]),(ray.crystal_point[1],end[1]),
                    color=st["color"],linestyle="-" if ray.passes_system else "--",label=st["label"])
        _draw_bundle_projection(result, "c", ax, x_right)
        ax.set_xlim(x_right,-housing_r-12)
    ax.legend(fontsize=7, loc="best")
