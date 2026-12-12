from __future__ import annotations

"""Pure Matplotlib rendering for instrument-kinematics workspace panels.

This module contains presentation code only. All positions, rotations and
rigid-body transforms are delegated to diffraction_geometry.instrument_kinematics.
"""

import math
from dataclasses import replace
import numpy as np

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry, arm_endpoints, incident_beam_point, nominal_points, omega_stage_bounds,
    ring_paths, sample_vertices, state, table_vertices, transform_points,
)
from roc_mcs.diffraction_geometry.silicon_monochromator import (
    format_silicon_hkl, trace_silicon_bragg_monochromator,
)

# Geometry semantics use per-theme colors in _PLOT_THEMES below.
_Z = np.array((0.0, 0.0, 1.0), dtype=float)


_PLOT_THEMES = {
    # Keep one continuous canvas surface: the figure, axes and 3D panes must
    # not form nested white/grey rectangles when the application theme changes.
    "light": {
        "canvas": "#f5f7fa", "text": "#263445", "muted": "#64748b",
        "border": "#cbd5e1", "grid": "#dfe6ee", "housing": "#e8edef",
        "table": "#aab8c2", "ring_face": "#d7e0e5", "ring_edge": "#60717a",
        "omega": "#b44b45", "psi": "#2674a6", "beta": "#8664a8",
        "beam": "#a8750d", "arm": "#16806b", "sample": "#6e91b4",
        "mono": "#8a969f", "mono_plane": "#4b5964", "kalpha2": "#a34a87",
    },
    "dark": {
        "canvas": "#11151b", "text": "#d8e0ec", "muted": "#9eafc3",
        "border": "#384454", "grid": "#344255", "housing": "#202a35",
        "table": "#718392", "ring_face": "#435260", "ring_edge": "#9aabba",
        "omega": "#f08078", "psi": "#62b7ed", "beta": "#bb9de6",
        "beam": "#e7b74a", "arm": "#59c7a6", "sample": "#86b4e8",
        "mono": "#778999", "mono_plane": "#c0cfdb", "kalpha2": "#e58ac7",
    },
}


def _plot_theme(theme: str | None) -> dict[str, str]:
    key = str(theme or "light").strip().lower()
    return _PLOT_THEMES.get(key, _PLOT_THEMES["light"]).copy()
BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
BOX_FACES = (
    (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5),
    (2, 3, 7, 6), (3, 0, 4, 7),
)

def _box_corners(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """All eight corners of an axis-aligned 3D bounding box."""
    return np.asarray(
        [(x, y, z) for x in (lo[0], hi[0])
                    for y in (lo[1], hi[1])
                    for z in (lo[2], hi[2])],
        dtype=float,
    )

def _project(points: np.ndarray, view: str) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(points, dtype=float)
    if view == "side":       # A: X-Z, +X is left on the page as in the source sketch
        return -p[..., 0], p[..., 2]
    if view == "end":        # B: view along the incident beam, Y-Z
        return p[..., 1], p[..., 2]
    if view == "plan":       # C: X-Y, +X is left on the page
        return -p[..., 0], p[..., 1]
    raise ValueError(f"Неизвестный вид: {view}")

def _line2d(ax, points: np.ndarray, view: str, **kwargs) -> None:
    u, v = _project(points, view)
    ax.plot(u, v, **kwargs)

def _draw_box_edges_2d(ax, vertices: np.ndarray, view: str, **kwargs) -> None:
    for i, j in BOX_EDGES:
        _line2d(ax, np.vstack((vertices[i], vertices[j])), view, **kwargs)

def _draw_box_fill_2d(ax, vertices: np.ndarray, view: str, facecolor: str,
                      edgecolor: str, alpha: float = 0.26) -> None:
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba

    projected_faces = []
    for face in BOX_FACES:
        u, v = _project(vertices[list(face)], view)
        poly = np.column_stack((u, v))
        edge1 = poly[1] - poly[0]
        edge2 = poly[2] - poly[0]
        area2 = abs(float(edge1[0] * edge2[1] - edge1[1] * edge2[0]))
        if area2 > 1e-8:
            projected_faces.append(poly)
    if projected_faces:
        collection = PolyCollection(
            projected_faces, facecolors=[to_rgba(facecolor, alpha)],
            edgecolors=edgecolor, linewidths=0.55, zorder=5,
        )
        ax.add_collection(collection)

def _dimension(ax, p1, p2, label: str, offset=(0.0, 0.0), text_shift=(0.0, 0.0), text_rotation: float = 0.0, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    a0, b0 = np.asarray(p1, float), np.asarray(p2, float)
    off = np.asarray(offset, float)
    a, b = a0 + off, b0 + off
    ax.annotate("", xy=b, xytext=a,
                arrowprops=dict(arrowstyle="<->", color=style["muted"], lw=0.75, shrinkA=0, shrinkB=0))
    ax.plot((a0[0], a[0]), (a0[1], a[1]), color=style["muted"], lw=0.55)
    ax.plot((b0[0], b[0]), (b0[1], b[1]), color=style["muted"], lw=0.55)
    mid = 0.5 * (a + b) + np.asarray(text_shift, float)
    ax.text(mid[0], mid[1], label, ha="center", va="center", rotation=text_rotation, fontsize=7.0,
            color=style["text"], bbox=dict(boxstyle="square,pad=0.12", fc=style["canvas"], ec="none", alpha=0.94))

def _setup_2d(ax, title: str, xlabel: str, ylabel: str, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    ax.set_title(title, fontsize=9.0, loc="left", pad=5, fontweight="bold", color=style["text"])
    ax.set_xlabel(xlabel, fontsize=7.0, labelpad=2, color=style["muted"])
    ax.set_ylabel(ylabel, fontsize=7.0, labelpad=2, color=style["muted"])
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_color(style["border"])
        spine.set_linewidth(0.7)
    ax.set_facecolor(style["canvas"])
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)

def _draw_axis_2d(ax, point: np.ndarray, direction: np.ndarray, view: str,
                  extent: float, color: str, lw: float = 1.0) -> None:
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    _line2d(ax, np.vstack((point - extent*d, point + extent*d)), view,
            color=color, lw=lw, ls=(0, (5, 2, 1, 2)), zorder=3)

def _draw_ring_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    for path in ring_paths(g):
        _line2d(ax, transform_points(path, g), view, color=style["text"], lw=1.0, zorder=4)

def _draw_table_sample_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    table = transform_points(table_vertices(g), g)
    specimen = transform_points(sample_vertices(g), g)
    _draw_box_fill_2d(ax, table, view, style["table"], style["text"], 0.34)
    _draw_box_edges_2d(ax, table, view, color=style["text"], lw=0.8, zorder=5)
    _draw_box_fill_2d(ax, specimen, view, style["sample"], style["text"], 0.42)
    _draw_box_edges_2d(ax, specimen, view, color=style["text"], lw=1.0, zorder=7)

def _draw_housing_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    from matplotlib.patches import Circle, Rectangle

    q = nominal_points(g)
    c = q["omega_axis_point"]
    top = q["sample_seat"][2] - g.table_thickness_mm - g.omega_stage_top_clearance_mm
    bottom = top - g.omega_stage_height_mm
    r = g.omega_stage_radius_mm
    if view == "side":
        ax.add_patch(Rectangle((-c[0]-r, bottom), 2*r, top-bottom,
                               facecolor=style["housing"], edgecolor=style["border"], lw=0.9, zorder=0))
        ax.plot((-c[0]-r, -c[0]+r), (top, top), color=style["muted"], lw=1.05, zorder=1)
    elif view == "end":
        ax.add_patch(Rectangle((c[1]-r, bottom), 2*r, top-bottom,
                               facecolor=style["housing"], edgecolor=style["border"], lw=0.9, zorder=0))
        ax.plot((c[1]-r, c[1]+r), (top, top), color=style["muted"], lw=1.05, zorder=1)
    elif view == "plan":
        ax.add_patch(Circle((-c[0], c[1]), r, facecolor=style["housing"],
                            edgecolor=style["border"], lw=0.9, zorder=0))
        ax.plot(-c[0], c[1], marker="+", color=style["muted"], ms=7, mew=0.9, zorder=1)

def _draw_beam_2d(ax, view: str, g: InstrumentGeometry, *, style=None) -> None:
    """Draw the fixed LAB incident beam in the requested orthographic view."""
    style = style or _PLOT_THEMES["light"]
    color = style["beam"]
    point = incident_beam_point(g)
    beam_z = float(point[2])
    span = max(g.ring_to_sample_mm + 1.8*g.omega_stage_radius_mm, 180.0)

    if view == "side":
        # Side view is X-Z: a positive offset raises the horizontal beam line.
        text_gap = max(3.0, 0.012 * span)
        ax.annotate("", xy=(0.0, beam_z), xytext=(span, beam_z),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.25, mutation_scale=10), zorder=2)
        ax.text(0.50*span, beam_z + text_gap, r"$\vec{k}_i$  (+X)", color=color,
                fontsize=7.0, ha="center", va="bottom")
        ax.axhline(beam_z, color=color, lw=0.5, ls=(0, (5, 3)), alpha=0.65, zorder=0)
    elif view == "plan":
        # In X-Y projection height is intentionally invisible; the line remains
        # at y=0. The actual Z offset is visible in side and 3D views.
        ax.annotate("", xy=(0.0, 0.0), xytext=(span, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.25, mutation_scale=10), zorder=2)
        ax.text(0.50*span, 3.0, r"$\vec{k}_i$  (+X)", color=color,
                fontsize=7.0, ha="center", va="bottom")
        ax.axhline(0.0, color=color, lw=0.5, ls=(0, (5, 3)), alpha=0.65, zorder=0)
    elif view == "end":
        # Looking along +X collapses the beam line to its Y-Z cross-section.
        # A hollow marker keeps the intersection readable on top of the table.
        ax.plot((0.0,), (beam_z,), linestyle="none", marker="o", markersize=4.8,
                markerfacecolor=style["canvas"], markeredgecolor=color,
                markeredgewidth=1.15, zorder=15)
        ax.plot((0.0,), (beam_z,), linestyle="none", marker=".", markersize=2.3,
                color=color, zorder=16)
        ax.text(0.02, 0.965,
                f"Пучок (+X), Z_LAB={beam_z:+.1f} мм",
                transform=ax.transAxes, color=color, fontsize=6.4,
                ha="left", va="top", zorder=16)

def _silicon_monochromator_trace(g: InstrumentGeometry):
    """Return the configured Si ray trace, or ``None`` when the layer is off."""
    if not g.monochromator_enabled:
        return None
    return trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(g),
        hkl=g.monochromator_hkl,
        asymmetry_deg=g.monochromator_asymmetry_deg,
        source_to_crystal_mm=g.monochromator_source_distance_mm,
        crystal_to_sample_mm=g.monochromator_to_sample_mm,
        crystal_length_mm=g.monochromator_crystal_length_mm,
        crystal_thickness_mm=g.monochromator_crystal_thickness_mm,
        crystal_width_mm=g.monochromator_crystal_width_mm,
    )


def _monochromator_extent_points(trace) -> np.ndarray:
    """Points required to include the complete crystal and both central rays in a view."""
    return np.vstack((
        trace.source_point,
        trace.reflection_point_kalpha1,
        trace.reflection_point_kalpha2,
        trace.exit_endpoint_kalpha1,
        trace.exit_endpoint_kalpha2,
        trace.crystal_vertices,
    ))


def _draw_silicon_monochromator_2d(ax, g: InstrumentGeometry, trace, view: str, *, style=None) -> None:
    """Draw the Si plate and wavelength-resolved central rays in an orthographic view."""
    if trace is None:
        return
    style = style or _PLOT_THEMES["light"]
    _draw_box_fill_2d(ax, trace.crystal_vertices, view, style["mono"], style["mono_plane"], 0.46)
    _draw_box_edges_2d(ax, trace.crystal_vertices, view,
                       color=style["mono_plane"], lw=0.8, zorder=8)

    if view == "side":
        # The monochromator dispersion plane is X-Z. The two incident rays
        # originate at one schematic Mo focal point and strike separate points.
        paths = (
            (trace.source_point, trace.reflection_point_kalpha1, style["beam"], (0, (4, 2)), 0.95),
            (trace.source_point, trace.reflection_point_kalpha2, style["kalpha2"], (0, (2, 2)), 1.05),
            (trace.reflection_point_kalpha1, trace.exit_endpoint_kalpha1, style["beam"], "-", 1.9),
            (trace.reflection_point_kalpha2, trace.exit_endpoint_kalpha2, style["kalpha2"], "-", 1.9),
        )
        for start, end, color, linestyle, width in paths:
            uv = np.column_stack(_project(np.vstack((start, end)), view))
            ax.plot(uv[:, 0], uv[:, 1], color=color, lw=width, ls=linestyle, zorder=9)
            delta = uv[1] - uv[0]
            if float(np.linalg.norm(delta)) > 1.0e-5:
                ax.annotate("", xy=uv[1], xytext=uv[1] - 0.12 * delta,
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=width,
                                            mutation_scale=7.0), zorder=10)
        source_u, source_v = _project(trace.source_point, view)
        ax.plot(source_u, source_v, marker="*", ms=7.0, color=style["beam"],
                mec=style["text"], mew=0.35, linestyle="none", zorder=12)
        ax.annotate("Mo-трубка\n(условный фокус)", xy=(source_u, source_v),
                    xytext=(source_u - 28.0, source_v + 18.0),
                    fontsize=5.8, color=style["text"], ha="right", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=style["muted"], lw=0.55),
                    bbox=dict(boxstyle="square,pad=0.12", fc=style["canvas"], ec="none", alpha=0.92),
                    zorder=13)
        p1u, p1v = _project(trace.reflection_point_kalpha1, view)
        p2u, p2v = _project(trace.reflection_point_kalpha2, view)
        e1u, e1v = _project(trace.exit_endpoint_kalpha1, view)
        e2u, e2v = _project(trace.exit_endpoint_kalpha2, view)
        # Place wavelength labels along their respective outgoing segments, away
        # from the sample/table hardware at the X=0 reference plane.
        label_fraction = 0.16  # put labels just downstream of the crystal, away from the sample-seat callout
        k1_mid = (p1u + label_fraction * (e1u - p1u),
                  p1v + label_fraction * (e1v - p1v))
        k2_mid = (p2u + label_fraction * (e2u - p2u),
                  p2v + label_fraction * (e2v - p2v))
        ax.text(k1_mid[0], k1_mid[1] + 5.0, "Kα₁  (+X)", fontsize=6.1,
                color=style["beam"], ha="center", va="bottom", zorder=13,
                bbox=dict(boxstyle="square,pad=0.10", fc=style["canvas"], ec="none", alpha=0.90))
        ax.text(k2_mid[0], k2_mid[1] - 5.0, "Kα₂", fontsize=6.1,
                color=style["kalpha2"], ha="center", va="top", zorder=13,
                bbox=dict(boxstyle="square,pad=0.10", fc=style["canvas"], ec="none", alpha=0.90))
        for point, color, marker in (
            (trace.reflection_point_kalpha1, style["beam"], "o"),
            (trace.reflection_point_kalpha2, style["kalpha2"], "D"),
        ):
            u, v = _project(point, view)
            ax.plot(u, v, marker=marker, ms=3.0, mfc=style["canvas"], mec=color,
                    mew=0.9, linestyle="none", zorder=12)
        center_u, center_v = _project(trace.surface_center, view)
        ax.text(center_u, center_v + 0.58 * g.monochromator_crystal_length_mm,
                f"Si({format_silicon_hkl(trace.hkl)}) · α={trace.asymmetry_deg:+.2f}°",
                fontsize=6.6, color=style["mono_plane"], ha="center", va="bottom",
                bbox=dict(boxstyle="square,pad=0.12", fc=style["canvas"], ec="none", alpha=0.92),
                zorder=13)
        # One clear marker for the reflecting planes; the plate outline represents
        # the cut surface. Their angular difference is the signed asymmetry alpha.
        plane_half = 0.28 * g.monochromator_crystal_length_mm
        plane_line = np.vstack((
            trace.surface_center - plane_half * trace.plane_tangent,
            trace.surface_center + plane_half * trace.plane_tangent,
        ))
        _line2d(ax, plane_line, view, color=style["mono_plane"], lw=1.05,
                ls=(0, (3, 1)), zorder=11)
    elif view == "end":
        # Looking along +X: show the predicted cross-sections of both outgoing rays
        # in the sample reference plane. The separation is visible as ΔZ.
        for point, color, label, marker in (
            (trace.exit_endpoint_kalpha1, style["beam"], "Kα₁", "o"),
            (trace.exit_endpoint_kalpha2, style["kalpha2"], "Kα₂", "D"),
        ):
            u, v = _project(point, view)
            ax.plot(u, v, marker=marker, ms=5.2, mfc=style["canvas"], mec=color,
                    mew=1.15, linestyle="none", zorder=18, label=label)
        ax.text(0.02, 0.035,
                f"Выходные сечения Kα₁/Kα₂; ΔZ={trace.exit_endpoint_kalpha2[2]-trace.exit_endpoint_kalpha1[2]:+.3f} мм",
                transform=ax.transAxes, fontsize=5.8, color=style["kalpha2"],
                ha="left", va="bottom", zorder=18,
                bbox=dict(boxstyle="square,pad=0.16", fc=style["canvas"],
                          ec=style["border"], lw=0.45, alpha=0.94))
    else:  # plan: both central rays remain in the X-Z plane, so angular split is invisible here.
        source_u, source_v = _project(trace.source_point, view)
        mono_u, mono_v = _project(trace.surface_center, view)
        # Show the Kα₁ output segment in plan view; it is exactly the existing +X beam.
        _line2d(ax, np.vstack((trace.reflection_point_kalpha1, trace.exit_endpoint_kalpha1)),
                view, color=style["beam"], lw=1.9, zorder=9)
        ax.plot(source_u, source_v, marker="*", ms=6.0, color=style["beam"], linestyle="none", zorder=12)
        ax.plot(mono_u, mono_v, marker="s", ms=4.5, mfc=style["canvas"],
                mec=style["mono_plane"], mew=1.0, linestyle="none", zorder=12)
        ax.annotate(f"Si({format_silicon_hkl(trace.hkl)})",
                    xy=(mono_u, mono_v), xytext=(mono_u + 9.0, mono_v + 8.0),
                    fontsize=5.8, color=style["mono_plane"],
                    arrowprops=dict(arrowstyle="-", color=style["muted"], lw=0.45),
                    bbox=dict(boxstyle="square,pad=0.10", fc=style["canvas"], ec="none", alpha=0.9),
                    zorder=13)
        ax.text(0.98, 0.91,
                "Дисперсия Kα₁/Kα₂ лежит в плоскости X–Z и в виде сверху не видна",
                transform=ax.transAxes, fontsize=5.6, color=style["muted"],
                ha="right", va="top", zorder=18)


def _draw_silicon_monochromator_3d(ax, trace, *, style=None) -> None:
    """Render the Si plate and the two source-to-sample central ray paths in 3D."""
    if trace is None:
        return
    style = style or _PLOT_THEMES["light"]
    _draw_prism_3d(ax, trace.crystal_vertices, style["mono"], 0.54,
                   style["mono_plane"], 0.65)
    paths = (
        (trace.source_point, trace.reflection_point_kalpha1, style["beam"], (0, (4, 2)), 0.95,
         "вход Kα₁"),
        (trace.source_point, trace.reflection_point_kalpha2, style["kalpha2"], (0, (2, 2)), 1.0,
         "вход Kα₂"),
        (trace.reflection_point_kalpha1, trace.exit_endpoint_kalpha1, style["beam"], "-", 1.8,
         "выход Kα₁ → прежний +X"),
        (trace.reflection_point_kalpha2, trace.exit_endpoint_kalpha2, style["kalpha2"], "-", 1.8,
         "выход Kα₂"),
    )
    for start, end, color, linestyle, width, label in paths:
        points = np.vstack((start, end))
        ax.plot(points[:, 0], points[:, 1], points[:, 2], color=color, lw=width,
                ls=linestyle, label=label, zorder=12)
    ax.scatter([trace.source_point[0]], [trace.source_point[1]], [trace.source_point[2]],
               marker="*", s=42, color=style["beam"], edgecolors=style["text"],
               linewidths=0.35, depthshade=False, label="условный фокус Mo-трубки", zorder=15)
    ax.text(*trace.surface_center, f"Si({format_silicon_hkl(trace.hkl)})\nα={trace.asymmetry_deg:+.2f}°",
            color=style["mono_plane"], fontsize=6.0)


def _arm_line_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    p = arm_endpoints(g)
    _line2d(ax, p, view, color=style["arm"], lw=1.45, ls=(0, (4, 2)), zorder=9)
    uv = _project(p, view)
    ax.plot(uv[0], uv[1], linestyle="none", marker="o", ms=3.0,
            markerfacecolor=style["canvas"], markeredgecolor=style["arm"], markeredgewidth=1.0, zorder=10)

def _draw_ring_3d(ax, g: InstrumentGeometry, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    q = nominal_points(g)
    u, v = q["psi_axis_direction"], q["table_width_axis"]
    centre = q["ring_center"]
    theta = np.linspace(0.0, 2.0*math.pi, 72, endpoint=False)
    outer, inner = g.ring_radius_mm, g.ring_radius_mm - g.ring_radial_width_mm
    half_t = 0.5*g.ring_axial_thickness_mm
    polygons = []
    # Outer and inner cylindrical walls, plus the two annular end faces.
    for radius, reverse in ((outer, False), (inner, True)):
        for i in range(len(theta)):
            a0, a1 = theta[i], theta[(i+1) % len(theta)]
            def pt(a, axial):
                return centre + axial*u + radius*(math.cos(a)*_Z + math.sin(a)*v)
            poly = np.array([pt(a0,-half_t), pt(a1,-half_t), pt(a1,half_t), pt(a0,half_t)])
            polygons.append(transform_points(poly, g))
    for axial in (-half_t, half_t):
        for i in range(len(theta)):
            a0, a1 = theta[i], theta[(i+1) % len(theta)]
            def pt(a, radius):
                return centre + axial*u + radius*(math.cos(a)*_Z + math.sin(a)*v)
            poly = np.array([pt(a0,inner), pt(a1,inner), pt(a1,outer), pt(a0,outer)])
            polygons.append(transform_points(poly, g))
    collection = Poly3DCollection(polygons, facecolors=style["ring_face"], edgecolors=style["ring_edge"],
                                  linewidths=0.16, alpha=0.63)
    ax.add_collection3d(collection)

def _draw_prism_3d(ax, vertices: np.ndarray, facecolor: str, alpha: float,
                   edgecolor: str, linewidth: float = 0.55) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    faces = [vertices[list(face)] for face in BOX_FACES]
    collection = Poly3DCollection(faces, facecolors=facecolor, edgecolors=edgecolor,
                                  linewidths=linewidth, alpha=alpha)
    ax.add_collection3d(collection)

def _draw_housing_3d(ax, g: InstrumentGeometry, *, style=None) -> None:
    """Draw the fixed omega housing as a light, open wireframe envelope.

    The source sketch shows a cylindrical pedestal but gives no surface detail.
    An opaque top disk would conceal the table/sample, so the 3D view uses only
    faint side generators and the upper/lower circular outlines.
    """
    style = style or _PLOT_THEMES["light"]
    q = nominal_points(g)
    c = q["omega_axis_point"]
    r = g.omega_stage_radius_mm
    seat_z = q["sample_seat"][2]
    z1 = seat_z - g.table_thickness_mm - g.omega_stage_top_clearance_mm
    z0 = z1 - g.omega_stage_height_mm
    theta = np.linspace(0.0, 2.0*math.pi, 96)
    x = c[0] + r*np.cos(theta)
    y = c[1] + r*np.sin(theta)
    ax.plot(x, y, np.full_like(theta, z0), color=style["border"], lw=0.55, alpha=0.78)
    ax.plot(x, y, np.full_like(theta, z1), color=style["muted"], lw=0.65, alpha=0.72)
    # Four cardinal and four diagonal generators make the cylindrical envelope
    # legible without painting an opaque cap over the sample-support geometry.
    for angle in np.linspace(0.0, 2.0*math.pi, 8, endpoint=False):
        xx = c[0] + r*math.cos(angle)
        yy = c[1] + r*math.sin(angle)
        ax.plot((xx, xx), (yy, yy), (z0, z1), color=style["border"], lw=0.45, alpha=0.58)

def _psi_sample_locus(g: InstrumentGeometry, samples: int = 181) -> np.ndarray:
    """LAB locus of the specimen seat while only the psi motor is swept.

    beta_psi and omega are held fixed.  The horizontal psi-axis line is
    invariant during this sweep; the seat moves on a circle of radius D3.
    """
    angles = np.linspace(-180.0, 180.0, max(37, int(samples)))
    return np.asarray([
        state(replace(g, psi_deg=float(angle))).sample_seat
        for angle in angles
    ], dtype=float)


def _axis_bearing_lab_deg(g: InstrumentGeometry) -> float:
    """Current LAB azimuth of the horizontal psi axis, in [-180, 180]."""
    direction = state(g).psi_axis_direction
    return math.degrees(math.atan2(float(direction[1]), float(direction[0])))


def _draw_axis_bearing_angle_2d(ax, g: InstrumentGeometry, *, style=None) -> None:
    """Show the current horizontal psi-axis azimuth in the plan view.

    beta_psi is the installation azimuth at omega=0; omega carries that axis
    around the vertical LAB axis. psi itself does not change this azimuth.
    """
    style = style or _PLOT_THEMES["light"]
    st = state(g)
    angle = math.radians(_axis_bearing_lab_deg(g))
    radius = max(10.0, min(0.24 * g.ring_radius_mm, 24.0))
    origin = st.sample_seat
    theta = np.linspace(0.0, angle, max(12, int(abs(math.degrees(angle)) / 2.0) + 2))
    arc = origin + radius * np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    _line2d(ax, arc, "plan", color=style["beta"], lw=1.2, ls="-", zorder=11)
    # The origin and endpoint make the two reference directions explicit.
    ref_end = origin + np.array((radius, 0.0, 0.0))
    axis_end = origin + radius * st.psi_axis_direction
    _line2d(ax, np.vstack((origin, ref_end)), "plan", color=style["muted"],
            lw=0.65, ls=(0, (2, 2)), zorder=10)
    _line2d(ax, np.vstack((origin, axis_end)), "plan", color=style["beta"],
            lw=1.0, zorder=10)
    # Keep the numeric label in the panel margin: placing it at the geometric
    # arc can obscure the support arm for some beta/omega values.
    ax.text(0.98, 0.96,
            rf"азимут оси в LAB: $\theta_{{\psi,LAB}}={_axis_bearing_lab_deg(g):+.1f}^\circ$",
            transform=ax.transAxes, fontsize=6.0, color=style["beta"],
            ha="right", va="top",
            bbox=dict(boxstyle="square,pad=0.14", fc=style["canvas"], ec="none", alpha=0.92),
            zorder=12)


def _draw_psi_locus_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    """Show where the sample seat moves when only the psi motor is varied."""
    style = style or _PLOT_THEMES["light"]
    locus = _psi_sample_locus(g)
    _line2d(ax, locus, view, color=style["psi"], lw=1.05,
            ls=(0, (2.0, 2.0)), alpha=0.78, zorder=6,
            label="траектория посадки при изменении ψ")
    reference = state(replace(g, psi_deg=0.0)).sample_seat
    current = state(g).sample_seat
    u0, v0 = _project(reference, view)
    uc, vc = _project(current, view)
    ax.plot(u0, v0, marker="o", ms=4.2, mfc=style["canvas"], mec=style["psi"], mew=1.0,
            linestyle="none", zorder=11)
    ax.plot(uc, vc, marker="o", ms=3.8, mfc=style["psi"], mec=style["canvas"], mew=0.55,
            linestyle="none", zorder=12)


def _draw_table_normal_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    """Draw the current table normal; it responds to psi, not to beta alone."""
    style = style or _PLOT_THEMES["light"]
    st = state(g)
    start = st.sample_center + 0.58 * g.specimen_z_mm * st.table_normal
    end = start + max(0.24 * g.ring_radius_mm, 12.0) * st.table_normal
    uv0 = np.asarray(_project(start, view), dtype=float)
    uv1 = np.asarray(_project(end, view), dtype=float)
    if np.linalg.norm(uv1 - uv0) < 1.0:
        return
    ax.annotate("", xy=uv1, xytext=uv0,
                arrowprops=dict(arrowstyle="-|>", color=style["sample"], lw=1.05,
                                mutation_scale=7.0), zorder=12)
    ax.text(float(uv1[0]), float(uv1[1]), r"$\mathbf{n}_{table}$",
            fontsize=6.0, color=style["sample"], ha="left", va="bottom", zorder=13)


def _draw_3d(ax, g: InstrumentGeometry, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    q = nominal_points(g)
    st = state(g)
    ring_paths_now = [transform_points(path, g) for path in ring_paths(g)]
    table = transform_points(table_vertices(g), g)
    specimen = transform_points(sample_vertices(g), g)
    ring_pts = np.vstack(ring_paths_now)

    ax.set_facecolor(style["canvas"])
    _draw_housing_3d(ax, g, style=style)
    # The dashed orbit is the trace of the sample seat while psi changes and
    # beta_psi / omega are held fixed. It is distinct from the axis-azimuth arc.
    psi_locus = _psi_sample_locus(g)
    ax.plot(psi_locus[:, 0], psi_locus[:, 1], psi_locus[:, 2],
            color=style["psi"], lw=0.9, alpha=0.72, linestyle=(0, (2, 2)),
            label=r"траектория посадки при вращении $\psi$", zorder=2)
    psi_reference = state(replace(g, psi_deg=0.0)).sample_seat
    ax.scatter([psi_reference[0]], [psi_reference[1]], [psi_reference[2]],
               s=18, facecolors=style["canvas"], edgecolors=style["psi"], linewidths=0.9,
               depthshade=False, zorder=11)
    _draw_ring_3d(ax, g, style=style)
    _draw_prism_3d(ax, table, style["table"], 0.48, style["text"], 0.45)
    _draw_prism_3d(ax, specimen, style["sample"], 0.78, style["text"], 0.65)

    # The arm reference line is shown explicitly: this is the horizontal invariant.
    endpoints = arm_endpoints(g)
    ax.plot(endpoints[:,0], endpoints[:,1], endpoints[:,2], color=style["arm"], lw=2.2,
            linestyle=(0,(4,2)), label="ось столика")
    ax.scatter(endpoints[:,0], endpoints[:,1], endpoints[:,2], color=style["arm"],
               edgecolors=style["canvas"], s=24, depthshade=False, zorder=10)
    ax.scatter([st.sample_seat[0]], [st.sample_seat[1]], [st.sample_seat[2]],
               color=style["omega"], s=22, depthshade=False)

    # Short, local segments of the mechanical axes.  Drawing full infinite-axis
    # surrogates distorted the 3D limits and made the instrument look tiny.
    omega_extent = max(0.72*g.omega_stage_height_mm, 0.62*g.ring_radius_mm, 28.0)
    psi_extent = max(0.62*g.ring_radius_mm, 28.0)
    om = st.omega_axis_point
    zline = np.array([om + np.array((0,0,-omega_extent)), om + np.array((0,0,omega_extent))])
    ax.plot(zline[:,0], zline[:,1], zline[:,2], color=style["omega"], lw=1.15,
            linestyle=(0,(5,2,1,2)), label=r"ось $\omega$ (LAB)")
    pp = st.psi_axis_point
    pd = st.psi_axis_direction
    pline = np.array([pp - psi_extent*pd, pp + psi_extent*pd])
    ax.plot(pline[:,0], pline[:,1], pline[:,2], color=style["psi"], lw=1.15,
            linestyle=(0,(5,2,1,2)),
            label=rf"ось $\psi$; азимут LAB={_axis_bearing_lab_deg(g):+.1f}°")

    # Fixed incident beam in LAB: +X, y=0. Its height is a configurable offset
    # from the nominal table-top plane; it does NOT follow the moving specimen.
    beam_span = max(1.7*g.ring_to_sample_mm, 180.0)
    beam_point = incident_beam_point(g)
    monochromator_trace = _silicon_monochromator_trace(g)
    if monochromator_trace is None:
        beam_start = np.array((-beam_span, 0.0, beam_point[2]), dtype=float)
        ax.quiver(*beam_start, beam_span, 0.0, 0.0,
                  color=style["beam"], linewidth=1.05, arrow_length_ratio=0.075, label=r"$\vec{k}_i$")
    else:
        _draw_silicon_monochromator_3d(ax, monochromator_trace, style=style)

    # Body-frame triad at the specimen seat: arm, table width, table normal.
    sample = st.sample_seat
    triad_len = max(0.18*g.ring_radius_mm, 12.0)
    for vec, color, label in ((st.table_arm_direction, style["arm"], "u: ось столика"),
                              (np.cross(st.table_normal, st.table_arm_direction), style["psi"], "v: ширина"),
                              (st.table_normal, style["omega"], "n: нормаль площадки")):
        ax.quiver(sample[0], sample[1], sample[2], *(triad_len*vec),
                  color=color, linewidth=1.0, arrow_length_ratio=0.16)

    optical_points = (
        _monochromator_extent_points(monochromator_trace)
        if monochromator_trace is not None else np.empty((0, 3), dtype=float)
    )
    beam_points = (np.vstack((beam_start, beam_point)) if monochromator_trace is None
                   else np.empty((0, 3), dtype=float))
    all_pts = np.vstack((ring_pts, table, specimen, endpoints, psi_locus,
                         beam_points, beam_point, optical_points))
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    # Include the housing and a restrained viewing margin.
    r = g.omega_stage_radius_mm
    seat_z = q["sample_seat"][2]
    z1 = seat_z - g.table_thickness_mm - g.omega_stage_top_clearance_mm
    z0 = z1 - g.omega_stage_height_mm
    lo = np.minimum(lo, (om[0]-r, om[1]-r, z0))
    hi = np.maximum(hi, (om[0]+r, om[1]+r, z1))
    span = max(float(np.max(hi-lo)), 80.0)
    mid = 0.5*(lo+hi)
    margin = 0.10*span
    lo, hi = mid-0.5*span-margin, mid+0.5*span+margin
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect((1.0, 1.0, 0.92))
    # Match the established crystal-geometry isometric camera: position is
    # proportional to (+1.7, -2.3, +1.6) in the laboratory coordinate system.
    ax.set_proj_type("persp", focal_length=1.0)
    camera_direction = np.asarray((1.7, -2.3, 1.6), dtype=float)
    camera_azimuth = math.degrees(math.atan2(camera_direction[1], camera_direction[0]))
    camera_elevation = math.degrees(math.atan2(
        camera_direction[2], math.hypot(camera_direction[0], camera_direction[1])
    ))
    ax.view_init(elev=camera_elevation, azim=camera_azimuth, roll=0)
    # The custom interaction layer owns pan and zoom so the visible limits are
    # explicit state and survive geometry/theme figure replacement. Matplotlib
    # retains only its well-tested left-drag camera orbit.
    ax.mouse_init(rotate_btn=1, pan_btn=None, zoom_btn=None)
    ax.set_xlabel("X, mm", fontsize=6.4, labelpad=0, color=style["muted"])
    ax.set_ylabel("Y, mm", fontsize=6.4, labelpad=0, color=style["muted"])
    ax.set_zlabel("Z, mm", fontsize=6.4, labelpad=0, color=style["muted"])
    from matplotlib.ticker import MaxNLocator
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=5.5, pad=0, colors=style["muted"])
    # The MDI subwindow already carries the panel title. A second title inside
    # the plotting surface wastes vertical space and creates visual nesting.
    ax.set_title("")
    mono_caption = ""
    if monochromator_trace is not None:
        mono_caption = (
            f"Si({format_silicon_hkl(monochromator_trace.hkl)}), α={monochromator_trace.asymmetry_deg:+.2f}°; "
            f"Kα₂−Kα₁={monochromator_trace.exit_separation_arcsec:+.1f}″\n"
        )
    ax.text2D(0.02, 0.965,
              f"Пунктир: траектория посадки при изменении ψ; сама ось ψ не поворачивается\n"
              f"βψ={g.psi_bearing_deg:+.1f}° (установка) · ω={g.omega_deg:+.1f}° · ψ={g.psi_deg:+.1f}° (мотор)\n"
              f"Пучок: ΔZ={g.incident_beam_height_offset_mm:+.1f} мм; Z_LAB={beam_point[2]:+.1f} мм\n"
              f"{mono_caption}",
              transform=ax.transAxes, fontsize=5.8, color=style["muted"], va="top")
    ax.grid(True, color=style["grid"], linewidth=0.35)
    ax.patch.set_facecolor(style["canvas"])
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        # A pane is the same surface as the canvas, not a second grey card.
        axis.pane.set_facecolor(style["canvas"])
        axis.pane.set_alpha(1.0)
        axis.pane.set_edgecolor(style["border"])
        try:
            axis.line.set_color(style["border"])
            axis.line.set_linewidth(0.55)
        except AttributeError:
            pass
        try:
            axis._axinfo["grid"]["color"] = style["grid"]
            axis._axinfo["grid"]["linewidth"] = 0.35
        except (AttributeError, KeyError, TypeError):
            pass

def make_figure(g: InstrumentGeometry, theme: str = "light"):
    from matplotlib.figure import Figure

    style = _plot_theme(theme)
    g.validate()
    q = nominal_points(g)
    st = state(g)
    monochromator_trace = _silicon_monochromator_trace(g)
    optical_points = (
        _monochromator_extent_points(monochromator_trace)
        if monochromator_trace is not None else np.empty((0, 3), dtype=float)
    )
    fig = Figure(figsize=(12.2, 8.0), dpi=120, facecolor=style["canvas"])
    grid = fig.add_gridspec(2, 2, left=0.055, right=0.975, bottom=0.075, top=0.91,
                            wspace=0.18, hspace=0.26)
    ax_a = fig.add_subplot(grid[0,0])
    ax_b = fig.add_subplot(grid[0,1])
    ax_c = fig.add_subplot(grid[1,0])
    ax_3d = fig.add_subplot(grid[1,1], projection="3d")

    fig.suptitle("ROC–MCS  |  ГЕОМЕТРИЯ И КИНЕМАТИКА УЗЛА ОБРАЗЦА",
                 fontsize=11.2, fontweight="bold", color=style["text"], y=0.982)
    fig.text(0.057, 0.942,
             r"$\beta_\psi$: установочный азимут оси в XY (не мотор)   |   "
             r"$\psi$: угол движения узла вокруг уже заданной оси   |   "
             r"$\omega$: внешняя вертикальная ступень LAB",
             fontsize=7.0, color=style["muted"], ha="left", va="center")

    # A — side elevation. The support-axis invariant is explicitly overlaid.
    _setup_2d(ax_a, "A  ·  ВИД СБОКУ  (X–Z)", "−X на листе; +X вдоль $\\vec{k}_i$", "Z, мм", style=style)
    _draw_housing_2d(ax_a, g, "side", style=style)
    (_draw_beam_2d(ax_a, "side", g, style=style) if monochromator_trace is None else None)
    _draw_silicon_monochromator_2d(ax_a, g, monochromator_trace, "side", style=style)
    _draw_axis_2d(ax_a, st.omega_axis_point, st.omega_axis_direction, "side",
                  max(g.psi_axis_height_mm+g.ring_radius_mm, 90.0), style["omega"], 0.95)
    _draw_ring_2d(ax_a, g, "side", style=style)
    _draw_table_sample_2d(ax_a, g, "side", style=style)
    _draw_table_normal_2d(ax_a, g, "side", style=style)
    _arm_line_2d(ax_a, g, "side", style=style)
    endpoints = arm_endpoints(g)
    e2u, e2v = _project(endpoints, "side")
    ax_a.text(e2u[1]-3.0, e2v[1]+5.0, "A", fontsize=6.4, fontweight="bold",
              color=style["arm"], ha="right", va="bottom")
    ax_a.annotate("опорная точка образца", xy=(e2u[0],e2v[0]),
                  xytext=(e2u[0]+17,e2v[0]+0.25*g.ring_radius_mm), fontsize=6.5,
                  color=style["omega"], arrowprops=dict(arrowstyle="-",lw=0.5,color=style["omega"]))
    # Dimensioning only in the nominal pose; never dimension a tilted projection as a true length.
    nominal = (abs(g.omega_deg)<1e-9 and abs(g.psi_deg)<1e-9 and abs(g.psi_bearing_deg)<1e-9)
    if nominal:
        seat = q["sample_seat"]
        attach = q["ring_attachment"]
        u_dim, v_dim = _project(np.vstack((seat,attach)),"side")
        p_seat = (u_dim[0], v_dim[0])
        p_attach = (u_dim[1], v_dim[1])
        _dimension(ax_a, p_seat, p_attach, f"D1 = {g.ring_to_sample_mm:.1f} mm",
                   offset=(0,-max(10.0,0.55*g.table_thickness_mm)), style=style)
        # Put the vertical D2 dimension just to the sample-side of the ring;
        # a rotated label fits without colliding with the Z-axis title.
        d2x = p_attach[0] + max(9.0, 0.10*g.ring_radial_width_mm + 6.0)
        _dimension(ax_a,(d2x,0.0),(d2x,g.psi_axis_height_mm),
                   f"D2 = {g.psi_axis_height_mm:.1f} mm",offset=(0,0),
                   text_shift=(4,0),text_rotation=90, style=style)
    # A-axis range from transformed hardware plus compact margins.
    housing_lo, housing_hi = omega_stage_bounds(g)
    housing_corners = _box_corners(housing_lo, housing_hi)
    a_pts = np.vstack([
        *[transform_points(p,g) for p in (ring_paths(g)+[table_vertices(g),sample_vertices(g)])],
        housing_corners,
        optical_points,
    ])
    a_u,a_v = _project(a_pts,"side")
    a_lo,a_hi = a_u.min(),a_u.max()
    housing_bottom_z = housing_lo[2]
    beam_z = float(incident_beam_point(g)[2])
    z_lo,z_hi = min(housing_bottom_z-8,a_v.min()-8,beam_z-8), max(a_v.max(),g.psi_axis_height_mm+g.ring_radius_mm,beam_z+8)+10
    a_margin = 0.08 * (a_hi - a_lo)
    beam_span = max(g.ring_to_sample_mm + 1.8*g.omega_stage_radius_mm, 180.0)
    if monochromator_trace is None:
        ax_a.set_xlim(min(a_lo-a_margin, -0.045*beam_span),
                      max(a_hi+a_margin, beam_span+0.045*beam_span))
    else:
        ax_a.set_xlim(a_lo-a_margin, a_hi+a_margin)
    ax_a.set_ylim(z_lo,z_hi)

    # B — end view along the incident beam; this exposes the roll of the table top.
    _setup_2d(ax_b, "B  ·  ВИД ПО ОСИ ПУЧКА  (Y–Z)", "Y, мм", "Z, мм", style=style)
    _draw_housing_2d(ax_b,g,"end", style=style)
    (_draw_beam_2d(ax_b, "end", g, style=style) if monochromator_trace is None else None)
    _draw_silicon_monochromator_2d(ax_b, g, monochromator_trace, "end", style=style)
    _draw_ring_2d(ax_b,g,"end", style=style)
    _draw_table_sample_2d(ax_b,g,"end", style=style)
    _draw_table_normal_2d(ax_b, g, "end", style=style)
    _draw_axis_2d(ax_b,st.omega_axis_point,st.omega_axis_direction,"end",
                  max(g.psi_axis_height_mm+g.ring_radius_mm,100.0),style["omega"],0.9)
    _draw_axis_2d(ax_b,st.psi_axis_point,st.psi_axis_direction,"end",
                  max(g.ring_radius_mm*1.25,45.0),style["psi"],1.0)
    _arm_line_2d(ax_b,g,"end", style=style)
    # Mark the psi-axis even when it is end-on.
    pu,pv = _project(st.psi_axis_point,"end")
    p2 = _project(st.psi_axis_point+st.psi_axis_direction,"end")
    if np.linalg.norm(p2-np.array((pu,pv))) < 1e-8:
        ax_b.plot(pu,pv,marker="o",ms=3.2,color=style["psi"],zorder=9)
        ax_b.annotate(r"ось $\psi$ (вдоль пучка)",xy=(pu,pv),xytext=(pu+0.48*g.ring_radius_mm,pv+0.2*g.ring_radius_mm),
                      fontsize=6.4,color=style["psi"],arrowprops=dict(arrowstyle="-",lw=0.5,color=style["psi"]))
    if nominal:
        _dimension(ax_b,(0,g.psi_axis_height_mm),(0,g.psi_axis_height_mm-g.ring_radius_mm),
                   f"D3 = {g.ring_radius_mm:.1f} mm",offset=(0.16*g.ring_radius_mm,0),text_shift=(4,0), style=style)
    b_optical_points = (
        np.vstack((monochromator_trace.crystal_vertices,
                   monochromator_trace.exit_endpoint_kalpha1,
                   monochromator_trace.exit_endpoint_kalpha2))
        if monochromator_trace is not None else np.empty((0, 3), dtype=float)
    )
    b_pts = np.vstack([
        *[transform_points(p,g) for p in (ring_paths(g)+[table_vertices(g),sample_vertices(g)])],
        housing_corners,
        b_optical_points,
    ])
    b_u,b_v = _project(b_pts,"end")
    bspan=max(g.ring_radius_mm*1.45,g.omega_stage_radius_mm*1.2,45.0)
    ax_b.set_xlim(min(-bspan,b_u.min()-8),max(bspan,b_u.max()+8))
    ax_b.set_ylim(min(housing_bottom_z-8,b_v.min()-8,beam_z-8),
                  max(b_v.max()+10,g.psi_axis_height_mm+g.ring_radius_mm+8,beam_z+8))

    # C — plan view: shows the installation azimuth of the horizontal psi axis.
    _setup_2d(ax_c,"C  ·  ВИД СВЕРХУ  (X–Y)","−X на листе; +X вдоль $\\vec{k}_i$","Y, мм", style=style)
    _draw_housing_2d(ax_c,g,"plan", style=style)
    (_draw_beam_2d(ax_c, "plan", g, style=style) if monochromator_trace is None else None)
    _draw_silicon_monochromator_2d(ax_c, g, monochromator_trace, "plan", style=style)
    _draw_ring_2d(ax_c,g,"plan", style=style)
    _draw_table_sample_2d(ax_c,g,"plan", style=style)
    _draw_axis_2d(ax_c,st.psi_axis_point,st.psi_axis_direction,"plan",
                  max(g.ring_to_sample_mm*0.8,70.0),style["psi"],1.0)
    _arm_line_2d(ax_c,g,"plan", style=style)
    _draw_axis_bearing_angle_2d(ax_c, g, style=style)
    ou,ov=_project(st.omega_axis_point,"plan")
    ax_c.plot(ou,ov,marker="+",ms=9,mew=1.15,color=style["omega"],zorder=9)
    ax_c.text(ou+4,ov+4,r"$\omega$",fontsize=7.0,color=style["omega"],fontweight="bold")
    omega_locus=[]
    omega_save=g.omega_deg
    try:
        for angle in np.linspace(-180,180,361):
            g.omega_deg=float(angle)
            omega_locus.append(transform_points(q["ring_center"],g))
    finally:
        g.omega_deg=omega_save
    _line2d(ax_c,np.asarray(omega_locus),"plan",color=style["omega"],lw=0.75,ls=(0,(2.5,2.5)),zorder=2)
    c_pts=np.vstack([
        *[transform_points(p,g) for p in (ring_paths(g)+[table_vertices(g),sample_vertices(g)])],
        housing_corners,
        np.asarray(omega_locus,dtype=float),
        optical_points,
    ])
    c_u,c_v=_project(c_pts,"plan")
    cspan=max(g.omega_stage_radius_mm*1.3,g.ring_to_sample_mm+g.ring_radius_mm,70.0)
    beam_span = max(g.ring_to_sample_mm + 1.8*g.omega_stage_radius_mm, 180.0)
    if monochromator_trace is None:
        ax_c.set_xlim(min(-cspan*1.2,c_u.min()-10),
                      max(cspan*0.8,c_u.max()+10,beam_span+0.045*beam_span))
    else:
        ax_c.set_xlim(min(-cspan*1.2,c_u.min()-10), c_u.max()+10)
    ax_c.set_ylim(c_v.min()-10,c_v.max()+10)
    if abs(g.incident_beam_height_offset_mm) > 1e-9:
        ax_c.text(0.98, 0.035,
                  f"ΔZ пучка = {g.incident_beam_height_offset_mm:+.1f} мм (высота не отображается в XY)",
                  transform=ax_c.transAxes, fontsize=5.8, color=style["beam"],
                  ha="right", va="bottom")

    # D — full 3D scene; Axes3D provides orbit, while the interaction layer owns zoom/pan.
    _draw_3d(ax_3d,g, style=style)

    dz=endpoints[1,2]-endpoints[0,2]
    fig.text(0.055,0.028,
             f"Проверка жёсткого звена: ΔZ(ось столика) = {dz:+.3e} mm   |   "
             f"основание образца лежит на верхней плоскости столика   |   "
             f"βψ(установка)={g.psi_bearing_deg:+.2f}°   ω={g.omega_deg:+.2f}°   ψ(мотор)={g.psi_deg:+.2f}°",
             fontsize=7.0,color=style["arm"],ha="left",va="center")
    return fig

def _panel_limits_from_points(ax, points, view: str, *, pad_fraction: float = 0.08,
                              min_pad: float = 8.0) -> None:
    u, v = _project(np.asarray(points, dtype=float), view)
    u0, u1 = float(np.min(u)), float(np.max(u))
    v0, v1 = float(np.min(v)), float(np.max(v))
    du = max(u1 - u0, min_pad * 2.0)
    dv = max(v1 - v0, min_pad * 2.0)
    pu, pv = max(min_pad, du * pad_fraction), max(min_pad, dv * pad_fraction)
    ax.set_xlim(u0 - pu, u1 + pu)
    ax.set_ylim(v0 - pv, v1 + pv)


def _include_incident_beam_2d(ax, g: InstrumentGeometry, *, view: str) -> None:
    """Keep the incoming-beam arrow and its actual projected position in view."""
    span = max(g.ring_to_sample_mm + 1.8 * g.omega_stage_radius_mm, 180.0)
    low, high = map(float, ax.get_xlim())
    margin = max(8.0, 0.045 * span)
    ax.set_xlim(min(low, -margin), max(high, span + margin))
    if view == "side":
        beam_z = float(incident_beam_point(g)[2])
        low_z, high_z = map(float, ax.get_ylim())
        ax.set_ylim(min(low_z, beam_z - margin), max(high_z, beam_z + margin))



def capture_panel_view_limits(ax, panel_key: str):
    """Return the current visible limits for one independent panel."""
    if str(panel_key).lower() == "d":
        return (tuple(map(float, ax.get_xlim3d())),
                tuple(map(float, ax.get_ylim3d())),
                tuple(map(float, ax.get_zlim3d())))
    return (tuple(map(float, ax.get_xlim())), tuple(map(float, ax.get_ylim())))


def remember_default_panel_view(ax, panel_key: str) -> None:
    """Store the automatic limits and camera for deterministic reset and view presets."""
    key = str(panel_key).lower()
    ax._instrument_default_view_limits = capture_panel_view_limits(ax, key)
    if key == "d":
        ax._instrument_default_camera = (
            float(ax.elev), float(ax.azim), float(getattr(ax, "roll", 0.0)),
            float(getattr(ax, "_focal_length", 1.0)),
        )


def _set_camera_angles(ax, elevation: float, azimuth: float, roll: float = 0.0) -> None:
    """Set mplot3d angles while remaining compatible with older Matplotlib versions."""
    try:
        ax.view_init(elev=float(elevation), azim=float(azimuth), roll=float(roll))
    except TypeError:  # Matplotlib before the roll argument was introduced.
        ax.view_init(elev=float(elevation), azim=float(azimuth))


def reset_panel_view(ax, panel_key: str) -> None:
    """Restore automatic bounds and the canonical camera for one panel."""
    key = str(panel_key).lower()
    limits = getattr(ax, "_instrument_default_view_limits", None)
    if limits is not None:
        apply_panel_view_limits(ax, key, limits)
    if key == "d":
        camera = getattr(ax, "_instrument_default_camera", None)
        if camera is not None:
            elevation, azimuth, roll, focal_length = camera
            ax.set_proj_type("persp", focal_length=max(1e-6, float(focal_length)))
            _set_camera_angles(ax, elevation, azimuth, roll)
        ax.mouse_init(rotate_btn=1, pan_btn=None, zoom_btn=None)


def set_camera_axis_view(ax, axis: str, polarity: int = 1) -> None:
    """Look along a signed laboratory axis without changing geometry or model state."""
    axis = str(axis).strip().lower()
    polarity = 1 if int(polarity) > 0 else -1
    if axis not in {"x", "y", "z"}:
        raise ValueError("Ось ракурса должна быть x, y или z.")
    if str(getattr(ax, "name", "")) != "3d":
        raise ValueError("Стандартные ракурсы доступны только для 3D-панели.")

    # Camera position follows the LAB axis; the up-vector is chosen so Z remains
    # vertical in X/Y views and Y is vertical in the top/bottom views.
    directions = {
        "x": (0.0, 0.0),
        "y": (0.0, 90.0),
        "z": (90.0, -90.0),
    }
    elevation, azimuth = directions[axis]
    if axis == "z" and polarity < 0:
        elevation = -90.0
        # Keep +LAB Y upright from below, matching the VTK camera convention.
        azimuth = 90.0
    elif axis != "z" and polarity < 0:
        azimuth = (azimuth + 180.0 + 180.0) % 360.0 - 180.0
    ax.set_proj_type("persp", focal_length=max(1e-6, float(getattr(ax, "_focal_length", 1.0))))
    _set_camera_angles(ax, elevation, azimuth, 0.0)
    defaults = getattr(ax, "_instrument_default_view_limits", None)
    if defaults is not None:
        apply_panel_view_limits(ax, "d", defaults)
    ax.mouse_init(rotate_btn=1, pan_btn=None, zoom_btn=None)


def set_camera_perspective_view(ax) -> None:
    """Restore the canonical perspective isometric camera used at scene startup."""
    if str(getattr(ax, "name", "")) != "3d":
        return
    camera = getattr(ax, "_instrument_default_camera", None)
    if camera is None:
        _set_camera_angles(ax, 29.4, -53.5, 0.0)
        ax.set_proj_type("persp", focal_length=1.0)
    else:
        elevation, azimuth, roll, focal_length = camera
        ax.set_proj_type("persp", focal_length=max(1e-6, float(focal_length)))
        _set_camera_angles(ax, elevation, azimuth, roll)
    # Like the reference application's standard-camera command, return to a
    # complete instrument view rather than leaving a cropped orthographic face.
    defaults = getattr(ax, "_instrument_default_view_limits", None)
    if defaults is not None:
        apply_panel_view_limits(ax, "d", defaults)
    ax.mouse_init(rotate_btn=1, pan_btn=None, zoom_btn=None)


def panel_view_was_adjusted(current, default, *, abs_tol: float = 1e-7, rel_tol: float = 1e-8) -> bool:
    """True when the user has panned/zoomed away from the automatic view limits."""
    if current is None or default is None or len(current) != len(default):
        return False
    import math
    for current_axis, default_axis in zip(current, default):
        if len(current_axis) != len(default_axis):
            return False
        for value, reference in zip(current_axis, default_axis):
            if not math.isclose(float(value), float(reference), abs_tol=abs_tol, rel_tol=rel_tol):
                return True
    return False


def apply_panel_view_limits(ax, panel_key: str, limits) -> None:
    """Apply a saved visible view to a freshly created panel Axes."""
    if limits is None:
        return
    if str(panel_key).lower() == "d":
        ax.set_xlim3d(limits[0])
        ax.set_ylim3d(limits[1])
        ax.set_zlim3d(limits[2])
    else:
        ax.set_xlim(limits[0])
        ax.set_ylim(limits[1])

def make_panel_figure(g: InstrumentGeometry, panel_key: str, theme: str = "light"):
    """Create one independent scientific view: A, B, C or D (interactive 3D).

    Figures are deliberately independent so a QMdiSubWindow can be moved,
    resized, maximized, minimized and restored without affecting its siblings.
    No geometry is reconstructed here: every artist consumes the same
    InstrumentGeometry and the shared transform functions.
    """
    from matplotlib.figure import Figure

    style = _plot_theme(theme)
    g.validate()
    key = str(panel_key).lower()
    if key not in {"a", "b", "c", "d"}:
        raise ValueError(f"Неизвестная панель {panel_key!r}; ожидается A, B, C или D.")

    fig = Figure(figsize=(6.4, 4.7), dpi=110, facecolor=style["canvas"])
    if key == "d":
        ax = fig.add_subplot(111, projection="3d")
        _draw_3d(ax, g, style=style)
        remember_default_panel_view(ax, key)
        fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.995)
        return fig

    q = nominal_points(g)
    st = state(g)
    monochromator_trace = _silicon_monochromator_trace(g)
    optical_points = (
        _monochromator_extent_points(monochromator_trace)
        if monochromator_trace is not None else np.empty((0, 3), dtype=float)
    )
    housing_lo, housing_hi = omega_stage_bounds(g)
    housing_corners = _box_corners(housing_lo, housing_hi)
    hardware = [transform_points(p, g) for p in
                (ring_paths(g) + [table_vertices(g), sample_vertices(g)])]
    if key == "a":
        panel_extra = optical_points
    elif key == "b" and monochromator_trace is not None:
        panel_extra = np.vstack((monochromator_trace.crystal_vertices,
                                 monochromator_trace.exit_endpoint_kalpha1,
                                 monochromator_trace.exit_endpoint_kalpha2))
    elif key == "c":
        panel_extra = optical_points
    else:
        panel_extra = np.empty((0, 3), dtype=float)
    all_points = np.vstack([*hardware, housing_corners, panel_extra])
    nominal_pose = (abs(g.omega_deg) < 1e-9 and abs(g.psi_deg) < 1e-9
                    and abs(g.psi_bearing_deg) < 1e-9)

    if key == "a":
        ax = fig.add_subplot(111)
        _setup_2d(ax, "A  ·  ВИД СБОКУ  (X–Z)",
                  "−X на листе; +X вдоль $\\vec{k}_i$", "Z, мм", style=style)
        _draw_housing_2d(ax, g, "side", style=style)
        (_draw_beam_2d(ax, "side", g, style=style) if monochromator_trace is None else None)
        _draw_silicon_monochromator_2d(ax, g, monochromator_trace, "side", style=style)
        _draw_axis_2d(ax, st.omega_axis_point, st.omega_axis_direction, "side",
                      max(g.psi_axis_height_mm + g.ring_radius_mm, 90.0), style["omega"], 0.95)
        _draw_ring_2d(ax, g, "side", style=style)
        _draw_table_sample_2d(ax, g, "side", style=style)
        _draw_table_normal_2d(ax, g, "side", style=style)
        _arm_line_2d(ax, g, "side", style=style)
        endpoints = arm_endpoints(g)
        eu, ev = _project(endpoints, "side")
        ax.text(eu[1]-3.0, ev[1]+4.0, "A", fontsize=7, fontweight="bold",
                color=style["arm"], ha="right", va="bottom")
        if nominal_pose:
            seat, attach = q["sample_seat"], q["ring_attachment"]
            u_dim, v_dim = _project(np.vstack((seat, attach)), "side")
            _dimension(ax, (u_dim[0], v_dim[0]), (u_dim[1], v_dim[1]),
                       f"D1 = {g.ring_to_sample_mm:.1f} mm",
                       offset=(0, -max(10.0, 0.55*g.table_thickness_mm)), style=style)
            d2x = u_dim[1] + max(9.0, 0.10*g.ring_radial_width_mm + 6.0)
            _dimension(ax, (d2x, 0.0), (d2x, g.psi_axis_height_mm),
                       f"D2 = {g.psi_axis_height_mm:.1f} mm",
                       text_shift=(4,0), text_rotation=90, style=style)
        _panel_limits_from_points(ax, all_points, "side", pad_fraction=0.09, min_pad=9.0)
        if monochromator_trace is None:
            _include_incident_beam_2d(ax, g, view="side")
        ax.set_title("Продольное звено и высота D2", fontsize=7.0,
                     loc="left", color=style["muted"], pad=4)

    elif key == "b":
        ax = fig.add_subplot(111)
        _setup_2d(ax, "B  ·  ВИД ПО ОСИ ПУЧКА  (Y–Z)", "Y, мм", "Z, мм", style=style)
        _draw_housing_2d(ax, g, "end", style=style)
        (_draw_beam_2d(ax, "end", g, style=style) if monochromator_trace is None else None)
        _draw_silicon_monochromator_2d(ax, g, monochromator_trace, "end", style=style)
        _draw_ring_2d(ax, g, "end", style=style)
        _draw_psi_locus_2d(ax, g, "end", style=style)
        _draw_table_sample_2d(ax, g, "end", style=style)
        _draw_table_normal_2d(ax, g, "end", style=style)
        _draw_axis_2d(ax, st.omega_axis_point, st.omega_axis_direction, "end",
                      max(g.psi_axis_height_mm + g.ring_radius_mm, 100.0), style["omega"], 0.9)
        _draw_axis_2d(ax, st.psi_axis_point, st.psi_axis_direction, "end",
                      max(g.ring_radius_mm * 1.25, 45.0), style["psi"], 1.0)
        _arm_line_2d(ax, g, "end", style=style)
        pu, pv = _project(st.psi_axis_point, "end")
        p2 = _project(st.psi_axis_point + st.psi_axis_direction, "end")
        if np.linalg.norm(p2 - np.array((pu, pv))) < 1e-8:
            ax.plot(pu, pv, marker="o", ms=3.2, color=style["psi"], zorder=9)
            ax.annotate(r"ось $\psi$ (вдоль пучка)", xy=(pu,pv),
                        xytext=(pu + 0.48*g.ring_radius_mm,
                                pv + 0.2*g.ring_radius_mm), fontsize=6.6,
                        color=style["psi"], arrowprops=dict(arrowstyle="-", lw=0.5, color=style["psi"]))
        if nominal_pose:
            _dimension(ax, (0, g.psi_axis_height_mm),
                       (0, g.psi_axis_height_mm-g.ring_radius_mm),
                       f"D3 = {g.ring_radius_mm:.1f} mm",
                       offset=(0.16*g.ring_radius_mm, 0), text_shift=(4,0), style=style)
        _panel_limits_from_points(ax, np.vstack((all_points, incident_beam_point(g))),
                                  "end", pad_fraction=0.12, min_pad=10.0)
        ax.text(0.02, 0.025, "Синяя пунктирная линия: траектория посадки при изменении ψ;\nβψ задаёт направление этой траектории.",
            transform=ax.transAxes, fontsize=5.8, color=style["psi"], va="bottom",
            bbox=dict(boxstyle="square,pad=0.12", fc=style["canvas"], ec="none", alpha=0.90))
        ax.set_title("Кольцо и площадка в поперечной проекции", fontsize=7.0,
                     loc="left", color=style["muted"], pad=4)

    else:  # C — plan view
        ax = fig.add_subplot(111)
        _setup_2d(ax, "C  ·  ВИД СВЕРХУ  (X–Y)",
                  "−X на листе; +X вдоль $\\vec{k}_i$", "Y, мм", style=style)
        _draw_housing_2d(ax, g, "plan", style=style)
        (_draw_beam_2d(ax, "plan", g, style=style) if monochromator_trace is None else None)
        _draw_silicon_monochromator_2d(ax, g, monochromator_trace, "plan", style=style)
        _draw_ring_2d(ax, g, "plan", style=style)
        _draw_table_sample_2d(ax, g, "plan", style=style)
        _draw_axis_2d(ax, st.psi_axis_point, st.psi_axis_direction, "plan",
                      max(g.ring_to_sample_mm * 0.8, 70.0), style["psi"], 1.0)
        _arm_line_2d(ax, g, "plan", style=style)
        _draw_axis_bearing_angle_2d(ax, g, style=style)
        ou, ov = _project(st.omega_axis_point, "plan")
        ax.plot(ou, ov, marker="+", ms=9, mew=1.15, color=style["omega"], zorder=9)
        ax.text(ou+4, ov+4, r"$\omega$", fontsize=7.0, color=style["omega"], fontweight="bold")
        omega_locus = []
        original_omega = g.omega_deg
        try:
            for angle in np.linspace(-180.0, 180.0, 181):
                g.omega_deg = float(angle)
                omega_locus.append(transform_points(q["ring_center"], g))
        finally:
            g.omega_deg = original_omega
        _line2d(ax, np.asarray(omega_locus), "plan", color=style["omega"],
                lw=0.75, ls=(0, (2.5, 2.5)), zorder=2)
        _panel_limits_from_points(ax, np.vstack((all_points, np.asarray(omega_locus))),
                                  "plan", pad_fraction=0.10, min_pad=12.0)
        if monochromator_trace is None:
            _include_incident_beam_2d(ax, g, view="plan")
        if abs(g.incident_beam_height_offset_mm) > 1e-9:
            ax.text(0.98, 0.035,
                    f"ΔZ пучка = {g.incident_beam_height_offset_mm:+.1f} мм (высота не отображается в XY)",
                    transform=ax.transAxes, fontsize=5.8, color=style["beam"],
                    ha="right", va="bottom")
        ax.set_title("Траектория центра кольца при внешнем вращении ω", fontsize=7.0,
                     loc="left", color=style["muted"], pad=4)

    # Keep one consistent annotation line in the footer of every orthographic panel.
    endpoints = arm_endpoints(g)
    dz = float(endpoints[1, 2] - endpoints[0, 2])
    fig.text(0.02, 0.015,
             f"ΔZ продольной оси = {dz:+.2e} mm   ·   βψ(установка)={g.psi_bearing_deg:+.2f}°   "
             f"ω={g.omega_deg:+.2f}°   ψ(мотор)={g.psi_deg:+.2f}°",
             fontsize=7.0, color=style["arm"], ha="left", va="bottom")
    remember_default_panel_view(ax, key)
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.09, top=0.94)
    return fig
