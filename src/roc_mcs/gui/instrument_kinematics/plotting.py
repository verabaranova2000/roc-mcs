from __future__ import annotations

"""Pure Matplotlib rendering for instrument-kinematics workspace panels.

This module contains presentation code only. All positions, rotations and
rigid-body transforms are delegated to diffraction_geometry.instrument_kinematics.
"""

import math
from dataclasses import replace
import numpy as np

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry, arm_endpoints, nominal_points, omega_stage_bounds,
    ring_paths, sample_vertices, state, table_vertices, transform_points,
)

# restrained technical-drawing palette shared with the verified static preview
C_DARK = "#26343c"
C_MID = "#64737c"
C_LIGHT = "#c7d0d5"
C_OMEGA = "#b44b45"
C_PSI = "#2674a6"
C_BETA = "#8664a8"
C_BEAM = "#c18a19"
C_ARM = "#16806b"
C_SAMPLE = "#6e91b4"
C_TABLE = "#aab8c2"
C_HOUSING = "#e8edef"
C_GRID = "#e4e9ec"
_Z = np.array((0.0, 0.0, 1.0), dtype=float)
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

def _dimension(ax, p1, p2, label: str, offset=(0.0, 0.0), text_shift=(0.0, 0.0), text_rotation: float = 0.0) -> None:
    a0, b0 = np.asarray(p1, float), np.asarray(p2, float)
    off = np.asarray(offset, float)
    a, b = a0 + off, b0 + off
    ax.annotate("", xy=b, xytext=a,
                arrowprops=dict(arrowstyle="<->", color=C_MID, lw=0.75, shrinkA=0, shrinkB=0))
    ax.plot((a0[0], a[0]), (a0[1], a[1]), color=C_MID, lw=0.55)
    ax.plot((b0[0], b[0]), (b0[1], b[1]), color=C_MID, lw=0.55)
    mid = 0.5 * (a + b) + np.asarray(text_shift, float)
    ax.text(mid[0], mid[1], label, ha="center", va="center", rotation=text_rotation, fontsize=7.0,
            color=C_DARK, bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.94))

def _setup_2d(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=9.0, loc="left", pad=6, fontweight="bold", color=C_DARK)
    ax.set_xlabel(xlabel, fontsize=7.0, labelpad=2, color=C_MID)
    ax.set_ylabel(ylabel, fontsize=7.0, labelpad=2, color=C_MID)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_color(C_LIGHT)
        spine.set_linewidth(0.7)
    ax.set_facecolor("white")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(False)

def _draw_axis_2d(ax, point: np.ndarray, direction: np.ndarray, view: str,
                  extent: float, color: str, lw: float = 1.0) -> None:
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    _line2d(ax, np.vstack((point - extent*d, point + extent*d)), view,
            color=color, lw=lw, ls=(0, (5, 2, 1, 2)), zorder=3)

def _draw_ring_2d(ax, g: InstrumentGeometry, view: str) -> None:
    for path in ring_paths(g):
        _line2d(ax, transform_points(path, g), view, color=C_DARK, lw=1.0, zorder=4)

def _draw_table_sample_2d(ax, g: InstrumentGeometry, view: str) -> None:
    table = transform_points(table_vertices(g), g)
    specimen = transform_points(sample_vertices(g), g)
    _draw_box_fill_2d(ax, table, view, C_TABLE, C_DARK, 0.34)
    _draw_box_edges_2d(ax, table, view, color=C_DARK, lw=0.8, zorder=5)
    _draw_box_fill_2d(ax, specimen, view, C_SAMPLE, C_DARK, 0.42)
    _draw_box_edges_2d(ax, specimen, view, color=C_DARK, lw=1.0, zorder=7)

def _draw_housing_2d(ax, g: InstrumentGeometry, view: str) -> None:
    from matplotlib.patches import Circle, Rectangle

    q = nominal_points(g)
    c = q["omega_axis_point"]
    top = q["sample_seat"][2] - g.table_thickness_mm - g.omega_stage_top_clearance_mm
    bottom = top - g.omega_stage_height_mm
    r = g.omega_stage_radius_mm
    if view == "side":
        ax.add_patch(Rectangle((-c[0]-r, bottom), 2*r, top-bottom,
                               facecolor=C_HOUSING, edgecolor=C_LIGHT, lw=0.9, zorder=0))
        ax.plot((-c[0]-r, -c[0]+r), (top, top), color=C_MID, lw=1.05, zorder=1)
    elif view == "end":
        ax.add_patch(Rectangle((c[1]-r, bottom), 2*r, top-bottom,
                               facecolor=C_HOUSING, edgecolor=C_LIGHT, lw=0.9, zorder=0))
        ax.plot((c[1]-r, c[1]+r), (top, top), color=C_MID, lw=1.05, zorder=1)
    elif view == "plan":
        ax.add_patch(Circle((-c[0], c[1]), r, facecolor=C_HOUSING,
                            edgecolor=C_LIGHT, lw=0.9, zorder=0))
        ax.plot(-c[0], c[1], marker="+", color=C_MID, ms=7, mew=0.9, zorder=1)

def _draw_beam_2d(ax, view: str, g: InstrumentGeometry) -> None:
    if view not in {"side", "plan"}:
        return
    span = max(g.ring_to_sample_mm + 1.8*g.omega_stage_radius_mm, 180.0)
    ax.annotate("", xy=(0.0, 0.0), xytext=(span, 0.0),
                arrowprops=dict(arrowstyle="-|>", color=C_BEAM, lw=1.25, mutation_scale=10), zorder=2)
    ax.text(0.50*span, 3.0, r"$\vec{k}_i$  (+X)", color=C_BEAM,
            fontsize=7.0, ha="center", va="bottom")
    ax.axhline(0.0, color=C_BEAM, lw=0.5, ls=(0, (5, 3)), alpha=0.65, zorder=0)

def _arm_line_2d(ax, g: InstrumentGeometry, view: str) -> None:
    p = arm_endpoints(g)
    _line2d(ax, p, view, color=C_ARM, lw=1.45, ls=(0, (4, 2)), zorder=9)
    uv = _project(p, view)
    ax.plot(uv[0], uv[1], linestyle="none", marker="o", ms=3.0,
            markerfacecolor="white", markeredgecolor=C_ARM, markeredgewidth=1.0, zorder=10)

def _draw_ring_3d(ax, g: InstrumentGeometry) -> None:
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
    collection = Poly3DCollection(polygons, facecolors="#d7e0e5", edgecolors="#60717a",
                                  linewidths=0.16, alpha=0.63)
    ax.add_collection3d(collection)

def _draw_prism_3d(ax, vertices: np.ndarray, facecolor: str, alpha: float,
                   edgecolor: str, linewidth: float = 0.55) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    faces = [vertices[list(face)] for face in BOX_FACES]
    collection = Poly3DCollection(faces, facecolors=facecolor, edgecolors=edgecolor,
                                  linewidths=linewidth, alpha=alpha)
    ax.add_collection3d(collection)

def _draw_housing_3d(ax, g: InstrumentGeometry) -> None:
    """Draw the fixed omega housing as a light, open wireframe envelope.

    The source sketch shows a cylindrical pedestal but gives no surface detail.
    An opaque top disk would conceal the table/sample, so the 3D view uses only
    faint side generators and the upper/lower circular outlines.
    """
    q = nominal_points(g)
    c = q["omega_axis_point"]
    r = g.omega_stage_radius_mm
    seat_z = q["sample_seat"][2]
    z1 = seat_z - g.table_thickness_mm - g.omega_stage_top_clearance_mm
    z0 = z1 - g.omega_stage_height_mm
    theta = np.linspace(0.0, 2.0*math.pi, 96)
    x = c[0] + r*np.cos(theta)
    y = c[1] + r*np.sin(theta)
    ax.plot(x, y, np.full_like(theta, z0), color=C_LIGHT, lw=0.55, alpha=0.78)
    ax.plot(x, y, np.full_like(theta, z1), color=C_MID, lw=0.65, alpha=0.72)
    # Four cardinal and four diagonal generators make the cylindrical envelope
    # legible without painting an opaque cap over the sample-support geometry.
    for angle in np.linspace(0.0, 2.0*math.pi, 8, endpoint=False):
        xx = c[0] + r*math.cos(angle)
        yy = c[1] + r*math.sin(angle)
        ax.plot((xx, xx), (yy, yy), (z0, z1), color=C_LIGHT, lw=0.45, alpha=0.58)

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


def _draw_axis_bearing_angle_2d(ax, g: InstrumentGeometry) -> None:
    """Show the current horizontal psi-axis azimuth in the plan view.

    beta_psi is the installation azimuth at omega=0; omega carries that axis
    around the vertical LAB axis. psi itself does not change this azimuth.
    """
    st = state(g)
    angle = math.radians(_axis_bearing_lab_deg(g))
    radius = max(10.0, min(0.24 * g.ring_radius_mm, 24.0))
    origin = st.sample_seat
    theta = np.linspace(0.0, angle, max(12, int(abs(math.degrees(angle)) / 2.0) + 2))
    arc = origin + radius * np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
    _line2d(ax, arc, "plan", color=C_BETA, lw=1.2, ls="-", zorder=11)
    # The origin and endpoint make the two reference directions explicit.
    ref_end = origin + np.array((radius, 0.0, 0.0))
    axis_end = origin + radius * st.psi_axis_direction
    _line2d(ax, np.vstack((origin, ref_end)), "plan", color=C_MID,
            lw=0.65, ls=(0, (2, 2)), zorder=10)
    _line2d(ax, np.vstack((origin, axis_end)), "plan", color=C_BETA,
            lw=1.0, zorder=10)
    # Keep the numeric label in the panel margin: placing it at the geometric
    # arc can obscure the support arm for some beta/omega values.
    ax.text(0.98, 0.96,
            rf"азимут оси в LAB: $\theta_{{\psi,LAB}}={_axis_bearing_lab_deg(g):+.1f}^\circ$",
            transform=ax.transAxes, fontsize=6.0, color=C_BETA,
            ha="right", va="top",
            bbox=dict(boxstyle="square,pad=0.14", fc="white", ec="none", alpha=0.92),
            zorder=12)


def _draw_psi_locus_2d(ax, g: InstrumentGeometry, view: str) -> None:
    """Show where the sample seat moves when only the psi motor is varied."""
    locus = _psi_sample_locus(g)
    _line2d(ax, locus, view, color=C_PSI, lw=1.05,
            ls=(0, (2.0, 2.0)), alpha=0.78, zorder=6,
            label="траектория посадки при изменении ψ")
    reference = state(replace(g, psi_deg=0.0)).sample_seat
    current = state(g).sample_seat
    u0, v0 = _project(reference, view)
    uc, vc = _project(current, view)
    ax.plot(u0, v0, marker="o", ms=4.2, mfc="white", mec=C_PSI, mew=1.0,
            linestyle="none", zorder=11)
    ax.plot(uc, vc, marker="o", ms=3.8, mfc=C_PSI, mec="white", mew=0.55,
            linestyle="none", zorder=12)


def _draw_table_normal_2d(ax, g: InstrumentGeometry, view: str) -> None:
    """Draw the current table normal; it responds to psi, not to beta alone."""
    st = state(g)
    start = st.sample_center + 0.58 * g.specimen_z_mm * st.table_normal
    end = start + max(0.24 * g.ring_radius_mm, 12.0) * st.table_normal
    uv0 = np.asarray(_project(start, view), dtype=float)
    uv1 = np.asarray(_project(end, view), dtype=float)
    if np.linalg.norm(uv1 - uv0) < 1.0:
        return
    ax.annotate("", xy=uv1, xytext=uv0,
                arrowprops=dict(arrowstyle="-|>", color=C_SAMPLE, lw=1.05,
                                mutation_scale=7.0), zorder=12)
    ax.text(float(uv1[0]), float(uv1[1]), r"$\mathbf{n}_{table}$",
            fontsize=6.0, color=C_SAMPLE, ha="left", va="bottom", zorder=13)


def _draw_3d(ax, g: InstrumentGeometry) -> None:
    q = nominal_points(g)
    st = state(g)
    ring_paths_now = [transform_points(path, g) for path in ring_paths(g)]
    table = transform_points(table_vertices(g), g)
    specimen = transform_points(sample_vertices(g), g)
    ring_pts = np.vstack(ring_paths_now)

    _draw_housing_3d(ax, g)
    # The dashed orbit is the trace of the sample seat while psi changes and
    # beta_psi / omega are held fixed. It is distinct from the axis-azimuth arc.
    psi_locus = _psi_sample_locus(g)
    ax.plot(psi_locus[:, 0], psi_locus[:, 1], psi_locus[:, 2],
            color=C_PSI, lw=0.9, alpha=0.62, linestyle=(0, (2, 2)),
            label=r"траектория посадки при вращении $\psi$", zorder=2)
    psi_reference = state(replace(g, psi_deg=0.0)).sample_seat
    ax.scatter([psi_reference[0]], [psi_reference[1]], [psi_reference[2]],
               s=18, facecolors="white", edgecolors=C_PSI, linewidths=0.9,
               depthshade=False, zorder=11)
    _draw_ring_3d(ax, g)
    _draw_prism_3d(ax, table, C_TABLE, 0.48, C_DARK, 0.45)
    _draw_prism_3d(ax, specimen, C_SAMPLE, 0.78, C_DARK, 0.65)

    # The arm reference line is shown explicitly: this is the horizontal invariant.
    endpoints = arm_endpoints(g)
    ax.plot(endpoints[:,0], endpoints[:,1], endpoints[:,2], color=C_ARM, lw=2.2,
            linestyle=(0,(4,2)), label="ось столика")
    ax.scatter(endpoints[:,0], endpoints[:,1], endpoints[:,2], color=C_ARM,
               edgecolors="white", s=24, depthshade=False, zorder=10)
    ax.scatter([st.sample_seat[0]], [st.sample_seat[1]], [st.sample_seat[2]],
               color=C_OMEGA, s=22, depthshade=False)

    # Short, local segments of the mechanical axes.  Drawing full infinite-axis
    # surrogates distorted the 3D limits and made the instrument look tiny.
    omega_extent = max(0.72*g.omega_stage_height_mm, 0.62*g.ring_radius_mm, 28.0)
    psi_extent = max(0.62*g.ring_radius_mm, 28.0)
    om = st.omega_axis_point
    zline = np.array([om + np.array((0,0,-omega_extent)), om + np.array((0,0,omega_extent))])
    ax.plot(zline[:,0], zline[:,1], zline[:,2], color=C_OMEGA, lw=1.15,
            linestyle=(0,(5,2,1,2)), label=r"ось $\omega$ (LAB)")
    pp = st.psi_axis_point
    pd = st.psi_axis_direction
    pline = np.array([pp - psi_extent*pd, pp + psi_extent*pd])
    ax.plot(pline[:,0], pline[:,1], pline[:,2], color=C_PSI, lw=1.15,
            linestyle=(0,(5,2,1,2)),
            label=rf"ось $\psi$; азимут LAB={_axis_bearing_lab_deg(g):+.1f}°")

    # Fixed incident beam in LAB: +X, y=0, z=0. It is NOT attached to the
    # moving specimen; at non-zero psi the illuminated point moves over the sample.
    beam_span = max(1.7*g.ring_to_sample_mm, 180.0)
    ax.quiver(-beam_span, 0.0, 0.0, beam_span, 0.0, 0.0,
              color=C_BEAM, linewidth=1.05, arrow_length_ratio=0.075, label=r"$\vec{k}_i$")

    # Body-frame triad at the specimen seat: arm, table width, table normal.
    sample = st.sample_seat
    triad_len = max(0.18*g.ring_radius_mm, 12.0)
    for vec, color, label in ((st.table_arm_direction, C_ARM, "u: ось столика"),
                              (np.cross(st.table_normal, st.table_arm_direction), C_PSI, "v: ширина"),
                              (st.table_normal, C_OMEGA, "n: нормаль площадки")):
        ax.quiver(sample[0], sample[1], sample[2], *(triad_len*vec),
                  color=color, linewidth=1.0, arrow_length_ratio=0.16)

    all_pts = np.vstack((ring_pts, table, specimen, endpoints, psi_locus))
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
    ax.set_proj_type("ortho")
    # This initial azimuth shows the ring plane and the table-to-sample connection
    # at the same time; the user can freely rotate away from this camera pose.
    ax.view_init(elev=27, azim=-142)
    ax.set_xlabel("X, mm", fontsize=6.4, labelpad=0)
    ax.set_ylabel("Y, mm", fontsize=6.4, labelpad=0)
    ax.set_zlabel("Z, mm", fontsize=6.4, labelpad=0)
    from matplotlib.ticker import MaxNLocator
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_major_locator(MaxNLocator(4))
    ax.tick_params(labelsize=5.5, pad=0)
    ax.set_title("3D  ·  ИНТЕРАКТИВНАЯ СЦЕНА", fontsize=9.0, loc="left", pad=6,
                 fontweight="bold", color=C_DARK)
    ax.text2D(0.02, 0.965,
              f"Пунктир: траектория посадки при изменении ψ; сама ось ψ не поворачивается\n"
              f"βψ={g.psi_bearing_deg:+.1f}° (установка) · ω={g.omega_deg:+.1f}° · ψ={g.psi_deg:+.1f}° (мотор)",
              transform=ax.transAxes, fontsize=5.8, color=C_MID, va="top",
              bbox=dict(fc="white", ec="none", alpha=0.88, pad=1.0))
    ax.grid(True, color=C_GRID, linewidth=0.35)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0,1.0,1.0,0.0))
        axis.pane.set_edgecolor(C_LIGHT)

def make_figure(g: InstrumentGeometry):
    from matplotlib.figure import Figure

    g.validate()
    q = nominal_points(g)
    st = state(g)
    fig = Figure(figsize=(12.2, 8.0), dpi=120, facecolor="white")
    grid = fig.add_gridspec(2, 2, left=0.055, right=0.975, bottom=0.075, top=0.91,
                            wspace=0.18, hspace=0.26)
    ax_a = fig.add_subplot(grid[0,0])
    ax_b = fig.add_subplot(grid[0,1])
    ax_c = fig.add_subplot(grid[1,0])
    ax_3d = fig.add_subplot(grid[1,1], projection="3d")

    fig.suptitle("ROC–MCS  |  ГЕОМЕТРИЯ И КИНЕМАТИКА УЗЛА ОБРАЗЦА",
                 fontsize=11.2, fontweight="bold", color=C_DARK, y=0.982)
    fig.text(0.057, 0.942,
             r"$\beta_\psi$: установочный азимут оси в XY (не мотор)   |   "
             r"$\psi$: угол движения узла вокруг уже заданной оси   |   "
             r"$\omega$: внешняя вертикальная ступень LAB",
             fontsize=7.0, color=C_MID, ha="left", va="center")

    # A — side elevation. The support-axis invariant is explicitly overlaid.
    _setup_2d(ax_a, "A  ·  ВИД СБОКУ  (X–Z)", "−X на листе; +X вдоль $\\vec{k}_i$", "Z, мм")
    _draw_housing_2d(ax_a, g, "side")
    _draw_beam_2d(ax_a, "side", g)
    _draw_axis_2d(ax_a, st.omega_axis_point, st.omega_axis_direction, "side",
                  max(g.psi_axis_height_mm+g.ring_radius_mm, 90.0), C_OMEGA, 0.95)
    _draw_ring_2d(ax_a, g, "side")
    _draw_table_sample_2d(ax_a, g, "side")
    _draw_table_normal_2d(ax_a, g, "side")
    _arm_line_2d(ax_a, g, "side")
    endpoints = arm_endpoints(g)
    e2u, e2v = _project(endpoints, "side")
    ax_a.text(e2u[1]-3.0, e2v[1]+5.0, "A", fontsize=6.4, fontweight="bold",
              color=C_ARM, ha="right", va="bottom")
    ax_a.annotate("опорная точка образца", xy=(e2u[0],e2v[0]),
                  xytext=(e2u[0]+17,e2v[0]+0.25*g.ring_radius_mm), fontsize=6.5,
                  color=C_OMEGA, arrowprops=dict(arrowstyle="-",lw=0.5,color=C_OMEGA))
    # Dimensioning only in the nominal pose; never dimension a tilted projection as a true length.
    nominal = (abs(g.omega_deg)<1e-9 and abs(g.psi_deg)<1e-9 and abs(g.psi_bearing_deg)<1e-9)
    if nominal:
        seat = q["sample_seat"]
        attach = q["ring_attachment"]
        u_dim, v_dim = _project(np.vstack((seat,attach)),"side")
        p_seat = (u_dim[0], v_dim[0])
        p_attach = (u_dim[1], v_dim[1])
        _dimension(ax_a, p_seat, p_attach, f"D1 = {g.ring_to_sample_mm:.1f} mm",
                   offset=(0,-max(10.0,0.55*g.table_thickness_mm)))
        # Put the vertical D2 dimension just to the sample-side of the ring;
        # a rotated label fits without colliding with the Z-axis title.
        d2x = p_attach[0] + max(9.0, 0.10*g.ring_radial_width_mm + 6.0)
        _dimension(ax_a,(d2x,0.0),(d2x,g.psi_axis_height_mm),
                   f"D2 = {g.psi_axis_height_mm:.1f} mm",offset=(0,0),
                   text_shift=(4,0),text_rotation=90)
    # A-axis range from transformed hardware plus compact margins.
    housing_lo, housing_hi = omega_stage_bounds(g)
    housing_corners = _box_corners(housing_lo, housing_hi)
    a_pts = np.vstack([
        *[transform_points(p,g) for p in (ring_paths(g)+[table_vertices(g),sample_vertices(g)])],
        housing_corners,
    ])
    a_u,a_v = _project(a_pts,"side")
    a_lo,a_hi = a_u.min(),a_u.max()
    housing_bottom_z = housing_lo[2]
    z_lo,z_hi = min(housing_bottom_z-8,a_v.min()-8), max(a_v.max(),g.psi_axis_height_mm+g.ring_radius_mm)+10
    ax_a.set_xlim(a_lo-0.08*(a_hi-a_lo), a_hi+0.08*(a_hi-a_lo))
    ax_a.set_ylim(z_lo,z_hi)

    # B — end view along the incident beam; this exposes the roll of the table top.
    _setup_2d(ax_b, "B  ·  ВИД ПО ОСИ ПУЧКА  (Y–Z)", "Y, мм", "Z, мм")
    _draw_housing_2d(ax_b,g,"end")
    _draw_ring_2d(ax_b,g,"end")
    _draw_table_sample_2d(ax_b,g,"end")
    _draw_table_normal_2d(ax_b, g, "end")
    _draw_axis_2d(ax_b,st.omega_axis_point,st.omega_axis_direction,"end",
                  max(g.psi_axis_height_mm+g.ring_radius_mm,100.0),C_OMEGA,0.9)
    _draw_axis_2d(ax_b,st.psi_axis_point,st.psi_axis_direction,"end",
                  max(g.ring_radius_mm*1.25,45.0),C_PSI,1.0)
    _arm_line_2d(ax_b,g,"end")
    # Mark the psi-axis even when it is end-on.
    pu,pv = _project(st.psi_axis_point,"end")
    p2 = _project(st.psi_axis_point+st.psi_axis_direction,"end")
    if np.linalg.norm(p2-np.array((pu,pv))) < 1e-8:
        ax_b.plot(pu,pv,marker="o",ms=3.2,color=C_PSI,zorder=9)
        ax_b.annotate(r"ось $\psi$ (вдоль пучка)",xy=(pu,pv),xytext=(pu+0.48*g.ring_radius_mm,pv+0.2*g.ring_radius_mm),
                      fontsize=6.4,color=C_PSI,arrowprops=dict(arrowstyle="-",lw=0.5,color=C_PSI))
    if nominal:
        _dimension(ax_b,(0,g.psi_axis_height_mm),(0,g.psi_axis_height_mm-g.ring_radius_mm),
                   f"D3 = {g.ring_radius_mm:.1f} mm",offset=(0.16*g.ring_radius_mm,0),text_shift=(4,0))
    b_pts = np.vstack([
        *[transform_points(p,g) for p in (ring_paths(g)+[table_vertices(g),sample_vertices(g)])],
        housing_corners,
    ])
    b_u,b_v = _project(b_pts,"end")
    bspan=max(g.ring_radius_mm*1.45,g.omega_stage_radius_mm*1.2,45.0)
    ax_b.set_xlim(min(-bspan,b_u.min()-8),max(bspan,b_u.max()+8))
    ax_b.set_ylim(min(housing_bottom_z-8,b_v.min()-8),
                  max(b_v.max()+10,g.psi_axis_height_mm+g.ring_radius_mm+8))

    # C — plan view: shows the installation azimuth of the horizontal psi axis.
    _setup_2d(ax_c,"C  ·  ВИД СВЕРХУ  (X–Y)","−X на листе; +X вдоль $\\vec{k}_i$","Y, мм")
    _draw_housing_2d(ax_c,g,"plan")
    _draw_beam_2d(ax_c,"plan",g)
    _draw_ring_2d(ax_c,g,"plan")
    _draw_table_sample_2d(ax_c,g,"plan")
    _draw_axis_2d(ax_c,st.psi_axis_point,st.psi_axis_direction,"plan",
                  max(g.ring_to_sample_mm*0.8,70.0),C_PSI,1.0)
    _arm_line_2d(ax_c,g,"plan")
    _draw_axis_bearing_angle_2d(ax_c, g)
    ou,ov=_project(st.omega_axis_point,"plan")
    ax_c.plot(ou,ov,marker="+",ms=9,mew=1.15,color=C_OMEGA,zorder=9)
    ax_c.text(ou+4,ov+4,r"$\omega$",fontsize=7.0,color=C_OMEGA,fontweight="bold")
    omega_locus=[]
    omega_save=g.omega_deg
    try:
        for angle in np.linspace(-180,180,361):
            g.omega_deg=float(angle)
            omega_locus.append(transform_points(q["ring_center"],g))
    finally:
        g.omega_deg=omega_save
    _line2d(ax_c,np.asarray(omega_locus),"plan",color=C_OMEGA,lw=0.75,ls=(0,(2.5,2.5)),zorder=2)
    c_pts=np.vstack([
        *[transform_points(p,g) for p in (ring_paths(g)+[table_vertices(g),sample_vertices(g)])],
        housing_corners,
        np.asarray(omega_locus,dtype=float),
    ])
    c_u,c_v=_project(c_pts,"plan")
    cspan=max(g.omega_stage_radius_mm*1.3,g.ring_to_sample_mm+g.ring_radius_mm,70.0)
    ax_c.set_xlim(min(-cspan*1.2,c_u.min()-10),max(cspan*0.8,c_u.max()+10))
    ax_c.set_ylim(c_v.min()-10,c_v.max()+10)

    # D — full 3D scene; mplot3d provides native mouse rotation and wheel zoom.
    _draw_3d(ax_3d,g)

    dz=endpoints[1,2]-endpoints[0,2]
    fig.text(0.055,0.028,
             f"Проверка жёсткого звена: ΔZ(ось столика) = {dz:+.3e} mm   |   "
             f"основание образца лежит на верхней плоскости столика   |   "
             f"βψ(установка)={g.psi_bearing_deg:+.2f}°   ω={g.omega_deg:+.2f}°   ψ(мотор)={g.psi_deg:+.2f}°",
             fontsize=7.0,color=C_ARM,ha="left",va="center")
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



def capture_panel_view_limits(ax, panel_key: str):
    """Return the current visible limits for one independent panel."""
    if str(panel_key).lower() == "d":
        return (tuple(map(float, ax.get_xlim3d())),
                tuple(map(float, ax.get_ylim3d())),
                tuple(map(float, ax.get_zlim3d())))
    return (tuple(map(float, ax.get_xlim())), tuple(map(float, ax.get_ylim())))


def remember_default_panel_view(ax, panel_key: str) -> None:
    """Store the automatic limits so edits can distinguish auto-fit from user zoom."""
    ax._instrument_default_view_limits = capture_panel_view_limits(ax, panel_key)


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

def make_panel_figure(g: InstrumentGeometry, panel_key: str):
    """Create one independent scientific view: A, B, C or D (interactive 3D).

    Figures are deliberately independent so a QMdiSubWindow can be moved,
    resized, maximized, minimized and restored without affecting its siblings.
    No geometry is reconstructed here: every artist consumes the same
    InstrumentGeometry and the shared transform functions.
    """
    from matplotlib.figure import Figure

    g.validate()
    key = str(panel_key).lower()
    if key not in {"a", "b", "c", "d"}:
        raise ValueError(f"Неизвестная панель {panel_key!r}; ожидается A, B, C или D.")

    fig = Figure(figsize=(6.4, 4.7), dpi=110, facecolor="white")
    if key == "d":
        ax = fig.add_subplot(111, projection="3d")
        _draw_3d(ax, g)
        remember_default_panel_view(ax, key)
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.90)
        return fig

    q = nominal_points(g)
    st = state(g)
    housing_lo, housing_hi = omega_stage_bounds(g)
    housing_corners = _box_corners(housing_lo, housing_hi)
    hardware = [transform_points(p, g) for p in
                (ring_paths(g) + [table_vertices(g), sample_vertices(g)])]
    all_points = np.vstack([*hardware, housing_corners])
    nominal_pose = (abs(g.omega_deg) < 1e-9 and abs(g.psi_deg) < 1e-9
                    and abs(g.psi_bearing_deg) < 1e-9)

    if key == "a":
        ax = fig.add_subplot(111)
        _setup_2d(ax, "A  ·  ВИД СБОКУ  (X–Z)",
                  "−X на листе; +X вдоль $\\vec{k}_i$", "Z, мм")
        _draw_housing_2d(ax, g, "side")
        _draw_beam_2d(ax, "side", g)
        _draw_axis_2d(ax, st.omega_axis_point, st.omega_axis_direction, "side",
                      max(g.psi_axis_height_mm + g.ring_radius_mm, 90.0), C_OMEGA, 0.95)
        _draw_ring_2d(ax, g, "side")
        _draw_table_sample_2d(ax, g, "side")
        _draw_table_normal_2d(ax, g, "side")
        _arm_line_2d(ax, g, "side")
        endpoints = arm_endpoints(g)
        eu, ev = _project(endpoints, "side")
        ax.text(eu[1]-3.0, ev[1]+4.0, "A", fontsize=7, fontweight="bold",
                color=C_ARM, ha="right", va="bottom")
        if nominal_pose:
            seat, attach = q["sample_seat"], q["ring_attachment"]
            u_dim, v_dim = _project(np.vstack((seat, attach)), "side")
            _dimension(ax, (u_dim[0], v_dim[0]), (u_dim[1], v_dim[1]),
                       f"D1 = {g.ring_to_sample_mm:.1f} mm",
                       offset=(0, -max(10.0, 0.55*g.table_thickness_mm)))
            d2x = u_dim[1] + max(9.0, 0.10*g.ring_radial_width_mm + 6.0)
            _dimension(ax, (d2x, 0.0), (d2x, g.psi_axis_height_mm),
                       f"D2 = {g.psi_axis_height_mm:.1f} mm",
                       text_shift=(4,0), text_rotation=90)
        _panel_limits_from_points(ax, all_points, "side", pad_fraction=0.09, min_pad=9.0)
        ax.set_title("Продольное звено и высота D2", fontsize=7.0,
                     loc="left", color=C_MID, pad=5)

    elif key == "b":
        ax = fig.add_subplot(111)
        _setup_2d(ax, "B  ·  ВИД ПО ОСИ ПУЧКА  (Y–Z)", "Y, мм", "Z, мм")
        _draw_housing_2d(ax, g, "end")
        _draw_ring_2d(ax, g, "end")
        _draw_psi_locus_2d(ax, g, "end")
        _draw_table_sample_2d(ax, g, "end")
        _draw_table_normal_2d(ax, g, "end")
        _draw_axis_2d(ax, st.omega_axis_point, st.omega_axis_direction, "end",
                      max(g.psi_axis_height_mm + g.ring_radius_mm, 100.0), C_OMEGA, 0.9)
        _draw_axis_2d(ax, st.psi_axis_point, st.psi_axis_direction, "end",
                      max(g.ring_radius_mm * 1.25, 45.0), C_PSI, 1.0)
        _arm_line_2d(ax, g, "end")
        pu, pv = _project(st.psi_axis_point, "end")
        p2 = _project(st.psi_axis_point + st.psi_axis_direction, "end")
        if np.linalg.norm(p2 - np.array((pu, pv))) < 1e-8:
            ax.plot(pu, pv, marker="o", ms=3.2, color=C_PSI, zorder=9)
            ax.annotate(r"ось $\psi$ (вдоль пучка)", xy=(pu,pv),
                        xytext=(pu + 0.48*g.ring_radius_mm,
                                pv + 0.2*g.ring_radius_mm), fontsize=6.6,
                        color=C_PSI, arrowprops=dict(arrowstyle="-", lw=0.5, color=C_PSI))
        if nominal_pose:
            _dimension(ax, (0, g.psi_axis_height_mm),
                       (0, g.psi_axis_height_mm-g.ring_radius_mm),
                       f"D3 = {g.ring_radius_mm:.1f} mm",
                       offset=(0.16*g.ring_radius_mm, 0), text_shift=(4,0))
        _panel_limits_from_points(ax, all_points, "end", pad_fraction=0.12, min_pad=10.0)
        ax.text(0.02, 0.025, "Синяя пунктирная линия: траектория посадки при изменении ψ;\nβψ задаёт направление этой траектории.",
            transform=ax.transAxes, fontsize=5.8, color=C_PSI, va="bottom",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.90))
        ax.set_title("Кольцо и площадка в поперечной проекции", fontsize=7.0,
                     loc="left", color=C_MID, pad=5)

    else:  # C — plan view
        ax = fig.add_subplot(111)
        _setup_2d(ax, "C  ·  ВИД СВЕРХУ  (X–Y)",
                  "−X на листе; +X вдоль $\\vec{k}_i$", "Y, мм")
        _draw_housing_2d(ax, g, "plan")
        _draw_beam_2d(ax, "plan", g)
        _draw_ring_2d(ax, g, "plan")
        _draw_table_sample_2d(ax, g, "plan")
        _draw_axis_2d(ax, st.psi_axis_point, st.psi_axis_direction, "plan",
                      max(g.ring_to_sample_mm * 0.8, 70.0), C_PSI, 1.0)
        _arm_line_2d(ax, g, "plan")
        _draw_axis_bearing_angle_2d(ax, g)
        ou, ov = _project(st.omega_axis_point, "plan")
        ax.plot(ou, ov, marker="+", ms=9, mew=1.15, color=C_OMEGA, zorder=9)
        ax.text(ou+4, ov+4, r"$\omega$", fontsize=7.0, color=C_OMEGA, fontweight="bold")
        omega_locus = []
        original_omega = g.omega_deg
        try:
            for angle in np.linspace(-180.0, 180.0, 181):
                g.omega_deg = float(angle)
                omega_locus.append(transform_points(q["ring_center"], g))
        finally:
            g.omega_deg = original_omega
        _line2d(ax, np.asarray(omega_locus), "plan", color=C_OMEGA,
                lw=0.75, ls=(0, (2.5, 2.5)), zorder=2)
        _panel_limits_from_points(ax, np.vstack((all_points, np.asarray(omega_locus))),
                                  "plan", pad_fraction=0.10, min_pad=12.0)
        ax.set_title("Траектория центра кольца при внешнем вращении ω", fontsize=7.0,
                     loc="left", color=C_MID, pad=5)

    # Keep one consistent annotation line in the footer of every orthographic panel.
    endpoints = arm_endpoints(g)
    dz = float(endpoints[1, 2] - endpoints[0, 2])
    fig.text(0.02, 0.015,
             f"ΔZ продольной оси = {dz:+.2e} mm   ·   βψ(установка)={g.psi_bearing_deg:+.2f}°   "
             f"ω={g.omega_deg:+.2f}°   ψ(мотор)={g.psi_deg:+.2f}°",
             fontsize=7.0, color=C_ARM, ha="left", va="bottom")
    remember_default_panel_view(ax, key)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.12, top=0.88)
    return fig
