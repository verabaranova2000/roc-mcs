from __future__ import annotations

"""Four-view parametric instrument scene: A/B/C orthographic + interactive 3D."""

import argparse
import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
os.environ.setdefault("QT_API", "pyqt6")
os.environ.setdefault("PYTHONUTF8", "1")

from roc_mcs.diffraction_geometry.instrument_kinematics import (  # noqa: E402
    InstrumentGeometry,
    arm_endpoints,
    nominal_points,
    omega_stage_bounds,
    ring_paths,
    sample_vertices,
    self_test,
    state,
    table_vertices,
    transform_points,
)

DEFAULT_CONFIG = ROOT / "config" / "instrument_kinematics_nominal.json"

# restrained technical-drawing palette
C_DARK = "#26343c"
C_MID = "#64737c"
C_LIGHT = "#c7d0d5"
C_OMEGA = "#b44b45"
C_PSI = "#2674a6"
C_BEAM = "#c18a19"
C_ARM = "#16806b"
C_SAMPLE = "#6e91b4"
C_TABLE = "#aab8c2"
C_HOUSING = "#e8edef"
C_GRID = "#e4e9ec"
_Z = np.array((0.0, 0.0, 1.0), dtype=float)

BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
BOX_FACES = (
    (0, 1, 2, 3), (4, 5, 6, 7),
    (0, 1, 5, 4), (1, 2, 6, 5),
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


def _draw_3d(ax, g: InstrumentGeometry) -> None:
    q = nominal_points(g)
    st = state(g)
    ring_paths_now = [transform_points(path, g) for path in ring_paths(g)]
    table = transform_points(table_vertices(g), g)
    specimen = transform_points(sample_vertices(g), g)
    ring_pts = np.vstack(ring_paths_now)

    _draw_housing_3d(ax, g)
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
            linestyle=(0,(5,2,1,2)), label=r"ось $\psi$")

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

    all_pts = np.vstack((ring_pts, table, specimen, endpoints))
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
    ax.text2D(0.02, 0.965, "ЛКМ — вращение   ·   колесо — масштаб   ·   СКМ — панорама",
              transform=ax.transAxes, fontsize=6.0, color=C_MID, va="top",
              bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.0))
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
             r"$\omega$: вертикальная ось LAB   |   $\psi$: горизонтальная ось узла   |   "
             r"кольцо + столик + образец: одно жёсткое тело",
             fontsize=7.4, color=C_MID, ha="left", va="center")

    # A — side elevation. The support-axis invariant is explicitly overlaid.
    _setup_2d(ax_a, "A  ·  ВИД СБОКУ  (X–Z)", "−X на листе; +X вдоль $\\vec{k}_i$", "Z, мм")
    _draw_housing_2d(ax_a, g, "side")
    _draw_beam_2d(ax_a, "side", g)
    _draw_axis_2d(ax_a, st.omega_axis_point, st.omega_axis_direction, "side",
                  max(g.psi_axis_height_mm+g.ring_radius_mm, 90.0), C_OMEGA, 0.95)
    _draw_ring_2d(ax_a, g, "side")
    _draw_table_sample_2d(ax_a, g, "side")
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

    # C — plan view: verifies the horizontal in-plane sweep and beam azimuth.
    _setup_2d(ax_c,"C  ·  ВИД СВЕРХУ  (X–Y)","−X на листе; +X вдоль $\\vec{k}_i$","Y, мм")
    _draw_housing_2d(ax_c,g,"plan")
    _draw_beam_2d(ax_c,"plan",g)
    _draw_ring_2d(ax_c,g,"plan")
    _draw_table_sample_2d(ax_c,g,"plan")
    _draw_axis_2d(ax_c,st.psi_axis_point,st.psi_axis_direction,"plan",
                  max(g.ring_to_sample_mm*0.8,70.0),C_PSI,1.0)
    _arm_line_2d(ax_c,g,"plan")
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
             f"ω={g.omega_deg:+.2f}°   ψ={g.psi_deg:+.2f}°",
             fontsize=7.0,color=C_ARM,ha="left",va="center")
    return fig


def _load_config(path: Path) -> InstrumentGeometry:
    data=json.loads(path.read_text(encoding="utf-8"))
    g=InstrumentGeometry(**data)
    g.validate()
    return g


def _save_config(g: InstrumentGeometry, path: Path) -> None:
    g.validate()
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(asdict(g),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def _export_png(g: InstrumentGeometry, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig=make_figure(g)
    FigureCanvasAgg(fig)
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=180,facecolor="white")
    fig.clear()


class InstrumentKinematicsWindow:
    @staticmethod
    def run(g: InstrumentGeometry, config_path: Path) -> int:
        try:
            from PyQt6.QtCore import Qt
            from PyQt6.QtWidgets import (
                QApplication,QWidget,QVBoxLayout,QGridLayout,QGroupBox,QLabel,
                QDoubleSpinBox,QPushButton,QFileDialog,QMessageBox,QSizePolicy,
            )
            from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
            from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
        except ImportError as exc:
            print("Для интерактивного окна требуются PyQt6 и Matplotlib.\n"+str(exc),file=sys.stderr)
            return 2

        app=QApplication.instance() or QApplication(sys.argv[:1])
        app.setApplicationName("ROC-MCS Instrument Kinematics")

        class Window(QWidget):
            def __init__(self):
                super().__init__()
                self.g=InstrumentGeometry(**asdict(g))
                self.config_path=config_path
                self.setWindowTitle("ROC-MCS · геометрия установки · A/B/C + 3D")
                self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint,True)
                self.setMinimumSize(980,700)
                root=QVBoxLayout(self); root.setContentsMargins(7,6,7,6); root.setSpacing(4)

                controls=QGroupBox("Калибруемые расстояния, габариты образца и углы")
                grid=QGridLayout(controls); grid.setContentsMargins(7,5,7,5)
                grid.setHorizontalSpacing(7); grid.setVerticalSpacing(2)
                self.widgets={}
                specs=[
                    ("D1 · кольцо—посадка, мм","ring_to_sample_mm",1,2000,1,1),
                    ("D2 · высота оси ψ, мм","psi_axis_height_mm",1,1000,1,1),
                    ("D3 · радиус кольца, мм","ring_radius_mm",5,1000,1,1),
                    ("βψ · направление оси, °","psi_bearing_deg",-180,180,0.1,2),
                    ("eωX · эксцентриситет, мм","omega_eccentricity_x_mm",-500,500,0.1,2),
                    ("eωY · эксцентриситет, мм","omega_eccentricity_y_mm",-500,500,0.1,2),
                    ("ω · поворот, °","omega_deg",-180,180,0.1,2),
                    ("ψ · поворот, °","psi_deg",-180,180,0.1,2),
                    ("Ширина кольца, мм","ring_radial_width_mm",0.1,100,0.5,1),
                    ("Толщина кольца, мм","ring_axial_thickness_mm",0.1,100,0.5,1),
                    ("Ширина столика, мм","table_width_mm",1,200,0.5,1),
                    ("Толщина столика, мм","table_thickness_mm",0.1,50,0.2,1),
                    ("Образец X · основание, мм","specimen_x_mm",1,100,0.5,1),
                    ("Образец Y · основание, мм","specimen_y_mm",1,100,0.5,1),
                    ("Образец Z · высота, мм","specimen_z_mm",1,200,0.5,1),
                    ("Корпус ω · радиус, мм","omega_stage_radius_mm",5,1000,1,1),
                    ("Корпус ω · высота, мм","omega_stage_height_mm",1,500,1,1),
                    ("Зазор корпуса ω, мм","omega_stage_top_clearance_mm",0,500,1,1),
                ]
                columns=6
                for i,(label,key,lo,hi,step,dec) in enumerate(specs):
                    r,c=divmod(i,columns)
                    cell=QVBoxLayout(); cell.setSpacing(1)
                    lab=QLabel(label); lab.setStyleSheet("font-size:8px;color:#52616a;")
                    spin=QDoubleSpinBox(); spin.setRange(lo,hi); spin.setDecimals(dec)
                    spin.setSingleStep(step); spin.setValue(float(getattr(self.g,key)))
                    spin.setKeyboardTracking(False); spin.setFixedWidth(108)
                    spin.valueChanged.connect(lambda value,k=key:self.update_value(k,value))
                    self.widgets[key]=spin; cell.addWidget(lab); cell.addWidget(spin)
                    grid.addLayout(cell,r,c)
                root.addWidget(controls)

                from PyQt6.QtWidgets import QHBoxLayout
                row=QHBoxLayout(); self.status=QLabel(); self.status.setStyleSheet("font-size:8px;color:#16806b;")
                row.addWidget(self.status,1)
                for title,slot in (("Сохранить JSON",self.save_json),
                                   ("Экспорт PNG",self.export_png),
                                   ("Номинал",self.reset)):
                    button=QPushButton(title); button.setMaximumHeight(24)
                    button.setStyleSheet("QPushButton { padding:2px 8px; font-size:8px; }")
                    button.clicked.connect(slot); row.addWidget(button)
                root.addLayout(row)

                self.figure=make_figure(self.g)
                self.canvas=FigureCanvasQTAgg(self.figure)
                self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
                self.toolbar=NavigationToolbar2QT(self.canvas,self)
                self.toolbar.setMaximumHeight(24)
                root.addWidget(self.toolbar)
                root.addWidget(self.canvas,1)
                self._style()
                self.update_status()

            def _style(self):
                self.setStyleSheet(
                    "QWidget { background:#f5f7f8; } "
                    "QGroupBox { font-size:8px;font-weight:600;border:1px solid #c8d0d5;"
                    "border-radius:4px;margin-top:4px;background:white;} "
                    "QGroupBox::title {subcontrol-origin:margin;left:8px;padding:0 3px;}"
                )

            def update_value(self,key,value):
                old=getattr(self.g,key); setattr(self.g,key,float(value))
                try: self.g.validate()
                except ValueError as exc:
                    setattr(self.g, key, old)
                    widget = self.widgets.get(key)
                    if widget is not None:
                        widget.blockSignals(True)
                        widget.setValue(float(old))
                        widget.blockSignals(False)
                    self.status.setText(str(exc))
                    return
                self.refresh()

            def refresh(self):
                old = self.figure
                camera = None
                for old_ax in old.axes:
                    if getattr(old_ax, "name", "") == "3d":
                        camera = (
                            float(old_ax.elev),
                            float(old_ax.azim),
                            float(getattr(old_ax, "roll", 0.0)),
                        )
                        break
                self.figure = make_figure(self.g)
                if camera is not None:
                    for new_ax in self.figure.axes:
                        if getattr(new_ax, "name", "") == "3d":
                            try:
                                new_ax.view_init(elev=camera[0], azim=camera[1], roll=camera[2])
                            except TypeError:  # Matplotlib versions predating the roll argument.
                                new_ax.view_init(elev=camera[0], azim=camera[1])
                            break
                self.canvas.figure = self.figure
                self.figure.set_canvas(self.canvas)
                self.canvas.draw_idle()
                old.clear()
                self.update_status()

            def update_status(self):
                ends=arm_endpoints(self.g); dz=float(ends[1,2]-ends[0,2])
                note="" if self.g.specimen_y_mm<=self.g.table_width_mm else " · образец выступает за ширину столика"
                self.status.setText(f"ΔZ оси столика = {dz:+.2e} mm · основание образца на площадке{note}")

            def save_json(self):
                path,_=QFileDialog.getSaveFileName(self,"Сохранить параметры",str(self.config_path),"JSON (*.json)")
                if path:
                    try:_save_config(self.g,Path(path))
                    except Exception as exc:QMessageBox.critical(self,"Ошибка",str(exc))

            def export_png(self):
                path,_=QFileDialog.getSaveFileName(self,"Экспортировать четыре вида",str(ROOT/"instrument_kinematics_4views.png"),"PNG (*.png)")
                if path:
                    try:_export_png(self.g,Path(path))
                    except Exception as exc:QMessageBox.critical(self,"Ошибка",str(exc))

            def reset(self):
                nominal=InstrumentGeometry()
                for key,spin in self.widgets.items():
                    spin.blockSignals(True); spin.setValue(float(getattr(nominal,key))); spin.blockSignals(False)
                self.g=nominal; self.refresh()

        window=Window()
        screen=app.primaryScreen()
        if screen is not None:
            avail=screen.availableGeometry()
            width=min(1250,max(980,int(avail.width()*0.52)))
            height=min(850,max(700,int(avail.height()*0.62)))
            window.resize(width,height)
            window.move(avail.x()+max(0,(avail.width()-width)//2),avail.y()+max(0,(avail.height()-height)//2))
        window.show()
        return app.exec()


def main(argv: list[str] | None = None) -> int:
    parser=argparse.ArgumentParser(description="Параметрическая геометрия установки ROC-MCS: A/B/C + интерактивный 3D")
    parser.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    parser.add_argument("--export-png",type=Path,default=None)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args(argv)
    try:
        if args.self_test:
            self_test()
            print("OK: ось столика остаётся горизонтальной при ψ и ω; ΔZ=0.")
            print("OK: нижняя грань образца совпадает с верхней плоскостью столика.")
            print("OK: кольцо, столик и образец сохраняют взаимные расстояния как одно жёсткое тело.")
            print("OK: матрицы вращения ортогональны; det(R)=+1.")
            return 0
        g=_load_config(args.config)
        if args.export_png is not None:
            _export_png(g,args.export_png); print(f"Схема записана: {args.export_png.resolve()}"); return 0
        return InstrumentKinematicsWindow.run(g,args.config)
    except Exception as exc:
        print(f"Ошибка геометрии установки: {exc}",file=sys.stderr); return 2


if __name__ == "__main__":
    raise SystemExit(main())
