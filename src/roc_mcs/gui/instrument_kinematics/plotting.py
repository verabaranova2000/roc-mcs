from __future__ import annotations

"""Pure Matplotlib rendering for instrument-kinematics workspace panels.

This module contains presentation code only. All positions, rotations and
rigid-body transforms are delegated to diffraction_geometry.instrument_kinematics.
"""

import math
from dataclasses import fields, replace
from collections import OrderedDict
from threading import RLock
import numpy as np

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry, arm_endpoints, incident_beam_point, nominal_points, omega_stage_bounds,
    ring_paths, sample_vertices, state, plate_upper_vertices, transform_points,
    sample_center_psi_locus,
)
from roc_mcs.diffraction_geometry.silicon_monochromator import (
    format_silicon_hkl, trace_silicon_bragg_monochromator,
)
from roc_mcs.diffraction_geometry.detector_assembly import detector_assembly_geometry
from roc_mcs.diffraction_geometry.beam_envelope import (
    BeamEnvelope, beam_envelope_side_facets, build_beam_envelope,
)
from roc_mcs.diffraction_geometry.instrument_diffraction import (
    current_reflection_exit_direction, reflection_plane_sections,
)
from roc_mcs.diffraction_geometry.diffracted_beam import (
    build_diffracted_beam_geometry, configured_incident_bundle,
    configured_incident_rays,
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
        "slide": "#16806b",
        "beam": "#a8750d", "arm": "#16806b", "sample": "#6e91b4",
        "mono": "#8a969f", "mono_plane": "#4b5964", "kalpha2": "#a34a87",
        "mono_housing": "#b78a45", "mono_collimator": "#667781",
        "mono_mount": "#8a969f", "mono_source": "#d45b35",
        "mono_rejected": "#d45b35",
        "detector_body": "#252b31", "detector_face": "#343c43",
        "detector_window": "#12465a", "detector_glass": "#79bfd0",
        "detector_metal": "#7d8a93", "detector_scale": "#8c9aa3",
        "diffraction_plane": "#d97706",
        "diffracted_beam": "#0f9f92", "diffracted_volume": "#e58a2b",
        "diffracted_detector": "#0f9f92", "diffracted_shadow": "#d45b35",
    },
    "dark": {
        "canvas": "#11151b", "text": "#d8e0ec", "muted": "#9eafc3",
        "border": "#384454", "grid": "#344255", "housing": "#202a35",
        "table": "#718392", "ring_face": "#435260", "ring_edge": "#9aabba",
        "omega": "#f08078", "psi": "#62b7ed", "beta": "#bb9de6",
        "slide": "#59c7a6",
        "beam": "#e7b74a", "arm": "#59c7a6", "sample": "#86b4e8",
        "mono": "#778999", "mono_plane": "#c0cfdb", "kalpha2": "#e58ac7",
        "mono_housing": "#d6a858", "mono_collimator": "#9baab5",
        "mono_mount": "#c0cfdb", "mono_source": "#ff8b67",
        "mono_rejected": "#ff8b67",
        "detector_body": "#141a21", "detector_face": "#26323d",
        "detector_window": "#081d29", "detector_glass": "#58a9c4",
        "detector_metal": "#a5b5c2", "detector_scale": "#63788b",
        "diffraction_plane": "#f5c15d",
        "diffracted_beam": "#54d4c2", "diffracted_volume": "#f0a04b",
        "diffracted_detector": "#54d4c2", "diffracted_shadow": "#ff8b67",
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

def _oriented_box_vertices(center: np.ndarray, axis0: np.ndarray, axis1: np.ndarray,
                           axis2: np.ndarray, size0: float, size1: float,
                           size2: float) -> np.ndarray:
    """Return box vertices in the topology expected by BOX_FACES."""
    c = np.asarray(center, dtype=float)
    a0 = 0.5 * float(size0) * np.asarray(axis0, dtype=float)
    a1 = 0.5 * float(size1) * np.asarray(axis1, dtype=float)
    a2 = 0.5 * float(size2) * np.asarray(axis2, dtype=float)
    return np.asarray((
        c-a0-a1-a2, c-a0+a1-a2, c-a0+a1+a2, c-a0-a1+a2,
        c+a0-a1-a2, c+a0+a1-a2, c+a0+a1+a2, c+a0-a1+a2,
    ), dtype=float)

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


def _cache_render_result(cache: OrderedDict, key: tuple, value):
    """Insert one exact render result into a bounded LRU while holding the lock."""
    with _OPTICAL_CONTEXT_CACHE_LOCK:
        existing = cache.get(key, _CACHE_MISS)
        if existing is not _CACHE_MISS:
            cache.move_to_end(key)
            return existing
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > _DIFFRACTION_RENDER_CACHE_MAXSIZE:
            cache.popitem(last=False)
    return value


def _current_diffraction_sections(g: InstrumentGeometry):
    """Best-effort current-pose plane sections, shared exactly by A/B/C/3D views."""
    if not bool(getattr(g, "diffraction_enabled", False)):
        return None
    try:
        signature = _geometry_render_signature(g)
        with _OPTICAL_CONTEXT_CACHE_LOCK:
            cached = _DIFFRACTION_SECTIONS_CACHE.get(signature, _CACHE_MISS)
            if cached is not _CACHE_MISS:
                _DIFFRACTION_SECTIONS_CACHE.move_to_end(signature)
                return cached
        result = reflection_plane_sections(g)
    except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
        result = None
        try:
            signature = _geometry_render_signature(g)
        except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
            return None
    return _cache_render_result(_DIFFRACTION_SECTIONS_CACHE, signature, result)


def _build_current_diffracted_beam(g: InstrumentGeometry, monochromator_trace=None,
                                   beam_envelope: BeamEnvelope | None = None,
                                   occluder_polygons=None):
    """Build the exact current-pose Ewald beam for one occluder source."""
    try:
        exit_direction = current_reflection_exit_direction(g)
        if exit_direction is None:
            return None
        profile = None
        if monochromator_trace is not None:
            branch_index = 0 if abs(
                float(monochromator_trace.wavelength_kalpha1_angstrom)
                - float(g.diffraction_wavelength_A)
            ) <= abs(
                float(monochromator_trace.wavelength_kalpha2_angstrom)
                - float(g.diffraction_wavelength_A)
            ) else 1
            if beam_envelope is not None:
                selected = beam_envelope.branches[branch_index]
                profile = (selected.sample_plane_polygon
                           if len(selected.sample_plane_polygon) >= 3 else None)
            if branch_index == 0:
                incident_direction = monochromator_trace.exit_direction_kalpha1
                incident_origin = monochromator_trace.reflection_point_kalpha1
            else:
                incident_direction = monochromator_trace.exit_direction_kalpha2
                incident_origin = monochromator_trace.reflection_point_kalpha2
        else:
            profile, incident_direction, incident_origin = configured_incident_bundle(
                g, float(g.diffraction_wavelength_A)
            )
        incident_rays = configured_incident_rays(g, float(g.diffraction_wavelength_A))
        detector_pose = (
            (float(g.detector_angle_deg), float(g.detector_vertical_offset_mm))
            if g.detector_enabled else None
        )
        if occluder_polygons is None:
            from roc_mcs.diffraction_geometry.instrument_occlusion import build_instrument_occluder_polygons
            occluder_polygons = build_instrument_occluder_polygons(g)
        return build_diffracted_beam_geometry(
            g, exit_direction,
            incident_profile_polygon_lab_mm=profile,
            incident_direction_lab=incident_direction,
            incident_ray_origin_lab_mm=incident_origin,
            incident_rays=incident_rays,
            detector_pose_deg=detector_pose,
            occluder_polygons_lab_mm=occluder_polygons,
        )
    except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
        return None


def _current_diffracted_beam(g: InstrumentGeometry, monochromator_trace=None,
                              beam_envelope: BeamEnvelope | None = None,
                              occluder_polygons=None):
    """Return exact current-pose Ewald geometry, cached per model/occluder source.

    A/B/C ask for the domain occluder geometry; VTK passes the exact solid
    polygons from its prepared scene. They are separate cache variants so one
    path never substitutes a differently tessellated occluder set for another.
    The complete model-value signature invalidates both variants after any
    geometry change.
    """
    if not bool(getattr(g, "diffraction_enabled", False)):
        return None
    try:
        signature = _geometry_render_signature(g)
        occluder_kind = "vtk_scene" if occluder_polygons is not None else "domain"
        key = (signature, occluder_kind)
        with _OPTICAL_CONTEXT_CACHE_LOCK:
            cached = _DIFFRACTION_BEAM_CACHE.get(key, _CACHE_MISS)
            if cached is not _CACHE_MISS:
                _DIFFRACTION_BEAM_CACHE.move_to_end(key)
                return cached
        result = _build_current_diffracted_beam(
            g, monochromator_trace, beam_envelope, occluder_polygons
        )
        return _cache_render_result(_DIFFRACTION_BEAM_CACHE, key, result)
    except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
        return None

def _draw_diffraction_planes_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    sections = _current_diffraction_sections(g)
    if sections is None:
        return
    middle = len(sections.polygons_lab_mm) // 2
    for index, polygon in enumerate(sections.polygons_lab_mm):
        u, v = _project(polygon, view)
        # The exact polygon projection may collapse to a line in an edge-on view.
        ax.plot(
            np.r_[u, u[:1]], np.r_[v, v[:1]],
            color=style["diffraction_plane"],
            lw=1.05 if index == middle else 0.72,
            alpha=0.92, linestyle="-", zorder=8,
        )

def _projection_view_vector(view: str) -> np.ndarray:
    """Unit direction from a projected object toward the orthographic viewer."""
    vectors = {
        "side": np.array((0.0, -1.0, 0.0)),  # camera on the −Y side, looking along +Y
        "end": np.array((-1.0, 0.0, 0.0)),   # camera upstream, looking along +X
        "plan": np.array((0.0, 0.0, 1.0)),   # camera above the tabletop
    }
    try:
        return vectors[view]
    except KeyError as exc:
        raise ValueError(f"Неизвестный ортографический вид: {view}") from exc


def _visible_box_faces(vertices: np.ndarray, view: str) -> tuple[tuple[int, ...], ...]:
    """Return outward-facing box facets for a true orthographic projection."""
    box = np.asarray(vertices, dtype=float)
    center = np.mean(box, axis=0)
    viewer = _projection_view_vector(view)
    visible = []
    for face in BOX_FACES:
        points = box[list(face)]
        normal = np.cross(points[1] - points[0], points[2] - points[0])
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-12:
            continue
        normal /= norm
        if float(np.dot(normal, np.mean(points, axis=0) - center)) < 0.0:
            normal = -normal
        if float(np.dot(normal, viewer)) > 1e-9:
            visible.append(face)
    return tuple(visible)


def _prism_faces(vertices: np.ndarray) -> tuple[tuple[int, ...], ...]:
    """Faces for a polygon prism: n lower vertices followed by n upper ones."""
    points = np.asarray(vertices, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 6 or len(points) % 2:
        raise ValueError("Ожидалась полигональная призма с двумя равными гранями")
    n = len(points) // 2
    faces = [tuple(reversed(range(n))), tuple(range(n, 2*n))]
    faces.extend((i, (i+1) % n, n+(i+1) % n, n+i) for i in range(n))
    return tuple(faces)


def _visible_prism_faces(vertices: np.ndarray, view: str) -> tuple[tuple[int, ...], ...]:
    points = np.asarray(vertices, dtype=float)
    center = np.mean(points, axis=0)
    viewer = _projection_view_vector(view)
    visible = []
    for face in _prism_faces(points):
        polygon = points[list(face)]
        normal = np.cross(polygon[1] - polygon[0], polygon[2] - polygon[0])
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-12:
            continue
        normal /= norm
        if float(np.dot(normal, np.mean(polygon, axis=0) - center)) < 0.0:
            normal = -normal
        if float(np.dot(normal, viewer)) > 1e-9:
            visible.append(face)
    return tuple(visible)


def _draw_prism_edges_2d(ax, vertices: np.ndarray, view: str, **kwargs) -> None:
    edges = set()
    for face in _visible_prism_faces(vertices, view):
        for index in range(len(face)):
            a, b = face[index], face[(index + 1) % len(face)]
            edges.add((min(a, b), max(a, b)))
    for i, j in sorted(edges):
        _line2d(ax, np.vstack((vertices[i], vertices[j])), view, **kwargs)


def _draw_prism_fill_2d(ax, vertices: np.ndarray, view: str, facecolor: str,
                        edgecolor: str, alpha: float = 0.26) -> None:
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    projected_faces = []
    for face in _visible_prism_faces(vertices, view):
        u, v = _project(vertices[list(face)], view)
        poly = np.column_stack((u, v))
        if len(poly) >= 3:
            area2 = abs(float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1)
                                    - poly[:, 1] * np.roll(poly[:, 0], -1))))
            if area2 > 1e-8:
                projected_faces.append(poly)
    if projected_faces:
        collection = PolyCollection(
            projected_faces, facecolors=[to_rgba(facecolor, alpha)],
            edgecolors=edgecolor, linewidths=0.55, zorder=5,
        )
        ax.add_collection(collection)


def _draw_box_edges_2d(ax, vertices: np.ndarray, view: str, **kwargs) -> None:
    """Draw only edges belonging to visible facets; never expose hidden back edges."""
    edges = set()
    for face in _visible_box_faces(vertices, view):
        for index in range(len(face)):
            a, b = face[index], face[(index + 1) % len(face)]
            edges.add((min(a, b), max(a, b)))
    for i, j in sorted(edges):
        _line2d(ax, np.vstack((vertices[i], vertices[j])), view, **kwargs)


def _draw_box_fill_2d(ax, vertices: np.ndarray, view: str, facecolor: str,
                      edgecolor: str, alpha: float = 0.26) -> None:
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba

    projected_faces = []
    for face in _visible_box_faces(vertices, view):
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
    # Equal data units are applied after the view limits are established in
    # make_figure()/make_panel_figure(); doing it here causes Matplotlib to
    # log "Ignoring fixed ... limits" while the model draws its initial extent.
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
    """Draw the tabletop and the specimen resting on it without fictitious links."""
    style = style or _PLOT_THEMES["light"]
    table = transform_points(plate_upper_vertices(g), g)
    specimen = transform_points(sample_vertices(g), g)
    _draw_prism_fill_2d(ax, table, view, style["table"], style["text"], 0.34)
    _draw_prism_edges_2d(ax, table, view, color=style["text"], lw=0.8, zorder=5)
    _draw_box_fill_2d(ax, specimen, view, style["sample"], style["text"], 0.42)
    _draw_box_edges_2d(ax, specimen, view, color=style["text"], lw=1.0, zorder=7)
    _draw_diffraction_planes_2d(ax, g, view, style=style)

    # The polar placement is a coordinate vector, not a physical rod or support.
    # Show it only in plan view, as a thin dashed arrow lying in the tabletop.
    if view == "plan" and g.specimen_position_radius_mm > 1.0e-9:
        st = state(g)
        start, end = _project(np.vstack((st.sample_seat, st.sample_base_center)), "plan")
        ax.annotate(
            "", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="-|>", color=style["psi"], lw=0.75,
                            linestyle=(0, (2.0, 2.0)), mutation_scale=7.0,
                            shrinkA=1.0, shrinkB=1.0),
            zorder=8,
        )
        midpoint = 0.5 * (start + end)
        ax.text(float(midpoint[0]), float(midpoint[1]),
                rf"$\rho={g.specimen_position_radius_mm:.1f}$ mm, "
                rf"$\varphi={g.specimen_position_azimuth_deg:+.1f}^\circ$",
                fontsize=5.8, color=style["psi"], ha="center", va="bottom",
                bbox=dict(boxstyle="square,pad=0.10", fc=style["canvas"], ec="none", alpha=0.90),
                zorder=9)

def _draw_housing_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    from matplotlib.patches import Circle, Rectangle

    q = nominal_points(g)
    c = q["omega_axis_point"]
    stage_low, stage_high = omega_stage_bounds(g)
    top, bottom = float(stage_high[2]), float(stage_low[2])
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

# Rendering cache shared by the independent A/B/C matplotlib panels and the
# VTK scene.  It stores only deterministic optical geometry keyed by the full
# InstrumentGeometry value signature; no time-based invalidation is used.
_OPTICAL_CONTEXT_CACHE: "OrderedDict[tuple, tuple[object, BeamEnvelope | None]]" = OrderedDict()
# The monochromator trace depends only on the incident-beam datum and the Si
# optical prescription. Mechanical changes to the support/detector must not
# repeat the comparatively expensive Bragg trace. The finite envelope remains
# keyed by the full geometry because it also depends on the current mechanics.
_SILICON_TRACE_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
_DIFFRACTION_SECTIONS_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
_DIFFRACTION_BEAM_CACHE: "OrderedDict[tuple, object]" = OrderedDict()
_OPTICAL_CONTEXT_CACHE_LOCK = RLock()
_OPTICAL_CONTEXT_CACHE_MAXSIZE = 8
_SILICON_TRACE_CACHE_MAXSIZE = 16
_DIFFRACTION_RENDER_CACHE_MAXSIZE = 8
_CACHE_MISS = object()


def _geometry_render_signature(g: InstrumentGeometry) -> tuple:
    """Typed, hashable snapshot of every model field after datum sync.

    Include concrete value types as validation does: ``True == 1.0`` in Python,
    but booleans and physical scalar values are not interchangeable. This exact
    complete key prevents stale geometry from being reused after any edit.
    """
    g.validate()
    return tuple(
        (item.name, type(getattr(g, item.name)), getattr(g, item.name))
        for item in fields(g)
    )


def _silicon_trace_signature(g: InstrumentGeometry) -> tuple:
    """Exact subset of model values consumed by Si ray-trace construction."""
    names = (
        "monochromator_enabled",
        "incident_beam_height_above_omega_surface_mm",
        "monochromator_hkl",
        "monochromator_asymmetry_deg",
        "monochromator_roll_deg",
        "monochromator_line_source",
        "monochromator_cell_source",
        "monochromator_source_distance_mm",
        "monochromator_to_sample_mm",
        "monochromator_crystal_length_mm",
        "monochromator_crystal_thickness_mm",
        "monochromator_crystal_width_mm",
    )
    return tuple((name, type(getattr(g, name)), getattr(g, name)) for name in names)


def _cached_silicon_monochromator_trace(g: InstrumentGeometry):
    """Cache the exact Si trace independently from unrelated mechanical edits."""
    key = _silicon_trace_signature(g)
    with _OPTICAL_CONTEXT_CACHE_LOCK:
        cached = _SILICON_TRACE_CACHE.get(key, _CACHE_MISS)
        if cached is not _CACHE_MISS:
            _SILICON_TRACE_CACHE.move_to_end(key)
            return cached
    trace = _silicon_monochromator_trace(g)
    with _OPTICAL_CONTEXT_CACHE_LOCK:
        existing = _SILICON_TRACE_CACHE.get(key, _CACHE_MISS)
        if existing is not _CACHE_MISS:
            _SILICON_TRACE_CACHE.move_to_end(key)
            return existing
        _SILICON_TRACE_CACHE[key] = trace
        _SILICON_TRACE_CACHE.move_to_end(key)
        while len(_SILICON_TRACE_CACHE) > _SILICON_TRACE_CACHE_MAXSIZE:
            _SILICON_TRACE_CACHE.popitem(last=False)
    return trace


def _silicon_monochromator_trace(g: InstrumentGeometry):
    """Return the configured Si ray trace, or ``None`` when the layer is off."""
    if not g.monochromator_enabled:
        return None
    return trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(g),
        hkl=g.monochromator_hkl,
        asymmetry_deg=g.monochromator_asymmetry_deg,
        roll_deg=g.monochromator_roll_deg,
        wavelength_source=g.monochromator_line_source,
        cell_source=g.monochromator_cell_source,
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


def _beam_envelope_for(g: InstrumentGeometry, trace) -> BeamEnvelope | None:
    """Construct one shared finite-beam model for all projections."""
    if trace is None or not g.beam_envelope_enabled:
        return None
    return build_beam_envelope(g, trace)


def _optical_render_context(g: InstrumentGeometry):
    """Return the exact Si trace and finite envelope shared by all renderers.

    Callers must treat the returned NumPy arrays as read-only.  The trace and
    envelope are deterministic functions of the complete geometry signature;
    any changed source, crystal, beam, or mechanical field selects a new cache
    entry.  The bounded LRU prevents obsolete edits from accumulating.
    """
    signature = _geometry_render_signature(g)
    with _OPTICAL_CONTEXT_CACHE_LOCK:
        cached = _OPTICAL_CONTEXT_CACHE.get(signature)
        if cached is not None:
            _OPTICAL_CONTEXT_CACHE.move_to_end(signature)
            return cached

    trace = _cached_silicon_monochromator_trace(g)
    envelope = _beam_envelope_for(g, trace)
    result = (trace, envelope)
    with _OPTICAL_CONTEXT_CACHE_LOCK:
        # A concurrent painter may have populated the same exact signature.
        existing = _OPTICAL_CONTEXT_CACHE.get(signature)
        if existing is not None:
            _OPTICAL_CONTEXT_CACHE.move_to_end(signature)
            return existing
        _OPTICAL_CONTEXT_CACHE[signature] = result
        while len(_OPTICAL_CONTEXT_CACHE) > _OPTICAL_CONTEXT_CACHE_MAXSIZE:
            _OPTICAL_CONTEXT_CACHE.popitem(last=False)
    return result


def _clear_optical_render_cache() -> None:
    """Clear all bounded exact rendering caches (used by deterministic tests)."""
    with _OPTICAL_CONTEXT_CACHE_LOCK:
        _OPTICAL_CONTEXT_CACHE.clear()
        _SILICON_TRACE_CACHE.clear()
        _DIFFRACTION_SECTIONS_CACHE.clear()
        _DIFFRACTION_BEAM_CACHE.clear()


def _beam_envelope_extent_points(envelope: BeamEnvelope | None) -> np.ndarray:
    if envelope is None:
        return np.empty((0, 3), dtype=float)
    points = []
    for branch in envelope.branches:
        # The incident primary bundle terminates at the virtual sample plane.
        # detector_polygon is a free-space diagnostic extrapolation only; the
        # physically outgoing detector path belongs to the diffracted beam.
        for value in (branch.exit_corners, branch.sample_plane_polygon,
                      branch.specimen_entry_points):
            if len(value):
                points.append(np.asarray(value, dtype=float))
    return np.vstack(points) if points else np.empty((0, 3), dtype=float)


def _add_projected_beam_polygon(ax, points: np.ndarray, view: str, color: str,
                                *, alpha: float, linewidth: float = 0.65,
                                linestyle: str = "-", zorder: int = 15) -> None:
    """Add one non-degenerate projected finite-beam polygon."""
    from matplotlib.patches import Polygon
    from matplotlib.colors import to_rgba

    polygon = np.asarray(points, dtype=float)
    if polygon.ndim != 2 or len(polygon) < 3:
        return
    u, v = _project(polygon, view)
    projected = np.column_stack((u, v))
    # The projection can collapse a real 3-D face to a line in a given view.
    area = 0.5 * abs(float(np.dot(projected[:, 0], np.roll(projected[:, 1], -1))
                           - np.dot(projected[:, 1], np.roll(projected[:, 0], -1))))
    if area <= 1.0e-8:
        return
    patch = Polygon(projected, closed=True, facecolor=to_rgba(color, alpha),
                    edgecolor=color, linewidth=linewidth, linestyle=linestyle,
                    zorder=zorder, joinstyle="round")
    ax.add_patch(patch)


def _draw_beam_envelope_2d(ax, envelope: BeamEnvelope | None, view: str, *, style=None) -> None:
    """Render free-space envelopes first and visible specimen decals last.

    A projected orthographic view has no per-pixel depth buffer. Therefore
    only the specimen face directed toward that view's camera receives a
    footprint; rear-face polygons are not allowed to overlay the visible face.
    The two wavelength footprints are rendered in a separate final pass so
    one branch's free-space fill cannot paint over the other's sample patch.
    """
    if envelope is None:
        return
    style = style or _PLOT_THEMES["light"]
    colors = (style["beam"], style["kalpha2"])

    # Pass 1: full free-space envelopes from Si to the virtual sample plane.
    for branch, color in zip(envelope.branches, colors):
        for face in beam_envelope_side_facets(branch):
            _add_projected_beam_polygon(ax, face, view, color,
                                        alpha=0.045, linewidth=0.35, zorder=14)
        _add_projected_beam_polygon(ax, branch.sample_plane_polygon, view, color,
                                    alpha=0.12, linewidth=0.75, zorder=16)
        _line2d(ax, np.vstack((branch.exit_corners, branch.exit_corners[0])), view,
                color=color, lw=0.75, alpha=0.92, zorder=17)
        if len(branch.sample_plane_polygon) >= 3:
            _line2d(ax, np.vstack((branch.sample_plane_polygon,
                                   branch.sample_plane_polygon[0])), view,
                    color=color, lw=0.85, zorder=17)

    # Pass 2: only the face that is actually visible in this projection.
    viewer = _projection_view_vector(view)
    for branch, color in zip(envelope.branches, colors):
        for _face_id, face_polygon, outward_normal in branch.specimen_face_patches:
            if float(np.dot(outward_normal, viewer)) <= 1.0e-9:
                continue
            _add_projected_beam_polygon(ax, face_polygon, view, color,
                                        alpha=0.22, linewidth=0.80, zorder=20)


def _draw_beam_profile_inset(ax, g: InstrumentGeometry, envelope: BeamEnvelope | None,
                             *, style=None) -> None:
    """Add a small sensor-plane magnification view to the beam-axis panel."""
    if envelope is None:
        return
    from matplotlib.patches import Polygon
    style = style or _PLOT_THEMES["light"]
    # The detail belongs to the dedicated B-panel window, not the compact
    # four-view overview. Keep it in the otherwise unused upper-right margin.
    inset = ax.inset_axes([0.71, 0.63, 0.27, 0.31], zorder=30)
    inset.set_facecolor(style["canvas"])
    inset.patch.set_alpha(0.985)
    for spine in inset.spines.values():
        spine.set_color(style["border"])
        spine.set_linewidth(0.65)
    colors = (style["beam"], style["kalpha2"])
    extents = []
    for branch, color in zip(envelope.branches, colors):
        polygon = branch.sample_plane_polygon
        if len(polygon) < 3:
            continue
        u = polygon[:, 1]
        v = polygon[:, 2]
        points = np.column_stack((u, v))
        extents.append(points)
        inset.add_patch(Polygon(
            points, closed=True, facecolor=color, edgecolor=color,
            linewidth=0.9, alpha=0.20, joinstyle="round",
        ))
        inset.plot(np.r_[u, u[0]], np.r_[v, v[0]], color=color, lw=0.85)
        inset.plot(float(np.mean(u)), float(np.mean(v)), marker="+", ms=4.2,
                   mew=0.85, color=color)
    if not extents:
        inset.remove()
        return
    all_xy = np.vstack(extents)
    low = all_xy.min(axis=0)
    high = all_xy.max(axis=0)
    span = np.maximum(high - low, np.array((1.0, 1.0)))
    pad = np.maximum(0.10 * span, np.array((0.5, 0.5)))
    inset.set_xlim(low[0] - pad[0], high[0] + pad[0])
    inset.set_ylim(low[1] - pad[1], high[1] + pad[1])
    inset.set_aspect("equal", adjustable="box")
    inset.tick_params(labelsize=5.0, length=2.0, pad=1.0, colors=style["muted"])
    inset.set_xlabel("Y, мм", fontsize=5.4, labelpad=0.5, color=style["muted"])
    inset.set_ylabel("Z, мм", fontsize=5.4, labelpad=0.5, color=style["muted"])
    inset.axvline(0.0, color=style["grid"], lw=0.45, ls=(0, (2, 2)), zorder=0)
    inset.axhline(0.0, color=style["grid"], lw=0.45, ls=(0, (2, 2)), zorder=0)
    inset.set_title("Полное сечение на виртуальной плоскости образца (LAB X=0)",
                    fontsize=5.8, color=style["text"], pad=1.7)
    inset.grid(False)


def _draw_beam_envelope_3d(ax, envelope: BeamEnvelope | None, *, style=None) -> None:
    """Draw free-space beam volumes behind opaque mechanical solids.

    The sample-entry patches are intentionally not drawn here; they are added
    as face decals to the single depth-sorted mechanical mesh. This prevents
    the beam fill from appearing through the specimen or the support table.
    """
    if envelope is None:
        return
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    style = style or _PLOT_THEMES["light"]
    colors = (style["beam"], style["kalpha2"])
    for branch, color in zip(envelope.branches, colors):
        faces = list(beam_envelope_side_facets(branch))
        faces.append(branch.exit_corners)
        if len(branch.sample_plane_polygon) >= 3:
            faces.append(branch.sample_plane_polygon)
        if faces:
            collection = Poly3DCollection(
                faces, facecolors=color, edgecolors=color,
                linewidths=0.42, alpha=0.075, zsort="average",
            )
            collection.set_zorder(1.0)
            ax.add_collection3d(collection)
        for polygon, linestyle, linewidth in (
            (branch.exit_corners, "-", 0.65),
            (branch.sample_plane_polygon, "-", 0.72),
        ):
            if len(polygon) >= 3:
                closed = np.vstack((polygon, polygon[0]))
                ax.plot(closed[:, 0], closed[:, 1], closed[:, 2],
                        color=color, lw=linewidth, ls=linestyle, alpha=0.9, zorder=1.2)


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
        delta_y, delta_z = trace.sample_plane_separation_mm[1:3]
        ax.text(0.02, 0.035,
                f"Выходные сечения Kα₁/Kα₂; ΔY={delta_y:+.3f} мм; ΔZ={delta_z:+.3f} мм",
                transform=ax.transAxes, fontsize=5.8, color=style["kalpha2"],
                ha="left", va="bottom", zorder=18,
                bbox=dict(boxstyle="square,pad=0.16", fc=style["canvas"],
                          ec=style["border"], lw=0.45, alpha=0.94))
    else:  # plan: X-Y; the rolled dispersion is visible as a transverse Y split.
        paths = (
            (trace.source_point, trace.reflection_point_kalpha1, style["beam"], (0, (4, 2)), 0.85),
            (trace.source_point, trace.reflection_point_kalpha2, style["kalpha2"], (0, (2, 2)), 0.95),
            (trace.reflection_point_kalpha1, trace.exit_endpoint_kalpha1, style["beam"], "-", 1.8),
            (trace.reflection_point_kalpha2, trace.exit_endpoint_kalpha2, style["kalpha2"], "-", 1.8),
        )
        for start, end, color, linestyle, width in paths:
            uv = np.column_stack(_project(np.vstack((start, end)), view))
            ax.plot(uv[:, 0], uv[:, 1], color=color, lw=width, ls=linestyle, zorder=9)
        source_u, source_v = _project(trace.source_point, view)
        mono_u, mono_v = _project(trace.surface_center, view)
        ax.plot(source_u, source_v, marker="*", ms=6.0, color=style["beam"], linestyle="none", zorder=12)
        ax.plot(mono_u, mono_v, marker="s", ms=4.5, mfc=style["canvas"],
                mec=style["mono_plane"], mew=1.0, linestyle="none", zorder=12)
        ax.annotate(f"Si({format_silicon_hkl(trace.hkl)})",
                    xy=(mono_u, mono_v), xytext=(mono_u + 9.0, mono_v + 8.0),
                    fontsize=5.8, color=style["mono_plane"],
                    arrowprops=dict(arrowstyle="-", color=style["muted"], lw=0.45),
                    bbox=dict(boxstyle="square,pad=0.10", fc=style["canvas"], ec="none", alpha=0.9),
                    zorder=13)
        delta_y, delta_z = trace.sample_plane_separation_mm[1:3]
        view_note = (
            f"Дисперсия Kα₂: ΔY={delta_y:+.3f} мм; ΔZ={delta_z:+.3f} мм"
            if abs(delta_y) > 1.0e-6 else
            "При roll=0 дисперсия направлена по Z и в виде сверху не видна"
        )
        ax.text(0.98, 0.91, view_note,
                transform=ax.transAxes, fontsize=5.6, color=style["muted"],
                ha="right", va="top", zorder=18)


def _draw_silicon_monochromator_3d(ax, trace, *, style=None) -> None:
    """Render the Si plate and the two source-to-sample central ray paths in 3D."""
    if trace is None:
        return
    style = style or _PLOT_THEMES["light"]
    _draw_prism_3d(ax, trace.crystal_vertices, style["mono"], 1.0,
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
    from roc_mcs.diffraction_geometry.instrument_kinematics import ring_surface_polygons

    polygons = [transform_points(poly, g) for poly in ring_surface_polygons(g)]
    collection = Poly3DCollection(polygons, facecolors=style["ring_face"], edgecolors=style["ring_edge"],
                                  linewidths=0.16, alpha=0.63)
    ax.add_collection3d(collection)

def _draw_prism_3d(ax, vertices: np.ndarray, facecolor: str, alpha: float,
                   edgecolor: str, linewidth: float = 0.55) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    faces = [vertices[list(face)] for face in _prism_faces(vertices)]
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
    stage_low, stage_high = omega_stage_bounds(g)
    z0, z1 = float(stage_low[2]), float(stage_high[2])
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

def _detector_geometry(g: InstrumentGeometry):
    return detector_assembly_geometry(g) if g.detector_enabled else None


def _draw_detector_scale_2d(ax, assembly, view: str, *, style=None) -> None:
    """Lower detector scale: coaxial with omega and equal in radius to its stage."""
    from matplotlib.patches import Circle, Rectangle
    style = style or _PLOT_THEMES["light"]
    c = assembly.axis_point
    r = assembly.scale_radius_mm
    z0, z1 = assembly.scale_bottom_z_mm, assembly.scale_top_z_mm
    if view == "side":
        centre_u = -float(c[0])
        ax.add_patch(Rectangle((centre_u-r, z0), 2*r, z1-z0,
                               facecolor=style["detector_scale"], edgecolor=style["detector_metal"],
                               linewidth=0.8, alpha=0.62, zorder=1))
        for frac in (-0.42, 0.0, 0.42):
            uu = centre_u + frac*r
            ax.plot((uu, uu), (z0+1.2, z1-1.2), color=style["detector_metal"],
                    lw=0.45, alpha=0.75, zorder=2)
    elif view == "end":
        centre_u = float(c[1])
        ax.add_patch(Rectangle((centre_u-r, z0), 2*r, z1-z0,
                               facecolor=style["detector_scale"], edgecolor=style["detector_metal"],
                               linewidth=0.8, alpha=0.62, zorder=1))
        for frac in (-0.42, 0.0, 0.42):
            uu = centre_u + frac*r
            ax.plot((uu, uu), (z0+1.2, z1-1.2), color=style["detector_metal"],
                    lw=0.45, alpha=0.75, zorder=2)
    elif view == "plan":
        centre = (-float(c[0]), float(c[1]))
        ax.add_patch(Circle(centre, r, facecolor=style["detector_scale"],
                            edgecolor=style["detector_metal"], linewidth=0.85,
                            alpha=0.54, zorder=1))
        ax.add_patch(Circle(centre, 0.88*r, facecolor="none",
                            edgecolor=style["detector_metal"], linewidth=0.55,
                            alpha=0.8, zorder=2))
        for deg in range(0, 360, 5):
            a = math.radians(deg)
            length = 0.11*r if deg % 15 == 0 else 0.055*r
            p0 = c + (r-length)*np.array((math.cos(a), math.sin(a), 0.0))
            p1 = c + r*np.array((math.cos(a), math.sin(a), 0.0))
            u0, v0 = _project(p0, "plan")
            u1, v1 = _project(p1, "plan")
            ax.plot((u0, u1), (v0, v1), color=style["text"],
                    lw=0.55 if deg % 15 == 0 else 0.32, alpha=0.85, zorder=3)
        ax.plot(centre[0], centre[1], marker="+", ms=7.0, mew=0.9,
                color=style["detector_metal"], zorder=4)


def _detector_front_panel_frame_faces(assembly):
    """Four solid front-panel strips around the open recessed sensor aperture.

    Drawing a full opaque front rectangle and placing the CdTe area behind it
    makes mplot3d depth sorting hide the sensor. The real panel is an annular
    frame around an opening, so represent those four strips explicitly.
    Corner order for both arrays is lower-left, lower-right, upper-right,
    upper-left in the panel's tangent/Z coordinates.
    """
    outer = np.asarray(assembly.front_panel_corners, dtype=float)
    inner = np.asarray(assembly.window_frame_corners, dtype=float)
    return (
        np.asarray((outer[0], outer[1], inner[1], inner[0])),  # lower rail
        np.asarray((inner[3], inner[2], outer[2], outer[3])),  # upper rail
        np.asarray((outer[0], inner[0], inner[3], outer[3])),  # left rail
        np.asarray((inner[1], outer[1], outer[2], inner[2])),  # right rail
    )


def _draw_detector_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    """Draw the L-shaped detector support and recessed AdvaPIX face in 2D."""
    if not g.detector_enabled:
        return
    from matplotlib.patches import Polygon
    style = style or _PLOT_THEMES["light"]
    d = _detector_geometry(g)
    _draw_detector_scale_2d(ax, d, view, style=style)

    # Side mounting shoe overlaps the OUTER wall of the lower scale cylinder.
    # The radial beam starts at the shoe's outer face, never at the rotation
    # centre; this keeps the cylinder and radial support mechanically distinct.
    _draw_box_fill_2d(ax, d.scale_mount_vertices, view,
                      style["detector_metal"], style["text"], alpha=0.95)
    _draw_box_edges_2d(ax, d.scale_mount_vertices, view,
                       color=style["text"], lw=0.7, zorder=7)

    # The horizontal beam begins at the outer face of the side shoe and runs
    # radially outwards. It is naturally hidden only where it enters the rear
    # detector mounting plate; it must not cross the scale cylinder.
    _draw_box_fill_2d(ax, d.horizontal_arm_vertices, view,
                      style["detector_metal"], style["text"], alpha=0.82)
    _draw_box_edges_2d(ax, d.horizontal_arm_vertices, view,
                       color=style["text"], lw=0.65, zorder=6)

    # Rear support parts are drawn first.  The enclosure then occludes the
    # portions hidden behind it, so the L-bracket cannot appear as diagonal
    # edges laid over the detector's front face.
    for vertices in (d.vertical_arm_vertices, d.elbow_vertices, d.mount_plate_vertices):
        _draw_box_fill_2d(ax, vertices, view, style["detector_metal"], style["text"], alpha=0.88)
        _draw_box_edges_2d(ax, vertices, view, color=style["text"], lw=0.7, zorder=7)

    _draw_box_fill_2d(ax, d.body_vertices, view, style["detector_body"], style["text"], alpha=0.98)
    _draw_box_edges_2d(ax, d.body_vertices, view, color=style["text"], lw=0.85, zorder=9)

    def polygon(points, face, edge, lw=0.7, alpha=1.0, z=10):
        uv = np.column_stack(_project(np.asarray(points, dtype=float), view))
        if np.linalg.norm(np.ptp(uv, axis=0)) < 1.0e-9:
            return
        ax.add_patch(Polygon(uv, closed=True, facecolor=face, edgecolor=edge,
                             linewidth=lw, alpha=alpha, zorder=z))
    # The front panel is a frame around a real opening, not a filled plate
    # behind the recessed sensor. Drawing four strips leaves the aperture clear.
    for panel_face in _detector_front_panel_frame_faces(d):
        polygon(panel_face, style["detector_face"], style["detector_metal"], 0.65, 0.98, 10)
    polygon(d.service_panel_corners, style["detector_body"], style["detector_metal"], 0.55, 0.95, 11)
    polygon(d.window_frame_corners, style["detector_metal"], style["text"], 0.7, 1.0, 12)
    polygon(d.active_area_corners, style["detector_glass"], style["detector_window"], 0.8, 1.0, 13)

    # Four small fixing points on the front panel (schematic positions).
    half_y = 0.5*g.detector_body_width_mm - 6.0
    half_z = 0.5*g.detector_body_height_mm - 6.0
    screws = []
    for sy in (-1, 1):
        for sz in (-1, 1):
            screws.append(d.front_panel_center + sy*half_y*d.tangent + sz*half_z*_Z)
    su, sv = _project(np.asarray(screws), view)
    if len(su):
        ax.plot(su, sv, linestyle="none", marker="o", ms=1.6,
                markerfacecolor=style["detector_metal"], markeredgecolor=style["text"],
                markeredgewidth=0.35, zorder=13)

    if view == "end":
        u, v = _project(d.active_center, "end")
        ax.annotate("AdvaPIX TPX3 / CdTe\n256×256 · 55 μm · 14.08 mm",
                    xy=(u, v), xytext=(u+0.62*g.detector_body_width_mm,
                                      v-0.36*g.detector_body_height_mm),
                    fontsize=5.1, color=style["detector_metal"],
                    arrowprops=dict(arrowstyle="-", lw=0.55, color=style["detector_metal"]),
                    zorder=14)
        ax.plot(u, v, marker="+", ms=5.0, mew=0.9, color=style["beam"], zorder=15)
    elif view == "side":
        u, v = _project(d.active_center, "side")
        ax.annotate("центр матрицы", xy=(u, v), xytext=(u+18, v+12),
                    fontsize=5.5, color=style["detector_metal"],
                    arrowprops=dict(arrowstyle="-", lw=0.45, color=style["detector_metal"]),
                    zorder=14)


def _draw_detector_scale_3d(ax, d, *, style=None) -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    style = style or _PLOT_THEMES["light"]
    theta = np.linspace(0.0, 2.0*math.pi, 96, endpoint=False)
    c = d.axis_point
    r = d.scale_radius_mm
    z0, z1 = d.scale_bottom_z_mm, d.scale_top_z_mm
    lo = np.column_stack((c[0] + r*np.cos(theta), c[1] + r*np.sin(theta), np.full_like(theta, z0)))
    hi = np.column_stack((c[0] + r*np.cos(theta), c[1] + r*np.sin(theta), np.full_like(theta, z1)))
    polygons = []
    for i in range(len(theta)):
        j = (i+1) % len(theta)
        polygons.append(np.asarray((lo[i], lo[j], hi[j], hi[i])))
    polygons.append(hi)
    polygons.append(lo[::-1])
    collection = Poly3DCollection(polygons,
        facecolors=[style["detector_scale"]]*(len(theta)) + [style["detector_face"], style["detector_scale"]],
        edgecolors=style["detector_metal"], linewidths=0.16, alpha=0.76)
    ax.add_collection3d(collection)
    # Fine engraved graduations on the upper annular rim; every 15 degrees is major.
    for deg in range(0, 360, 5):
        a = math.radians(deg)
        length = 0.11*r if deg % 15 == 0 else 0.055*r
        p0 = c + np.array(((r-length)*math.cos(a), (r-length)*math.sin(a), z1+0.02))
        p1 = c + np.array((r*math.cos(a), r*math.sin(a), z1+0.02))
        ax.plot((p0[0], p1[0]), (p0[1], p1[1]), (p0[2], p1[2]),
                color=style["text"], lw=0.65 if deg % 15 == 0 else 0.35, alpha=0.9)


def _draw_detector_3d(ax, g: InstrumentGeometry, *, style=None) -> None:
    """Draw the detector as one depth-sorted mechanical assembly.

    mplot3d sorts polygons reliably inside one Poly3DCollection, but separate
    collections can be painter-sorted independently.  Splitting a bracket,
    enclosure, front frame and sensor into many collections made rear support
    faces appear on top of the front cover.  The solid faces are therefore
    assembled into one collection with per-face colours and one depth sort.
    """
    if not g.detector_enabled:
        return
    from matplotlib.colors import to_rgba
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    style = style or _PLOT_THEMES["light"]
    d = _detector_geometry(g)
    _draw_detector_scale_3d(ax, d, style=style)

    polygons: list[np.ndarray] = []
    facecolors = []
    linewidths = []

    def add_polygon(points, color, alpha=1.0, linewidth=0.45):
        polygon = np.asarray(points, dtype=float)
        if polygon.ndim != 2 or polygon.shape[0] < 3 or polygon.shape[1] != 3:
            raise ValueError("Некорректная грань детекторной сборки")
        polygons.append(polygon)
        facecolors.append(to_rgba(color, alpha))
        linewidths.append(float(linewidth))

    def add_box(vertices, color, alpha=1.0, *, faces=BOX_FACES, linewidth=0.45):
        box = np.asarray(vertices, dtype=float)
        if box.shape != (8, 3):
            raise ValueError("Прямоугольное тело детектора должно иметь 8 вершин")
        for face in faces:
            add_polygon(box[list(face)], color, alpha, linewidth)

    # Rear bracket, shoe and mounting plate are included before/with the
    # enclosure in the same collection.  Depth sorting then hides the portions
    # physically behind the lower scale or the detector body.
    add_box(d.scale_mount_vertices, style["detector_metal"], 0.98)
    add_box(d.horizontal_arm_vertices, style["detector_metal"], 0.92)
    add_box(d.vertical_arm_vertices, style["detector_metal"], 0.96)
    add_box(d.elbow_vertices, style["detector_metal"], 0.98)
    add_box(d.mount_plate_vertices, style["detector_metal"], 0.94)

    # Omit the -radial front face of the housing.  The four front-cover strips
    # below form the actual frame around the recessed sensor aperture.
    add_box(d.body_vertices, style["detector_body"], 1.0, faces=BOX_FACES[1:], linewidth=0.6)
    for face in _detector_front_panel_frame_faces(d):
        add_polygon(face, style["detector_face"], 1.0, 0.55)

    # Lower service panel is flush with the outer front cover, not floating
    # inside the housing volume.
    add_polygon(d.service_panel_corners, style["detector_body"], 1.0, 0.5)

    frame = np.asarray(d.window_frame_corners, dtype=float)
    active = np.asarray(d.active_area_corners, dtype=float)
    well_walls = [np.asarray((frame[i], frame[(i+1)%4],
                              active[(i+1)%4], active[i])) for i in range(4)]
    for wall in well_walls:
        add_polygon(wall, style["detector_metal"], 0.98, 0.35)

    # CdTe slab and the active entrance surface are separate: the entrance
    # plane remains recessed by detector_matrix_recess_mm from the cover.
    add_box(d.sensor_volume_vertices, style["detector_glass"], 0.58, linewidth=0.35)
    add_polygon(active, style["detector_glass"], 1.0, 0.8)

    for connector in d.connector_vertices:
        add_box(connector, style["detector_metal"], 1.0, linewidth=0.4)

    assembly_collection = Poly3DCollection(
        polygons,
        facecolors=facecolors,
        edgecolors=style["text"],
        linewidths=linewidths,
        zsort="average",
        antialiaseds=True,
    )
    ax.add_collection3d(assembly_collection)

    # Fastener heads are small isolated points on the front panel; they do not
    # participate in the solid painter ordering.
    half_y = 0.5*g.detector_body_width_mm - 6.0
    half_z = 0.5*g.detector_body_height_mm - 6.0
    screw_points = [d.front_panel_center + sy*half_y*d.tangent + sz*half_z*_Z
                    for sy in (-1, 1) for sz in (-1, 1)]
    screw_points = np.asarray(screw_points)
    ax.scatter(screw_points[:,0], screw_points[:,1], screw_points[:,2],
               s=8, c=style["detector_metal"], edgecolors=style["text"],
               linewidths=0.35, depthshade=False)



def _draw_mechanical_solid_mesh_3d(
    ax, g: InstrumentGeometry, table: np.ndarray, specimen: np.ndarray, *,
    detector=None, envelope: BeamEnvelope | None = None,
    diffraction_planes=(), diffracted_beam=None, style=None,
) -> None:
    """Render all principal opaque instrument solids in one depth-sorted mesh.

    ``mplot3d`` painter-sorts separate Poly3DCollections as separate artists.
    A transparent table collection and a transparent specimen collection can
    therefore be painted in the wrong relative order, exposing rear faces.
    Combining the physical faces in one collection makes mplot3d sort the
    individual polygons together. Opaque support parts then occlude rear parts
    according to their projected depth instead of relying on call order.
    """
    from matplotlib.colors import to_rgba
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    style = style or _PLOT_THEMES["light"]
    polygons: list[np.ndarray] = []
    facecolors: list[tuple[float, float, float, float]] = []
    edgecolors: list[str] = []
    linewidths: list[float] = []

    def add_face(points, color, alpha=1.0, linewidth=0.42, edge=None):
        poly = np.asarray(points, dtype=float)
        if poly.ndim != 2 or poly.shape[1] != 3 or len(poly) < 3:
            return
        polygons.append(poly)
        facecolors.append(to_rgba(color, alpha))
        edgecolors.append(edge or style["text"])
        linewidths.append(float(linewidth))

    def add_box(vertices, color, alpha=1.0, *, skip_faces=(), linewidth=0.48, edge=None):
        box = np.asarray(vertices, dtype=float)
        for face_index, face in enumerate(BOX_FACES):
            if face_index in skip_faces:
                continue
            add_face(box[list(face)], color, alpha, linewidth, edge)

    def add_prism(vertices, color, alpha=1.0, linewidth=0.48, edge=None):
        prism = np.asarray(vertices, dtype=float)
        for face in _prism_faces(prism):
            add_face(prism[list(face)], color, alpha, linewidth, edge)

    # Receiving ring uses the authoritative hole-centred RING-frame mesh.
    # The same facets are consumed by VTK, so physical surfaces and beam
    # occlusion remain identical between renderers.
    from roc_mcs.diffraction_geometry.instrument_kinematics import ring_surface_polygons
    for ring_facet in ring_surface_polygons(g):
        add_face(transform_points(ring_facet, g), style["ring_face"], 1.0, 0.20, style["ring_edge"])

    # Detector scale cylinder. Keep both end caps; the common collection
    # handles their mutual occlusion with the table instead of drawing order.
    if detector is not None:
        d = detector
        theta_d = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
        c = d.axis_point
        r = d.scale_radius_mm
        z0, z1 = d.scale_bottom_z_mm, d.scale_top_z_mm
        lo = np.column_stack((c[0] + r * np.cos(theta_d),
                              c[1] + r * np.sin(theta_d), np.full_like(theta_d, z0)))
        hi = np.column_stack((c[0] + r * np.cos(theta_d),
                              c[1] + r * np.sin(theta_d), np.full_like(theta_d, z1)))
        for index in range(len(theta_d)):
            next_index = (index + 1) % len(theta_d)
            add_face((lo[index], lo[next_index], hi[next_index], hi[index]),
                     style["detector_scale"], 1.0, 0.18, style["detector_metal"])
        add_face(hi, style["detector_face"], 1.0, 0.25, style["detector_metal"])
        add_face(lo[::-1], style["detector_scale"], 1.0, 0.18, style["detector_metal"])

    # sample_vertices stores its four lower vertices first, so BOX_FACES[0]
    # is exactly the underside (−n) in the domain topology. It is coplanar
    # with the tabletop and omitted to avoid z-fighting; no side wall is dropped.
    add_prism(table, style["table"], 1.0, linewidth=0.55)
    # The specimen is deliberately rendered as a translucent body while the
    # diffraction overlay is active.  Internal lattice planes are NOT inserted
    # into this large mechanical mesh: mplot3d sorts polygons inside a
    # Poly3DCollection independently, which can bury small internal sections
    # behind the specimen/table faces.  They are drawn as a dedicated overlay
    # after the mechanical mesh in _draw_3d().
    sample_alpha = 0.20 if diffraction_planes else 1.0
    add_box(specimen, style["sample"], sample_alpha, skip_faces=(0,), linewidth=0.65)

    # Add the detector support/body faces to this same painter-sorted mesh.
    screw_points = np.empty((0, 3), dtype=float)
    if detector is not None:
        d = detector
        add_box(d.scale_mount_vertices, style["detector_metal"], 1.0, linewidth=0.42)
        add_box(d.horizontal_arm_vertices, style["detector_metal"], 1.0, linewidth=0.42)
        add_box(d.vertical_arm_vertices, style["detector_metal"], 1.0, linewidth=0.42)
        add_box(d.elbow_vertices, style["detector_metal"], 1.0, linewidth=0.42)
        add_box(d.mount_plate_vertices, style["detector_metal"], 1.0, linewidth=0.42)
        # Omit the body front face; four opaque rails form a real aperture.
        add_box(d.body_vertices, style["detector_body"], 1.0, skip_faces=(0,), linewidth=0.58)
        for face in _detector_front_panel_frame_faces(d):
            add_face(face, style["detector_face"], 1.0, 0.50)
        add_face(d.service_panel_corners, style["detector_body"], 1.0, 0.45)
        frame = np.asarray(d.window_frame_corners, dtype=float)
        active = np.asarray(d.active_area_corners, dtype=float)
        for index in range(4):
            next_index = (index + 1) % 4
            add_face((frame[index], frame[next_index], active[next_index], active[index]),
                     style["detector_metal"], 1.0, 0.32)
        # The CdTe volume is translucent only inside the recessed aperture;
        # its active entrance plane is opaque and remains a separately sorted face.
        add_box(d.sensor_volume_vertices, style["detector_glass"], 0.56, linewidth=0.30)
        add_face(active, style["detector_glass"], 1.0, 0.70, style["detector_window"])
        for connector in d.connector_vertices:
            add_box(connector, style["detector_metal"], 1.0, linewidth=0.38)
        half_y = 0.5 * float(g.detector_body_width_mm) - 6.0
        half_z = 0.5 * float(g.detector_body_height_mm) - 6.0
        screw_points = np.asarray([
            d.front_panel_center + sy * half_y * d.tangent + sz * half_z * _Z
            for sy in (-1, 1) for sz in (-1, 1)
        ], dtype=float)

    if diffracted_beam is not None:
        for face in diffracted_beam.illuminated_faces_lab_mm:
            add_face(face, style["diffracted_volume"], 0.34, 0.35,
                     style["diffracted_volume"])
        for face in diffracted_beam.outgoing_beam_side_faces_lab_mm:
            add_face(face, style["diffracted_beam"], 0.13, 0.18,
                     style["diffracted_beam"])
        for face in diffracted_beam.outgoing_shadow_beam_side_faces_lab_mm:
            add_face(face, style["diffracted_shadow"], 0.16, 0.18,
                     style["diffracted_shadow"])
        for face in diffracted_beam.outgoing_shadow_contact_faces_lab_mm:
            add_face(face, style["diffracted_shadow"], 0.78, 0.48,
                     style["diffracted_shadow"])
        for polygon in diffracted_beam.detector_visible_polygons_lab_mm:
            add_face(polygon, style["diffracted_detector"], 0.42, 0.20,
                     style["diffracted_detector"])
        for polygon in diffracted_beam.detector_shadow_polygons_lab_mm:
            add_face(polygon, style["diffracted_shadow"], 0.48, 0.20,
                     style["diffracted_shadow"])

    # The incidence patch is a surface decal. A 0.05 mm graphics-only normal
    # offset prevents z-fighting with the specimen face; model coordinates and
    # ray intersections remain unchanged. All faces are sorted in this mesh.
    if envelope is not None:
        decal_offset_mm = 0.05
        for branch, color in zip(envelope.branches, (style["beam"], style["kalpha2"])):
            for _face_id, polygon, outward_normal in branch.specimen_face_patches:
                decal = np.asarray(polygon, dtype=float) + decal_offset_mm * np.asarray(outward_normal, dtype=float)
                add_face(decal, color, 0.34, 0.75, color)

    if polygons:
        collection = Poly3DCollection(
            polygons, facecolors=facecolors, edgecolors=edgecolors,
            linewidths=linewidths, zsort="average", antialiaseds=True,
        )
        collection.set_zorder(4.0)
        ax.add_collection3d(collection)
    if diffracted_beam is not None:
        source_outline = diffracted_beam.outgoing_source_polygon_lab_mm
        if len(source_outline) >= 3:
            closed = np.vstack((source_outline, source_outline[:1]))
            ax.plot(closed[:, 0], closed[:, 1], closed[:, 2],
                    color=style["diffracted_beam"], linewidth=1.05,
                    alpha=0.96, zorder=20)

    if len(screw_points):
        ax.scatter(screw_points[:, 0], screw_points[:, 1], screw_points[:, 2],
                   s=8, c=style["detector_metal"], edgecolors=style["text"],
                   linewidths=0.35, depthshade=False, zorder=9.0)
    if detector is not None:
        # Engraved graduations lie on the upper rim of the scale and are drawn
        # after the solid mesh as fine mechanical markings, not as surfaces.
        d = detector
        c, r, z1 = d.axis_point, d.scale_radius_mm, d.scale_top_z_mm + 0.02
        for degree in range(0, 360, 5):
            angle = math.radians(degree)
            length = 0.11 * r if degree % 15 == 0 else 0.055 * r
            p0 = c + np.asarray(((r - length) * math.cos(angle),
                                 (r - length) * math.sin(angle), z1 - c[2]))
            p1 = c + np.asarray((r * math.cos(angle), r * math.sin(angle), z1 - c[2]))
            ax.plot((p0[0], p1[0]), (p0[1], p1[1]), (p0[2], p1[2]),
                    color=style["text"], lw=0.55 if degree % 15 == 0 else 0.30,
                    alpha=0.88, zorder=9.2)


def _psi_sample_locus(g: InstrumentGeometry, samples: int = 181) -> np.ndarray:
    """LAB locus of the actual specimen centre while only psi is swept.

    The in-plane placement is fixed in the carrier frame, so its centre moves
    with the table. beta_psi and omega are held fixed.
    """
    angles = np.linspace(-180.0, 180.0, max(37, int(samples)))
    return sample_center_psi_locus(g, angles)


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


def _transverse_stage_axis_points(g: InstrumentGeometry) -> np.ndarray:
    """Short display segment of the horizontal cross-slide reference axis."""
    st = state(g)
    half_span = max(0.34 * float(g.ring_radius_mm), 20.0)
    return np.asarray((
        st.sample_seat - half_span * st.transverse_stage_axis_direction,
        st.sample_seat + half_span * st.transverse_stage_axis_direction,
    ), dtype=float)


def _draw_transverse_stage_axis_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    """Show the horizontal slide axis and, when nonzero, its current offset."""
    style = style or _PLOT_THEMES["light"]
    st = state(g)
    axis_points = _transverse_stage_axis_points(g)
    p0, p1 = _project(axis_points, view)
    projected_span = float(np.linalg.norm(p1 - p0))
    if projected_span < 1.0e-6:
        return  # The motion axis is normal to this orthographic view.
    ax.annotate(
        "", xy=p1, xytext=p0,
        arrowprops=dict(
            arrowstyle="<->", color=style["slide"], lw=0.85,
            linestyle=(0, (2.0, 2.0)), mutation_scale=6.5, alpha=0.78,
        ), zorder=8,
    )
    ax.text(float(p1[0]), float(p1[1]), r"$s_\perp$",
            fontsize=6.0, color=style["slide"], ha="left", va="bottom", zorder=9)

    offset = float(g.carrier_transverse_offset_mm)
    if abs(offset) > 1.0e-9:
        zero_seat = st.sample_seat - offset * st.transverse_stage_axis_direction
        z0 = np.asarray(_project(zero_seat, view), dtype=float)
        z1 = np.asarray(_project(st.sample_seat, view), dtype=float)
        if np.linalg.norm(z1 - z0) > 1.0e-6:
            ax.annotate(
                "", xy=z1, xytext=z0,
                arrowprops=dict(
                    arrowstyle="-|>", color=style["slide"], lw=1.25,
                    mutation_scale=7.0,
                ), zorder=10,
            )
            ax.plot(z0[0], z0[1], marker="+", ms=4.0, mew=0.9,
                    color=style["slide"], linestyle="none", zorder=10)
            midpoint = 0.5 * (z0 + z1)
            ax.text(float(midpoint[0]), float(midpoint[1]),
                    f"{offset:+.1f} мм", fontsize=5.6, color=style["slide"],
                    ha="center", va="bottom", zorder=11)


def _draw_psi_locus_2d(ax, g: InstrumentGeometry, view: str, *, style=None) -> None:
    """Show where the specimen centre moves when only the psi motor is varied."""
    style = style or _PLOT_THEMES["light"]
    locus = _psi_sample_locus(g)
    _line2d(ax, locus, view, color=style["psi"], lw=1.05,
            ls=(0, (2.0, 2.0)), alpha=0.78, zorder=6,
            label="траектория центра образца при изменении ψ")
    reference = state(replace(g, psi_deg=0.0)).sample_center
    current = state(g).sample_center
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


def _draw_diffraction_planes_3d(ax, sections, *, style=None) -> None:
    """Draw exact lattice-plane polygons above the mechanical painter mesh.

    The polygons are the already clipped physical intersections supplied by
    ``reflection_plane_sections``.  This routine changes only their visual
    layering: no geometry is expanded, translated or recomputed.
    """
    if sections is None or not sections.polygons_lab_mm:
        return

    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from matplotlib.colors import to_rgba

    style = style or _PLOT_THEMES["light"]
    polygons = [np.asarray(polygon, dtype=float) for polygon in sections.polygons_lab_mm]
    middle = len(polygons) // 2
    color = style["diffraction_plane"]

    # A very light fill gives the planes a visible surface without making the
    # handful of display planes look like a solid slab.  Outlines are drawn in
    # a separate high-zorder artist so they remain legible through the sample.
    fills = Poly3DCollection(
        polygons,
        facecolors=[to_rgba(color, 0.12 if i != middle else 0.20)
                    for i in range(len(polygons))],
        edgecolors="none",
        linewidths=0.0,
        zsort="average",
        antialiaseds=True,
    )
    fills.set_zorder(18)
    ax.add_collection3d(fills, autolim=False)

    closed_edges = [np.vstack((polygon, polygon[:1])) for polygon in polygons]
    outlines = Line3DCollection(
        closed_edges,
        colors=[color] * len(closed_edges),
        linewidths=[1.55 if i == middle else 0.95 for i in range(len(closed_edges))],
        alpha=0.98,
    )
    outlines.set_zorder(19)
    ax.add_collection3d(outlines, autolim=False)


def _draw_3d(ax, g: InstrumentGeometry, *, style=None) -> None:
    style = style or _PLOT_THEMES["light"]
    q = nominal_points(g)
    st = state(g)
    ring_paths_now = [transform_points(path, g) for path in ring_paths(g)]
    table = transform_points(plate_upper_vertices(g), g)
    specimen = transform_points(sample_vertices(g), g)
    ring_pts = np.vstack(ring_paths_now)

    ax.set_facecolor(style["canvas"])
    # Explicit painter layers are used for non-solid annotations. Main physical
    # surfaces are depth-sorted together in _draw_mechanical_solid_mesh_3d.
    ax.computed_zorder = False
    _draw_housing_3d(ax, g, style=style)
    # The dashed orbit is the trace of the actual specimen centre while psi
    # changes and beta_psi / omega are held fixed. It is not a physical linkage.
    psi_locus = _psi_sample_locus(g)
    ax.plot(psi_locus[:, 0], psi_locus[:, 1], psi_locus[:, 2],
            color=style["psi"], lw=0.9, alpha=0.72, linestyle=(0, (2, 2)),
            label=r"траектория центра образца при вращении $\psi$", zorder=2)
    psi_reference = state(replace(g, psi_deg=0.0)).sample_center
    ax.scatter([psi_reference[0]], [psi_reference[1]], [psi_reference[2]],
               s=18, facecolors=style["canvas"], edgecolors=style["psi"], linewidths=0.9,
               depthshade=False, zorder=11)

    # The arm reference line is shown explicitly: this is the horizontal invariant.
    endpoints = arm_endpoints(g)
    ax.plot(endpoints[:,0], endpoints[:,1], endpoints[:,2], color=style["arm"], lw=2.2,
            linestyle=(0,(4,2)), label="ось столика")
    ax.scatter(endpoints[:,0], endpoints[:,1], endpoints[:,2], color=style["arm"],
               edgecolors=style["canvas"], s=24, depthshade=False, zorder=10)
    # Mark the nominal tabletop reference only when it is not hidden by the
    # specimen footprint. This marker is a datum, never a physical support.
    if g.specimen_position_radius_mm > 1.0e-9:
        ax.scatter([st.sample_seat[0]], [st.sample_seat[1]], [st.sample_seat[2]],
                   marker="+", color=style["muted"], s=18, depthshade=False,
                   label="номинальная точка отсчёта ρ")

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

    # Independent prismatic coordinate: this reference stays horizontal and
    # perpendicular to the current psi axis for every psi value.  It is an
    # axis annotation, not an invented physical rail or support component.
    transverse_axis = _transverse_stage_axis_points(g)
    ax.plot(
        transverse_axis[:, 0], transverse_axis[:, 1], transverse_axis[:, 2],
        color=style["slide"], lw=0.9, linestyle=(0, (2, 2)), alpha=0.82,
        label=r"горизонтальная ось поперечного хода $s_\perp$",
    )
    transverse_zero = st.sample_seat - (
        float(g.carrier_transverse_offset_mm) * st.transverse_stage_axis_direction
    )
    if abs(float(g.carrier_transverse_offset_mm)) > 1.0e-9:
        slide_vector = st.sample_seat - transverse_zero
        ax.quiver(
            *transverse_zero, *slide_vector,
            color=style["slide"], linewidth=1.3,
            arrow_length_ratio=min(0.22, 5.0 / max(float(np.linalg.norm(slide_vector)), 1.0)),
            label=rf"поперечное смещение $s_\perp={g.carrier_transverse_offset_mm:+.2f}$ мм",
        )
        ax.scatter(
            [transverse_zero[0]], [transverse_zero[1]], [transverse_zero[2]],
            marker="+", color=style["slide"], s=22, depthshade=False,
        )

    # Fixed incident beam in LAB: +X, y=0. Its height is a configurable offset
    # from the nominal table-top plane; it does NOT follow the moving specimen.
    beam_span = max(1.7*g.ring_to_sample_mm, 180.0)
    beam_point = incident_beam_point(g)
    monochromator_trace, beam_envelope = _optical_render_context(g)
    if monochromator_trace is None:
        beam_start = np.array((-beam_span, 0.0, beam_point[2]), dtype=float)
        ax.quiver(*beam_start, beam_span, 0.0, 0.0,
                  color=style["beam"], linewidth=1.05, arrow_length_ratio=0.075, label=r"$\vec{k}_i$", zorder=1.3)
    else:
        _draw_silicon_monochromator_3d(ax, monochromator_trace, style=style)
        _draw_beam_envelope_3d(ax, beam_envelope, style=style)

    # One common polygon collection sorts the tabletop, specimen, ring,
    # detector scale and detector housing faces against one another. The beam
    # volume has already been drawn behind this opaque assembly.
    detector_data = _detector_geometry(g)
    diffraction_sections = _current_diffraction_sections(g)
    diffraction_polygons = (
        diffraction_sections.polygons_lab_mm if diffraction_sections is not None else ()
    )
    diffracted_beam = _current_diffracted_beam(g, monochromator_trace, beam_envelope)
    _draw_mechanical_solid_mesh_3d(
        ax, g, table, specimen, detector=detector_data,
        envelope=beam_envelope, diffraction_planes=diffraction_polygons,
        diffracted_beam=diffracted_beam, style=style,
    )
    # Draw lattice cuts as a dedicated overlay after the mechanical depth mesh.
    # This avoids mplot3d hiding internal planes while sorting the full assembly.
    _draw_diffraction_planes_3d(ax, diffraction_sections, style=style)

    # No 3-D bar, hook or pivot is drawn between the nominal table reference
    # and the translated specimen. The specimen is supported by the table face;
    # its polar placement is a coordinate parameter, not a mechanical part.

    optical_points = (
        np.vstack((_monochromator_extent_points(monochromator_trace),
                   _beam_envelope_extent_points(beam_envelope)))
        if monochromator_trace is not None else np.empty((0, 3), dtype=float)
    )
    beam_points = (np.vstack((beam_start, beam_point)) if monochromator_trace is None
                   else np.empty((0, 3), dtype=float))
    detector_data = _detector_geometry(g)
    detector_points = (detector_data.extent_points if detector_data is not None
                       else np.empty((0, 3), dtype=float))
    diffraction_beam_points = (
        np.vstack((diffracted_beam.illuminated_vertices_lab_mm,
                   diffracted_beam.outgoing_source_polygon_lab_mm,
                   diffracted_beam.outgoing_detector_polygon_lab_mm,
                   diffracted_beam.detector_active_intersection_lab_mm,
                   *diffracted_beam.detector_visible_polygons_lab_mm,
                   *diffracted_beam.detector_shadow_polygons_lab_mm))
        if diffracted_beam is not None else np.empty((0, 3), dtype=float)
    )
    all_pts = np.vstack((ring_pts, table, specimen, endpoints, psi_locus,
                         transverse_axis, transverse_zero.reshape(1, 3),
                         beam_points, beam_point, optical_points, detector_points,
                         diffraction_beam_points))
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    # Include the housing and a restrained viewing margin.
    r = g.omega_stage_radius_mm
    stage_low, stage_high = omega_stage_bounds(g)
    z0, z1 = float(stage_low[2]), float(stage_high[2])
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
    camera_direction = np.asarray(
        (-2.1, -1.6, 1.5) if g.detector_enabled else (1.7, -2.3, 1.6),
        dtype=float,
    )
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
            f"roll={monochromator_trace.roll_deg:+.1f}°; "
            f"ΔY={monochromator_trace.sample_plane_separation_mm[1]:+.3f} мм, "
            f"ΔZ={monochromator_trace.sample_plane_separation_mm[2]:+.3f} мм\n"
        )
    if g.detector_enabled:
        mono_caption += (
            f"AdvaPIX TPX3: γD={g.detector_angle_deg:+.2f}°; "
            f"r(aω→центр)={g.detector_distance_mm:.1f} мм; "
            f"сенсор CdTe={g.detector_sensor_thickness_mm:.1f} мм; "
            f"утопление={g.detector_matrix_recess_mm:.1f} мм\n"
        )
    if diffraction_sections is not None:
        mono_caption += (
            f"Семейство ({g.diffraction_h} {g.diffraction_k} {g.diffraction_l}): "
            f"d={diffraction_sections.d_spacing_A:.6g} Å; "
            f"каждый {diffraction_sections.display_stride_planes}-й слой "
            f"(шаг {diffraction_sections.display_spacing_A:.6g} Å)\n"
        )
    ax.text2D(0.02, 0.965,
              f"Пунктир: траектория центра образца при изменении ψ; сама ось ψ не поворачивается\n"
              f"βψ={g.psi_bearing_deg:+.1f}° (установка) · ω={g.omega_deg:+.1f}° · ψ={g.psi_deg:+.1f}° (мотор)\n"
              f"Поперечный ход каретки: s⊥={g.carrier_transverse_offset_mm:+.2f} мм\n"
              f"Пучок: hω={g.incident_beam_height_above_omega_surface_mm:.1f} мм над цилиндром ω; Z_LAB={beam_point[2]:+.1f} мм\n"
              f"{mono_caption}",
              transform=ax.transAxes, fontsize=(5.2 if g.detector_enabled else 5.8),
              color=style["muted"], va="top")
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
    monochromator_trace, beam_envelope = _optical_render_context(g)
    optical_points = (
        np.vstack((_monochromator_extent_points(monochromator_trace),
                   _beam_envelope_extent_points(beam_envelope)))
        if monochromator_trace is not None else np.empty((0, 3), dtype=float)
    )
    detector_data = _detector_geometry(g)
    detector_points = (detector_data.extent_points if detector_data is not None
                       else np.empty((0, 3), dtype=float))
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
    _draw_detector_2d(ax_a, g, "side", style=style)
    _draw_axis_2d(ax_a, st.omega_axis_point, st.omega_axis_direction, "side",
                  max(g.psi_axis_height_mm+g.ring_radius_mm, 90.0), style["omega"], 0.95)
    _draw_ring_2d(ax_a, g, "side", style=style)
    _draw_table_sample_2d(ax_a, g, "side", style=style)
    _draw_beam_envelope_2d(ax_a, beam_envelope, "side", style=style)
    _draw_table_normal_2d(ax_a, g, "side", style=style)
    _arm_line_2d(ax_a, g, "side", style=style)
    endpoints = arm_endpoints(g)
    e2u, e2v = _project(endpoints, "side")
    ax_a.text(e2u[1]-3.0, e2v[1]+5.0, "A", fontsize=6.4, fontweight="bold",
              color=style["arm"], ha="right", va="bottom")
    ax_a.annotate("номинальная точка отсчёта столика", xy=(e2u[0],e2v[0]),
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
        *[transform_points(p,g) for p in (ring_paths(g)+[plate_upper_vertices(g),sample_vertices(g)])],
        housing_corners,
        optical_points,
        detector_points,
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
    _draw_detector_2d(ax_b, g, "end", style=style)
    _draw_ring_2d(ax_b,g,"end", style=style)
    _draw_table_sample_2d(ax_b,g,"end", style=style)
    _draw_beam_envelope_2d(ax_b, beam_envelope, "end", style=style)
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
        *[transform_points(p,g) for p in (ring_paths(g)+[plate_upper_vertices(g),sample_vertices(g)])],
        housing_corners,
        b_optical_points,
        detector_points,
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
    _draw_detector_2d(ax_c, g, "plan", style=style)
    _draw_ring_2d(ax_c,g,"plan", style=style)
    _draw_table_sample_2d(ax_c,g,"plan", style=style)
    _draw_beam_envelope_2d(ax_c, beam_envelope, "plan", style=style)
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
        *[transform_points(p,g) for p in (ring_paths(g)+[plate_upper_vertices(g),sample_vertices(g)])],
        housing_corners,
        np.asarray(omega_locus,dtype=float),
        optical_points,
        detector_points,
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
    if abs(g.incident_beam_height_above_omega_surface_mm) > 1e-9:
        ax_c.text(0.98, 0.035,
                  f"hω пучка = {g.incident_beam_height_above_omega_surface_mm:.1f} мм над цилиндром ω (высота не отображается в XY)",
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
    for axes in (ax_a, ax_b, ax_c):
        axes.set_aspect("equal", adjustable="datalim")
        # Keep autoscale enabled so aspect-driven limit expansion is intentional
        # and Matplotlib does not warn that the user's explicit extent is ignored.
        axes.set_autoscalex_on(True)
        axes.set_autoscaley_on(True)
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
        ax.set_autoscalex_on(True)
        ax.set_autoscaley_on(True)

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
    monochromator_trace, beam_envelope = _optical_render_context(g)
    optical_points = (
        np.vstack((_monochromator_extent_points(monochromator_trace),
                   _beam_envelope_extent_points(beam_envelope)))
        if monochromator_trace is not None else np.empty((0, 3), dtype=float)
    )
    detector_data = _detector_geometry(g)
    detector_points = (detector_data.extent_points if detector_data is not None
                       else np.empty((0, 3), dtype=float))
    housing_lo, housing_hi = omega_stage_bounds(g)
    housing_corners = _box_corners(housing_lo, housing_hi)
    hardware = [transform_points(p, g) for p in
                (ring_paths(g) + [plate_upper_vertices(g), sample_vertices(g)])]
    transverse_axis_points = _transverse_stage_axis_points(g)
    if key == "a":
        panel_extra = np.vstack((optical_points, detector_points))
    elif key == "b" and monochromator_trace is not None:
        panel_extra = optical_points
    elif key == "c":
        panel_extra = np.vstack((optical_points, detector_points))
    elif key == "b":
        panel_extra = detector_points
    else:
        panel_extra = np.empty((0, 3), dtype=float)
    all_points = np.vstack([*hardware, housing_corners, panel_extra, transverse_axis_points])
    nominal_pose = (abs(g.omega_deg) < 1e-9 and abs(g.psi_deg) < 1e-9
                    and abs(g.psi_bearing_deg) < 1e-9
                    and abs(g.carrier_transverse_offset_mm) < 1e-9)

    if key == "a":
        ax = fig.add_subplot(111)
        _setup_2d(ax, "A  ·  ВИД СБОКУ  (X–Z)",
                  "−X на листе; +X вдоль $\\vec{k}_i$", "Z, мм", style=style)
        _draw_housing_2d(ax, g, "side", style=style)
        ax.axhline(0.0, color=style["muted"], linewidth=0.65, linestyle=(0, (3, 3)), alpha=0.85, zorder=1)
        ax.text(0.015, 0.018, "верх цилиндра ω · LAB Z=0", transform=ax.transAxes,
                fontsize=5.5, color=style["muted"], va="bottom")
        (_draw_beam_2d(ax, "side", g, style=style) if monochromator_trace is None else None)
        _draw_silicon_monochromator_2d(ax, g, monochromator_trace, "side", style=style)
        _draw_detector_2d(ax, g, "side", style=style)
        _draw_axis_2d(ax, st.omega_axis_point, st.omega_axis_direction, "side",
                      max(g.psi_axis_height_mm + g.ring_radius_mm, 90.0), style["omega"], 0.95)
        _draw_ring_2d(ax, g, "side", style=style)
        _draw_table_sample_2d(ax, g, "side", style=style)
        _draw_transverse_stage_axis_2d(ax, g, "side", style=style)
        _draw_beam_envelope_2d(ax, beam_envelope, "side", style=style)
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
        ax.axhline(0.0, color=style["muted"], linewidth=0.65, linestyle=(0, (3, 3)), alpha=0.85, zorder=1)
        ax.text(0.015, 0.018, "верх цилиндра ω · LAB Z=0", transform=ax.transAxes,
                fontsize=5.5, color=style["muted"], va="bottom")
        (_draw_beam_2d(ax, "end", g, style=style) if monochromator_trace is None else None)
        _draw_silicon_monochromator_2d(ax, g, monochromator_trace, "end", style=style)
        _draw_detector_2d(ax, g, "end", style=style)
        _draw_ring_2d(ax, g, "end", style=style)
        _draw_psi_locus_2d(ax, g, "end", style=style)
        _draw_table_sample_2d(ax, g, "end", style=style)
        _draw_transverse_stage_axis_2d(ax, g, "end", style=style)
        _draw_beam_envelope_2d(ax, beam_envelope, "end", style=style)
        _draw_beam_profile_inset(ax, g, beam_envelope, style=style)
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
        ax.text(0.02, 0.025, "Синяя пунктирная линия: траектория центра образца при изменении ψ;\nβψ задаёт направление этой траектории.",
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
        _draw_detector_2d(ax, g, "plan", style=style)
        _draw_ring_2d(ax, g, "plan", style=style)
        _draw_table_sample_2d(ax, g, "plan", style=style)
        _draw_transverse_stage_axis_2d(ax, g, "plan", style=style)
        _draw_beam_envelope_2d(ax, beam_envelope, "plan", style=style)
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
        if abs(g.incident_beam_height_above_omega_surface_mm) > 1e-9:
            ax.text(0.98, 0.035,
                    f"hω пучка = {g.incident_beam_height_above_omega_surface_mm:.1f} мм над цилиндром ω (высота не отображается в XY)",
                    transform=ax.transAxes, fontsize=5.8, color=style["beam"],
                    ha="right", va="bottom")
        ax.set_title("Траектория центра кольца при внешнем вращении ω", fontsize=7.0,
                     loc="left", color=style["muted"], pad=4)

    # Keep one consistent annotation line in the footer of every orthographic panel.
    endpoints = arm_endpoints(g)
    dz = float(endpoints[1, 2] - endpoints[0, 2])
    fig.text(0.02, 0.015,
             f"ΔZ продольной оси = {dz:+.2e} mm   ·   βψ(установка)={g.psi_bearing_deg:+.2f}°   "
             f"ω={g.omega_deg:+.2f}°   ψ(мотор)={g.psi_deg:+.2f}°   "
             f"s⊥={g.carrier_transverse_offset_mm:+.2f} мм",
             fontsize=7.0, color=style["arm"], ha="left", va="bottom")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_autoscalex_on(True)
    ax.set_autoscaley_on(True)
    remember_default_panel_view(ax, key)
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.075, top=0.975)
    return fig
