from __future__ import annotations

"""VTK renderer for the interactive instrument-kinematics 3D panel.

All coordinates originate in ``diffraction_geometry`` and the shared geometry
helpers in ``plotting``.  This module owns only scene assembly, VTK actors,
lighting, camera state and interaction-facing commands; it does not contain a
second kinematic model.
"""

from dataclasses import dataclass, replace
from collections import OrderedDict
from threading import RLock
import math
import time
from typing import Any

import numpy as np

from roc_mcs.gui.instrument_kinematics.beam_appearance_model import (
    normalize_beam_appearance,
)
from roc_mcs.diffraction_geometry.beam_envelope import beam_envelope_side_facets
from roc_mcs.diffraction_geometry.instrument_kinematics import state as instrument_state
from roc_mcs.diffraction_geometry.reciprocal_space import (
    ReciprocalLatticeNode, ReciprocalSpaceSnapshot, build_reciprocal_space_snapshot,
)
from roc_mcs.diffraction_geometry.instrument_diffraction import (
    calculate_reflection_motor_guidance,
)
from roc_mcs.gui.instrument_kinematics.reciprocal_space_options import (
    DEFAULT_RECIPROCAL_SPACE_OPTIONS, normalize_reciprocal_space_options,
)


# Solid groups participating in outgoing-beam occlusion.  Kept as a shared
# contract so 3D rendering and detector-scan rasterisation use identical faces.
OCCLUDER_MATERIAL_NAMES = (
    "ring_face", "table", "support_base_plate", "support_upper_plate",
    "press_column", "sample_carrier_disk", "sample_carrier_washer_lower",
    "sample_carrier_washer_upper", "omega_housing", "omega_rotor",
    "omega_flange", "omega_scale_band",
)


# The supplied installation photo shows a substantially taller fixed housing
# than the schematic 42 mm model envelope. This display-only aspect ratio is
# deliberately isolated from InstrumentGeometry and all calculation modules.
_OMEGA_STAGE_VISUAL_HEIGHT_TO_DIAMETER = 0.92
# The photo shows the fixed detector zero tab on the front-facing side of the
# lower ring. This renderer-only azimuth keeps the index and moving witness
# readable in the default oblique camera; the graduation still reports γ.
_DETECTOR_ZERO_INDEX_ANGLE_DEG = -55.0


@dataclass(frozen=True)
class InstrumentSceneData:
    """Geometry-only scene payload, independent of Qt and the VTK renderer."""

    solids: dict[str, tuple[np.ndarray, ...]]
    translucent: dict[str, tuple[np.ndarray, ...]]
    lines: dict[str, tuple[np.ndarray, ...]]
    markers: tuple[tuple[np.ndarray, str, float], ...]
    labels: tuple[tuple[np.ndarray, str, str], ...]
    bounds: tuple[float, float, float, float, float, float]
    caption: str
    initial_camera_direction: tuple[float, float, float]
    diffraction_enabled: bool = False
    detail_solids: dict[str, tuple[np.ndarray, ...]] | None = None
    detail_translucent: dict[str, tuple[np.ndarray, ...]] | None = None
    detail_lines: dict[str, tuple[np.ndarray, ...]] | None = None
    detail_bounds: tuple[float, float, float, float, float, float] | None = None
    detail_caption: str = ""
    # The exact domain result used to create translucent detector polygons.
    # Exposed so snapshots and future tools consume the same geometry rather
    # than independently rebuilding a subtly different occluder approximation.
    diffracted_beam: Any | None = None


def _branch_beam_segment_facets(branch) -> tuple[
    tuple[np.ndarray, ...], tuple[np.ndarray, ...], tuple[np.ndarray, ...]
]:
    """Return the incident beam volume, terminated at the virtual sample plane.

    The incoming Kα bundle retains its complete cross-section from the Si exit
    section to ``sample_plane_polygon`` (the virtual LAB X=0 specimen plane).
    The finite specimen is an independent opaque solid: where it physically
    intersects the bundle, its surface occludes the incoming volume and the
    entry-face patches show the real footprint. Rays outside the specimen
    continue to the virtual plane and terminate there.

    No primary-beam volume is drawn inside or downstream of the specimen.
    The diffracted signal is calculated and rendered separately from the real
    illuminated specimen volume by ``build_diffracted_beam_geometry``.
    The two empty tuple results are retained for the existing scene-assembly
    call contract; they intentionally contain no transmitted-primary beam.
    """
    start = np.asarray(getattr(branch, "exit_corners", ()), dtype=np.float64)
    end = np.asarray(getattr(branch, "sample_plane_polygon", ()), dtype=np.float64)
    if (start.ndim != 2 or start.shape[1:] != (3,) or len(start) < 3
            or end.ndim != 2 or end.shape[1:] != (3,) or len(end) < 3
            or not np.isfinite(start).all() or not np.isfinite(end).all()):
        return (), (), ()

    side_facets = beam_envelope_side_facets(branch)
    if not side_facets:
        return (), (), ()
    # Preserve the true complete sections as end caps. They must not be
    # replaced by the much smaller physical entry/exit footprints.
    incident_facets = (*side_facets, start.copy(), end.copy())
    return tuple(incident_facets), (), ()


def _polygon(points) -> np.ndarray:
    result = np.asarray(points, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < 3:
        raise ValueError("VTK scene polygon must have at least three 3D vertices")
    if not np.all(np.isfinite(result)):
        raise ValueError("VTK scene polygon contains non-finite coordinates")
    return result.copy()


def _line(points) -> np.ndarray:
    result = np.asarray(points, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < 2:
        raise ValueError("VTK scene line must contain at least two 3D points")
    if not np.all(np.isfinite(result)):
        raise ValueError("VTK scene line contains non-finite coordinates")
    return result.copy()


def _cylinder_side_polygons(
    center_xy, radius: float, z_bottom: float, z_top: float, *, segments: int = 180,
) -> tuple[np.ndarray, ...]:
    """Return a closed cylindrical side mesh; dimensions stay in model units."""
    center = np.asarray(center_xy, dtype=float)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("Cylinder centre must be a finite XY point")
    radius = float(radius)
    z_bottom, z_top = float(z_bottom), float(z_top)
    if radius <= 0.0 or z_top <= z_bottom or int(segments) < 24:
        raise ValueError("Cylinder dimensions or tessellation are invalid")
    angles = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    points = np.column_stack((
        center[0] + radius * np.cos(angles),
        center[1] + radius * np.sin(angles),
    ))
    low = np.column_stack((points, np.full(len(points), z_bottom)))
    high = np.column_stack((points, np.full(len(points), z_top)))
    return tuple(np.asarray((low[i], low[(i + 1) % len(low)],
                            high[(i + 1) % len(high)], high[i]), dtype=float)
                 for i in range(len(low)))


def _annular_face_polygons(
    center_xy, inner_radius: float, outer_radius: float, z: float, *, segments: int = 180,
) -> tuple[np.ndarray, ...]:
    """Return a flat annular face as non-overlapping quads."""
    center = np.asarray(center_xy, dtype=float)
    inner_radius, outer_radius, z = float(inner_radius), float(outer_radius), float(z)
    if (center.shape != (2,) or not np.all(np.isfinite(center))
            or inner_radius < 0.0 or outer_radius <= inner_radius
            or int(segments) < 24):
        raise ValueError("Annular face dimensions or tessellation are invalid")
    angles = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    inner = np.column_stack((center[0] + inner_radius * np.cos(angles),
                             center[1] + inner_radius * np.sin(angles)))
    outer = np.column_stack((center[0] + outer_radius * np.cos(angles),
                             center[1] + outer_radius * np.sin(angles)))
    result = []
    for i in range(len(angles)):
        nxt = (i + 1) % len(angles)
        result.append(np.asarray((
            (inner[i, 0], inner[i, 1], z),
            (outer[i, 0], outer[i, 1], z),
            (outer[nxt, 0], outer[nxt, 1], z),
            (inner[nxt, 0], inner[nxt, 1], z),
        ), dtype=float))
    return tuple(result)


def _disk_face_polygons(
    center_xy, radius: float, z: float, *, segments: int = 180,
) -> tuple[np.ndarray, ...]:
    """Return a planar circular cap as non-degenerate centre-fan triangles."""
    center = np.asarray(center_xy, dtype=float)
    radius, z = float(radius), float(z)
    if (center.shape != (2,) or not np.all(np.isfinite(center))
            or radius <= 0.0 or not math.isfinite(z) or int(segments) < 24):
        raise ValueError("Circular face dimensions or tessellation are invalid")
    angles = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    rim = np.column_stack((center[0] + radius * np.cos(angles),
                           center[1] + radius * np.sin(angles)))
    origin = np.asarray((center[0], center[1], z), dtype=float)
    result = []
    for i in range(len(angles)):
        nxt = (i + 1) % len(angles)
        result.append(np.asarray((
            origin,
            (rim[i, 0], rim[i, 1], z),
            (rim[nxt, 0], rim[nxt, 1], z),
        ), dtype=float))
    return tuple(result)


def _cylindrical_scale_ticks(
    center_xy, radius: float, z_center: float, rotation_deg: float, *,
    step_deg: int = 5, radial_offset_mm: float = 0.18,
    length_scale: float = 1.0,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Build minor/major side graduations for a cylindrical angular scale.

    Tick positions rotate with the physical dial.  The printed degree numbers
    are handled separately so the fixed index reads positive model angles.
    """
    center = np.asarray(center_xy, dtype=float)
    radius = float(radius)
    z_center = float(z_center)
    offset = float(radial_offset_mm)
    step = int(step_deg)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("Scale centre must be a finite XY point")
    length_scale = float(length_scale)
    if (radius <= 0.0 or step <= 0 or 360 % step or offset < 0.0
            or not math.isfinite(length_scale) or length_scale <= 0.0):
        raise ValueError("Scale graduation parameters are invalid")
    minor, major = [], []
    rotation = math.radians(float(rotation_deg))
    for degree in range(0, 360, step):
        angle = math.radians(degree) + rotation
        length = length_scale * (3.2 if degree % 30 == 0 else
                                  2.6 if degree % 10 == 0 else
                                  1.9 if degree % 5 == 0 else 1.2)
        r = radius + offset
        x = center[0] + r * math.cos(angle)
        y = center[1] + r * math.sin(angle)
        path = np.asarray(((x, y, z_center - 0.5 * length),
                           (x, y, z_center + 0.5 * length)), dtype=float)
        (major if degree % 10 == 0 else minor).append(path)
    return tuple(minor), tuple(major)


def _cylindrical_scale_labels(
    center_xy, radius: float, z_center: float, rotation_deg: float, *,
    step_deg: int = 30, radial_offset_mm: float = 2.0,
) -> tuple[tuple[np.ndarray, str], ...]:
    """Positions for numbered labels; positive readout follows model +angle."""
    center = np.asarray(center_xy, dtype=float)
    rotation = math.radians(float(rotation_deg))
    labels = []
    for local_degree in range(0, 360, int(step_deg)):
        angle = math.radians(local_degree) + rotation
        r = float(radius) + float(radial_offset_mm)
        point = np.asarray((center[0] + r * math.cos(angle),
                            center[1] + r * math.sin(angle), float(z_center)), dtype=float)
        # As a rotating scale passes a fixed +X index, this direction makes
        # the displayed reading increase with the positive CCW model angle.
        value = (-local_degree) % 360
        labels.append((point, str(value)))
    return tuple(labels)


_MONO_ASSEMBLY_CACHE_LOCK = RLock()
_MONO_ASSEMBLY_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_MONO_ASSEMBLY_CACHE_MAXSIZE = 8
_MONO_OPTICS_CACHE_LOCK = RLock()
_MONO_OPTICS_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_MONO_OPTICS_CACHE_MAXSIZE = 3
_MONO_SCENE_MAX_PHASE_SPACE_POWER = 8
_MONO_SCENE_MAX_REPLICATES = 2
_MONO_SCENE_RAYS_PER_BRANCH = 12


def _cached_monochromator_optics(config):
    """Cache the deterministic central/preview optics calculation by exact config."""
    key = tuple((name, getattr(config, name)) for name in config.__dataclass_fields__)
    with _MONO_OPTICS_CACHE_LOCK:
        cached = _MONO_OPTICS_CACHE.get(key)
        if cached is not None:
            _MONO_OPTICS_CACHE.move_to_end(key)
            return cached
    from roc_mcs.monochromator_optics.model import calculate_optics
    result = calculate_optics(config)
    with _MONO_OPTICS_CACHE_LOCK:
        existing = _MONO_OPTICS_CACHE.get(key)
        if existing is not None:
            _MONO_OPTICS_CACHE.move_to_end(key)
            return existing
        _MONO_OPTICS_CACHE[key] = result
        while len(_MONO_OPTICS_CACHE) > _MONO_OPTICS_CACHE_MAXSIZE:
            _MONO_OPTICS_CACHE.popitem(last=False)
    return result


def _cached_monochromator_assembly(config, crystal_vertices: np.ndarray):
    """Return the immutable-by-convention parametric assembly for this exact input."""
    vertices = np.asarray(crystal_vertices, dtype=np.float64)
    config_key = tuple(
        (name, getattr(config, name))
        for name in config.__dataclass_fields__
    )
    key = (config_key, vertices.shape, vertices.tobytes())
    with _MONO_ASSEMBLY_CACHE_LOCK:
        cached = _MONO_ASSEMBLY_CACHE.get(key)
        if cached is not None:
            _MONO_ASSEMBLY_CACHE.move_to_end(key)
            return cached
    from roc_mcs.monochromator_optics.parametric_assembly import build_parametric_assembly
    assembly = build_parametric_assembly(config, vertices)
    with _MONO_ASSEMBLY_CACHE_LOCK:
        existing = _MONO_ASSEMBLY_CACHE.get(key)
        if existing is not None:
            _MONO_ASSEMBLY_CACHE.move_to_end(key)
            return existing
        _MONO_ASSEMBLY_CACHE[key] = assembly
        while len(_MONO_ASSEMBLY_CACHE) > _MONO_ASSEMBLY_CACHE_MAXSIZE:
            _MONO_ASSEMBLY_CACHE.popitem(last=False)
    return assembly


def _collimator_ray_terminal_point(origin, direction, config) -> tuple[np.ndarray, bool]:
    """Clip a central ray to the straight circular-bore interval.

    Return (endpoint, accepted). For a rejected ray the endpoint is the first
    geometric contact with the entrance rim or inner bore wall, never a point
    beyond an obstruction.
    """
    p = np.asarray(origin, dtype=float)
    d = np.asarray(direction, dtype=float)
    if p.shape != (3,) or d.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(d).all():
        raise ValueError("Центральный луч коллиматора должен иметь конечные 3D-векторы")
    norm = float(np.linalg.norm(d))
    if norm <= 1e-14 or float(d[0]) <= 1e-14:
        raise ValueError("Луч не направлен вперёд через прямой коллиматор")
    d = d / norm
    x_start = max(float(config.collimator_start_x_mm), float(p[0]))
    x_end = float(config.collimator_start_x_mm + config.collimator_length_mm)
    if x_end <= x_start:
        raise ValueError("Выходной торец коллиматора расположен до точки отражения")
    at_start = p + ((x_start - p[0]) / d[0]) * d
    at_end = p + ((x_end - p[0]) / d[0]) * d
    radius = 0.5 * float(config.collimator_bore_diameter_mm)
    radial_start = float(np.hypot(at_start[1], at_start[2]))
    radial_end = float(np.hypot(at_end[1], at_end[2]))
    if radial_start > radius + 1e-10:
        return at_start, False
    if radial_end <= radius + 1e-10:
        return at_end, True

    # Solve |r0 + s*r'|^2 = R^2 for the first positive exit from the bore.
    slope = np.array((d[1] / d[0], d[2] / d[0]), dtype=float)
    transverse = np.array((at_start[1], at_start[2]), dtype=float)
    a = float(np.dot(slope, slope))
    b = 2.0 * float(np.dot(transverse, slope))
    c = float(np.dot(transverse, transverse) - radius * radius)
    if a <= 1e-24:
        return at_start, False
    discriminant = max(b * b - 4.0 * a * c, 0.0)
    roots = ((-b - math.sqrt(discriminant)) / (2.0 * a),
             (-b + math.sqrt(discriminant)) / (2.0 * a))
    positive = [value for value in roots if value >= -1e-10]
    if not positive:
        return at_start, False
    delta_x = max(0.0, min(positive))
    hit = at_start + np.array((delta_x, delta_x * slope[0], delta_x * slope[1]))
    return hit, False


def build_instrument_scene_data(geometry, theme: str = "light") -> InstrumentSceneData:
    """Build exact render primitives from the shared, validated instrument model.

    The 3D presentation deliberately follows the established Matplotlib scene:
    it retains the same physical parts, reference paths, monochromator rays,
    finite beam envelopes and detector assembly.  No display-only geometry is
    fed back into the domain model.
    """
    from dataclasses import replace

    from roc_mcs.diffraction_geometry.instrument_kinematics import (
        arm_endpoints, incident_beam_point, nominal_points, omega_stage_bounds,
        plate_lower_vertices, ring_paths, ring_surface_polygons, sample_vertices, state, plate_upper_vertices,
        transform_points,
    )
    from roc_mcs.diffraction_geometry.instrument_support_geometry import (
        plate_lower_outline_sample_mm, plate_upper_outline_sample_mm,
        support_assembly_dimensions,
    )
    from roc_mcs.diffraction_geometry.xray_tube_source import INSTALLED_XRAY_TUBE
    INSTALLED_SOURCE_FOCUS_SHORT_MM = float(INSTALLED_XRAY_TUBE.physical_focus_short_mm)
    INSTALLED_SOURCE_FOCUS_LONG_MM = float(INSTALLED_XRAY_TUBE.physical_focus_long_mm)
    from roc_mcs.gui.instrument_kinematics.plotting import (
        BOX_FACES, _beam_envelope_extent_points,
        _detector_front_panel_frame_faces, _detector_geometry,
        _monochromator_extent_points, _plot_theme, _optical_render_context,
        _psi_sample_locus, _current_diffracted_beam,
    )

    geometry.validate()
    # Resolve the shared support dimensions once for this scene build.  The
    # render helpers below deliberately consume this canonical value instead
    # of re-deriving plate/washer/column dimensions independently.
    support_dims = support_assembly_dimensions(geometry)
    style = _plot_theme(theme)
    q = nominal_points(geometry)
    st = state(geometry)
    plate_upper_mesh = transform_points(plate_upper_vertices(geometry), geometry)
    specimen = transform_points(sample_vertices(geometry), geometry)
    ring_paths_now = tuple(transform_points(path, geometry) for path in ring_paths(geometry))

    solids: dict[str, list[np.ndarray]] = {
        "ring_face": [], "table": [], "sample": [],
        "omega_housing": [], "omega_rotor": [], "omega_flange": [],
        "omega_scale_band": [], "omega_reference": [],
        "detector_scale": [], "detector_scale_band": [],
        "detector_zero": [], "detector_zero_pointer": [], "detector_marker": [],
        "detector_metal": [], "detector_body": [],
        "detector_face": [], "detector_glass": [], "monochromator": [],
        "support_base_plate": [], "support_upper_plate": [],
        "support_bracket": [], "support_ring_web": [],
        "press_column": [],
        "sample_carrier_disk": [],
        "sample_carrier_washer_lower": [], "sample_carrier_washer_upper": [],
    }
    translucent: dict[str, list[np.ndarray]] = {
        "beam": [], "kalpha2": [], "sensor": [], "diffraction_plane": [],
        "beam_interaction_kalpha1": [], "beam_interaction_kalpha2": [],
        "mono_housing": [], "mono_collimator": [], "mono_mount": [], "mono_source": [],
        "diffracted_illuminated": [], "diffracted_beam": [],
        "diffracted_shadow_beam": [], "diffracted_shadow_contact": [],
        "diffracted_detector": [], "diffracted_detector_shadow": [],
    }
    lines: dict[str, list[np.ndarray]] = {
        "housing": [], "housing_seam": [], "omega_scale_minor": [],
        "omega_scale_major": [], "detector_scale_minor": [],
        "detector_scale_major": [], "detector_zero": [], "detector_zero_pointer": [],
        "psi": [], "arm": [], "omega": [], "beam": [], "kalpha2": [],
        "detector_metal": [], "monochromator": [], "mono_source": [], "muted": [],
        "support_plate_edges": [], "support_bracket_edges": [],
        "sample_carrier_edge": [], "detector_riser_edges": [],
        "transverse_slide_axis": [], "transverse_slide_offset": [],
        "sample_outline": [], "diffraction_plane": [],
        "diffraction_plane_primary": [], "diffracted_beam": [],
        "diffracted_shadow": [], "lab_x_datum": [],
    }
    markers: list[tuple[np.ndarray, str, float]] = []
    labels: list[tuple[np.ndarray, str, str]] = []
    detail_solids: dict[str, list[np.ndarray]] = {"sample": []}
    detail_translucent: dict[str, list[np.ndarray]] = {"diffraction_plane": []}
    detail_lines: dict[str, list[np.ndarray]] = {
        "sample_outline": [], "diffraction_plane": [],
        "diffraction_plane_primary": [],
    }
    detail_bounds = None
    detail_caption = ""
    diffraction_active = False
    diffraction_summary = ""
    diffraction_warning = ""

    def add_solid(material: str, points) -> None:
        solids[material].append(_polygon(points))

    def add_translucent(material: str, points) -> None:
        translucent[material].append(_polygon(points))

    def add_line(material: str, points) -> None:
        lines[material].append(_line(points))

    def add_box(material: str, vertices, *, skip_faces=()) -> None:
        vertices = np.asarray(vertices, dtype=float)
        if vertices.shape != (8, 3):
            raise ValueError(f"Expected 8 box vertices for {material}, got {vertices.shape}")
        for face_id, face in enumerate(BOX_FACES):
            if face_id not in skip_faces:
                add_solid(material, vertices[list(face)])

    # The ring solid is generated from the same hole-centred local frame and
    # profile used by the analytical ring paths and the Settings preview. This
    # prevents the VTK occluder from drifting away from the measured face.
    for ring_face in ring_surface_polygons(geometry):
        add_solid("ring_face", transform_points(ring_face, geometry))

    # No triangular gusset plates are generated.  The lower ring mounting body
    # meets the red lower support platform directly at their shared plane.

    # Main support surfaces. The specimen is seated on the washer stack, not
    # tabletop and is intentionally omitted to prevent z-fighting.  The two
    # broad plates are a renderer-only reconstruction of the annotated slide:
    # upper platform (green outline in the sketch) rests on the lower platform
    # attached to the receiving ring (red outline).  Their vertical faces are
    # exactly contiguous: no geometry overlaps or new kinematic degree of
    # freedom are introduced. Their LAB positions are anchored to the measured
    # lower-face datum of plate_lower, not to the moving ψ-axis or washer height.
    seat = q["sample_seat"]
    support_u = q["table_arm_direction"]
    support_v = q["table_width_axis"]
    support_n = q["table_normal"]
    support_extent_points: list[np.ndarray] = []

    def add_polygon_platform(material: str, outline: tuple[tuple[float, float], ...],
                             z_bottom: float, z_top: float) -> None:
        """Create a closed straight-sided prism from the authoritative planform."""
        points = np.asarray(outline, dtype=float)
        bottom = np.asarray([
            seat + x * support_u + y * support_v + z_bottom * support_n
            for x, y in points
        ], dtype=float)
        top = np.asarray([
            seat + x * support_u + y * support_v + z_top * support_n
            for x, y in points
        ], dtype=float)
        bottom = transform_points(bottom, geometry)
        top = transform_points(top, geometry)
        add_solid(material, bottom[::-1])
        add_solid(material, top)
        for index in range(len(points)):
            nxt = (index + 1) % len(points)
            add_solid(material, (bottom[index], bottom[nxt], top[nxt], top[index]))
        add_line("support_plate_edges", np.vstack((top, top[0])))
        add_line("support_plate_edges", np.vstack((bottom, bottom[0])))
        support_extent_points.extend((bottom, top))

    def add_washer(material: str, outer_diameter: float, inner_diameter: float,
                   z_bottom: float, z_top: float) -> None:
        """Build either an annular lower washer or a solid seating disk.

        ``inner_diameter == 0`` is intentional for the upper seating washer:
        it creates triangulated, fully covered top/bottom faces with no central
        bore. Positive inner diameters retain the closed annular construction.
        All vertices are generated in the same moving tabletop frame.
        """
        count = 96
        angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
        ro, ri = 0.5 * float(outer_diameter), 0.5 * float(inner_diameter)
        outer_low, outer_high = [], []
        inner_low, inner_high = [], []
        for angle in angles:
            radial = math.cos(float(angle)) * support_u + math.sin(float(angle)) * support_v
            outer_low.append(seat + ro * radial + z_bottom * support_n)
            outer_high.append(seat + ro * radial + z_top * support_n)
            if ri > 1.0e-12:
                inner_low.append(seat + ri * radial + z_bottom * support_n)
                inner_high.append(seat + ri * radial + z_top * support_n)
        outer_low = transform_points(np.asarray(outer_low), geometry)
        outer_high = transform_points(np.asarray(outer_high), geometry)

        if ri <= 1.0e-12:
            centre_low = transform_points(
                (seat + z_bottom * support_n).reshape(1, 3), geometry
            )[0]
            centre_high = transform_points(
                (seat + z_top * support_n).reshape(1, 3), geometry
            )[0]
            for i in range(count):
                j = (i + 1) % count
                # Outer cylindrical wall plus two closed radial-fan end faces.
                add_solid(material, (outer_low[i], outer_low[j], outer_high[j], outer_high[i]))
                add_solid(material, (centre_high, outer_high[i], outer_high[j]))
                add_solid(material, (centre_low, outer_low[j], outer_low[i]))
            support_extent_points.extend((outer_low, outer_high, centre_low.reshape(1, 3),
                                          centre_high.reshape(1, 3)))
            return

        inner_low = transform_points(np.asarray(inner_low), geometry)
        inner_high = transform_points(np.asarray(inner_high), geometry)
        for i in range(count):
            j = (i + 1) % count
            add_solid(material, (outer_low[i], outer_low[j], outer_high[j], outer_high[i]))
            add_solid(material, (inner_low[j], inner_low[i], inner_high[i], inner_high[j]))
            add_solid(material, (outer_high[i], outer_high[j], inner_high[j], inner_high[i]))
            add_solid(material, (inner_low[i], inner_low[j], outer_low[j], outer_low[i]))
        support_extent_points.extend((outer_low, outer_high, inner_low, inner_high))

    def add_press_column(x_offset: float, y_offset: float) -> None:
        """Create one vertical tie column along the local tabletop normal."""
        count = 32
        radius = 0.5 * support_dims.press_column_diameter_mm
        height = support_dims.press_column_height_mm
        angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
        centre = seat + x_offset * support_u + y_offset * support_v + plate_lower_bottom_relative_seat_z * support_n
        low, high = [], []
        for angle in angles:
            radial = radius * (math.cos(float(angle)) * support_u
                               + math.sin(float(angle)) * support_v)
            low.append(centre + radial)
            high.append(centre + radial + height * support_n)
        low = transform_points(np.asarray(low), geometry)
        high = transform_points(np.asarray(high), geometry)
        centre_low = transform_points(centre.reshape(1, 3), geometry)[0]
        centre_high = transform_points((centre + height * support_n).reshape(1, 3), geometry)[0]
        for i in range(count):
            j = (i + 1) % count
            add_solid("press_column", (low[i], low[j], high[j], high[i]))
            add_solid("press_column", (centre_low, low[j], low[i]))
            add_solid("press_column", (centre_high, high[i], high[j]))
        support_extent_points.extend((low, high))

    # plate_lower (red) and plate_upper (green) are independent polygonal
    # prisms. The lower-face measurement of plate_lower is the vertical datum;
    # all interfaces are exact, with no gaps or artificial overlap.
    washer_stack = float(
        support_dims.washer_lower_thickness_mm + support_dims.washer_upper_thickness_mm
    )
    plate_upper_top_z = -washer_stack
    plate_upper_bottom_z = plate_upper_top_z - support_dims.upper_plate_thickness_mm
    plate_lower_top_z = plate_upper_bottom_z
    plate_lower_bottom_z = plate_lower_top_z - support_dims.plate_thickness_mm
    add_polygon_platform(
        "support_base_plate", plate_lower_outline_sample_mm(geometry),
        plate_lower_bottom_z, plate_lower_top_z,
    )
    add_polygon_platform(
        "support_upper_plate", plate_upper_outline_sample_mm(geometry),
        plate_upper_bottom_z, plate_upper_top_z,
    )
    plate_lower_bottom_relative_seat_z = plate_lower_bottom_z
    plate_upper_top_relative_seat_z = plate_upper_top_z

    # Four pneumatic-press tie columns. Their centres follow the 72 mm square
    # pitch from the top view. The complete visible span is reconstructed from
    # the A-A vertical dimension chain (20 + 65 + 194 + 208 + 4 = 491 mm);
    # 194 mm is only one segment, not the full column length. The individual
    # rod diameter is not dimensioned and remains an editable estimate.
    # The JSON switch affects rendering only.
    if geometry.show_press_columns:
        pitch_half = 0.5 * support_dims.press_column_pitch_mm
        for x_offset in (-pitch_half, pitch_half):
            for y_offset in (-pitch_half, pitch_half):
                add_press_column(x_offset, y_offset)

    # washer_lower and washer_upper are concentric with the plate_upper centre
    # (the omega axis at zero pose). washer_upper's top face is the sample-seat
    # plane; the specimen underside is omitted to prevent z-fighting.
    lower_bottom = plate_upper_top_relative_seat_z
    lower_top = plate_upper_top_relative_seat_z + float(support_dims.washer_lower_thickness_mm)
    upper_top = lower_top + float(support_dims.washer_upper_thickness_mm)
    add_washer(
        "sample_carrier_washer_lower",
        support_dims.washer_lower_outer_diameter_mm,
        support_dims.washer_bore_diameter_mm,
        lower_bottom, lower_top,
    )
    add_washer(
        "sample_carrier_washer_upper",
        support_dims.washer_upper_outer_diameter_mm,
        0.0,  # solid upper seating disk: deliberately no central hole
        lower_top, upper_top,
    )
    washer_edge_local = np.asarray([
        seat + 0.5 * support_dims.washer_upper_outer_diameter_mm
        * (math.cos(float(a)) * support_u + math.sin(float(a)) * support_v)
        + upper_top * support_n
        for a in np.linspace(0.0, 2.0 * math.pi, 97)
    ], dtype=float)
    add_line("sample_carrier_edge", transform_points(washer_edge_local, geometry))

    add_box("sample", specimen, skip_faces=(0,))

    # The interactive D panel is rendered by VTK (not by plotting.py).  Build
    # its diffraction primitives here from the single authoritative domain
    # calculation and carry the exact same LAB polygons into both the main
    # installation view and the specimen-detail viewport.
    if bool(getattr(geometry, "diffraction_enabled", False)):
        try:
            from roc_mcs.diffraction_geometry.instrument_diffraction import (
                reflection_plane_sections,
            )

            sections = reflection_plane_sections(geometry)
            polygons_lab = tuple(
                _polygon(polygon) for polygon in sections.polygons_lab_mm
            )
            if polygons_lab:
                diffraction_active = True
                middle = len(polygons_lab) // 2
                specimen_rotation = np.asarray(st.sample_rotation, dtype=float)
                specimen_center = np.asarray(st.sample_center, dtype=float)
                specimen_local = (specimen - specimen_center) @ specimen_rotation
                planes_local = tuple(
                    _polygon((polygon - specimen_center) @ specimen_rotation)
                    for polygon in polygons_lab
                )

                # Main installation view: translucent lattice faces plus crisp
                # outlines.  The sample itself is faded by the VTK actor factory
                # only while a valid diffraction overlay is present.
                for index, polygon in enumerate(polygons_lab):
                    add_translucent("diffraction_plane", polygon)
                    closed = np.vstack((polygon, polygon[:1]))
                    add_line(
                        "diffraction_plane_primary" if index == middle else "diffraction_plane",
                        closed,
                    )
                # Explicit sample silhouette makes the plate readable after
                # its opaque fill is reduced for internal-plane visibility.
                edge_ids = set()
                for face in BOX_FACES:
                    for index in range(len(face)):
                        a = int(face[index])
                        b = int(face[(index + 1) % len(face)])
                        edge_ids.add(tuple(sorted((a, b))))
                for a, b in sorted(edge_ids):
                    add_line("sample_outline", (specimen[a], specimen[b]))

                # A non-interactive VTK viewport displays the same geometry in
                # the specimen's local XYZ frame, large enough to inspect while
                # retaining the full instrument context in the main renderer.
                for face in BOX_FACES:
                    detail_solids["sample"].append(
                        _polygon(specimen_local[list(face)])
                    )
                for polygon in planes_local:
                    detail_translucent["diffraction_plane"].append(polygon)
                for a, b in sorted(edge_ids):
                    detail_lines["sample_outline"].append(
                        _line((specimen_local[a], specimen_local[b]))
                    )
                for index, polygon in enumerate(planes_local):
                    closed = np.vstack((polygon, polygon[:1]))
                    detail_lines[
                        "diffraction_plane_primary" if index == middle else "diffraction_plane"
                    ].append(_line(closed))

                half = 0.5 * np.asarray(
                    (geometry.specimen_x_mm, geometry.specimen_y_mm, geometry.specimen_z_mm),
                    dtype=float,
                )
                margin = max(0.06 * float(np.max(half)), 0.5)
                detail_bounds = (
                    float(-half[0] - margin), float(half[0] + margin),
                    float(-half[1] - margin), float(half[1] + margin),
                    float(-half[2] - margin), float(half[2] + margin),
                )
                detail_caption = (
                    f"ОБРАЗЕЦ · ({geometry.diffraction_h} {geometry.diffraction_k} "
                    f"{geometry.diffraction_l}) · d={sections.d_spacing_A:.4g} Å\n"
                    f"{sections.displayed_plane_count} сечений · шаг "
                    f"{sections.display_spacing_A * 1.0e-7:.4g} мм\n"
                    "X — толщина · Y — ширина · Z — высота"
                )
                diffraction_summary = (
                    f"\nОтражающие плоскости ({geometry.diffraction_h} "
                    f"{geometry.diffraction_k} {geometry.diffraction_l}): "
                    f"{sections.displayed_plane_count}; d={sections.d_spacing_A:.6g} Å"
                )
            else:
                diffraction_warning = "\nДифракция включена, но сечения не пересекают конечный образец."
        except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError) as exc:
            # Keep the instrument renderable if a user is editing an invalid
            # crystallographic combination. Never silently claim planes exist.
            diffraction_warning = f"\nПлоскости не построены: {type(exc).__name__}: {exc}"

    # Renderer-only reconstruction of the coaxial mechanics shown in the
    # annotated installation photo.  The dataclass explicitly calls these
    # dimensions a schematic envelope: no new physical dimensions or motion
    # coordinates are introduced here.  The upper graduated collar follows
    # omega_deg; the lower detector drum is built separately from the exact
    # detector_assembly_geometry() dimensions below.
    omega_center = q["omega_axis_point"]
    stage_radius = float(geometry.omega_stage_radius_mm)
    stage_low, stage_high = omega_stage_bounds(geometry)
    model_stage_bottom, stage_top = float(stage_low[2]), float(stage_high[2])
    model_stage_height = stage_top - model_stage_bottom
    # The model's omega_stage_height_mm is explicitly an unknown schematic
    # envelope. Reconstruct the visible housing at the photo's approximate
    # height/diameter ratio, keeping its top datum fixed at LAB Z=0: the upper
    # surface of the graduated omega cylinder and the reference plane for +X.
    # The lower detector drum and its support are shifted in the render layer
    # only, so the two separate angular stages remain visually separated.
    stage_height = max(
        model_stage_height,
        _OMEGA_STAGE_VISUAL_HEIGHT_TO_DIAMETER * (2.0 * stage_radius),
    )
    stage_bottom = stage_top - stage_height
    detector_display_shift_z = stage_bottom - model_stage_bottom
    rotor_height = 0.22 * stage_height
    rotor_bottom = stage_top - rotor_height
    body_radius = stage_radius - max(1.0, 0.012 * stage_radius)
    rotor_radius = stage_radius - 0.45
    angles_for_body = 180

    for face in _cylinder_side_polygons(
        omega_center[:2], body_radius, stage_bottom, rotor_bottom - 0.35,
        segments=angles_for_body,
    ):
        add_solid("omega_housing", face)
    for face in _cylinder_side_polygons(
        omega_center[:2], rotor_radius, rotor_bottom, stage_top - 0.55,
        segments=angles_for_body,
    ):
        add_solid("omega_rotor", face)

    # Lower and upper housing lips are shallow shoulders, not separate
    # bearings or additional kinematic bodies.
    for face in _cylinder_side_polygons(
        omega_center[:2], stage_radius - 0.25, stage_bottom + 0.8,
        stage_bottom + 2.0, segments=angles_for_body,
    ):
        add_solid("omega_flange", face)
    for face in _cylinder_side_polygons(
        omega_center[:2], stage_radius - 0.15, rotor_bottom - 1.0,
        rotor_bottom + 0.2, segments=angles_for_body,
    ):
        add_solid("omega_flange", face)
    for face in _cylinder_side_polygons(
        omega_center[:2], stage_radius - 0.10, stage_top - 2.0,
        stage_top - 0.55, segments=angles_for_body,
    ):
        add_solid("omega_flange", face)

    # The top annulus is just below the plate_upper attachment plane. This prevents
    # coincident faces while making the upper rotating stage read as a real
    # machined disk rather than two faint wireframe circles.
    for face in _annular_face_polygons(
        omega_center[:2], 0.38 * stage_radius, stage_radius - 0.30,
        stage_top - 0.58, segments=angles_for_body,
    ):
        add_solid("omega_flange", face)
    for face in _disk_face_polygons(
        omega_center[:2], 0.38 * stage_radius, stage_top - 0.58,
        segments=angles_for_body,
    ):
        add_solid("omega_flange", face)

    # Two circumferential omega graduation tracks are carried by the upper
    # rotating collar.  Marks and numbers rotate about the established LAB Z
    # axis by the existing omega_deg value; no transform is fed back to physics.
    omega_rows = (
        stage_top - 0.22 * rotor_height,
        stage_top - 0.70 * rotor_height,
    )
    omega_rotation = float(geometry.omega_deg)
    for row_z in omega_rows:
        for face in _cylinder_side_polygons(
            omega_center[:2], stage_radius - 0.08, row_z - 0.22,
            row_z + 0.22, segments=angles_for_body,
        ):
            add_solid("omega_scale_band", face)
        minor_ticks, major_ticks = _cylindrical_scale_ticks(
            omega_center[:2], stage_radius - 0.03, row_z, omega_rotation,
            step_deg=5, radial_offset_mm=0.12, length_scale=1.30,
        )
        lines["omega_scale_minor"].extend(minor_ticks)
        lines["omega_scale_major"].extend(major_ticks)
        for point, text in _cylindrical_scale_labels(
            omega_center[:2], stage_radius - 0.03, row_z, omega_rotation,
            step_deg=30, radial_offset_mm=2.2,
        ):
            labels.append((point, text, "scale_text"))

    # A small fixed index tongue on the housing gives the moving omega scales
    # a stationary reference.  It is deliberately subtle and remains fixed in
    # LAB coordinates while the upper collar's markings move.
    omega_index_angle = 0.0
    omega_index_radial = np.asarray((math.cos(omega_index_angle), math.sin(omega_index_angle)))
    omega_index_tangent = np.asarray((-omega_index_radial[1], omega_index_radial[0]))
    omega_index_z = omega_rows[1]
    omega_index_base = omega_center[:2] + (stage_radius - 2.2) * omega_index_radial
    omega_index_tip = omega_center[:2] + (stage_radius - 0.02) * omega_index_radial
    omega_pointer = np.asarray((
        (omega_index_base + 2.3 * omega_index_tangent)[0],
        (omega_index_base + 2.3 * omega_index_tangent)[1], omega_index_z - 1.7,
    ), dtype=float)
    omega_pointer_2 = np.asarray((
        (omega_index_base - 2.3 * omega_index_tangent)[0],
        (omega_index_base - 2.3 * omega_index_tangent)[1], omega_index_z - 1.7,
    ), dtype=float)
    omega_pointer_tip = np.asarray((omega_index_tip[0], omega_index_tip[1], omega_index_z), dtype=float)
    add_solid("omega_reference", (omega_pointer, omega_pointer_2, omega_pointer_tip))

    # A few restrained fasteners on the exposed upper annulus make the cap
    # visually legible without inventing a motor, shaft or support linkage.
    for screw_deg in (45.0, 135.0, 225.0, 315.0):
        angle = math.radians(screw_deg + omega_rotation)
        screw = np.asarray((
            omega_center[0] + 0.80 * stage_radius * math.cos(angle),
            omega_center[1] + 0.80 * stage_radius * math.sin(angle),
            stage_top - 0.48,
        ), dtype=float)
        markers.append((screw, "machine_fastener", 1.05))

    # Hairline seams on the stationary shell separate the machined shoulders
    # from the cylindrical wall.  They do not represent extra moving parts.
    seam_angles = np.linspace(0.0, 2.0 * math.pi, angles_for_body + 1)
    body_bottom = rotor_bottom - 0.35
    for seam_z in (
        stage_bottom + 2.0,
        stage_bottom + 0.36 * (body_bottom - stage_bottom),
        stage_bottom + 0.72 * (body_bottom - stage_bottom),
        rotor_bottom - 0.35,
    ):
        seam_radius = body_radius + 0.22  # offset from the wall avoids z-fighting
        seam = np.column_stack((
            omega_center[0] + seam_radius * np.cos(seam_angles),
            omega_center[1] + seam_radius * np.sin(seam_angles),
            np.full(len(seam_angles), seam_z),
        ))
        add_line("housing_seam", seam)

    # Actual sample-centre locus and axis references; the dashed locus is a
    # kinematic trace, not a physical bar or suspension.
    psi_locus = _psi_sample_locus(geometry)
    add_line("psi", psi_locus)
    psi_reference = state(replace(geometry, psi_deg=0.0)).sample_center
    markers.append((psi_reference, "psi", 2.1))
    endpoints = arm_endpoints(geometry)
    add_line("arm", endpoints)
    for point in endpoints:
        markers.append((point, "arm", 2.8))
    if geometry.specimen_position_radius_mm > 1.0e-9:
        markers.append((st.sample_seat, "muted", 2.2))

    omega_extent = max(
        0.36 * stage_height,
        0.62 * geometry.ring_radius_mm,
        28.0,
    )
    psi_extent = max(0.62 * geometry.ring_radius_mm, 28.0)
    omega_axis = np.asarray((
        st.omega_axis_point + (0.0, 0.0, -omega_extent),
        st.omega_axis_point + (0.0, 0.0, omega_extent),
    ))
    psi_axis = np.asarray((
        st.psi_axis_point - psi_extent * st.psi_axis_direction,
        st.psi_axis_point + psi_extent * st.psi_axis_direction,
    ))
    add_line("omega", omega_axis)
    add_line("psi", psi_axis)
    # The canonical LAB +X direction is parallel to the incident beam and
    # lies in the upper plane of the graduated omega cylinder (Z=0). A tiny
    # rendering-only lift prevents z-fighting with the cylinder's top face.
    lab_x_span = max(1.55 * float(geometry.omega_stage_radius_mm), 220.0)
    lab_x_datum = np.asarray(((-lab_x_span, 0.0, 0.12), (lab_x_span, 0.0, 0.12)))
    add_line("lab_x_datum", lab_x_datum)
    labels.extend((
        (omega_axis[1], "ω · LAB Z", "omega"),
        (psi_axis[1], f"ψ · LAB {math.degrees(math.atan2(st.psi_axis_direction[1], st.psi_axis_direction[0])):+.1f}°", "psi"),
        (lab_x_datum[1], "LAB +X · Z=0", "muted"),
    ))

    # Horizontal prismatic carrier motion.  This is a kinematic reference
    # axis, not a guessed physical rail: the mechanical guide construction and
    # its stroke are not specified in the supplied installation geometry.
    # Its direction is defined in the domain model and is horizontal and
    # perpendicular to the current psi axis for every psi/omega pose.
    slide_direction = st.transverse_stage_axis_direction
    slide_half_span = max(0.34 * float(geometry.ring_radius_mm), 20.0)
    slide_axis = np.asarray((
        st.sample_seat - slide_half_span * slide_direction,
        st.sample_seat + slide_half_span * slide_direction,
    ), dtype=float)
    # Use separated short segments instead of a solid line so the annotation
    # remains visibly distinct from a physical machine member.
    dash_count = 9
    dash_fraction = 0.58
    for dash_index in range(dash_count):
        start_fraction = (dash_index + 0.5 * (1.0 - dash_fraction)) / dash_count
        end_fraction = start_fraction + dash_fraction / dash_count
        dash_start = slide_axis[0] + start_fraction * (slide_axis[1] - slide_axis[0])
        dash_end = slide_axis[0] + end_fraction * (slide_axis[1] - slide_axis[0])
        add_line("transverse_slide_axis", (dash_start, dash_end))

    slide_zero_seat = (
        st.sample_seat
        - float(geometry.carrier_transverse_offset_mm) * slide_direction
    )
    if abs(float(geometry.carrier_transverse_offset_mm)) > 1.0e-9:
        add_line("transverse_slide_offset", (slide_zero_seat, st.sample_seat))
        markers.append((slide_zero_seat, "slide", 1.5))
        offset_midpoint = 0.5 * (slide_zero_seat + st.sample_seat)
        labels.append((
            offset_midpoint,
            f"s⊥ = {geometry.carrier_transverse_offset_mm:+.2f} мм",
            "slide",
        ))
    labels.append((slide_axis[1], "s⊥ · горизонтальный ход", "slide"))

    # Monochromator, finite Kα envelopes and wavelength-resolved rays are the
    # exact outputs of the existing Bragg/beam-envelope calculation modules.
    beam_point = incident_beam_point(geometry)
    monochromator_trace, beam_envelope = _optical_render_context(geometry)
    optical_points = np.empty((0, 3), dtype=float)
    beam_points = np.empty((0, 3), dtype=float)
    if monochromator_trace is None:
        beam_span = max(1.7 * geometry.ring_to_sample_mm, 180.0)
        beam_start = np.asarray((-beam_span, 0.0, beam_point[2]), dtype=float)
        add_line("beam", (beam_start, beam_point))
        beam_points = np.vstack((beam_start, beam_point))
        labels.append((beam_point, "kᵢ · +X", "beam"))
    else:
        trace = monochromator_trace
        add_box("monochromator", trace.crystal_vertices)

        # Reuse the same optical/source and mechanical assembly domain modules
        # as the standalone monochromator workbench. Rendering uses the main
        # InstrumentGeometry as the sole input; the standalone JSON is not read.
        from roc_mcs.monochromator_optics.instrument_adapter import (
            optics_config_from_instrument, optics_frame_from_instrument,
        )

        optics_config = optics_config_from_instrument(geometry)
        optics_frame = optics_frame_from_instrument(geometry)
        # The main scene draws a deterministic, low-cost representative sample
        # of the same finite-source/Darwin/aperture model. Full configured Sobol
        # resolution remains available to the standalone optics workbench and
        # is not silently replaced in the persisted InstrumentGeometry.
        optics_render_config = optics_config
        if optics_config.finite_beam_enabled:
            optics_render_config = replace(
                optics_config,
                phase_space_power=min(
                    optics_config.phase_space_power, _MONO_SCENE_MAX_PHASE_SPACE_POWER,
                ),
                phase_space_replicates=min(
                    optics_config.phase_space_replicates, _MONO_SCENE_MAX_REPLICATES,
                ),
            )
        optics_result = _cached_monochromator_optics(optics_render_config)
        local_trace = optics_result.bragg_trace
        parity_pairs = (
            ("источник", local_trace.source_point, trace.source_point),
            ("отражение Kα₁", local_trace.reflection_point_kalpha1, trace.reflection_point_kalpha1),
            ("отражение Kα₂", local_trace.reflection_point_kalpha2, trace.reflection_point_kalpha2),
            ("выход Kα₁", local_trace.exit_endpoint_kalpha1, trace.exit_endpoint_kalpha1),
            ("выход Kα₂", local_trace.exit_endpoint_kalpha2, trace.exit_endpoint_kalpha2),
            ("кристалл", local_trace.crystal_vertices, trace.crystal_vertices),
        )
        for datum_name, local_value, main_value in parity_pairs:
            local_lab = optics_frame.to_lab(local_value)
            if not np.allclose(local_lab, main_value, rtol=0.0, atol=2.0e-6):
                raise RuntimeError(
                    f"Главная и отдельная модели монохроматора разошлись: {datum_name}. "
                    "Сцена остановлена вместо отображения двух противоречивых геометрий."
                )
        for datum_name, local_value, main_value in (
            ("направление Kα₁", local_trace.exit_direction_kalpha1, trace.exit_direction_kalpha1),
            ("направление Kα₂", local_trace.exit_direction_kalpha2, trace.exit_direction_kalpha2),
        ):
            if not np.allclose(local_value, main_value, rtol=0.0, atol=2.0e-10):
                raise RuntimeError(
                    f"Главная и отдельная модели монохроматора разошлись: {datum_name}. "
                    "Сцена остановлена вместо отображения двух противоречивых геометрий."
                )

        # Physical rectangular anode face and axes are transformed from the
        # local source model into the same LAB frame as the instrument.
        source_corners = optics_frame.to_lab(optics_result.source_patch_corners_world_mm)
        source_center = optics_frame.to_lab(optics_result.source_frame.center_mm)
        add_translucent("mono_source", source_corners)
        add_line("mono_source", np.vstack((source_corners, source_corners[0])))
        for axis_vector, half_span in (
            (optics_result.source_frame.e_long, 0.5 * INSTALLED_SOURCE_FOCUS_LONG_MM),
            (optics_result.source_frame.e_short, 0.5 * INSTALLED_SOURCE_FOCUS_SHORT_MM),
        ):
            axis_start = optics_frame.to_lab(optics_result.source_frame.center_mm - half_span * axis_vector)
            axis_end = optics_frame.to_lab(optics_result.source_frame.center_mm + half_span * axis_vector)
            add_line("mono_source", (axis_start, axis_end))
        markers.append((source_center, "mono_source", 2.2))
        labels.extend((
            (source_center, f"Mo · анодное пятно {INSTALLED_SOURCE_FOCUS_SHORT_MM:.1f}×{INSTALLED_SOURCE_FOCUS_LONG_MM:.0f} мм", "mono_source"),
            (trace.reflection_point_kalpha1, "Kα₁", "beam"),
            (trace.reflection_point_kalpha2, "Kα₂", "kalpha2"),
        ))

        # Assemble the exact same parametric housing, port adapter and Ø24/Ø18
        # collimator tube as launch_monochromator_optics. The independent toggle
        # controls only these meshes; the Si crystal and optics remain visible.
        if geometry.monochromator_assembly_visible:
            assembly = _cached_monochromator_assembly(
                optics_config, optics_result.bragg_trace.crystal_vertices,
            )
            for component in assembly.components:
                lab_vertices = optics_frame.to_lab(component.world_vertices)
                triangles = np.asarray(component.mesh.triangles, dtype=np.int64)
                mesh_polygons = lab_vertices[triangles]
                if component.name.startswith(("Коллиматор", "Переходный адаптер")):
                    bucket = "mono_collimator"
                elif component.name.startswith(("Корпус", "Сегментная")):
                    bucket = "mono_housing"
                else:
                    bucket = "mono_mount"
                translucent[bucket].extend(_polygon(face) for face in mesh_polygons)

        # Draw central Kα paths through the actual transition slit and the
        # finite circular bore. A rejected central ray terminates at the slit
        # or first bore contact; it is not shown continuing through an obstacle.
        for ray in optics_result.rays:
            branch = "beam" if ray.name == "Kα₁" else "kalpha2"
            source_lab = optics_frame.to_lab(ray.source_point)
            crystal_lab = optics_frame.to_lab(ray.crystal_point)
            slit_lab = optics_frame.to_lab(ray.slit_point)
            add_line(branch, (source_lab, crystal_lab))
            if not ray.passes_slit:
                add_line(branch, (crystal_lab, slit_lab))
                markers.append((slit_lab, "mono_rejected", 1.8))
                continue
            bore_end_local, in_bore = _collimator_ray_terminal_point(
                ray.crystal_point, ray.direction, optics_config,
            )
            bore_end_lab = optics_frame.to_lab(bore_end_local)
            add_line(branch, (crystal_lab, bore_end_lab))
            if not (ray.passes_collimator and in_bore):
                markers.append((bore_end_lab, "mono_rejected", 1.8))
                continue
            outlet_lab = optics_frame.to_lab(ray.reference_point)
            if np.linalg.norm(outlet_lab - bore_end_lab) > 1e-9:
                add_line(branch, (bore_end_lab, outlet_lab))

        # The finite-source engine has already sampled the anode phase space,
        # intersected the finite crystal, applied Darwin weights and mapped
        # outgoing directions with asymmetric surface-parallel momentum
        # matching. Render a small deterministic subset of those same rays.
        finite_result = optics_result.finite_beam
        if finite_result is not None:
            outlet_x = float(
                optics_config.collimator_start_x_mm + optics_config.collimator_length_mm
            )
            reference_x = float(optics_config.crystal_to_reference_mm)
            for bundle in finite_result.bundles:
                branch = "beam" if bundle.name == "Kα₁" else "kalpha2"
                valid = bundle.hit_crystal & (bundle.reflectivity > 0.0)
                accepted = np.flatnonzero(valid & bundle.passes_system)
                slit_rejected = np.flatnonzero(valid & ~bundle.passes_slit)
                bore_rejected = np.flatnonzero(
                    valid & bundle.passes_slit & ~bundle.passes_collimator
                )
                selection: list[int] = []
                for candidates, limit in (
                    (accepted, _MONO_SCENE_RAYS_PER_BRANCH),
                    (slit_rejected, 2),
                    (bore_rejected, 2),
                ):
                    if len(candidates):
                        positions = np.linspace(
                            0, len(candidates) - 1, min(limit, len(candidates)),
                        ).round().astype(int)
                        selection.extend(int(candidates[index]) for index in positions)
                for ray_index in selection:
                    source_local = bundle.source_points[ray_index]
                    crystal_local = bundle.crystal_points[ray_index]
                    direction = bundle.exit_directions[ray_index]
                    slit_local = bundle.slit_points[ray_index]
                    source_lab = optics_frame.to_lab(source_local)
                    crystal_lab = optics_frame.to_lab(crystal_local)
                    add_line(branch, (source_lab, crystal_lab))
                    if not bundle.passes_slit[ray_index]:
                        if np.isfinite(slit_local).all():
                            add_line(branch, (crystal_lab, optics_frame.to_lab(slit_local)))
                        continue
                    terminal_local, in_bore = _collimator_ray_terminal_point(
                        crystal_local, direction, optics_config,
                    )
                    terminal_lab = optics_frame.to_lab(terminal_local)
                    add_line(branch, (crystal_lab, terminal_lab))
                    if not (bundle.passes_collimator[ray_index] and in_bore):
                        markers.append((terminal_lab, "mono_rejected", 0.9))
                        continue
                    if direction[0] <= 1.0e-14:
                        continue
                    outlet_local = crystal_local + (
                        (outlet_x - crystal_local[0]) / direction[0]
                    ) * direction
                    reference_local = crystal_local + (
                        (reference_x - crystal_local[0]) / direction[0]
                    ) * direction
                    if np.linalg.norm(outlet_local - terminal_local) > 1.0e-9:
                        add_line(branch, (
                            terminal_lab, optics_frame.to_lab(outlet_local),
                        ))
                    if reference_x > outlet_x:
                        add_line(branch, (
                            optics_frame.to_lab(outlet_local),
                            optics_frame.to_lab(reference_local),
                        ))

        # Source is shown independently of the Kα branch visibility switches.
        markers.extend((
            (trace.reflection_point_kalpha1, "beam", 2.2),
            (trace.reflection_point_kalpha2, "kalpha2", 2.2),
        ))
        collimator_exit_local = np.array((
            optics_config.collimator_start_x_mm + optics_config.collimator_length_mm,
            0.0, 0.0,
        ), dtype=float)
        collimator_exit_lab = optics_frame.to_lab(collimator_exit_local)
        omega_axis_lab = np.asarray(incident_beam_point(geometry), dtype=float)
        markers.append((collimator_exit_lab, "mono_collimator", 1.8))
        labels.append((
            collimator_exit_lab,
            f"Выход коллиматора → ось ω: {geometry.collimator_exit_to_omega_axis_mm:.1f} мм",
            "mono_collimator",
        ))
        optical_parts = [
            _monochromator_extent_points(trace),
            _beam_envelope_extent_points(beam_envelope),
            source_corners,
            np.vstack((collimator_exit_lab, omega_axis_lab)),
        ]
        optical_points = np.vstack([part for part in optical_parts if len(part)])

    # The complete incident beam terminates on the virtual specimen reference
    # plane (LAB X=0), not on the much smaller patch where it intersects the
    # finite specimen.  The opaque specimen hides the part of this full-volume
    # envelope that lies inside the crystal. Its real entry-face decal is kept
    # separately. Only the diffracted signal from the real illuminated volume
    # is allowed to continue towards the detector.
    if beam_envelope is not None:
        for branch, material in zip(beam_envelope.branches, ("beam", "kalpha2")):
            incident_facets, interaction_facets, transmitted_facets = (
                _branch_beam_segment_facets(branch)
            )
            for facet in incident_facets:
                add_translucent(material, facet)
            # These are intentionally empty: no un-diffracted primary beam is
            # rendered inside the specimen or downstream of the virtual cap.
            # The diffracted beam is assembled below from the physical sample
            # intersection and has its own source polygon and detector path.
            _ = interaction_facets, transmitted_facets

            virtual_sample_plane = np.asarray(
                getattr(branch, "sample_plane_polygon", ()), dtype=np.float64
            )
            if virtual_sample_plane.ndim == 2 and virtual_sample_plane.shape[1:] == (3,) and len(virtual_sample_plane) >= 3:
                add_line(material, np.vstack((virtual_sample_plane, virtual_sample_plane[0])))

            # Show only the real *incident* footprint on the actual specimen
            # entry faces. The small offset is a render-only z-fighting bias.
            for _face_id, polygon, normal in branch.specimen_face_patches:
                patch = np.asarray(polygon, dtype=np.float64) + 1.0e-4 * np.asarray(normal)[None, :]
                if len(patch) >= 3:
                    add_line(material, np.vstack((patch, patch[0])))
            if not branch.specimen_face_patches and len(branch.exit_corners) >= 3:
                add_line(material, np.vstack((branch.exit_corners, branch.exit_corners[0])))

    # A diffracted bundle is displayed only for a current pose satisfying the
    # elastic Ewald condition; the calculation panel separately reports the
    # recommended target pose and detector angle.
    # Use the exact opaque surfaces assembled for this scene.  The shared
    # ray-clipping routine also serves the Matplotlib views, which build the
    # same parts from the domain geometry rather than VTK actors.
    occluder_polygons = tuple(
        polygon for material in OCCLUDER_MATERIAL_NAMES
        for polygon in solids.get(material, ())
    )
    diffracted_beam = _current_diffracted_beam(
        geometry, monochromator_trace, beam_envelope,
        occluder_polygons=occluder_polygons,
    )
    if diffracted_beam is not None and diffracted_beam.shadowed_ray_fraction > 0.0:
        diffraction_warning += (
            f"\nЗатенение элементами установки: "
            f"{100.0 * diffracted_beam.shadowed_ray_fraction:.1f}% площади огибающей. "
            "Зелёный — доступный пучок; оранжево-красный — перекрытая часть и её "
            "гипотетический след без препятствия."
        )
    if diffracted_beam is not None:
        for face in diffracted_beam.illuminated_faces_lab_mm:
            add_translucent("diffracted_illuminated", face)
        for face in diffracted_beam.outgoing_beam_side_faces_lab_mm:
            add_translucent("diffracted_beam", face)
        for face in diffracted_beam.outgoing_shadow_beam_side_faces_lab_mm:
            add_translucent("diffracted_shadow_beam", face)
        for face in diffracted_beam.outgoing_shadow_contact_faces_lab_mm:
            add_translucent("diffracted_shadow_contact", face)
        for polygon in diffracted_beam.detector_visible_polygons_lab_mm:
            add_translucent("diffracted_detector", polygon)
        for polygon in diffracted_beam.detector_shadow_polygons_lab_mm:
            add_translucent("diffracted_detector_shadow", polygon)
        if len(diffracted_beam.outgoing_source_polygon_lab_mm) >= 3:
            source_outline = diffracted_beam.outgoing_source_polygon_lab_mm
            add_line("diffracted_beam", np.vstack((source_outline, source_outline[0])))

    # Detector assembly is a separate kinematic object around LAB Z. Every
    # supporting block and sensor surface uses detector_assembly_geometry().
    detector = _detector_geometry(geometry)
    detector_points = np.empty((0, 3), dtype=float)
    if detector is not None:
        # Renderer-only copy: the lower graduated drum sits beneath the
        # reconstructed tall housing. Translate the drum, shoe and horizontal
        # arm down together; extend the vertical riser to the unchanged TPX3
        # enclosure. The numerical DetectorAssembly returned by the domain
        # module is never mutated.
        shift = float(detector_display_shift_z)
        if abs(shift) > 1.0e-12:
            def shifted_z(points):
                result = np.asarray(points, dtype=float).copy()
                result[..., 2] += shift
                return result

            scale_points = np.asarray([
                (detector.axis_point[0] + detector.scale_radius_mm * math.cos(a),
                 detector.axis_point[1] + detector.scale_radius_mm * math.sin(a), z)
                for z in (detector.scale_bottom_z_mm + shift,
                          detector.scale_top_z_mm + shift)
                for a in np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
            ], dtype=float)
            visual_vertical_arm = np.asarray(detector.vertical_arm_vertices, dtype=float).copy()
            # Extend the display-only riser down to the lowered detector drum,
            # then render it as a slimmer machined upright.  Its axis, bottom
            # elbow and top attachment remain the ones calculated by the
            # detector assembly; only the visible cross-section is reduced.
            # Canonical BOX topology from detector_assembly._box_vertices:
            # lower Z face = (0, 1, 4, 5), upper Z face = (2, 3, 6, 7).
            # The earlier [:4] slice selected one side face, not the bottom;
            # moving it sheared the upright. Shift the complete lower face.
            lower_face_indices = (0, 1, 4, 5)
            upper_face_indices = (2, 3, 6, 7)
            visual_vertical_arm[list(lower_face_indices), 2] += shift
            radial = np.asarray(detector.radial, dtype=float)
            tangent = np.asarray(detector.tangent, dtype=float)
            # The upright is slightly tapered: broader at the elbow, narrower
            # at the upper detector attachment. Scale each end face around its
            # own centre to preserve straight, untwisted longitudinal edges.
            for face_indices, radial_scale, tangent_scale in (
                (lower_face_indices, 0.86, 0.88),
                (upper_face_indices, 0.68, 0.72),
            ):
                face_center = np.mean(visual_vertical_arm[list(face_indices)], axis=0)
                for vertex_index in face_indices:
                    delta = visual_vertical_arm[vertex_index] - face_center
                    radial_offset = float(np.dot(delta, radial))
                    tangent_offset = float(np.dot(delta, tangent))
                    visual_vertical_arm[vertex_index] = (
                        face_center + radial_scale * radial_offset * radial
                        + tangent_scale * tangent_offset * tangent
                        + delta[2] * np.asarray((0.0, 0.0, 1.0))
                    )
            visual_extent = np.vstack((
                detector.body_vertices, detector.front_panel_corners,
                detector.service_panel_corners, detector.window_frame_corners,
                detector.active_area_corners, detector.sensor_volume_vertices,
                detector.mount_plate_vertices, *detector.connector_vertices,
                shifted_z(detector.horizontal_arm_vertices), visual_vertical_arm,
                shifted_z(detector.elbow_vertices), shifted_z(detector.scale_mount_vertices),
                scale_points, shifted_z(detector.arm_start),
                shifted_z(detector.arm_elbow), detector.riser_top, detector.active_center,
            ))
            detector = replace(
                detector,
                scale_bottom_z_mm=float(detector.scale_bottom_z_mm + shift),
                scale_top_z_mm=float(detector.scale_top_z_mm + shift),
                scale_center=shifted_z(detector.scale_center),
                scale_mount_center=shifted_z(detector.scale_mount_center),
                scale_mount_vertices=shifted_z(detector.scale_mount_vertices),
                arm_start=shifted_z(detector.arm_start),
                arm_elbow=shifted_z(detector.arm_elbow),
                horizontal_arm_vertices=shifted_z(detector.horizontal_arm_vertices),
                vertical_arm_vertices=visual_vertical_arm,
                elbow_vertices=shifted_z(detector.elbow_vertices),
                extent_points=visual_extent,
            )
        c = detector.axis_point
        r = float(detector.scale_radius_mm)
        z0, z1 = float(detector.scale_bottom_z_mm), float(detector.scale_top_z_mm)
        scale_mid_z = 0.5 * (z0 + z1)
        scale_height = z1 - z0
        detector_rotation = float(geometry.detector_angle_deg)
        detector_segments = 180

        # The lower independent detector drum is a light, machined metal part.
        # Its diameter and vertical limits are taken only from the domain model.
        for face in _cylinder_side_polygons(c[:2], r, z0, z1, segments=detector_segments):
            add_solid("detector_scale", face)
        for face in _annular_face_polygons(c[:2], 0.36 * r, r - 0.25, z1 - 0.20,
                                          segments=detector_segments):
            add_solid("detector_scale", face)
        for face in _cylinder_side_polygons(c[:2], r - 0.10, z0 + 0.75,
                                            z0 + 1.55, segments=detector_segments):
            add_solid("detector_scale_band", face)
        for face in _cylinder_side_polygons(c[:2], r - 0.10, z1 - 1.55,
                                            z1 - 0.75, segments=detector_segments):
            add_solid("detector_scale_band", face)
        detector_scale_z = z0 + 0.52 * scale_height
        for face in _cylinder_side_polygons(
            c[:2], r - 0.06, detector_scale_z - 0.48,
            detector_scale_z + 0.48, segments=detector_segments,
        ):
            add_solid("detector_scale_band", face)

        detector_dial_rotation = detector_rotation + _DETECTOR_ZERO_INDEX_ANGLE_DEG
        minor_ticks, major_ticks = _cylindrical_scale_ticks(
            c[:2], r - 0.02, detector_scale_z, detector_dial_rotation,
            step_deg=5, radial_offset_mm=0.14, length_scale=1.45,
        )
        lines["detector_scale_minor"].extend(minor_ticks)
        lines["detector_scale_major"].extend(major_ticks)
        for point, text in _cylindrical_scale_labels(
            c[:2], r - 0.02, detector_scale_z, detector_dial_rotation,
            step_deg=30, radial_offset_mm=2.2,
        ):
            labels.append((point, text, "scale_text"))

        # Fixed zero-index plate: a short stationary tab descends from the
        # omega housing to the lower detector dial. It is fixed in LAB +X,
        # while the orange witness patch belongs to the rotating lower drum.
        zero_angle = math.radians(_DETECTOR_ZERO_INDEX_ANGLE_DEG)
        zero_radial = np.asarray((math.cos(zero_angle), math.sin(zero_angle)), dtype=float)
        zero_tangent = np.asarray((-zero_radial[1], zero_radial[0]), dtype=float)
        # Keep the stationary index visibly proud of the rotating drum.  The
        # offset is a display-only clearance, not a new mechanical dimension.
        zero_radius = r + 1.75
        pointer_z = detector_scale_z
        plate_top_z = stage_bottom - 0.15
        plate_bottom_z = pointer_z + 2.6
        plate_half_width = 3.2
        plate_center = c[:2] + zero_radius * zero_radial
        side_a = plate_center - plate_half_width * zero_tangent
        side_b = plate_center + plate_half_width * zero_tangent
        zero_plate = np.asarray((
            (side_a[0], side_a[1], plate_top_z),
            (side_b[0], side_b[1], plate_top_z),
            (side_b[0], side_b[1], plate_bottom_z),
            (side_a[0], side_a[1], plate_bottom_z),
        ), dtype=float)
        add_solid("detector_zero", zero_plate)
        for edge in range(4):
            lines["detector_zero_pointer"].append(np.asarray((
                zero_plate[edge], zero_plate[(edge + 1) % 4],
            ), dtype=float))
        pointer_tip_xy = c[:2] + (r + 0.42) * zero_radial
        pointer_base_a = c[:2] + zero_radius * zero_radial - plate_half_width * zero_tangent
        pointer_base_b = c[:2] + zero_radius * zero_radial + plate_half_width * zero_tangent
        add_solid("detector_zero_pointer", np.asarray((
            (pointer_base_a[0], pointer_base_a[1], pointer_z + 2.6),
            (pointer_base_b[0], pointer_base_b[1], pointer_z + 2.6),
            (pointer_tip_xy[0], pointer_tip_xy[1], pointer_z),
        ), dtype=float))
        lines["detector_zero_pointer"].append(np.asarray((
            (pointer_tip_xy[0], pointer_tip_xy[1], pointer_z),
            (c[0] + (r + 0.12) * zero_radial[0],
             c[1] + (r + 0.12) * zero_radial[1], pointer_z),
        ), dtype=float))

        # Orange putty/tape witness: a short rectangular mark on the rotating
        # drum wall, rather than a dark protruding mechanical knob. It rotates
        # with detector_angle_deg and is visually distinct from the fixed zero.
        marker_angle = math.radians(detector_rotation + _DETECTOR_ZERO_INDEX_ANGLE_DEG)
        marker_radial = np.asarray((math.cos(marker_angle), math.sin(marker_angle)))
        marker_tangent = np.asarray((-marker_radial[1], marker_radial[0]))
        marker_radius = r + 0.36
        marker_center_xy = c[:2] + marker_radius * marker_radial
        marker_half_width = 3.4
        marker_half_height = 2.4
        marker_z = scale_mid_z
        marker_quad = np.asarray((
            (marker_center_xy[0] - marker_half_width * marker_tangent[0],
             marker_center_xy[1] - marker_half_width * marker_tangent[1], marker_z - marker_half_height),
            (marker_center_xy[0] + marker_half_width * marker_tangent[0],
             marker_center_xy[1] + marker_half_width * marker_tangent[1], marker_z - marker_half_height),
            (marker_center_xy[0] + marker_half_width * marker_tangent[0],
             marker_center_xy[1] + marker_half_width * marker_tangent[1], marker_z + marker_half_height),
            (marker_center_xy[0] - marker_half_width * marker_tangent[0],
             marker_center_xy[1] - marker_half_width * marker_tangent[1], marker_z + marker_half_height),
        ), dtype=float)
        add_solid("detector_marker", marker_quad)
        add_line("detector_metal", np.vstack((marker_quad, marker_quad[0])))

        # Domain-defined detector mount and sensor geometry remains untouched.
        add_box("detector_metal", detector.scale_mount_vertices)
        add_box("detector_metal", detector.horizontal_arm_vertices)
        add_box("detector_metal", detector.vertical_arm_vertices)
        # Four true Z-directed corner edges of the oriented box.
        # In _box_vertices topology the vertical pairs are 0-3, 1-2, 4-7, 5-6.
        for lower_index, upper_index in ((0, 3), (1, 2), (4, 7), (5, 6)):
            lines["detector_riser_edges"].append(np.asarray((
                detector.vertical_arm_vertices[lower_index],
                detector.vertical_arm_vertices[upper_index],
            ), dtype=float))
        add_box("detector_metal", detector.elbow_vertices)
        add_box("detector_metal", detector.mount_plate_vertices)
        add_box("detector_body", detector.body_vertices, skip_faces=(0,))
        for face in _detector_front_panel_frame_faces(detector):
            add_solid("detector_face", face)
        add_solid("detector_body", detector.service_panel_corners)
        frame = np.asarray(detector.window_frame_corners, dtype=float)
        active = np.asarray(detector.active_area_corners, dtype=float)
        for index in range(4):
            nxt = (index + 1) % 4
            add_solid("detector_metal", (frame[index], frame[nxt], active[nxt], active[index]))
        sensor_vertices = np.asarray(detector.sensor_volume_vertices, dtype=float)
        for face in BOX_FACES:
            add_translucent("sensor", sensor_vertices[list(face)])
        add_solid("detector_glass", active)
        for connector in detector.connector_vertices:
            add_box("detector_metal", connector)
        half_y = 0.5 * geometry.detector_body_width_mm - 6.0
        half_z = 0.5 * geometry.detector_body_height_mm - 6.0
        screw_points = [
            detector.front_panel_center + sy * half_y * detector.tangent + sz * half_z * np.asarray((0.0, 0.0, 1.0))
            for sy in (-1, 1) for sz in (-1, 1)
        ]
        markers.extend((point, "detector_metal", 1.5) for point in screw_points)
        detector_points = np.asarray(detector.extent_points, dtype=float)
        labels.append((detector.active_center, "AdvaPIX TPX3 · CdTe", "detector_metal"))

    # Include all visible geometry in the same bounds calculation as the
    # existing Matplotlib scene, including the schematic omega-stage envelope.
    all_parts = [
        np.vstack(ring_paths_now), plate_upper_mesh, specimen, endpoints, psi_locus,
        slide_axis, slide_zero_seat.reshape(1, 3),
        beam_points, beam_point.reshape(1, 3), optical_points, detector_points,
        *support_extent_points,
    ]
    all_parts = [part for part in all_parts if np.asarray(part).size]
    all_points = np.vstack(all_parts)
    low = np.min(all_points, axis=0)
    high = np.max(all_points, axis=0)
    housing_low = np.asarray((omega_center[0] - stage_radius, omega_center[1] - stage_radius, stage_bottom))
    housing_high = np.asarray((omega_center[0] + stage_radius, omega_center[1] + stage_radius, stage_top))
    low = np.minimum(low, housing_low)
    high = np.maximum(high, housing_high)
    span = max(float(np.max(high - low)), 80.0)
    midpoint = 0.5 * (low + high)
    padding = 0.10 * span
    low = midpoint - 0.5 * span - padding
    high = midpoint + 0.5 * span + padding
    bounds = (float(low[0]), float(high[0]), float(low[1]), float(high[1]), float(low[2]), float(high[2]))

    # Human-readable scene caption. Coordinates and values are directly from
    # the validated model and optical trace; this text is informative only.
    caption = (
        f"βψ={geometry.psi_bearing_deg:+.2f}°  ·  ω={geometry.omega_deg:+.2f}°  ·  "
        f"ψ={geometry.psi_deg:+.2f}°  ·  s⊥={geometry.carrier_transverse_offset_mm:+.2f} мм\n"
        f"LAB Z=0: верх цилиндра ω  ·  hпучка={geometry.incident_beam_height_above_omega_surface_mm:.2f} мм  ·  LAB +X"
    )
    if monochromator_trace is not None:
        from roc_mcs.diffraction_geometry.silicon_monochromator import format_silicon_hkl
        caption += (
            f"\nSi({format_silicon_hkl(monochromator_trace.hkl)}), "
            f"α={monochromator_trace.asymmetry_deg:+.2f}°; "
            f"roll={monochromator_trace.roll_deg:+.1f}°"
        )
    if detector is not None:
        caption += (
            f"\nAdvaPIX TPX3: γD={geometry.detector_angle_deg:+.2f}°; "
            f"r={geometry.detector_distance_mm:.1f} мм; "
            f"CdTe={geometry.detector_sensor_thickness_mm:.1f} мм"
        )
    caption += diffraction_summary + diffraction_warning

    initial_direction = (2.1, -1.6, 1.5) if geometry.detector_enabled else (1.7, -2.3, 1.6)
    return InstrumentSceneData(
        solids={key: tuple(value) for key, value in solids.items()},
        translucent={key: tuple(value) for key, value in translucent.items()},
        lines={key: tuple(value) for key, value in lines.items()},
        markers=tuple(markers), labels=tuple(labels), bounds=bounds,
        caption=caption, initial_camera_direction=initial_direction,
        diffraction_enabled=diffraction_active,
        detail_solids={key: tuple(value) for key, value in detail_solids.items()},
        detail_translucent={key: tuple(value) for key, value in detail_translucent.items()},
        detail_lines={key: tuple(value) for key, value in detail_lines.items()},
        detail_bounds=detail_bounds, detail_caption=detail_caption,
        diffracted_beam=diffracted_beam,
    )


def _vtk_modules():
    """Import the minimal VTK rendering surface lazily."""
    try:
        from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints, vtkUnsignedCharArray
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
        from vtkmodules.vtkFiltersCore import vtkPolyDataNormals
        from vtkmodules.vtkRenderingCore import (
            vtkActor, vtkBillboardTextActor3D, vtkGlyph3DMapper,
            vtkPointPicker, vtkPolyDataMapper, vtkRenderer, vtkTextActor,
        )
        from vtkmodules.vtkRenderingAnnotation import vtkCubeAxesActor
        from vtkmodules.vtkFiltersSources import vtkSphereSource, vtkLineSource
        from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
        from vtkmodules.vtkRenderingAnnotation import vtkAxesActor
        return locals()
    except Exception as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "Для интерактивной 3D-сцены требуется VTK с модулем vtkmodules.qt "
            "и Qt 6. Установите совместимую сборку vtk в используемое окружение."
        ) from exc


def _rgb(hex_color: str) -> tuple[float, float, float]:
    value = str(hex_color).lstrip("#")
    if len(value) != 6:
        return (0.5, 0.5, 0.5)
    return tuple(int(value[index:index + 2], 16) / 255.0 for index in (0, 2, 4))


def _vtk_mechanical_palette(theme: str) -> dict[str, str]:
    """VTK-only neutral metal finishes; the Matplotlib palette is unchanged."""
    palettes = {
        "light": {
            "omega_housing": "#B9C3C7", "omega_rotor": "#D6DEE1",
            "omega_flange": "#E0E5E7", "omega_scale_band": "#738188",
            "omega_scale_minor": "#4B5960", "omega_scale_major": "#26343B",
            "omega_reference": "#E2E7E8", "scale_text": "#34434A",
            "detector_scale": "#C9D1D4", "detector_scale_band": "#A6B2B7",
            "detector_scale_minor": "#46545B", "detector_scale_major": "#26343B",
            "detector_zero": "#87969D", "detector_zero_pointer": "#35434A",
            "detector_marker": "#ED7A34",
            "detector_body": "#9BA9B0", "detector_face": "#C7D0D4",
            "machine_fastener": "#59676D",
            "support_base_plate": "#87969D", "support_upper_plate": "#D4DDE1",
            "support_ring_web": "#9AA8AE",
            "support_fastener": "#59676D", "press_column": "#AAB7BD",
            "sample_carrier_disk": "#A8B6BC",
            "sample_carrier_washer_lower": "#424B50",
            "sample_carrier_washer_upper": "#D9E0E3",
        },
        "dark": {
            "omega_housing": "#86949B", "omega_rotor": "#B8C4C9",
            "omega_flange": "#CAD3D7", "omega_scale_band": "#596A73",
            "omega_scale_minor": "#D1DCE1", "omega_scale_major": "#F1F5F7",
            "omega_reference": "#DCE5E9", "scale_text": "#EAF0F3",
            "detector_scale": "#B7C3C9", "detector_scale_band": "#7E8D95",
            "detector_scale_minor": "#D8E2E7", "detector_scale_major": "#F4F7F9",
            "detector_zero": "#AAB7BE", "detector_zero_pointer": "#263640",
            "detector_marker": "#F18A45",
            "detector_body": "#75858E", "detector_face": "#AAB7BE",
            "machine_fastener": "#46545D",
            "support_base_plate": "#65757D", "support_upper_plate": "#AAB8BF",
            "support_ring_web": "#75858D",
            "support_fastener": "#46545D", "press_column": "#9AA8AE",
            "sample_carrier_disk": "#899AA3",
            "sample_carrier_washer_lower": "#303A40",
            "sample_carrier_washer_upper": "#BEC9CE",
        },
    }
    return palettes["dark" if str(theme).lower() == "dark" else "light"].copy()


class InstrumentKinematicsVTKScene:
    """Transactional VTK scene with persistent, scale-aware camera controls."""

    def __init__(self, render_window, interactor, geometry, theme: str = "light"):
        self._vtk = _vtk_modules()
        # Match ROI Explorer's proven source-point picking strategy.  The picker
        # is restricted to the reciprocal-node glyph actor; its point id maps
        # directly to the snapshot node index, never to sphere/line decoration.
        self._reciprocal_node_point_picker = self._vtk["vtkPointPicker"]()
        self._reciprocal_node_point_picker.SetTolerance(0.012)
        self._reciprocal_node_point_picker.PickFromListOn()
        self._reciprocal_node_point_picker.InitializePickList()
        self._render_window = render_window
        self._interactor = interactor
        self._render_window.SetNumberOfLayers(max(3, int(self._render_window.GetNumberOfLayers())))
        self._renderer = self._vtk["vtkRenderer"]()
        self._renderer.SetLayer(0)
        self._render_window.AddRenderer(self._renderer)
        self._renderer.SetUseDepthPeeling(1)
        self._renderer.SetMaximumNumberOfPeels(100)
        self._renderer.SetOcclusionRatio(0.05)

        # Layer 1 is reserved for optional reciprocal nodes hidden by opaque
        # instrument parts. It shares the main camera but deliberately clears
        # depth while preserving colour, so only ghost glyphs can show through.
        # They are visual-only and never participate in picking.
        self._occluded_renderer = self._vtk["vtkRenderer"]()
        self._occluded_renderer.SetLayer(1)
        self._occluded_renderer.SetViewport(0.0, 0.0, 1.0, 1.0)
        self._occluded_renderer.SetInteractive(0)
        self._occluded_renderer.SetPreserveColorBuffer(1)
        self._occluded_renderer.SetPreserveDepthBuffer(0)
        self._occluded_renderer.SetErase(0)
        # Do not let an empty upper layer touch the primary scene's depth
        # buffer. It is activated only while actual ghost/selection props exist.
        self._occluded_renderer.SetDraw(0)
        self._occluded_renderer.SetBackgroundAlpha(0.0)
        self._occluded_renderer.SetActiveCamera(self._renderer.GetActiveCamera())
        self._occluded_renderer.SetUseDepthPeeling(0)
        self._render_window.AddRenderer(self._occluded_renderer)

        # Dedicated overlay renderer: it keeps a magnified sample view visible
        # at every camera zoom of the full instrument and does not intercept
        # mouse interaction. Layer 2 is composited last, above both views.
        self._detail_renderer = self._vtk["vtkRenderer"]()
        self._detail_renderer.SetLayer(2)
        self._detail_renderer.SetViewport(0.012, 0.675, 0.345, 0.988)
        self._detail_renderer.SetInteractive(0)
        self._detail_renderer.SetPreserveColorBuffer(1)
        self._detail_renderer.SetErase(1)
        self._detail_renderer.SetGradientBackground(0)
        self._detail_renderer.SetBackgroundAlpha(0.96)
        self._detail_renderer.SetUseDepthPeeling(1)
        self._detail_renderer.SetMaximumNumberOfPeels(100)
        self._detail_renderer.SetOcclusionRatio(0.05)
        self._detail_renderer.SetDraw(0)
        self._render_window.AddRenderer(self._detail_renderer)

        # The reciprocal lattice and Ewald sphere are registered in the same
        # LAB coordinates and drawn in the primary instrument renderer. Only
        # the optional occluded-node ghosts use layer 1 to visualise hardware
        # occlusion without changing the mechanical model. The specimen detail
        # viewport remains layer 2 and retains its own camera.

        self._actors: list[Any] = []
        self._detail_actors: list[Any] = []
        self._sample_visible = True
        self._sample_actors: list[Any] = []
        self._reciprocal_actors: list[Any] = []
        self._reciprocal_caption_actor = None
        self._reciprocal_node_actor = None
        self._reciprocal_polydata = None
        self._reciprocal_selection_source = None
        self._reciprocal_selection_actor = None
        self._reciprocal_selection_label_actor = None
        self._reciprocal_occlusion_locator = None
        self._reciprocal_occlusion_polydata = None
        self._reciprocal_ghost_polydata = None
        self._reciprocal_ghost_actors: list[Any] = []
        self._reciprocal_node_base_rgb: tuple[tuple[int, int, int], ...] = ()
        self._reciprocal_node_glyph_radius_mm = 0.0
        self._reciprocal_depth_last_update = 0.0
        self._reciprocal_occlusion_last_update = 0.0
        self._reciprocal_occlusion_points = self._vtk["vtkPoints"]()
        self._reciprocal_occlusion_cell_ids = self._vtk["vtkIdList"]()
        self._reciprocal_snapshot: ReciprocalSpaceSnapshot | None = None
        self._reciprocal_nodes: tuple[ReciprocalLatticeNode, ...] = ()
        self._selected_reciprocal_hkl: tuple[int, int, int] | None = None
        self._selected_reciprocal_hkls: tuple[tuple[int, int, int], ...] = ()
        self._reciprocal_display_scale_mm_per_Ainv = 0.0
        self._reciprocal_display_origin_lab_mm = (0.0, 0.0, 0.0)
        self._reciprocal_node_positions_lab_mm: tuple[tuple[float, float, float], ...] = ()
        self._reciprocal_space_options = normalize_reciprocal_space_options(
            DEFAULT_RECIPROCAL_SPACE_OPTIONS
        )
        self._reciprocal_occlusion_observer_id = self._renderer.AddObserver(
            "EndEvent", self._update_reciprocal_occlusion,
        )
        self._reciprocal_camera_observer_id = self._renderer.GetActiveCamera().AddObserver(
            "ModifiedEvent", self._on_reciprocal_camera_modified,
        )
        self._guidance_cache = OrderedDict()
        self._scene_revision = 0
        self._scene_data: InstrumentSceneData | None = None
        self._geometry = None
        self._theme = "light"
        self._axes_widget = None
        self._cube_axes = None
        self._caption_actor = None
        self._detail_caption_actor = None
        self._initial_camera_direction = (1.7, -2.3, 1.6)
        self._camera_state = None
        self._beam_appearance = normalize_beam_appearance(None)
        self._finalized = False

        # Small orientation triad is an independent VTK widget. It never
        # intercepts scene navigation and remains in the same LAB convention.
        try:
            axes = self._vtk["vtkAxesActor"]()
            axes.SetTotalLength(1.0, 1.0, 1.0)
            axes.SetShaftTypeToCylinder()
            axes.SetCylinderRadius(0.025)
            widget = self._vtk["vtkOrientationMarkerWidget"]()
            widget.SetOrientationMarker(axes)
            widget.SetInteractor(interactor)
            widget.SetViewport(0.82, 0.02, 0.98, 0.18)
            widget.SetEnabled(1)
            widget.InteractiveOff()
            self._axes_widget = widget
        except Exception:
            self._axes_widget = None

        prepared = self.prepare(geometry, theme)
        self.commit(prepared, preserve_camera=False)

    @property
    def renderer(self):
        return self._renderer

    @property
    def interactor(self):
        """The owned interactor, exposed read-only for lightweight hover observers."""
        return self._interactor

    @property
    def reciprocal_space_options(self) -> dict:
        from copy import deepcopy
        return deepcopy(self._reciprocal_space_options)

    def set_reciprocal_space_options(self, values: dict | None) -> None:
        """Rebuild only through the existing atomic scene transaction."""
        if getattr(self, "_finalized", False):
            return
        normalized = normalize_reciprocal_space_options(values)
        if normalized == self._reciprocal_space_options:
            return
        previous = self._reciprocal_space_options
        self._reciprocal_space_options = normalized
        try:
            prepared = self.prepare(self._geometry, self._theme)
            self.commit(prepared, preserve_camera=True)
        except Exception:
            self._reciprocal_space_options = previous
            raise

    @property
    def beam_appearance(self) -> dict:
        from copy import deepcopy
        return deepcopy(self._beam_appearance)

    def set_beam_appearance(self, values: dict | None) -> None:
        """Rebuild the VTK scene with new visual parameters, preserving geometry/camera."""
        if getattr(self, "_finalized", False):
            return
        normalized = normalize_beam_appearance(values)
        if normalized == self._beam_appearance:
            return
        previous = self._beam_appearance
        self._beam_appearance = normalized
        try:
            prepared = self.prepare(self._geometry, self._theme)
            self.commit(prepared, preserve_camera=True)
        except Exception:
            # Keep the last working appearance if VTK actor preparation fails.
            self._beam_appearance = previous
            raise

    def prepare(self, geometry, theme: str | None = None):
        """Build all numerical primitives and VTK actors without changing the live scene."""
        if getattr(self, "_finalized", False):
            raise RuntimeError("Нельзя перестраивать завершённую VTK-сцену.")
        theme_key = str(theme or self._theme).strip().lower()
        if theme_key not in {"light", "dark"}:
            theme_key = "light"
        style = normalize_beam_appearance(getattr(self, "_beam_appearance", None))
        data = build_instrument_scene_data(geometry, theme_key)
        from roc_mcs.gui.instrument_kinematics.plotting import _plot_theme
        colors = _plot_theme(theme_key)
        colors.update(_vtk_mechanical_palette(theme_key))
        shadow_color = (
            style["outgoing_color"] if style["shadow_mode"] == "same"
            else style["shadow_color"]
        )
        colors.update({
            "beam": style["kalpha1_color"],
            "kalpha2": style["kalpha2_color"],
            "diffracted_illuminated": style["interaction_color"],
            "diffracted_volume": style["interaction_color"],
            "beam_interaction_kalpha1": style["interaction_color"],
            "beam_interaction_kalpha2": style["interaction_color"],
            "diffracted_beam": style["outgoing_color"],
            "diffracted_detector": style["outgoing_color"],
            "diffracted_shadow": shadow_color,
        })
        actors = []
        sample_actors = []
        material_colors = {"monochromator": "mono"}
        surface_finish = {
            "omega_housing": (0.48, 0.60, 0.26),
            "omega_rotor": (0.50, 0.58, 0.34),
            "omega_flange": (0.50, 0.52, 0.34),
            "omega_scale_band": (0.36, 0.58, 0.22),
            "detector_scale": (0.58, 0.52, 0.32),
            "detector_scale_band": (0.48, 0.54, 0.28),
            "omega_reference": (0.42, 0.52, 0.20),
            "detector_zero": (0.48, 0.52, 0.24),
            "detector_zero_pointer": (0.32, 0.58, 0.12),
            "detector_marker": (0.46, 0.52, 0.20),
            "support_base_plate": (0.30, 0.66, 0.24),
            "support_upper_plate": (0.32, 0.64, 0.28),
            "support_ring_web": (0.32, 0.66, 0.26),
            "press_column": (0.36, 0.58, 0.36),
            "sample_carrier_disk": (0.36, 0.62, 0.22),
            "sample_carrier_washer_lower": (0.25, 0.72, 0.28),
            "sample_carrier_washer_upper": (0.38, 0.60, 0.42),
        }
        for material, polygons in data.solids.items():
            if polygons:
                color_key = material_colors.get(material, material)
                ambient, diffuse, specular = surface_finish.get(material, (0.24, 0.72, 0.16))
                solid_opacity = (0.18 if material == "sample" and data.diffraction_enabled else 1.0)
                actor = self._poly_actor(
                    polygons, colors.get(color_key, colors["muted"]), opacity=solid_opacity,
                    ambient=ambient, diffuse=diffuse, specular=specular,
                )
                actors.append(actor)
                if material == "sample":
                    sample_actors.append(actor)
        opacity = {
            "beam": style["kalpha1_opacity"],
            "kalpha2": style["kalpha2_opacity"],
            "sensor": 0.42,
            "diffraction_plane": 0.22,
            "mono_housing": 0.34,
            "mono_collimator": 0.50,
            "mono_mount": 0.62,
            "mono_source": 0.92,
            "diffracted_illuminated": style["interaction_opacity"],
            "beam_interaction_kalpha1": style["interaction_opacity"],
            "beam_interaction_kalpha2": style["interaction_opacity"],
            "diffracted_beam": style["outgoing_opacity"],
            "diffracted_detector": style["outgoing_opacity"],
            "diffracted_detector_shadow": style["shadow_opacity"],
            "diffracted_shadow_beam": style["shadow_opacity"],
            "diffracted_shadow_contact": style["shadow_opacity"],
        }
        shadow_materials = {
            "diffracted_shadow_beam", "diffracted_shadow_contact",
            "diffracted_detector_shadow",
        }
        branch_visibility = {
            "beam": style["kalpha1_visible"],
            "kalpha2": style["kalpha2_visible"],
            "beam_interaction_kalpha1": style["kalpha1_visible"],
            "beam_interaction_kalpha2": style["kalpha2_visible"],
        }
        for material, polygons in data.translucent.items():
            if not polygons:
                continue
            if material in branch_visibility and not branch_visibility[material]:
                continue
            if style["shadow_mode"] == "hidden" and material in shadow_materials:
                continue
            color_key = "diffracted_shadow" if material in shadow_materials else material
            color = colors.get(color_key, colors["beam"])
            actors.append(self._poly_actor(
                polygons, color, opacity=opacity.get(material, 1.0),
                ambient=0.55, diffuse=0.40, specular=0.02,
            ))
        line_width = {
            "housing": 0.85, "housing_seam": 0.75,
            "omega_scale_minor": 1.0, "omega_scale_major": 1.35,
            "detector_scale_minor": 1.0, "detector_scale_major": 1.35,
            "detector_zero": 1.5, "detector_zero_pointer": 1.8,
            "psi": 1.55, "arm": 2.2, "omega": 1.55,
            "beam": 1.65, "kalpha2": 1.55, "detector_metal": 1.0,
            "support_plate_edges": 1.05,
            "sample_carrier_edge": 0.9, "detector_riser_edges": 0.85,
            "transverse_slide_axis": 0.9, "transverse_slide_offset": 1.55,
            "monochromator": 1.45, "mono_source": 1.6, "muted": 1.0,
            "sample_outline": 1.15, "lab_x_datum": 0.8, "diffraction_plane": 1.25,
            "diffraction_plane_primary": 2.25, "diffracted_beam": 1.45,
            "diffracted_shadow": 1.35,
        }
        main_line_colors = {
            "sample_outline": colors["text"],
            "diffraction_plane": colors["diffraction_plane"],
            "diffraction_plane_primary": colors["diffraction_plane"],
            "beam": style["kalpha1_color"],
            "kalpha2": style["kalpha2_color"],
            "diffracted_beam": style["outgoing_color"],
            "diffracted_shadow": shadow_color,
            "mono_source": colors.get("mono_source", colors["muted"]),
        }
        line_opacity = {
            "beam": style["kalpha1_opacity"],
            "kalpha2": style["kalpha2_opacity"],
            "diffracted_beam": style["outgoing_opacity"],
            "diffracted_shadow": style["shadow_opacity"],
        }
        for material, paths in data.lines.items():
            if not paths:
                continue
            if material in branch_visibility and not branch_visibility[material]:
                continue
            if style["shadow_mode"] == "hidden" and material == "diffracted_shadow":
                continue
            actors.append(self._line_actor(
                paths, main_line_colors.get(material, colors.get(material, colors["muted"])),
                width=line_width.get(material, 1.0),
                opacity=line_opacity.get(material, 0.98),
            ))
        for point, material, radius in data.markers:
            if material in branch_visibility and not branch_visibility[material]:
                continue
            if style["shadow_mode"] == "hidden" and material in {"diffracted_shadow", "diffracted_shadow_contact"}:
                continue
            color = colors.get(material, colors["muted"])
            if material == "beam":
                marker_opacity = style["kalpha1_opacity"]
            elif material == "kalpha2":
                marker_opacity = style["kalpha2_opacity"]
            elif material == "diffracted_beam":
                marker_opacity = style["outgoing_opacity"]
            elif material in {"diffracted_shadow", "diffracted_shadow_contact"}:
                marker_opacity = style["shadow_opacity"]
            else:
                marker_opacity = 1.0
            actors.append(self._sphere_actor(point, radius, color, opacity=marker_opacity))
        for point, label, material in data.labels:
            if material in branch_visibility and not branch_visibility[material]:
                continue
            actors.append(self._label_actor(
                point, label, colors.get(material, colors["text"]),
                font_size=11 if material == "scale_text" else 13,
            ))

        # Build the magnified specimen viewport from the same clipped polygons
        # as the main scene, transformed only into the specimen-local frame.
        detail_actors = []
        detail_caption = None
        if data.diffraction_enabled and data.detail_bounds is not None:
            for material, polygons in (data.detail_solids or {}).items():
                if polygons:
                    actor = self._poly_actor(
                        polygons, colors.get("sample", colors["muted"]),
                        opacity=0.16, ambient=0.48, diffuse=0.48, specular=0.04,
                    )
                    detail_actors.append(actor)
                    if material == "sample":
                        sample_actors.append(actor)
            for material, polygons in (data.detail_translucent or {}).items():
                if polygons:
                    detail_actors.append(self._poly_actor(
                        polygons, colors["diffraction_plane"], opacity=0.24,
                        ambient=0.66, diffuse=0.30, specular=0.02,
                    ))
            detail_line_widths = {
                "sample_outline": 1.4, "diffraction_plane": 1.25,
                "diffraction_plane_primary": 2.35,
            }
            detail_line_colors = {
                "sample_outline": colors["text"],
                "diffraction_plane": colors["diffraction_plane"],
                "diffraction_plane_primary": colors["diffraction_plane"],
            }
            for material, paths in (data.detail_lines or {}).items():
                if paths:
                    detail_actors.append(self._line_actor(
                        paths, detail_line_colors[material],
                        width=detail_line_widths[material], opacity=1.0,
                    ))
            detail_caption = self._vtk["vtkTextActor"]()
            detail_caption.SetInput(data.detail_caption)
            detail_caption.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
            detail_caption.SetPosition(0.045, 0.925)
            detail_caption.GetTextProperty().SetFontFamilyToArial()
            detail_caption.GetTextProperty().SetFontSize(9)
            detail_caption.GetTextProperty().SetBold(True)
            detail_caption.GetTextProperty().SetColor(*_rgb(colors["text"]))
            detail_caption.GetTextProperty().SetVerticalJustificationToTop()
            detail_caption.GetTextProperty().SetLineSpacing(0.9)
            detail_actors.append(detail_caption)

        # A 2D overlay keeps the explanatory text legible without moving with
        # the camera or consuming physical scene bounds.
        caption = self._vtk["vtkTextActor"]()
        caption.SetInput(data.caption)
        caption.SetDisplayPosition(12, 12)
        caption.GetTextProperty().SetFontSize(12)
        caption.GetTextProperty().SetColor(*_rgb(colors["muted"]))
        caption.GetTextProperty().SetFontFamilyToArial()
        caption.GetTextProperty().SetLineSpacing(1.1)
        actors.append(caption)

        cube_axes = self._vtk["vtkCubeAxesActor"]()
        cube_axes.SetBounds(*data.bounds)
        cube_axes.SetXTitle("X, мм")
        cube_axes.SetYTitle("Y, мм")
        cube_axes.SetZTitle("Z, мм")
        cube_axes.SetFlyModeToClosestTriad()
        cube_axes.SetCamera(self._renderer.GetActiveCamera())
        cube_axes.GetTitleTextProperty(0).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetTitleTextProperty(1).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetTitleTextProperty(2).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetLabelTextProperty(0).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetLabelTextProperty(1).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetLabelTextProperty(2).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetXAxesLinesProperty().SetColor(*_rgb(colors["border"]))
        cube_axes.GetYAxesLinesProperty().SetColor(*_rgb(colors["border"]))
        cube_axes.GetZAxesLinesProperty().SetColor(*_rgb(colors["border"]))
        cube_axes.SetGridLineLocation(cube_axes.VTK_GRID_LINES_FURTHEST)
        cube_axes.SetInertia(0)
        actors.append(cube_axes)
        reciprocal = self._prepare_reciprocal_scene(geometry, theme_key, scene_data=data)
        return {
            "geometry": geometry, "theme": theme_key, "data": data,
            "actors": actors, "cube_axes": cube_axes,
            "sample_actors": sample_actors,
            "reciprocal": reciprocal,
            "caption": caption,
            "detail_actors": detail_actors,
            "detail_caption": detail_caption,
            "detail_active": bool(data.diffraction_enabled and data.detail_bounds is not None),
        }

    def _prepare_reciprocal_scene(self, geometry, theme_key: str, *, scene_data=None) -> dict:
        """Prepare reciprocal-lattice nodes around the real specimen in the 3D scene.

        The sample centre comes from the authoritative installation state.
        Reciprocal coordinates are converted to display millimetres using one
        explicit scale; this hybrid overlay is a visualization convention, not
        a claim that reciprocal-space distances are mechanical dimensions.
        The Ewald sphere keeps its LAB orientation because the incident beam is
        fixed along LAB +X. Crystal nodes rotate through crystal→LAB.
        """
        options = normalize_reciprocal_space_options(getattr(
            self, "_reciprocal_space_options", DEFAULT_RECIPROCAL_SPACE_OPTIONS,
        ))
        result = {
            "actors": [], "caption": None, "snapshot": None,
            "polydata": None, "node_actor": None, "draw": False,
            "display_scale_mm_per_Ainv": 0.0,
            "display_origin_lab_mm": None,
            "node_positions_lab_mm": (), "ghost_actors": (),
            "occlusion_locator": None,
            "occlusion_polydata": None, "ghost_polydata": None,
            "selection_source": None, "selection_actor": None,
            "selection_label_actor": None, "node_base_rgb": (),
            "node_glyph_radius_mm": 0.0,
        }
        if not options["visible"]:
            return result

        from roc_mcs.gui.instrument_kinematics.plotting import _plot_theme
        colors = _plot_theme(theme_key)
        result["draw"] = True
        if not bool(getattr(geometry, "diffraction_enabled", False)):
            result["error"] = "Кристаллографическая модель дифракции отключена"
            return result

        try:
            snapshot = build_reciprocal_space_snapshot(
                geometry, index_limit=options["index_limit"],
            )
            sample_center = np.asarray(instrument_state(geometry).sample_center, dtype=np.float64)
        except (TypeError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            return result

        result["snapshot"] = snapshot
        actors = result["actors"]
        k = float(snapshot.wave_number_Ainv)
        selected = snapshot.selected_node
        specimen_extent = max(
            float(geometry.specimen_x_mm), float(geometry.specimen_y_mm),
            float(geometry.specimen_z_mm), 1.0,
        )
        # Pure display mapping: s = 1.7*m*D/k [mm·Å], so x_display =
        # x_sample + s*G_lab. At m=1, R_Ewald,display = 1.7*D. This is a
        # deliberate, dimensionless visualization multiplier, not a physical
        # conversion between mm and Å⁻¹. Values m>1 simply spread the reciprocal
        # geometry farther from the specimen in the shared mechanical scene.
        display_scale = float(options["display_scale"]) * 1.7 * specimen_extent / k
        radius_mm = display_scale * k
        if not math.isfinite(display_scale) or display_scale <= 0.0:
            raise ValueError("Некорректный масштаб reciprocal-space overlay")

        origin = sample_center
        ewald_center = origin + display_scale * np.asarray(
            snapshot.ewald_center_Ainv, dtype=np.float64,
        )
        node_positions = tuple(
            tuple(float(v) for v in (origin + display_scale * np.asarray(node.g_lab_Ainv)))
            for node in snapshot.nodes
        )
        result["display_scale_mm_per_Ainv"] = display_scale
        result["display_origin_lab_mm"] = tuple(float(v) for v in origin)
        result["node_positions_lab_mm"] = node_positions

        # Build a CPU spatial locator from the exact opaque machine polygons
        # already used by the mechanical scene.  It drives both click-through
        # rejection and the optional ghost-node layer; no GPU hardware selector
        # or render-window readback is needed.
        if options["show_nodes"] and scene_data is not None:
            occlusion_points = self._vtk["vtkPoints"]()
            occlusion_polys = self._vtk["vtkCellArray"]()
            for material, material_polygons in scene_data.solids.items():
                if material == "sample":
                    continue
                for polygon in material_polygons:
                    vertices = np.asarray(polygon, dtype=np.float64)
                    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
                        continue
                    occlusion_polys.InsertNextCell(len(vertices))
                    for vertex in vertices:
                        occlusion_polys.InsertCellPoint(occlusion_points.InsertNextPoint(*map(float, vertex)))
            if occlusion_polys.GetNumberOfCells() > 0:
                occlusion_mesh = self._vtk["vtkPolyData"]()
                occlusion_mesh.SetPoints(occlusion_points)
                occlusion_mesh.SetPolys(occlusion_polys)
                locator = self._vtk["vtkStaticCellLocator"]()
                locator.SetDataSet(occlusion_mesh)
                locator.BuildLocator()
                result["occlusion_polydata"] = occlusion_mesh
                result["occlusion_locator"] = locator

        # Wireframe Ewald sphere and principal great circles. They share the
        # main scene camera and have no independent viewport or auto-fit.
        if options["show_ewald_sphere"]:
            sphere = self._vtk["vtkSphereSource"]()
            sphere.SetCenter(*map(float, ewald_center))
            sphere.SetRadius(radius_mm)
            # A restrained latitude/longitude mesh is easier to read in the
            # instrument scene than a dense wire sphere plus three emphasized
            # great circles. The camera, axes and main incident beam already
            # provide the directional reference.
            sphere.SetThetaResolution(12)
            sphere.SetPhiResolution(8)
            mapper = self._vtk["vtkPolyDataMapper"]()
            mapper.SetInputConnection(sphere.GetOutputPort())
            actor = self._vtk["vtkActor"]()
            actor.SetMapper(mapper)
            actor.SetPickable(0)
            prop = actor.GetProperty()
            prop.SetRepresentationToWireframe()
            prop.SetColor(*_rgb(options["ewald_color"]))
            prop.SetLineWidth(float(options["ewald_line_width"]))
            prop.SetOpacity(float(options["ewald_opacity"]))
            prop.SetAmbient(1.0)
            prop.SetDiffuse(0.0)
            actors.append(actor)


        if options["show_nodes"] and snapshot.nodes:
            points = self._vtk["vtkPoints"]()
            vertices = self._vtk["vtkCellArray"]()
            color_array = self._vtk["vtkUnsignedCharArray"]()
            color_array.SetNumberOfComponents(4)
            color_array.SetName("reciprocal_node_rgba")
            node_colors: list[tuple[int, int, int]] = []
            selected_hkl = getattr(self, "_selected_reciprocal_hkl", None)
            selected_hkls = set(getattr(self, "_selected_reciprocal_hkls", ()) or ())
            if selected_hkl is not None:
                selected_hkls.add(selected_hkl)
            node_alpha = int(round(255.0 * float(options["node_opacity"])))
            for index, (node, position) in enumerate(zip(snapshot.nodes, node_positions)):
                points.InsertNextPoint(*position)
                vertices.InsertNextCell(1)
                vertices.InsertCellPoint(index)
                if node.hkl in selected_hkls:
                    color = options["selected_node_color"]
                elif node.is_configured_reflection:
                    color = options["configured_reflection_color"]
                elif node.is_on_ewald_with_scene_tolerance:
                    color = options["ewald_candidate_color"]
                else:
                    color = options["node_color"]
                rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
                color_array.InsertNextTuple4(*rgb, node_alpha)
                node_colors.append(rgb)

            polydata = self._vtk["vtkPolyData"]()
            polydata.SetPoints(points)
            polydata.SetVerts(vertices)
            polydata.GetPointData().SetScalars(color_array)
            source = self._vtk["vtkSphereSource"]()
            source.SetRadius(1.0)
            source.SetThetaResolution(8)
            source.SetPhiResolution(6)
            glyph_mapper = self._vtk["vtkGlyph3DMapper"]()
            glyph_mapper.SetInputData(polydata)
            glyph_mapper.SetSourceConnection(source.GetOutputPort())
            glyph_mapper.SetScaleModeToNoDataScaling()
            # Small matte markers avoid turning a dense reciprocal lattice
            # into a cloud of shiny beads. Picking uses an independent screen
            # tolerance, so visual size does not reduce target accessibility.
            glyph_radius = max(0.11, radius_mm * 0.012) * float(options["node_size_factor"])
            glyph_mapper.SetScaleFactor(glyph_radius)
            glyph_mapper.SetColorModeToDirectScalars()
            glyph_mapper.SetScalarModeToUsePointData()
            node_actor = self._vtk["vtkActor"]()
            node_actor.SetMapper(glyph_mapper)
            node_actor.SetPickable(1)
            node_actor.GetProperty().SetAmbient(0.92)
            node_actor.GetProperty().SetDiffuse(0.08)
            node_actor.GetProperty().SetSpecular(0.0)
            actors.append(node_actor)
            result["polydata"] = polydata
            result["node_actor"] = node_actor
            result["node_colors"] = tuple(node_colors)
            result["node_base_rgb"] = tuple(node_colors)
            result["node_glyph_radius_mm"] = float(glyph_radius)

            # A dedicated wireframe halo is more reliable and legible than
            # relying on scalar colour alone.  The selection input is a point set,
            # so ordinary click and Ctrl+click can highlight several HKLs at once.
            selection_points = self._vtk["vtkPoints"]()
            selection_points.SetDataTypeToDouble()
            selection_vertices = self._vtk["vtkCellArray"]()
            selected_indices = [
                i for i, node in enumerate(snapshot.nodes) if node.hkl in selected_hkls
            ]
            for output_index, node_index in enumerate(selected_indices):
                selection_points.InsertNextPoint(*map(float, node_positions[node_index]))
                selection_vertices.InsertNextCell(1)
                selection_vertices.InsertCellPoint(output_index)
            selection_polydata = self._vtk["vtkPolyData"]()
            selection_polydata.SetPoints(selection_points)
            selection_polydata.SetVerts(selection_vertices)
            selection_sphere = self._vtk["vtkSphereSource"]()
            selection_sphere.SetRadius(1.0)
            selection_sphere.SetThetaResolution(18)
            selection_sphere.SetPhiResolution(14)
            selection_mapper = self._vtk["vtkGlyph3DMapper"]()
            selection_mapper.SetInputData(selection_polydata)
            selection_mapper.SetSourceConnection(selection_sphere.GetOutputPort())
            selection_mapper.SetScaleModeToNoDataScaling()
            selection_mapper.SetScaleFactor(max(float(glyph_radius) * 2.40, radius_mm * 0.025))
            selection_actor = self._vtk["vtkActor"]()
            selection_actor.SetMapper(selection_mapper)
            selection_actor.SetPickable(0)
            selection_actor.GetProperty().SetRepresentationToWireframe()
            selection_actor.GetProperty().SetColor(*_rgb(options["selected_node_color"]))
            selection_actor.GetProperty().SetLineWidth(2.8)
            selection_actor.GetProperty().SetOpacity(1.0)
            selection_actor.GetProperty().SetAmbient(1.0)
            selection_actor.GetProperty().SetDiffuse(0.0)
            selection_actor.SetVisibility(1 if selected_indices else 0)
            actors.append(selection_actor)
            result["selection_source"] = selection_polydata
            result["selection_actor"] = selection_actor

            selected_index = (
                next((i for i, node in enumerate(snapshot.nodes) if node.hkl == selected_hkl), None)
                if selected_hkl is not None else None
            )
            # Persistent in-scene label: selection must remain apparent after
            # the transient hover tooltip disappears.  It follows the active (last
            # added) HKL while all Ctrl-selected nodes retain their halos.
            selection_label = self._vtk["vtkBillboardTextActor3D"]()
            selection_label.SetInput("")
            selection_label.SetPickable(0)
            label_prop = selection_label.GetTextProperty()
            label_prop.SetFontFamilyToArial()
            label_prop.SetFontSize(16)
            label_prop.SetBold(True)
            label_prop.SetShadow(True)
            label_prop.SetColor(*_rgb(options["selected_node_color"]))
            if selected_index is not None:
                h, kk, l = selected_hkl
                suffix = f"  +{len(selected_hkls)-1}" if len(selected_hkls) > 1 else ""
                selection_label.SetInput(f"◎  ({h} {kk} {l}){suffix}")
                label_position = np.asarray(node_positions[selected_index], dtype=np.float64)
                radial = label_position - origin
                radial_norm = float(np.linalg.norm(radial))
                if radial_norm > 1.0e-12:
                    label_position = label_position + radial / radial_norm * max(
                        0.65, glyph_radius * 2.8,
                    )
                selection_label.SetPosition(*map(float, label_position))
                selection_label.SetVisibility(1)
            else:
                selection_label.SetVisibility(0)
            actors.append(selection_label)
            result["selection_label_actor"] = selection_label

            if options["show_occluded_nodes"]:
                # Hidden-node centres are classified by ray/solid intersections
                # against the same opaque polygon mesh as the instrument scene.
                # The hollow glyphs are composited in a non-interactive layer
                # above the machine, but remain non-pickable.
                ghost_polydata = self._vtk["vtkPolyData"]()
                ghost_points = self._vtk["vtkPoints"]()
                ghost_vertices = self._vtk["vtkCellArray"]()
                ghost_rgba = self._vtk["vtkUnsignedCharArray"]()
                ghost_rgba.SetNumberOfComponents(4)
                ghost_rgba.SetName("occluded_reciprocal_node_rgba")
                ghost_polydata.SetPoints(ghost_points)
                ghost_polydata.SetVerts(ghost_vertices)
                ghost_polydata.GetPointData().SetScalars(ghost_rgba)
                ghost_source = self._vtk["vtkSphereSource"]()
                ghost_source.SetRadius(1.0)
                ghost_source.SetThetaResolution(9)
                ghost_source.SetPhiResolution(7)
                ghost_mapper = self._vtk["vtkGlyph3DMapper"]()
                ghost_mapper.SetInputData(ghost_polydata)
                ghost_mapper.SetSourceConnection(ghost_source.GetOutputPort())
                ghost_mapper.SetScaleModeToNoDataScaling()
                ghost_mapper.SetScaleFactor(float(glyph_radius) * 0.68)
                ghost_mapper.SetColorModeToDirectScalars()
                ghost_mapper.SetScalarModeToUsePointData()
                ghost_actor = self._vtk["vtkActor"]()
                ghost_actor.SetMapper(ghost_mapper)
                ghost_actor.SetPickable(0)
                ghost_actor.GetProperty().SetRepresentationToWireframe()
                ghost_actor.GetProperty().SetLineWidth(0.75)
                ghost_actor.GetProperty().SetOpacity(float(options["occluded_opacity"]))
                ghost_actor.GetProperty().SetAmbient(1.0)
                ghost_actor.GetProperty().SetDiffuse(0.0)
                ghost_actor.SetVisibility(0)
                result["ghost_actors"] = (ghost_actor,)
                result["ghost_polydata"] = ghost_polydata


            if options["show_hkl_labels"]:
                labelled = [
                    node for node in snapshot.nodes
                    if node.is_configured_reflection or node.is_on_ewald_with_scene_tolerance
                ][:64]
                for node in labelled:
                    label = self._vtk["vtkBillboardTextActor3D"]()
                    h, kk, l = node.hkl
                    label.SetInput(f"({h} {kk} {l})")
                    label.SetPickable(0)
                    label_position = origin + display_scale * np.asarray(node.g_lab_Ainv)
                    radial = label_position - origin
                    norm = float(np.linalg.norm(radial))
                    if norm > 1.0e-12:
                        label_position = label_position + radial / norm * max(0.24, radius_mm * 0.035)
                    label.SetPosition(*map(float, label_position))
                    label.GetTextProperty().SetFontFamilyToArial()
                    label.GetTextProperty().SetFontSize(10)
                    label.GetTextProperty().SetBold(bool(node.is_configured_reflection))
                    label.GetTextProperty().SetColor(*_rgb(
                        "#E7A447" if node.is_configured_reflection else colors["text"]
                    ))
                    actors.append(label)

        # (000) is an origin marker, not a diffraction reflection.
        origin_source = self._vtk["vtkSphereSource"]()
        origin_source.SetCenter(*map(float, origin))
        origin_source.SetRadius(max(0.16, radius_mm * 0.018))
        origin_source.SetThetaResolution(12)
        origin_source.SetPhiResolution(8)
        origin_mapper = self._vtk["vtkPolyDataMapper"]()
        origin_mapper.SetInputConnection(origin_source.GetOutputPort())
        origin_actor = self._vtk["vtkActor"]()
        origin_actor.SetMapper(origin_mapper)
        origin_actor.SetPickable(0)
        origin_actor.GetProperty().SetColor(*_rgb(colors["text"]))
        origin_actor.GetProperty().SetAmbient(1.0)
        origin_actor.GetProperty().SetDiffuse(0.0)
        actors.append(origin_actor)
        return result

    @staticmethod
    def _same_vtk_prop(left, right) -> bool:
        """Compare wrapped VTK objects by their native address, not Python `is`."""
        if left is right:
            return True
        if left is None or right is None:
            return False
        try:
            return left.GetAddressAsString("") == right.GetAddressAsString("")
        except Exception:
            return False

    def _node_is_occluded_by_hardware(self, position) -> bool:
        """Return whether an opaque instrument solid intersects the camera ray before a node."""
        locator = getattr(self, "_reciprocal_occlusion_locator", None)
        if locator is None:
            return False
        camera_position = np.asarray(self._renderer.GetActiveCamera().GetPosition(), dtype=np.float64)
        target = np.asarray(position, dtype=np.float64)
        target_distance = float(np.linalg.norm(target - camera_position))
        if target_distance <= 1.0e-9:
            return False
        points = self._reciprocal_occlusion_points
        cell_ids = self._reciprocal_occlusion_cell_ids
        points.Reset()
        cell_ids.Reset()
        try:
            count = locator.IntersectWithLine(
                tuple(map(float, camera_position)), tuple(map(float, target)),
                1.0e-7, points, cell_ids,
            )
        except Exception:
            # A locator/backend failure must not make nodes unselectable.
            return False
        if int(count) <= 0:
            return False
        for hit_index in range(points.GetNumberOfPoints()):
            hit = np.asarray(points.GetPoint(hit_index), dtype=np.float64)
            hit_distance = float(np.linalg.norm(hit - camera_position))
            if hit_distance < target_distance - max(1.0e-4, target_distance * 1.0e-7):
                return True
        return False

    def pick_reciprocal_node_at_display(
        self, x: float, y: float, *, hit_radius_px: float = 16.0,
    ) -> int | None:
        """Pick a real reciprocal-node glyph using ROI Explorer's VTK pattern.

        The vtkPointPicker is restricted to the reciprocal-node actor. Its point id
        is therefore the source-polydata index and maps directly to ``snapshot.nodes``.
        Opaque hardware occlusion is checked separately so ghost-node policy remains
        explicit and consistent with the optional hidden-node display.
        """
        actor = getattr(self, "_reciprocal_node_actor", None)
        picker = getattr(self, "_reciprocal_node_point_picker", None)
        if (self._finalized or not self._reciprocal_actors or actor is None
                or picker is None or not actor.GetVisibility()):
            return None
        try:
            width, height = self._render_window.GetSize()
            width, height = int(width), int(height)
            if width <= 0 or height <= 0 or not (0.0 <= float(x) < width and 0.0 <= float(y) < height):
                return None
            detail_renderer = getattr(self, "_detail_renderer", None)
            if detail_renderer is not None and detail_renderer.GetDraw():
                vx0, vy0, vx1, vy1 = detail_renderer.GetViewport()
                if (vx0 * width <= float(x) < vx1 * width
                        and vy0 * height <= float(y) < vy1 * height):
                    return None

            # Match ROI Explorer's point-picker tolerance model: a marker-size
            # target expressed as a fraction of the viewport, not a world-space
            # radius.  This remains usable at different window sizes and zooms.
            min_dimension = max(1, min(width, height))
            marker_size_px = max(4.0, min(10.0, float(hit_radius_px) * 0.5))
            tolerance = max(0.006, min(0.05, 1.8 * marker_size_px / min_dimension))
            options = normalize_reciprocal_space_options(getattr(
                self, "_reciprocal_space_options", DEFAULT_RECIPROCAL_SPACE_OPTIONS,
            ))
            allow_occluded = bool(options["show_occluded_nodes"])
            picker.SetTolerance(float(tolerance))
            point_id = None
            hit = picker.Pick(float(x), float(y), 0.0, self._renderer)
            if hit:
                picked_actor = picker.GetActor()
                if self._same_vtk_prop(picked_actor, actor):
                    candidate_id = int(picker.GetPointId())
                    if 0 <= candidate_id < len(self._reciprocal_nodes):
                        point_id = candidate_id

            # A VTK hit can still refer to a node behind hardware.  Reject it
            # here and let the bounded fallback consider another visible node
            # with a nearby screen projection instead of returning a false miss.
            if point_id is not None and not allow_occluded:
                if self._node_is_occluded_by_hardware(
                    self._reciprocal_node_positions_lab_mm[point_id]
                ):
                    point_id = None

            # vtkPointPicker is the primary path, matching ROI Explorer.  Some
            # VTK builds do not return source point ids for vtkGlyph3DMapper
            # consistently (the rendered glyph is an instanced sphere, while
            # the input is a vertex-only polydata).  In that case use a strictly
            # bounded screen-space fallback over the same source points.  This
            # fallback cannot select spheres, lines, hardware, or annotations.
            if point_id is None:
                point_id = self._pick_reciprocal_node_by_display_projection(
                    float(x), float(y), radius_px=max(12.0, float(hit_radius_px)),
                    allow_occluded=allow_occluded,
                )
            return point_id
        except Exception:
            # Picking is an optional UI affordance. A VTK backend exception must
            # never prevent the trackball camera from processing the same event.
            return None

    def _pick_reciprocal_node_by_display_projection(
        self, x: float, y: float, *, radius_px: float = 20.0,
        allow_occluded: bool = False,
    ) -> int | None:
        """Bounded fallback hit-test for source-node centres in display pixels.

        The VTK point picker remains authoritative whenever it reports a valid
        source point id.  This fallback only handles glyph-mapper backends that
        fail to expose instanced-glyph point ids; it searches the exact source
        node catalogue, honours the active camera and never scans instrument
        geometry or decorative props.  The nearest projected node wins; ties
        are resolved in favour of the nearer camera-space point.
        """
        try:
            width, height = (int(v) for v in self._render_window.GetSize())
            if width <= 0 or height <= 0:
                return None
            radius2 = max(1.0, float(radius_px) ** 2)
            candidates = []
            for index, position in enumerate(self._reciprocal_node_positions_lab_mm):
                self._renderer.SetWorldPoint(
                    float(position[0]), float(position[1]), float(position[2]), 1.0,
                )
                self._renderer.WorldToDisplay()
                display = self._renderer.GetDisplayPoint()
                dx = float(display[0]) - float(x)
                dy = float(display[1]) - float(y)
                distance2 = dx * dx + dy * dy
                if (distance2 <= radius2 and 0.0 <= float(display[2]) <= 1.0
                        and 0.0 <= float(display[0]) < width
                        and 0.0 <= float(display[1]) < height):
                    if not allow_occluded and self._node_is_occluded_by_hardware(position):
                        continue
                    candidates.append((distance2, float(display[2]), index))
            if not candidates:
                return None
            candidates.sort(key=lambda row: (row[0], row[1]))
            return int(candidates[0][2])
        except Exception:
            return None

    @property
    def selected_reciprocal_node_count(self) -> int:
        """Number of currently selected HKL nodes (Ctrl+click multi-selection)."""
        return len(getattr(self, "_selected_reciprocal_hkls", ()) or ())

    def set_selected_reciprocal_node(
        self, node_index: int | None, *, additive: bool = False,
    ) -> dict | None:
        """Select one HKL, or toggle it in a Ctrl+click multi-selection.

        The last added node is the active reflection used for motor guidance;
        all selected nodes receive the same persistent visual highlight.
        Passing ``None`` clears the complete selection.
        """
        selected = list(getattr(self, "_selected_reciprocal_hkls", ()) or ())
        active = getattr(self, "_selected_reciprocal_hkl", None)
        if active is not None and active not in selected:
            selected.append(active)

        if node_index is None:
            selected = []
            active = None
        else:
            index = int(node_index)
            if index < 0 or index >= len(self._reciprocal_nodes):
                return None
            hkl = tuple(self._reciprocal_nodes[index].hkl)
            if additive:
                if hkl in selected:
                    selected.remove(hkl)
                    active = selected[-1] if selected else None
                else:
                    selected.append(hkl)
                    active = hkl
            else:
                selected = [hkl]
                active = hkl

        self._selected_reciprocal_hkls = tuple(selected)
        self._selected_reciprocal_hkl = active
        selected_set = set(selected)
        scalars = (
            self._reciprocal_polydata.GetPointData().GetScalars()
            if self._reciprocal_polydata is not None else None
        )
        options = normalize_reciprocal_space_options(self._reciprocal_space_options)
        if scalars is not None:
            alpha = int(round(255.0 * float(options["node_opacity"])))
            for index, node in enumerate(self._reciprocal_nodes):
                if node.hkl in selected_set:
                    colour = options["selected_node_color"]
                elif node.is_configured_reflection:
                    colour = options["configured_reflection_color"]
                elif node.is_on_ewald_with_scene_tolerance:
                    colour = options["ewald_candidate_color"]
                else:
                    colour = options["node_color"]
                rgb = tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))
                scalars.SetTuple4(index, *rgb, alpha)
            scalars.Modified()
            self._reciprocal_polydata.Modified()

        selection_polydata = self._reciprocal_selection_source
        selection_actor = self._reciprocal_selection_actor
        if selection_polydata is not None:
            points = selection_polydata.GetPoints()
            vertices = selection_polydata.GetVerts()
            points.Reset()
            vertices.Reset()
            output_index = 0
            for index, node in enumerate(self._reciprocal_nodes):
                if node.hkl not in selected_set:
                    continue
                points.InsertNextPoint(*map(float, self._reciprocal_node_positions_lab_mm[index]))
                vertices.InsertNextCell(1)
                vertices.InsertCellPoint(output_index)
                output_index += 1
            points.Modified()
            vertices.Modified()
            selection_polydata.Modified()
            if selection_actor is not None:
                selection_actor.SetVisibility(1 if output_index else 0)

        label_actor = getattr(self, "_reciprocal_selection_label_actor", None)
        if label_actor is not None:
            if active is None:
                label_actor.SetVisibility(0)
            else:
                try:
                    label_index = next(
                        i for i, node in enumerate(self._reciprocal_nodes) if node.hkl == active
                    )
                    h, k, l = active
                    label_actor.SetInput(f"◎  ({h} {k} {l})" + (f"  +{len(selected)-1}" if len(selected) > 1 else ""))
                    label_position = np.asarray(
                        self._reciprocal_node_positions_lab_mm[label_index], dtype=np.float64
                    )
                    origin = np.asarray(self._reciprocal_display_origin_lab_mm, dtype=np.float64)
                    radial = label_position - origin
                    radial_norm = float(np.linalg.norm(radial))
                    if radial_norm > 1.0e-12:
                        label_position = label_position + radial / radial_norm * max(
                            0.65, self._reciprocal_node_glyph_radius_mm * 2.8
                        )
                    label_actor.SetPosition(*map(float, label_position))
                    label_actor.SetVisibility(1)
                except (StopIteration, IndexError, AttributeError):
                    label_actor.SetVisibility(0)

        self._update_reciprocal_node_depth_cue(force=True)
        self._update_reciprocal_occlusion(force=True)
        if active is None:
            return None
        try:
            active_index = next(
                i for i, node in enumerate(self._reciprocal_nodes) if node.hkl == active
            )
        except StopIteration:
            return None
        return self.reciprocal_node_hover_info(active_index)

    def _on_reciprocal_camera_modified(self, _caller=None, _event=None) -> None:
        """Throttle the optional atmospheric depth cue during camera drags."""
        if self._finalized or not self._reciprocal_space_options.get("depth_cue_enabled", False):
            return
        self._update_reciprocal_node_depth_cue(force=False)

    def _update_reciprocal_node_depth_cue(self, *, force: bool = False) -> None:
        """Attenuate colour and alpha smoothly with camera-space depth only."""
        polydata = getattr(self, "_reciprocal_polydata", None)
        positions = getattr(self, "_reciprocal_node_positions_lab_mm", ())
        if polydata is None or not positions:
            return
        now = time.monotonic()
        if not force and now - float(getattr(self, "_reciprocal_depth_last_update", 0.0)) < (1.0 / 30.0):
            return
        self._reciprocal_depth_last_update = now
        scalars = polydata.GetPointData().GetScalars()
        if scalars is None:
            return
        options = normalize_reciprocal_space_options(self._reciprocal_space_options)
        strength = float(options["depth_cue_strength"]) if options["depth_cue_enabled"] else 0.0
        base_rgb = getattr(self, "_reciprocal_node_base_rgb", ())
        if not base_rgb or len(base_rgb) != len(positions):
            base_rgb = tuple((165, 176, 181) for _ in positions)
        camera = self._renderer.GetActiveCamera()
        camera_position = np.asarray(camera.GetPosition(), dtype=float)
        direction = np.asarray(camera.GetFocalPoint(), dtype=float) - camera_position
        norm = float(np.linalg.norm(direction))
        if norm <= 1.0e-12:
            return
        direction /= norm
        depths = np.asarray([float(np.dot(np.asarray(p, dtype=float) - camera_position, direction))
                             for p in positions], dtype=float)
        low, high = float(np.min(depths)), float(np.max(depths))
        span = max(high - low, 1.0e-9)
        background_hex = self._get_theme_color("canvas")
        background = np.asarray(tuple(int(background_hex[i:i + 2], 16) for i in (1, 3, 5)), dtype=float)
        alpha0 = int(round(255.0 * float(options["node_opacity"])))
        for index, (rgb, depth) in enumerate(zip(base_rgb, depths)):
            t = float(np.clip((depth - low) / span, 0.0, 1.0))
            attenuation = 1.0 - 0.72 * strength * t
            colour = np.asarray(rgb, dtype=float) * attenuation + background * (1.0 - attenuation)
            alpha = int(round(alpha0 * (1.0 - 0.58 * strength * t)))
            if self._reciprocal_nodes[index].hkl in set(getattr(self, "_selected_reciprocal_hkls", ())):
                colour = np.asarray(tuple(int(options["selected_node_color"][i:i + 2], 16)
                                          for i in (1, 3, 5)), dtype=float)
                alpha = 255
            scalars.SetTuple4(index, int(round(colour[0])), int(round(colour[1])),
                              int(round(colour[2])), alpha)
        scalars.Modified()
        polydata.Modified()

    def _update_reciprocal_occlusion(self, _caller=None, _event=None, *, force: bool = False) -> None:
        """Refresh the optional hollow-node layer at a bounded rate (≤10 Hz)."""
        occluded_renderer = getattr(self, "_occluded_renderer", None)
        if getattr(self, "_finalized", False) or not self._reciprocal_space_options.get("show_occluded_nodes", False):
            if occluded_renderer is not None:
                occluded_renderer.SetDraw(0)
            return
        now = time.monotonic()
        if not force and now - float(getattr(self, "_reciprocal_occlusion_last_update", 0.0)) < 0.10:
            return
        self._reciprocal_occlusion_last_update = now
        locator = getattr(self, "_reciprocal_occlusion_locator", None)
        ghost_polydata = getattr(self, "_reciprocal_ghost_polydata", None)
        ghost_actors = getattr(self, "_reciprocal_ghost_actors", ())
        positions = getattr(self, "_reciprocal_node_positions_lab_mm", ())
        if locator is None or ghost_polydata is None or not ghost_actors or not positions:
            for actor in ghost_actors:
                actor.SetVisibility(0)
            if occluded_renderer is not None:
                occluded_renderer.SetDraw(0)
            return
        try:
            camera_position = np.asarray(self._renderer.GetActiveCamera().GetPosition(), dtype=np.float64)
            width, height = self._render_window.GetSize()
            hidden: list[int] = []
            points = self._reciprocal_occlusion_points
            cell_ids = self._reciprocal_occlusion_cell_ids
            for index, position in enumerate(positions):
                p = tuple(float(v) for v in position)
                self._renderer.SetWorldPoint(p[0], p[1], p[2], 1.0)
                self._renderer.WorldToDisplay()
                display = self._renderer.GetDisplayPoint()
                if not (0.0 <= float(display[0]) < width and
                        0.0 <= float(display[1]) < height and
                        0.0 <= float(display[2]) <= 1.0):
                    continue
                target = np.asarray(p, dtype=np.float64)
                target_distance = float(np.linalg.norm(target - camera_position))
                if target_distance <= 1.0e-9:
                    continue
                points.Reset(); cell_ids.Reset()
                count = locator.IntersectWithLine(
                    tuple(map(float, camera_position)), p, 1.0e-7, points, cell_ids,
                )
                if int(count) <= 0:
                    continue
                for hit_index in range(points.GetNumberOfPoints()):
                    hit_distance = float(np.linalg.norm(
                        np.asarray(points.GetPoint(hit_index), dtype=np.float64) - camera_position
                    ))
                    if hit_distance < target_distance - max(1.0e-4, target_distance * 1.0e-7):
                        hidden.append(index)
                        break

            ghost_points = ghost_polydata.GetPoints()
            ghost_vertices = ghost_polydata.GetVerts()
            ghost_scalars = ghost_polydata.GetPointData().GetScalars()
            ghost_points.Reset()
            ghost_vertices.Reset()
            ghost_scalars.Reset()
            options = normalize_reciprocal_space_options(self._reciprocal_space_options)
            hidden_opacity = float(options["occluded_opacity"])
            ghost_colour = options["occluded_node_color"]
            ghost_rgb_base = np.asarray(
                tuple(int(ghost_colour[i:i + 2], 16) for i in (1, 3, 5)), dtype=np.float64,
            )
            camera = self._renderer.GetActiveCamera()
            view_direction = np.asarray(camera.GetFocalPoint(), dtype=np.float64) - camera_position
            view_norm = float(np.linalg.norm(view_direction))
            if view_norm > 1.0e-12:
                view_direction /= view_norm
            all_depths = np.asarray([
                float(np.dot(np.asarray(p, dtype=np.float64) - camera_position, view_direction))
                for p in positions
            ], dtype=np.float64)
            low_depth = float(np.min(all_depths))
            depth_span = max(float(np.max(all_depths)) - low_depth, 1.0e-9)
            background_hex = self._get_theme_color("canvas")
            background_rgb = np.asarray(
                tuple(int(background_hex[i:i + 2], 16) for i in (1, 3, 5)), dtype=np.float64,
            )
            depth_strength = float(options["depth_cue_strength"]) if options["depth_cue_enabled"] else 0.0
            for output_index, node_index in enumerate(hidden):
                point = np.asarray(positions[node_index], dtype=np.float64)
                ghost_points.InsertNextPoint(*map(float, point))
                ghost_vertices.InsertNextCell(1)
                ghost_vertices.InsertCellPoint(output_index)
                depth_t = float(np.clip((all_depths[node_index] - low_depth) / depth_span, 0.0, 1.0))
                attenuation = 1.0 - 0.72 * depth_strength * depth_t
                rgb = ghost_rgb_base * attenuation + background_rgb * (1.0 - attenuation)
                alpha = int(round(255.0 * (1.0 - 0.58 * depth_strength * depth_t)))
                if self._reciprocal_nodes[node_index].hkl in set(getattr(self, "_selected_reciprocal_hkls", ())):
                    selected_hex = options["selected_node_color"]
                    rgb = np.asarray(
                        tuple(int(selected_hex[i:i + 2], 16) for i in (1, 3, 5)),
                        dtype=np.float64,
                    )
                    alpha = 255
                ghost_scalars.InsertNextTuple4(
                    int(round(rgb[0])), int(round(rgb[1])), int(round(rgb[2])), alpha,
                )
            ghost_points.Modified(); ghost_vertices.Modified(); ghost_scalars.Modified()
            ghost_polydata.Modified()
            for actor in ghost_actors:
                actor.GetProperty().SetOpacity(hidden_opacity)
                actor.SetVisibility(1 if hidden else 0)
            if occluded_renderer is not None:
                occluded_renderer.SetDraw(1 if hidden else 0)
        except Exception:
            # This optional treatment must never compromise the primary scene.
            for actor in ghost_actors:
                try:
                    actor.SetVisibility(0)
                except Exception:
                    pass

    def reciprocal_node_hover_info(self, node_index: int) -> dict | None:
        """Return node metadata plus a cached, on-demand ψ/ω recommendation."""
        if not 0 <= int(node_index) < len(self._reciprocal_nodes) or self._geometry is None:
            return None
        node = self._reciprocal_nodes[int(node_index)]
        info = {
            "hkl": node.hkl,
            "g_magnitude_Ainv": node.g_magnitude_Ainv,
            "d_spacing_A": node.d_spacing_A,
            "ewald_signed_distance_Ainv": node.ewald_signed_distance_Ainv,
            "ewald_relative_residual": node.ewald_relative_residual,
            "is_on_ewald": node.is_on_ewald_with_scene_tolerance,
            "is_configured_reflection": node.is_configured_reflection,
            "is_occluded_by_hardware": False,
            "display_position_lab_mm": (
                self._reciprocal_node_positions_lab_mm[int(node_index)]
                if int(node_index) < len(self._reciprocal_node_positions_lab_mm) else None
            ),
            "display_scale_mm_per_Ainv": self._reciprocal_display_scale_mm_per_Ainv,
            "scene_revision": int(getattr(self, "_scene_revision", 0)),
            "motor_guidance": None,
            "guidance_error": None,
        }
        if (self._reciprocal_space_options.get("show_occluded_nodes", False)
                and int(node_index) < len(self._reciprocal_node_positions_lab_mm)):
            info["is_occluded_by_hardware"] = self._node_is_occluded_by_hardware(
                self._reciprocal_node_positions_lab_mm[int(node_index)]
            )
        if not self._geometry.diffraction_enabled:
            return info
        key = (node.hkl, float(self._geometry.psi_deg), float(self._geometry.omega_deg),
               float(self._geometry.diffraction_wavelength_A),
               float(self._geometry.diffraction_azimuth_deg))
        guidance = self._guidance_cache.get(key)
        if guidance is None:
            try:
                guidance = calculate_reflection_motor_guidance(self._geometry, node.hkl)
            except (TypeError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
                info["guidance_error"] = str(exc)
            else:
                self._guidance_cache[key] = guidance
                self._guidance_cache.move_to_end(key)
                while len(self._guidance_cache) > 64:
                    self._guidance_cache.popitem(last=False)
        if guidance is not None:
            info["motor_guidance"] = guidance
        return info

    def selected_reciprocal_node_info(self) -> dict | None:
        """Refresh active-node guidance after pose/range changes.

        If a user reduces the HKL range, retain still-present Ctrl-selected nodes
        and promote the last remaining one to active rather than leaving a stale
        selection count or a motor action with no corresponding node.
        """
        available = {node.hkl for node in self._reciprocal_nodes}
        selected = tuple(
            hkl for hkl in getattr(self, "_selected_reciprocal_hkls", ())
            if hkl in available
        )
        active = getattr(self, "_selected_reciprocal_hkl", None)
        if active not in selected:
            active = selected[-1] if selected else None
        self._selected_reciprocal_hkls = selected
        self._selected_reciprocal_hkl = active
        if active is None:
            return None
        index = next(i for i, node in enumerate(self._reciprocal_nodes) if node.hkl == active)
        return self.reciprocal_node_hover_info(index)

    def set_sample_visible(self, visible: bool) -> None:
        """Show or hide only the specimen mesh in both the main and detail views.

        The sample carrier/table, diffraction planes, beams and all other actors
        remain untouched. Visibility is persistent across transactional scene
        rebuilds and does not mutate the scientific geometry.
        """
        if getattr(self, "_finalized", False):
            return
        self._sample_visible = bool(visible)
        for actor in tuple(getattr(self, "_sample_actors", ())):
            try:
                actor.SetVisibility(1 if self._sample_visible else 0)
            except (AttributeError, RuntimeError):
                continue
        try:
            self._render_window.Render()
        except (AttributeError, RuntimeError):
            pass

    def commit(self, prepared, *, preserve_camera: bool = True) -> None:
        """Atomically replace the mechanical scene and its scientific overlays.

        The mechanical view, specimen detail and reciprocal-space constellation are
        committed as one transaction. Reciprocal actors share the primary renderer
        and its depth buffer. If any part fails, the previous full scene is restored.
        """
        if getattr(self, "_finalized", False):
            raise RuntimeError("Нельзя фиксировать изменения в завершённой VTK-сцене.")
        if not prepared or not isinstance(prepared, dict):
            raise TypeError("VTK scene preparation payload is invalid")

        old_actors = list(self._actors)
        old_detail_actors = list(self._detail_actors)
        old_sample_actors = list(self._sample_actors)
        old_reciprocal_actors = list(self._reciprocal_actors)
        old_ghost_actors = list(self._reciprocal_ghost_actors)
        old_visibility = [(actor, int(actor.GetVisibility())) for actor in old_actors]
        old_detail_visibility = [
            (actor, int(actor.GetVisibility())) for actor in old_detail_actors
        ]
        old_reciprocal_visibility = [
            (actor, int(actor.GetVisibility())) for actor in old_reciprocal_actors
        ]
        old_ghost_visibility = [(actor, int(actor.GetVisibility())) for actor in old_ghost_actors]
        old_camera = self._capture_camera_state() if self._scene_data is not None else None
        # Reciprocal actors are part of the mechanical renderer, not a second view.
        old_caption_actor = self._caption_actor
        old_detail_caption_actor = self._detail_caption_actor
        old_reciprocal_caption = self._reciprocal_caption_actor
        old_reciprocal_caption_visibility = (
            int(old_reciprocal_caption.GetVisibility())
            if old_reciprocal_caption is not None else None
        )
        old_reciprocal_state = (
            self._reciprocal_snapshot, self._reciprocal_nodes,
            self._reciprocal_polydata, self._reciprocal_node_actor,
            self._reciprocal_caption_actor,
            self._reciprocal_display_scale_mm_per_Ainv,
            self._reciprocal_display_origin_lab_mm,
            self._reciprocal_node_positions_lab_mm,
            self._reciprocal_selection_source, self._reciprocal_selection_actor,
            self._reciprocal_selection_label_actor,
            self._reciprocal_occlusion_locator,
            self._reciprocal_occlusion_polydata, self._reciprocal_ghost_polydata,
            self._reciprocal_ghost_actors,
            self._reciprocal_node_base_rgb, self._reciprocal_node_glyph_radius_mm,
        )
        old_scene = (
            self._scene_data, self._geometry, self._theme, self._cube_axes,
            self._caption_actor, self._detail_caption_actor,
            self._initial_camera_direction,
        )
        old_background = tuple(self._renderer.GetBackground())
        old_detail_background = tuple(self._detail_renderer.GetBackground())
        old_detail_background_alpha = float(self._detail_renderer.GetBackgroundAlpha())
        old_detail_draw = int(self._detail_renderer.GetDraw())
        old_occluded_draw = int(self._occluded_renderer.GetDraw())
        new_actors = list(prepared["actors"])
        new_detail_actors = list(prepared.get("detail_actors", ()))
        new_sample_actors = list(prepared.get("sample_actors", ()))
        reciprocal = prepared.get("reciprocal") or {}
        new_reciprocal_actors = list(reciprocal.get("actors", ()))
        new_reciprocal_caption = reciprocal.get("caption")
        new_ghost_actors = list(reciprocal.get("ghost_actors", ()))
        added_main = []
        added_detail = []
        added_reciprocal = []
        added_ghost = []
        try:
            for actor in old_actors:
                actor.SetVisibility(0)
            for actor in old_detail_actors:
                actor.SetVisibility(0)
            for actor in old_reciprocal_actors:
                actor.SetVisibility(0)
            for actor in old_ghost_actors:
                actor.SetVisibility(0)
            if old_reciprocal_caption is not None:
                old_reciprocal_caption.SetVisibility(0)

            for actor in new_actors:
                if actor is prepared["caption"]:
                    self._renderer.AddViewProp(actor)
                else:
                    self._renderer.AddActor(actor)
                added_main.append(actor)

            detail_caption = prepared.get("detail_caption")
            for actor in new_detail_actors:
                if actor is detail_caption:
                    self._detail_renderer.AddViewProp(actor)
                else:
                    self._detail_renderer.AddActor(actor)
                added_detail.append(actor)

            for actor in new_sample_actors:
                actor.SetVisibility(1 if self._sample_visible else 0)

            for actor in new_reciprocal_actors:
                self._renderer.AddActor(actor)
                added_reciprocal.append(actor)
            for actor in new_ghost_actors:
                self._occluded_renderer.AddActor(actor)
                added_ghost.append(actor)
            if new_reciprocal_caption is not None:
                self._renderer.AddViewProp(new_reciprocal_caption)

            self._actors = new_actors
            self._detail_actors = new_detail_actors
            self._sample_actors = new_sample_actors
            self._scene_data = prepared["data"]
            self._geometry = prepared["geometry"]
            self._theme = prepared["theme"]
            self._cube_axes = prepared["cube_axes"]
            self._caption_actor = prepared["caption"]
            self._detail_caption_actor = prepared.get("detail_caption")
            self._reciprocal_actors = new_reciprocal_actors
            self._reciprocal_caption_actor = new_reciprocal_caption
            self._reciprocal_snapshot = reciprocal.get("snapshot")
            self._reciprocal_nodes = (
                self._reciprocal_snapshot.nodes if self._reciprocal_snapshot is not None else ()
            )
            self._reciprocal_polydata = reciprocal.get("polydata")
            self._reciprocal_node_actor = reciprocal.get("node_actor")
            self._reciprocal_node_point_picker.InitializePickList()
            if self._reciprocal_node_actor is not None:
                self._reciprocal_node_point_picker.AddPickList(self._reciprocal_node_actor)
            self._reciprocal_selection_source = reciprocal.get("selection_source")
            self._reciprocal_selection_actor = reciprocal.get("selection_actor")
            self._reciprocal_selection_label_actor = reciprocal.get("selection_label_actor")
            self._reciprocal_occlusion_locator = reciprocal.get("occlusion_locator")
            self._reciprocal_occlusion_polydata = reciprocal.get("occlusion_polydata")
            self._reciprocal_ghost_polydata = reciprocal.get("ghost_polydata")
            self._reciprocal_ghost_actors = new_ghost_actors
            self._reciprocal_occlusion_last_update = 0.0
            self._reciprocal_node_base_rgb = tuple(reciprocal.get("node_base_rgb", ()))
            self._reciprocal_node_glyph_radius_mm = float(reciprocal.get("node_glyph_radius_mm", 0.0))
            self._reciprocal_display_scale_mm_per_Ainv = float(
                reciprocal.get("display_scale_mm_per_Ainv", 0.0)
            )
            display_origin = reciprocal.get("display_origin_lab_mm")
            self._reciprocal_display_origin_lab_mm = (
                tuple(float(v) for v in display_origin) if display_origin is not None
                else (0.0, 0.0, 0.0)
            )
            self._reciprocal_node_positions_lab_mm = tuple(
                tuple(float(v) for v in row)
                for row in reciprocal.get("node_positions_lab_mm", ())
            )
            self._guidance_cache.clear()
            self._initial_camera_direction = self._scene_data.initial_camera_direction
            canvas_color = _rgb(self._get_theme_color("canvas"))
            self._renderer.SetBackground(*canvas_color)
            self._detail_renderer.SetBackground(*canvas_color)
            self._detail_renderer.SetBackgroundAlpha(0.96)
            self._detail_renderer.SetDraw(1 if prepared.get("detail_active", False) else 0)
            self._occluded_renderer.SetBackgroundAlpha(0.0)
            self._occluded_renderer.SetActiveCamera(self._renderer.GetActiveCamera())
            # Start disabled even when ghost props exist. The synchronous
            # visibility pass below enables this layer only if there are hidden
            # nodes to draw; an empty depth-clearing layer must never degrade
            # the ordinary instrument render.
            self._occluded_renderer.SetDraw(0)
            detail_bounds = self._scene_data.detail_bounds
            if detail_bounds is not None:
                self._set_detail_camera(detail_bounds)

            if preserve_camera and old_camera is not None:
                self._restore_camera_state(old_camera, self._scene_data.bounds)
            else:
                self._set_initial_camera()
            self._renderer.ResetCameraClippingRange()
            self._update_reciprocal_occlusion(force=True)
            self._render_window.Render()
        except Exception:
            for actor in added_main:
                try:
                    if actor is prepared.get("caption"):
                        self._renderer.RemoveViewProp(actor)
                    else:
                        self._renderer.RemoveActor(actor)
                except Exception:
                    pass
            for actor in added_detail:
                try:
                    if actor is prepared.get("detail_caption"):
                        self._detail_renderer.RemoveViewProp(actor)
                    else:
                        self._detail_renderer.RemoveActor(actor)
                except Exception:
                    pass
            for actor in added_reciprocal:
                try:
                    self._renderer.RemoveActor(actor)
                except Exception:
                    pass
            for actor in added_ghost:
                try:
                    self._occluded_renderer.RemoveActor(actor)
                except Exception:
                    pass
            if new_reciprocal_caption is not None:
                try:
                    self._renderer.RemoveViewProp(new_reciprocal_caption)
                except Exception:
                    pass
            (
                self._scene_data, self._geometry, self._theme, self._cube_axes,
                self._caption_actor, self._detail_caption_actor,
                self._initial_camera_direction,
            ) = old_scene
            (
                self._reciprocal_snapshot, self._reciprocal_nodes,
                self._reciprocal_polydata, self._reciprocal_node_actor,
                self._reciprocal_caption_actor,
                self._reciprocal_display_scale_mm_per_Ainv,
                self._reciprocal_display_origin_lab_mm,
                self._reciprocal_node_positions_lab_mm,
                self._reciprocal_selection_source, self._reciprocal_selection_actor,
                self._reciprocal_selection_label_actor,
                self._reciprocal_occlusion_locator,
                self._reciprocal_occlusion_polydata, self._reciprocal_ghost_polydata,
                self._reciprocal_ghost_actors,
                self._reciprocal_node_base_rgb, self._reciprocal_node_glyph_radius_mm,
            ) = old_reciprocal_state
            try:
                self._reciprocal_node_point_picker.InitializePickList()
                if self._reciprocal_node_actor is not None:
                    self._reciprocal_node_point_picker.AddPickList(self._reciprocal_node_actor)
            except Exception:
                pass
            self._actors = old_actors
            self._detail_actors = old_detail_actors
            self._sample_actors = old_sample_actors
            self._reciprocal_actors = old_reciprocal_actors
            self._reciprocal_ghost_actors = old_ghost_actors
            self._renderer.SetBackground(*old_background)
            self._detail_renderer.SetBackground(*old_detail_background)
            self._detail_renderer.SetBackgroundAlpha(old_detail_background_alpha)
            self._detail_renderer.SetDraw(old_detail_draw)
            self._occluded_renderer.SetDraw(old_occluded_draw)
            if old_reciprocal_caption is not None and old_reciprocal_caption_visibility is not None:
                try:
                    old_reciprocal_caption.SetVisibility(old_reciprocal_caption_visibility)
                except Exception:
                    pass
            for actor, visibility in (*old_visibility, *old_detail_visibility,
                                      *old_reciprocal_visibility, *old_ghost_visibility):
                try:
                    actor.SetVisibility(visibility)
                except Exception:
                    pass
            if old_camera is not None and self._scene_data is not None:
                self._restore_camera_state(old_camera, self._scene_data.bounds)
            if self._scene_data is not None and self._scene_data.detail_bounds is not None:
                self._set_detail_camera(self._scene_data.detail_bounds)
            self._renderer.ResetCameraClippingRange()
            try:
                self._render_window.Render()
            except Exception:
                pass
            raise

        # The replacement has rendered successfully; now release hidden actors.
        for actor in old_actors:
            if actor is old_caption_actor:
                self._renderer.RemoveViewProp(actor)
            else:
                self._renderer.RemoveActor(actor)
        for actor in old_detail_actors:
            if actor is old_detail_caption_actor:
                self._detail_renderer.RemoveViewProp(actor)
            else:
                self._detail_renderer.RemoveActor(actor)
        for actor in old_reciprocal_actors:
            self._renderer.RemoveActor(actor)
        for actor in old_ghost_actors:
            self._occluded_renderer.RemoveActor(actor)
        if old_reciprocal_caption is not None:
            self._renderer.RemoveViewProp(old_reciprocal_caption)
        self._scene_revision = int(getattr(self, "_scene_revision", 0)) + 1

    def _set_detail_camera(self, bounds) -> None:
        """Frame the local specimen and its planes in the fixed detail viewport."""
        camera = self._detail_renderer.GetActiveCamera()
        low = np.asarray((bounds[0], bounds[2], bounds[4]), dtype=float)
        high = np.asarray((bounds[1], bounds[3], bounds[5]), dtype=float)
        focal = 0.5 * (low + high)
        span = max(float(np.max(high - low)), 1.0)
        direction = np.asarray((1.7, -2.3, 1.6), dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1.0e-12)
        camera.SetFocalPoint(*map(float, focal))
        camera.SetPosition(*map(float, focal + direction * span * 3.2))
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.SetViewAngle(28.0)
        camera.SetParallelProjection(1)
        camera.SetParallelScale(0.67 * span)
        self._detail_renderer.ResetCameraClippingRange(*map(float, bounds))

    def update_geometry(self, geometry) -> None:
        self.commit(self.prepare(geometry, self._theme), preserve_camera=True)

    def apply_theme(self, theme: str) -> None:
        self.commit(self.prepare(self._geometry, theme), preserve_camera=True)

    def _get_theme_color(self, key: str) -> str:
        from roc_mcs.gui.instrument_kinematics.plotting import _plot_theme
        return _plot_theme(self._theme)[key]

    def _poly_actor(self, polygons, color: str, *, opacity=1.0,
                    ambient=0.22, diffuse=0.74, specular=0.12):
        vtk = self._vtk
        points = vtk["vtkPoints"]()
        cells = vtk["vtkCellArray"]()
        for polygon in polygons:
            points_in_cell = []
            for point in polygon:
                points_in_cell.append(points.InsertNextPoint(*map(float, point)))
            cells.InsertNextCell(len(points_in_cell))
            for point_id in points_in_cell:
                cells.InsertCellPoint(point_id)
        polydata = vtk["vtkPolyData"]()
        polydata.SetPoints(points)
        polydata.SetPolys(cells)
        normals = vtk["vtkPolyDataNormals"]()
        normals.SetInputData(polydata)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.SplittingOff()
        normals.Update()
        mapper = vtk["vtkPolyDataMapper"]()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtk["vtkActor"]()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*_rgb(color))
        prop.SetOpacity(float(opacity))
        prop.SetAmbient(float(ambient))
        prop.SetDiffuse(float(diffuse))
        prop.SetSpecular(float(specular))
        prop.SetSpecularPower(24.0)
        prop.SetInterpolationToPhong()
        prop.BackfaceCullingOff()
        prop.FrontfaceCullingOff()
        return actor

    def _line_actor(self, paths, color: str, *, width=1.0, opacity=1.0):
        points = self._vtk["vtkPoints"]()
        cells = self._vtk["vtkCellArray"]()
        for path in paths:
            ids = [points.InsertNextPoint(*map(float, point)) for point in path]
            cells.InsertNextCell(len(ids))
            for point_id in ids:
                cells.InsertCellPoint(point_id)
        polydata = self._vtk["vtkPolyData"]()
        polydata.SetPoints(points)
        polydata.SetLines(cells)
        mapper = self._vtk["vtkPolyDataMapper"]()
        mapper.SetInputData(polydata)
        actor = self._vtk["vtkActor"]()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*_rgb(color))
        prop.SetLineWidth(float(width))
        prop.SetOpacity(float(opacity))
        prop.SetRenderLinesAsTubes(True)
        prop.SetLighting(False)
        return actor

    def _sphere_actor(self, point, radius: float, color: str, *, opacity: float = 1.0):
        source = self._vtk["vtkSphereSource"]()
        source.SetCenter(*map(float, point))
        source.SetRadius(max(0.15, float(radius)))
        source.SetThetaResolution(16)
        source.SetPhiResolution(12)
        mapper = self._vtk["vtkPolyDataMapper"]()
        mapper.SetInputConnection(source.GetOutputPort())
        actor = self._vtk["vtkActor"]()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*_rgb(color))
        actor.GetProperty().SetAmbient(0.30)
        actor.GetProperty().SetDiffuse(0.70)
        actor.GetProperty().SetOpacity(float(max(0.0, min(1.0, opacity))))
        return actor

    def _label_actor(self, point, label: str, color: str, *, font_size=12):
        actor = self._vtk["vtkBillboardTextActor3D"]()
        actor.SetInput(str(label))
        actor.SetPosition(*map(float, point))
        prop = actor.GetTextProperty()
        prop.SetFontFamilyToArial()
        prop.SetFontSize(int(font_size))
        prop.SetColor(*_rgb(color))
        prop.SetBold(False)
        prop.SetShadow(False)
        return actor

    def _set_initial_camera(self, *, preserve_projection: bool = False):
        camera = self._renderer.GetActiveCamera()
        parallel_projection = bool(camera.GetParallelProjection())
        bounds = self._scene_data.bounds
        low = np.asarray((bounds[0], bounds[2], bounds[4]), dtype=float)
        high = np.asarray((bounds[1], bounds[3], bounds[5]), dtype=float)
        focal = 0.5 * (low + high)
        span = max(float(np.linalg.norm(high - low)), 1.0)
        direction = np.asarray(self._initial_camera_direction, dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        camera.SetFocalPoint(*map(float, focal))
        camera.SetPosition(*map(float, focal + direction * (span * 1.85)))
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.SetViewAngle(30.0)
        if preserve_projection and parallel_projection:
            camera.ParallelProjectionOn()
            camera.SetParallelScale(max(span * 0.50, 1.0))
        else:
            camera.ParallelProjectionOff()
        self._renderer.ResetCameraClippingRange()

    def _capture_camera_state(self):
        camera = self._renderer.GetActiveCamera()
        position = np.asarray(camera.GetPosition(), dtype=float)
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        direction = position - focal
        distance = max(float(np.linalg.norm(direction)), 1e-9)
        direction /= distance
        bounds = self._scene_data.bounds
        low = np.asarray((bounds[0], bounds[2], bounds[4]), dtype=float)
        high = np.asarray((bounds[1], bounds[3], bounds[5]), dtype=float)
        extents = np.maximum(high - low, 1.0e-9)
        span = max(float(np.linalg.norm(extents)), 1.0)
        return {
            "direction": direction,
            "view_up": np.asarray(camera.GetViewUp(), dtype=float),
            "distance_ratio": distance / span,
            "view_angle": float(camera.GetViewAngle()),
            "parallel": bool(camera.GetParallelProjection()),
            "parallel_scale_ratio": float(camera.GetParallelScale()) / span,
            # Preserve a deliberate pan when geometry is recomputed. Fractions
            # may lie outside [0, 1]; that is valid for a user-panned camera.
            "focal_fraction": (focal - low) / extents,
        }

    def _restore_camera_state(self, state, bounds):
        camera = self._renderer.GetActiveCamera()
        low = np.asarray((bounds[0], bounds[2], bounds[4]), dtype=float)
        high = np.asarray((bounds[1], bounds[3], bounds[5]), dtype=float)
        extents = np.maximum(high - low, 1.0e-9)
        fraction = state.get("focal_fraction")
        focal = (low + np.asarray(fraction, dtype=float) * extents
                 if fraction is not None else 0.5 * (low + high))
        span = max(float(np.linalg.norm(high - low)), 1.0)
        distance = max(1e-6, state["distance_ratio"] * span)
        direction = np.asarray(state["direction"], dtype=float)
        camera.SetFocalPoint(*map(float, focal))
        camera.SetPosition(*map(float, focal + direction * distance))
        camera.SetViewUp(*map(float, state["view_up"]))
        camera.SetViewAngle(state["view_angle"])
        if state["parallel"]:
            camera.ParallelProjectionOn()
            camera.SetParallelScale(max(1e-6, state["parallel_scale_ratio"] * span))
        else:
            camera.ParallelProjectionOff()
        self._renderer.ResetCameraClippingRange()

    def fit_view(self) -> None:
        if self._scene_data is None:
            return
        self._set_initial_camera(preserve_projection=True)
        self._render_window.Render()

    def set_camera_axis(self, axis: str, polarity: int = 1) -> None:
        axis = str(axis).lower()
        if axis not in {"x", "y", "z"}:
            raise ValueError("Camera axis must be x, y or z")
        camera = self._renderer.GetActiveCamera()
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        position = np.asarray(camera.GetPosition(), dtype=float)
        distance = max(float(np.linalg.norm(position - focal)), 1e-6)
        direction = np.zeros(3, dtype=float)
        direction[{"x": 0, "y": 1, "z": 2}[axis]] = 1.0 if int(polarity) >= 0 else -1.0
        world_up = np.asarray((0.0, 1.0, 0.0) if axis == "z" else (0.0, 0.0, 1.0))
        camera.SetPosition(*map(float, focal + direction * distance))
        camera.SetViewUp(*map(float, world_up))
        camera.OrthogonalizeViewUp()
        self._renderer.ResetCameraClippingRange()
        self._render_window.Render()

    def set_isometric_view(self) -> None:
        self._set_initial_camera(preserve_projection=True)
        self._render_window.Render()

    def set_projection(self, perspective: bool) -> None:
        camera = self._renderer.GetActiveCamera()
        if perspective:
            camera.ParallelProjectionOff()
        else:
            distance = max(float(np.linalg.norm(
                np.asarray(camera.GetPosition()) - np.asarray(camera.GetFocalPoint())
            )), 1e-6)
            camera.ParallelProjectionOn()
            camera.SetParallelScale(distance * math.tan(math.radians(camera.GetViewAngle()) * 0.5))
        self._renderer.ResetCameraClippingRange()
        self._render_window.Render()

    def finalize(self) -> None:
        """Idempotently detach every VTK prop/renderer before the Qt GL widget dies."""
        if getattr(self, "_finalized", False):
            return
        self._finalized = True

        axes_widget, self._axes_widget = self._axes_widget, None
        if axes_widget is not None:
            try:
                axes_widget.SetEnabled(0)
            except Exception:
                pass
            try:
                axes_widget.SetInteractor(None)
            except Exception:
                pass

        main_renderer = self._renderer
        detail_renderer = self._detail_renderer
        try:
            self._reciprocal_node_point_picker.InitializePickList()
        except Exception:
            pass
        occluded_renderer = self._occluded_renderer
        try:
            if self._reciprocal_occlusion_observer_id is not None:
                main_renderer.RemoveObserver(self._reciprocal_occlusion_observer_id)
        except Exception:
            pass
        try:
            if self._reciprocal_camera_observer_id is not None:
                main_renderer.GetActiveCamera().RemoveObserver(self._reciprocal_camera_observer_id)
        except Exception:
            pass
        for actor in tuple(self._actors):
            try:
                if actor is self._caption_actor:
                    main_renderer.RemoveViewProp(actor)
                else:
                    main_renderer.RemoveActor(actor)
            except Exception:
                pass
        for actor in tuple(self._detail_actors):
            try:
                if actor is self._detail_caption_actor:
                    detail_renderer.RemoveViewProp(actor)
                else:
                    detail_renderer.RemoveActor(actor)
            except Exception:
                pass
        for actor in tuple(self._reciprocal_actors):
            try:
                main_renderer.RemoveActor(actor)
            except Exception:
                pass
        if self._reciprocal_caption_actor is not None:
            try:
                main_renderer.RemoveViewProp(self._reciprocal_caption_actor)
            except Exception:
                pass
        for actor in tuple(self._reciprocal_ghost_actors):
            try:
                occluded_renderer.RemoveActor(actor)
            except Exception:
                pass
        self._actors.clear()
        self._detail_actors.clear()
        self._sample_actors.clear()
        self._reciprocal_actors.clear()
        self._reciprocal_ghost_actors.clear()
        self._reciprocal_occlusion_locator = None
        self._reciprocal_occlusion_polydata = None
        self._reciprocal_ghost_polydata = None
        self._guidance_cache.clear()

        try:
            if detail_renderer is not None:
                detail_renderer.SetDraw(0)
            if occluded_renderer is not None:
                occluded_renderer.SetDraw(0)
        except Exception:
            pass
        render_window = self._render_window
        if render_window is not None:
            for renderer in (detail_renderer, occluded_renderer, main_renderer):
                if renderer is None:
                    continue
                try:
                    render_window.RemoveRenderer(renderer)
                except Exception:
                    pass

        self._scene_data = None
        self._geometry = None
        self._caption_actor = None
        self._detail_caption_actor = None
        self._reciprocal_caption_actor = None
        self._reciprocal_node_actor = None
        self._reciprocal_node_point_picker = None
        self._reciprocal_polydata = None
        self._reciprocal_snapshot = None
        self._reciprocal_nodes = ()
        self._reciprocal_node_positions_lab_mm = ()
        self._cube_axes = None
        self._renderer = None
        self._detail_renderer = None
        self._interactor = None
        self._render_window = None

