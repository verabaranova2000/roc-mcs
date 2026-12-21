"""Opaque instrument surfaces used for outgoing-beam shadow calculations.

The returned polygons are physical surface facets in LAB coordinates.  They
are intentionally independent of any renderer, so the same intersection
results are used by the Matplotlib and VTK views.  Additional instrument parts
can be registered here without changing the ray-clipping algorithm.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .instrument_kinematics import nominal_points, table_vertices, transform_points
from .instrument_support_geometry import support_assembly_dimensions

_BOX_FACES = (
    (0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
    (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
)


def _append_box_faces(target: list[np.ndarray], vertices: np.ndarray) -> None:
    box = np.asarray(vertices, dtype=np.float64)
    target.extend(box[list(face)] for face in _BOX_FACES)


def _append_cylinder(
    target: list[np.ndarray], *, geometry, center: np.ndarray, axis_u: np.ndarray,
    axis_v: np.ndarray, axis_n: np.ndarray, radius: float,
    z_bottom: float, z_top: float, segments: int = 48,
    inner_radius: float = 0.0,
) -> None:
    """Append closed polygonal cylinder/annulus surfaces in the moving frame."""
    if radius <= 0.0 or z_top <= z_bottom:
        return
    angles = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    outer_low, outer_high, inner_low, inner_high = [], [], [], []
    for angle in angles:
        radial = math.cos(float(angle)) * axis_u + math.sin(float(angle)) * axis_v
        outer_low.append(center + radius * radial + z_bottom * axis_n)
        outer_high.append(center + radius * radial + z_top * axis_n)
        if inner_radius > 1.0e-10:
            inner_low.append(center + inner_radius * radial + z_bottom * axis_n)
            inner_high.append(center + inner_radius * radial + z_top * axis_n)
    outer_low = transform_points(np.asarray(outer_low), geometry)
    outer_high = transform_points(np.asarray(outer_high), geometry)
    if inner_radius > 1.0e-10:
        inner_low = transform_points(np.asarray(inner_low), geometry)
        inner_high = transform_points(np.asarray(inner_high), geometry)
    else:
        bottom_center = transform_points((center + z_bottom * axis_n).reshape(1, 3), geometry)[0]
        top_center = transform_points((center + z_top * axis_n).reshape(1, 3), geometry)[0]
    for index in range(len(angles)):
        nxt = (index + 1) % len(angles)
        target.append(np.asarray((outer_low[index], outer_low[nxt], outer_high[nxt], outer_high[index])))
        if inner_radius > 1.0e-10:
            target.append(np.asarray((inner_low[nxt], inner_low[index], inner_high[index], inner_high[nxt])))
            target.append(np.asarray((outer_high[index], outer_high[nxt], inner_high[nxt], inner_high[index])))
            target.append(np.asarray((inner_low[index], inner_low[nxt], outer_low[nxt], outer_low[index])))
        else:
            target.append(np.asarray((bottom_center, outer_low[nxt], outer_low[index])))
            target.append(np.asarray((top_center, outer_high[index], outer_high[nxt])))


def build_instrument_occluder_polygons(geometry) -> tuple[np.ndarray, ...]:
    """Build the opaque ring/support/stage surfaces in the current LAB pose.

    This is the single geometry-side source for software ray occlusion.  It
    includes the receiving ring, lower support plate, tabletop, washer stack,
    press tie columns (when visible), and the graduated omega cylinder.  The
    specimen itself and detector sensor are deliberately excluded: diffraction
    starts at the specimen exit surface and terminates at the detector plane.
    """
    geometry.validate()
    q = nominal_points(geometry)
    dims = support_assembly_dimensions(geometry)
    result: list[np.ndarray] = []

    ring_u = np.asarray(q["psi_axis_direction"], dtype=np.float64)
    ring_v = np.asarray(q["table_width_axis"], dtype=np.float64)
    ring_n = np.asarray(q["table_normal"], dtype=np.float64)
    ring_origin = np.asarray(q["sample_seat"], dtype=np.float64)
    ring_center = np.asarray(q["ring_center"], dtype=np.float64)
    ring_x = float(np.dot(ring_center - ring_origin, ring_u))
    ring_center_z = float(np.dot(ring_center - ring_origin, ring_n))
    outer = float(geometry.ring_radius_mm)
    inner = outer - float(geometry.ring_radial_width_mm)
    half_t = 0.5 * float(geometry.ring_axial_thickness_mm)
    half_width = 0.5 * float(dims.ring_mount_width_mm)
    mount_bottom = float(dims.ring_mount_bottom_z_mm)

    def ring_point(axial: float, y_value: float, z_value: float) -> np.ndarray:
        return (ring_origin + (ring_x + float(axial)) * ring_u
                + float(y_value) * ring_v + float(z_value) * ring_n)

    def ring_face(axial: float, profile) -> None:
        poly = np.asarray([ring_point(axial, y, z) for y, z in profile], dtype=float)
        result.append(transform_points(poly, geometry))

    def ring_wall(start, end) -> None:
        y0, z0 = start
        y1, z1 = end
        poly = np.asarray((ring_point(-half_t, y0, z0), ring_point(-half_t, y1, z1),
                           ring_point(+half_t, y1, z1), ring_point(+half_t, y0, z0)))
        result.append(transform_points(poly, geometry))

    # Annular upper arch: both axial faces and the inner/outer cylindrical walls.
    angles = np.linspace(0.0, math.pi, 65)
    outer_arc = [(outer * math.cos(float(a)), ring_center_z + outer * math.sin(float(a))) for a in angles]
    inner_arc = [(inner * math.cos(float(a)), ring_center_z + inner * math.sin(float(a))) for a in angles]
    for axial in (-half_t, +half_t):
        for i in range(len(angles) - 1):
            ring_face(axial, (outer_arc[i], outer_arc[i + 1], inner_arc[i + 1], inner_arc[i]))
    for i in range(len(angles) - 1):
        ring_wall(outer_arc[i], outer_arc[i + 1])
        ring_wall(inner_arc[i], inner_arc[i + 1])
    for side in (-1.0, +1.0):
        yo, yi = side * outer, side * inner
        poly = np.asarray((ring_point(-half_t, yo, ring_center_z), ring_point(-half_t, yi, ring_center_z),
                           ring_point(+half_t, yi, ring_center_z), ring_point(+half_t, yo, ring_center_z)))
        result.append(transform_points(poly, geometry))

    # Rectangular lower mount with the same upper semicircular notch as the renderer.
    notch_y = np.linspace(-inner, inner, 65)
    notch_z = [ring_center_z - math.sqrt(max(0.0, inner * inner - float(y) ** 2)) for y in notch_y]
    for axial in (-half_t, +half_t):
        ring_face(axial, ((-half_width, mount_bottom), (-inner, mount_bottom),
                          (-inner, ring_center_z), (-half_width, ring_center_z)))
        ring_face(axial, ((inner, mount_bottom), (half_width, mount_bottom),
                          (half_width, ring_center_z), (inner, ring_center_z)))
        for i in range(len(notch_y) - 1):
            ring_face(axial, ((notch_y[i], mount_bottom), (notch_y[i + 1], mount_bottom),
                              (notch_y[i + 1], notch_z[i + 1]), (notch_y[i], notch_z[i])))
    for start, end in (
        ((-half_width, mount_bottom), (+half_width, mount_bottom)),
        ((-half_width, mount_bottom), (-half_width, ring_center_z)),
        ((+half_width, mount_bottom), (+half_width, ring_center_z)),
        ((-half_width, ring_center_z), (-inner, ring_center_z)),
        ((+inner, ring_center_z), (+half_width, ring_center_z)),
    ):
        ring_wall(start, end)
    for i in range(len(notch_y) - 1):
        ring_wall((notch_y[i], notch_z[i]), (notch_y[i + 1], notch_z[i + 1]))

    # Fixed lower platform: same chamfered outline and location as the VTK scene.
    seat = np.asarray(q["sample_seat"], dtype=np.float64)
    u = np.asarray(q["table_arm_direction"], dtype=np.float64)
    v = np.asarray(q["table_width_axis"], dtype=np.float64)
    n = np.asarray(q["table_normal"], dtype=np.float64)
    plate_t = float(dims.plate_thickness_mm)
    base_top = -(float(geometry.washer_lower_thickness_mm)
                 + float(geometry.washer_upper_thickness_mm)
                 + float(geometry.table_thickness_mm))
    base_bottom = base_top - plate_t
    half_l, half_w = 0.5 * float(dims.base_platform_length_mm), 0.5 * float(dims.base_platform_width_mm)
    chamfer = min(float(dims.platform_chamfer_mm), 0.24 * min(half_l, half_w))
    outline = np.asarray(((-half_l + chamfer, -half_w), (half_l - chamfer, -half_w),
                          (half_l, -half_w + chamfer), (half_l, half_w - chamfer),
                          (half_l - chamfer, half_w), (-half_l + chamfer, half_w),
                          (-half_l, half_w - chamfer), (-half_l, -half_w + chamfer)))
    lower = transform_points(np.asarray([seat + x * u + y * v + base_bottom * n for x, y in outline]), geometry)
    upper = transform_points(np.asarray([seat + x * u + y * v + base_top * n for x, y in outline]), geometry)
    result.extend((upper, lower[::-1]))
    for i in range(len(outline)):
        j = (i + 1) % len(outline)
        result.append(np.asarray((lower[i], lower[j], upper[j], upper[i])))

    # Tabletop.  table_vertices() is the authoritative prism used by the kinematics.
    _append_box_faces(result, transform_points(table_vertices(geometry), geometry))

    # Two washers are potential outgoing-ray obstacles for downward reflections.
    _append_cylinder(result, geometry=geometry, center=seat, axis_u=u, axis_v=v, axis_n=n,
                     radius=0.5 * float(geometry.washer_lower_outer_diameter_mm),
                     inner_radius=0.5 * float(geometry.washer_bore_diameter_mm),
                     z_bottom=base_top + float(geometry.table_thickness_mm),
                     z_top=base_top + float(geometry.table_thickness_mm)
                     + float(geometry.washer_lower_thickness_mm), segments=48)
    _append_cylinder(result, geometry=geometry, center=seat, axis_u=u, axis_v=v, axis_n=n,
                     radius=0.5 * float(geometry.washer_upper_outer_diameter_mm),
                     z_bottom=base_top + float(geometry.table_thickness_mm)
                     + float(geometry.washer_lower_thickness_mm),
                     z_top=0.0, segments=48)

    # Pneumatic press tie columns, if the renderer is configured to show them.
    if bool(getattr(geometry, "show_press_columns", False)):
        pitch_half = 0.5 * float(dims.press_column_pitch_mm)
        radius = 0.5 * float(dims.press_column_diameter_mm)
        height = float(dims.press_column_height_mm)
        for x_offset in (-pitch_half, pitch_half):
            for y_offset in (-pitch_half, pitch_half):
                centre = seat + x_offset * u + y_offset * v + base_bottom * n
                _append_cylinder(result, geometry=geometry, center=centre, axis_u=u, axis_v=v, axis_n=n,
                                 radius=radius, z_bottom=0.0, z_top=height, segments=24)

    # Graduated omega cylinder: top surface is the LAB datum Z=0.
    omega_center = np.asarray((geometry.omega_eccentricity_x_mm,
                               geometry.omega_eccentricity_y_mm, 0.0), dtype=float)
    theta = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    radius = float(geometry.omega_stage_radius_mm)
    bottom_z = -float(geometry.omega_stage_height_mm)
    low = np.column_stack((omega_center[0] + radius * np.cos(theta),
                           omega_center[1] + radius * np.sin(theta), np.full_like(theta, bottom_z)))
    high = np.column_stack((omega_center[0] + radius * np.cos(theta),
                            omega_center[1] + radius * np.sin(theta), np.zeros_like(theta)))
    for i in range(len(theta)):
        j = (i + 1) % len(theta)
        result.append(np.asarray((low[i], low[j], high[j], high[i])))
    result.append(high[::-1])

    return tuple(np.asarray(poly, dtype=np.float64) for poly in result if len(poly) >= 3)


def _clip_polygon_to_halfspace_3d(
    polygon: np.ndarray,
    normal: np.ndarray,
    bound: float,
    *,
    keep_positive: bool,
    tolerance: float = 1.0e-9,
) -> np.ndarray:
    """Clip a planar 3-D polygon by n·x >= bound or n·x <= bound."""
    points = [np.asarray(point, dtype=np.float64) for point in np.asarray(polygon)]
    if len(points) < 3:
        return np.empty((0, 3), dtype=np.float64)
    result: list[np.ndarray] = []
    previous = points[-1]
    previous_value = float(np.dot(previous, normal) - bound)
    previous_inside = (previous_value >= -tolerance if keep_positive
                       else previous_value <= tolerance)
    for current in points:
        current_value = float(np.dot(current, normal) - bound)
        current_inside = (current_value >= -tolerance if keep_positive
                          else current_value <= tolerance)
        if current_inside != previous_inside:
            denominator = previous_value - current_value
            if abs(denominator) > 1.0e-15:
                fraction = previous_value / denominator
                result.append(previous + fraction * (current - previous))
        if current_inside:
            result.append(current)
        previous, previous_value, previous_inside = current, current_value, current_inside

    compact: list[np.ndarray] = []
    for point in result:
        if not compact or float(np.linalg.norm(point - compact[-1])) > 1.0e-9:
            compact.append(point)
    if len(compact) > 1 and float(np.linalg.norm(compact[0] - compact[-1])) <= 1.0e-9:
        compact.pop()
    return np.asarray(compact, dtype=np.float64) if len(compact) >= 3 else np.empty((0, 3), dtype=np.float64)


def project_occluder_polygons_to_detector(
    source_polygon_lab_mm: np.ndarray,
    direction_lab: Iterable[float],
    occluder_polygons_lab_mm: Iterable[np.ndarray],
    *,
    detector_center_lab_mm: Iterable[float],
    detector_radial_lab: Iterable[float],
) -> tuple[np.ndarray, ...]:
    """Project opaque mesh facets onto a detector plane along a parallel beam.

    Each face is triangulated, clipped to the finite slab bounded by the
    outgoing source plane and detector plane, then projected parallel to the
    beam direction.  The returned polygons are exact silhouettes of the
    supplied planar mesh facets (up to floating-point tolerance).  Detector
    bounds are intentionally not applied here; consumers may clip/rasterise
    the polygons for their own active-area geometry.
    """
    source = np.asarray(source_polygon_lab_mm, dtype=np.float64)
    if source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        return ()
    direction = np.asarray(tuple(direction_lab), dtype=np.float64)
    radial = np.asarray(tuple(detector_radial_lab), dtype=np.float64)
    detector_center = np.asarray(tuple(detector_center_lab_mm), dtype=np.float64)
    if (direction.shape != (3,) or radial.shape != (3,) or detector_center.shape != (3,)
            or not np.isfinite(direction).all() or not np.isfinite(radial).all()
            or not np.isfinite(detector_center).all()):
        raise ValueError("Геометрия проекции препятствий содержит некорректные 3D-векторы.")
    direction_norm = float(np.linalg.norm(direction))
    radial_norm = float(np.linalg.norm(radial))
    if direction_norm <= 1.0e-12 or radial_norm <= 1.0e-12:
        raise ValueError("Направление пучка и нормаль детектора должны быть ненулевыми.")
    direction = direction / direction_norm
    radial = radial / radial_norm
    denominator = float(np.dot(direction, radial))
    if denominator <= 1.0e-10:
        return ()

    source_center = np.mean(source, axis=0)
    source_plane_bound = float(np.dot(source_center, direction))
    detector_plane_bound = float(np.dot(detector_center, radial))
    projected: list[np.ndarray] = []

    for face in (() if occluder_polygons_lab_mm is None else occluder_polygons_lab_mm):
        points = np.asarray(face, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
            continue
        if not np.isfinite(points).all():
            raise ValueError("Поверхность препятствия содержит нечисловые координаты.")
        # Scene occluders are convex planar faces (triangles, quads and convex
        # polygon caps); the fan is exact for these authored primitives.
        for index in range(1, len(points) - 1):
            triangle = points[[0, index, index + 1]]
            if float(np.linalg.norm(np.cross(
                triangle[1] - triangle[0], triangle[2] - triangle[0]
            ))) <= 1.0e-12:
                continue
            clipped = _clip_polygon_to_halfspace_3d(
                triangle, direction, source_plane_bound, keep_positive=True,
            )
            if len(clipped) < 3:
                continue
            clipped = _clip_polygon_to_halfspace_3d(
                clipped, radial, detector_plane_bound, keep_positive=False,
            )
            if len(clipped) < 3:
                continue

            projected_points = []
            valid = True
            for point in clipped:
                distance = float(np.dot(detector_center - point, radial) / denominator)
                if distance < -1.0e-7:
                    valid = False
                    break
                projected_points.append(point + max(0.0, distance) * direction)
            if not valid or len(projected_points) < 3:
                continue
            polygon = np.asarray(projected_points, dtype=np.float64)
            # Ignore edge-on facets: their projection has zero area and cannot
            # occlude a finite detector area by themselves.
            relative = polygon - polygon[0]
            area_vector = np.zeros(3, dtype=np.float64)
            for vertex_index in range(1, len(relative) - 1):
                area_vector += np.cross(relative[vertex_index], relative[vertex_index + 1])
            if float(np.linalg.norm(area_vector)) <= 1.0e-10:
                continue
            projected.append(polygon)
    return tuple(projected)


def _triangulate(polygons: Iterable[np.ndarray]) -> np.ndarray:
    triangles: list[np.ndarray] = []
    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
            continue
        for index in range(1, len(points) - 1):
            tri = points[[0, index, index + 1]]
            if float(np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))) > 1.0e-10:
                triangles.append(tri)
    return np.asarray(triangles, dtype=np.float64).reshape((-1, 3, 3))


def _first_ray_hit(origin: np.ndarray, direction: np.ndarray, triangles: np.ndarray,
                   max_distance: float) -> tuple[float | None, np.ndarray | None]:
    """Two-sided Möller–Trumbore ray/triangle query; nearest positive hit wins."""
    if len(triangles) == 0:
        return None, None
    v0 = triangles[:, 0]
    edge1 = triangles[:, 1] - v0
    edge2 = triangles[:, 2] - v0
    pvec = np.cross(np.broadcast_to(direction, edge2.shape), edge2)
    det = np.einsum("ij,ij->i", edge1, pvec)
    valid = np.abs(det) > 1.0e-11
    inv_det = np.zeros_like(det)
    inv_det[valid] = 1.0 / det[valid]
    tvec = origin[None, :] - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, edge1)
    v = np.einsum("ij,j->i", qvec, direction) * inv_det
    distance = np.einsum("ij,ij->i", edge2, qvec) * inv_det
    valid &= (u >= -1.0e-9) & (v >= -1.0e-9) & (u + v <= 1.0 + 1.0e-9)
    valid &= (distance > 1.0e-4) & (distance < float(max_distance) - 1.0e-4)
    if not np.any(valid):
        return None, None
    nearest = float(np.min(distance[valid]))
    return nearest, origin + nearest * direction


def _fan_triangle_grid(a: np.ndarray, b: np.ndarray, c: np.ndarray, resolution: int):
    """Yield a barycentric triangular grid and its consistently tiled cells."""
    points: dict[tuple[int, int], np.ndarray] = {}
    for i in range(resolution + 1):
        for j in range(resolution + 1 - i):
            points[(i, j)] = a + (i / resolution) * (b - a) + (j / resolution) * (c - a)
    cells: list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = []
    for i in range(resolution):
        for j in range(resolution - i):
            cells.append(((i, j), (i + 1, j), (i, j + 1)))
            if i + j <= resolution - 2:
                cells.append(((i + 1, j), (i, j + 1), (i + 1, j + 1)))
    return points, cells


def _clip_to_detector_square(local_polygon: np.ndarray, half_size: float) -> np.ndarray:
    """Clip a convex detector-local polygon to the square active matrix."""
    polygon = [np.asarray(p, dtype=np.float64) for p in local_polygon]
    boundaries = ((0, -half_size, True), (0, half_size, False),
                  (1, -half_size, True), (1, half_size, False))
    for axis, bound, greater in boundaries:
        if not polygon:
            break
        output = []
        previous = polygon[-1]
        previous_in = previous[axis] >= bound - 1.0e-9 if greater else previous[axis] <= bound + 1.0e-9
        for current in polygon:
            current_in = current[axis] >= bound - 1.0e-9 if greater else current[axis] <= bound + 1.0e-9
            if current_in != previous_in:
                delta = float(current[axis] - previous[axis])
                if abs(delta) > 1.0e-12:
                    f = (bound - float(previous[axis])) / delta
                    output.append(previous + f * (current - previous))
            if current_in:
                output.append(current)
            previous, previous_in = current, current_in
        polygon = output
    return np.asarray(polygon, dtype=np.float64).reshape((-1, 2)) if len(polygon) >= 3 else np.empty((0, 2))


def split_parallel_beam_by_occluders(
    source_polygon_lab_mm: np.ndarray,
    direction_lab: np.ndarray,
    *,
    detector_center_lab_mm: np.ndarray,
    detector_azimuth_deg: float,
    detector_matrix_size_mm: float,
    occluder_polygons_lab_mm: Iterable[np.ndarray],
    resolution: int = 12,
) -> dict[str, object]:
    """Split an outgoing parallel beam into clear and shadowed ray bundles.

    Each sample ray is traced from the illuminated source polygon to the real
    detector plane.  The first opaque-surface intersection terminates the
    visible (green) segment; the remainder is retained as a red/orange
    counterfactual segment.  Both footprints are clipped to the active sensor
    square.  The finite grid approximates curved shadow boundaries with a
    documented, deterministic spatial resolution; it is not an intensity or
    diffraction calculation.
    """
    source = np.asarray(source_polygon_lab_mm, dtype=np.float64)
    direction = np.asarray(direction_lab, dtype=np.float64)
    direction /= max(float(np.linalg.norm(direction)), 1.0e-15)
    if source.ndim != 2 or source.shape[1] != 3 or len(source) < 3:
        return {"visible_faces": (), "shadow_faces": (), "shadow_contact_faces": (),
                "visible_detector": (), "shadow_detector": (),
                "occluded_fraction": 0.0, "ray_count": 0}
    triangles = _triangulate(occluder_polygons_lab_mm)
    if len(triangles) == 0:
        return {"visible_faces": (), "shadow_faces": (), "shadow_contact_faces": (),
                "visible_detector": (), "shadow_detector": (),
                "occluded_fraction": 0.0, "ray_count": 0}

    # Every ray is parallel. Project each triangle once into the plane
    # perpendicular to the beam and precompute its 2-D bounding box. A ray can
    # only hit triangles whose projected box contains its transverse origin.
    # This broad phase keeps scene updates responsive without changing the
    # exact Möller–Trumbore narrow-phase result.
    reference = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    if abs(float(np.dot(reference, direction))) > 0.92:
        reference = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    beam_u = np.cross(direction, reference)
    beam_u /= max(float(np.linalg.norm(beam_u)), 1.0e-15)
    beam_v = np.cross(direction, beam_u)
    projected_triangles = np.stack((
        np.einsum("tij,j->ti", triangles, beam_u),
        np.einsum("tij,j->ti", triangles, beam_v),
    ), axis=-1)
    projected_min = np.min(projected_triangles, axis=1) - 1.0e-8
    projected_max = np.max(projected_triangles, axis=1) + 1.0e-8

    def first_candidate_hit(origin: np.ndarray, max_distance: float):
        point_2d = np.asarray((np.dot(origin, beam_u), np.dot(origin, beam_v)))
        candidates = np.flatnonzero(np.all(point_2d >= projected_min, axis=1)
                                    & np.all(point_2d <= projected_max, axis=1))
        if len(candidates) == 0:
            return None, None
        return _first_ray_hit(origin, direction, triangles[candidates], max_distance)

    gamma = math.radians(float(detector_azimuth_deg))
    radial = np.asarray((math.cos(gamma), math.sin(gamma), 0.0), dtype=float)
    tangent = np.asarray((-math.sin(gamma), math.cos(gamma), 0.0), dtype=float)
    up = np.asarray((0.0, 0.0, 1.0), dtype=float)
    denominator = float(np.dot(direction, radial))
    if denominator <= 1.0e-10:
        return {"visible_faces": (), "shadow_faces": (), "shadow_contact_faces": (),
                "visible_detector": (), "shadow_detector": (),
                "occluded_fraction": 0.0, "ray_count": 0}
    detector_center = np.asarray(detector_center_lab_mm, dtype=np.float64)
    half_size = 0.5 * float(detector_matrix_size_mm)
    visible_faces: list[np.ndarray] = []
    shadow_faces: list[np.ndarray] = []
    shadow_contact_faces: list[np.ndarray] = []
    visible_detector: list[np.ndarray] = []
    shadow_detector: list[np.ndarray] = []
    visible_face_keys: set[tuple] = set()
    shadow_face_keys: set[tuple] = set()
    shadow_contact_keys: set[tuple] = set()
    cell_count = ray_count = 0
    total_cross_section_area = shadowed_cross_section_area = 0.0

    def add_unique(target: list[np.ndarray], keys: set[tuple], polygon: np.ndarray) -> None:
        poly = np.asarray(polygon, dtype=np.float64)
        if poly.ndim != 2 or poly.shape[1] != 3 or len(poly) < 3:
            return
        if float(np.linalg.norm(np.cross(poly[1] - poly[0], poly[2] - poly[0]))) <= 1.0e-10:
            return
        key_points = np.round(poly, decimals=6)
        key = tuple(sorted(tuple(row) for row in key_points.tolist()))
        if key not in keys:
            keys.add(key)
            target.append(poly)

    # The source polygon is convex (the diffraction builder forms a hull).
    # A fan from its centroid avoids assuming a rectangular beam profile.
    fan_center = np.mean(source, axis=0)
    for edge_index in range(len(source)):
        a = fan_center
        b = source[edge_index]
        c = source[(edge_index + 1) % len(source)]
        grid, cells = _fan_triangle_grid(a, b, c, max(4, int(resolution)))
        grid_keys = list(grid.keys())
        grid_points = [grid[key] for key in grid_keys]
        key_to_index = {key: i for i, key in enumerate(grid_keys)}
        ray_data: list[tuple[float, np.ndarray, float | None, np.ndarray | None]] = []
        for point in grid_points:
            distance_to_detector = float(np.dot(detector_center - point, radial) / denominator)
            if distance_to_detector <= 1.0e-8:
                ray_data.append((distance_to_detector, point, None, None))
                continue
            hit_distance, hit_point = first_candidate_hit(point, distance_to_detector)
            ray_data.append((distance_to_detector, point, hit_distance, hit_point))
        for cell in cells:
            indices = [key_to_index[key] for key in cell]
            source_tri = np.asarray([grid_points[i] for i in indices], dtype=float)
            detector_tri = np.asarray([
                ray_data[i][1] + ray_data[i][0] * direction for i in indices
            ], dtype=float)
            if not np.isfinite(detector_tri).all() or np.any([ray_data[i][0] <= 0.0 for i in indices]):
                continue
            center = np.mean(source_tri, axis=0)
            center_distance = float(np.dot(detector_center - center, radial) / denominator)
            center_hit_distance, center_hit = first_candidate_hit(center, center_distance)
            vertex_hits = [ray_data[i][2] is not None for i in indices]
            blocked = center_hit_distance is not None or any(vertex_hits)
            cell_area = 0.5 * float(np.linalg.norm(np.cross(
                source_tri[1] - source_tri[0], source_tri[2] - source_tri[0]
            )))
            if cell_area <= 1.0e-14:
                continue
            total_cross_section_area += cell_area
            cell_count += 1
            ray_count += 1
            if blocked:
                shadowed_cross_section_area += cell_area
                fallback_hit_distance = center_hit_distance
                if fallback_hit_distance is None:
                    candidates = [ray_data[i][2] for i in indices if ray_data[i][2] is not None]
                    fallback_hit_distance = min(candidates) if candidates else 0.5 * center_distance
                stop_points = []
                for i in indices:
                    hit_distance = ray_data[i][2]
                    if hit_distance is None:
                        hit_distance = fallback_hit_distance
                    stop_points.append(ray_data[i][1] + float(hit_distance) * direction)
                stop_tri = np.asarray(stop_points, dtype=float)
            else:
                stop_tri = detector_tri
            # The green beam exists only up to the first obstacle intersection.
            for i in range(3):
                j = (i + 1) % 3
                add_unique(visible_faces, visible_face_keys,
                           np.asarray((source_tri[i], source_tri[j], stop_tri[j], stop_tri[i])))
            # For a blocked cell, show a thin warning-coloured contact patch
            # just upstream of the first opaque surface.  The opaque component
            # can hide the counterfactual red volume behind it in a depth-tested
            # renderer; this patch makes the physical interception explicit.
            # Clear cells need no artificial end cap because the detector patch
            # is rendered separately on the active matrix.
            if blocked:
                contact = stop_tri - 0.025 * direction[None, :]
                add_unique(shadow_contact_faces, shadow_contact_keys, contact)
                # The red/orange continuation is the signal that would have
                # reached the sensor without the obstacle.
                for i in range(3):
                    j = (i + 1) % 3
                    add_unique(shadow_faces, shadow_face_keys,
                               np.asarray((stop_tri[i], stop_tri[j], detector_tri[j], detector_tri[i])))
                add_unique(shadow_faces, shadow_face_keys, detector_tri)

            detector_local = np.column_stack((
                (detector_tri - detector_center) @ tangent,
                (detector_tri - detector_center) @ up,
            ))
            clipped = _clip_to_detector_square(detector_local, half_size)
            if len(clipped) >= 3:
                patch = (detector_center[None, :] + clipped[:, :1] * tangent[None, :]
                         + clipped[:, 1:2] * up[None, :])
                # Display-only offset toward the source avoids coplanar
                # z-fighting with the detector's physical active-window face.
                patch = patch - 0.025 * radial[None, :]
                (shadow_detector if blocked else visible_detector).append(patch)

    return {
        "visible_faces": tuple(visible_faces),
        "shadow_faces": tuple(shadow_faces),
        "shadow_contact_faces": tuple(shadow_contact_faces),
        "visible_detector": tuple(visible_detector),
        "shadow_detector": tuple(shadow_detector),
        "occluded_fraction": (float(shadowed_cross_section_area / total_cross_section_area)
                               if total_cross_section_area > 0.0 else 0.0),
        "ray_count": int(ray_count),
    }
