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
    """Project opaque mesh facets onto the detector along the finite beam.

    The upstream clipping plane is the *actual specimen exit-face plane*,
    not a plane normal to the beam through the source centroid. This matters
    when the specimen is tilted: each parallel ray starts on a different
    point of that oblique physical face. All consumers (Scans and 3D) use the
    same projected facet records produced by ``_projected_occluder_facets``.
    """
    records, _frame = _projected_occluder_facets(
        source_polygon_lab_mm, direction_lab, occluder_polygons_lab_mm,
        detector_center_lab_mm=detector_center_lab_mm,
        detector_radial_lab=detector_radial_lab,
    )
    return tuple(np.asarray(record["detector_polygon"], dtype=np.float64)
                 for record in records)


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


def _signed_area_2d(polygon: np.ndarray) -> float:
    values = np.asarray(polygon, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 3:
        return 0.0
    return 0.5 * float(
        np.dot(values[:, 0], np.roll(values[:, 1], -1))
        - np.dot(values[:, 1], np.roll(values[:, 0], -1))
    )


def _clean_convex_polygon_2d(polygon: np.ndarray, *, tolerance: float = 1.0e-10) -> np.ndarray:
    values = np.asarray(polygon, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 3:
        return np.empty((0, 2), dtype=np.float64)
    compact: list[np.ndarray] = []
    for point in values:
        if not np.isfinite(point).all():
            return np.empty((0, 2), dtype=np.float64)
        if not compact or float(np.linalg.norm(point - compact[-1])) > tolerance:
            compact.append(point.copy())
    if len(compact) > 1 and float(np.linalg.norm(compact[0] - compact[-1])) <= tolerance:
        compact.pop()
    if len(compact) < 3:
        return np.empty((0, 2), dtype=np.float64)
    result = np.asarray(compact, dtype=np.float64)
    area = _signed_area_2d(result)
    if abs(area) <= tolerance * tolerance:
        return np.empty((0, 2), dtype=np.float64)
    if area < 0.0:
        result = result[::-1].copy()
    return result


def _clip_convex_polygon_halfspace_2d(
    polygon: np.ndarray,
    normal: np.ndarray,
    bound: float,
    *,
    keep_greater: bool,
    tolerance: float = 1.0e-10,
) -> np.ndarray:
    """Sutherland–Hodgman clipping against n·x >= bound or <= bound."""
    points = np.asarray(polygon, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or n.shape != (2,):
        return np.empty((0, 2), dtype=np.float64)
    output: list[np.ndarray] = []
    previous = points[-1]
    previous_value = float(np.dot(previous, n) - bound)
    previous_inside = (previous_value >= -tolerance if keep_greater
                       else previous_value <= tolerance)
    for current in points:
        current_value = float(np.dot(current, n) - bound)
        current_inside = (current_value >= -tolerance if keep_greater
                          else current_value <= tolerance)
        if current_inside != previous_inside:
            denominator = previous_value - current_value
            if abs(denominator) > 1.0e-15:
                fraction = previous_value / denominator
                output.append(previous + fraction * (current - previous))
        if current_inside:
            output.append(current.copy())
        previous, previous_value, previous_inside = current, current_value, current_inside
    return _clean_convex_polygon_2d(np.asarray(output, dtype=np.float64))


def _intersect_convex_polygons_2d(subject: np.ndarray, clipper: np.ndarray) -> np.ndarray:
    result = _clean_convex_polygon_2d(subject)
    clip = _clean_convex_polygon_2d(clipper)
    if len(result) < 3 or len(clip) < 3:
        return np.empty((0, 2), dtype=np.float64)
    for first, second in zip(clip, np.roll(clip, -1, axis=0)):
        edge = second - first
        inward = np.asarray((-edge[1], edge[0]), dtype=np.float64)
        result = _clip_convex_polygon_halfspace_2d(
            result, inward, float(np.dot(inward, first)), keep_greater=True,
        )
        if len(result) < 3:
            break
    return result


def _difference_convex_polygon_2d(subject: np.ndarray, clipper: np.ndarray) -> tuple[np.ndarray, ...]:
    """Partition convex ``subject`` into disjoint convex pieces outside ``clipper``."""
    remaining = _clean_convex_polygon_2d(subject)
    clip = _clean_convex_polygon_2d(clipper)
    if len(remaining) < 3:
        return ()
    if len(clip) < 3:
        return (remaining,)
    outside: list[np.ndarray] = []
    for first, second in zip(clip, np.roll(clip, -1, axis=0)):
        edge = second - first
        inward = np.asarray((-edge[1], edge[0]), dtype=np.float64)
        bound = float(np.dot(inward, first))
        piece_outside = _clip_convex_polygon_halfspace_2d(
            remaining, inward, bound, keep_greater=False,
        )
        if len(piece_outside) >= 3:
            outside.append(piece_outside)
        remaining = _clip_convex_polygon_halfspace_2d(
            remaining, inward, bound, keep_greater=True,
        )
        if len(remaining) < 3:
            break
    return tuple(outside)


def _append_side_faces(
    target: list[np.ndarray], start: np.ndarray, end: np.ndarray,
) -> None:
    first = np.asarray(start, dtype=np.float64)
    second = np.asarray(end, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 2 or first.shape[1] != 3 or len(first) < 3:
        return
    for index in range(len(first)):
        following = (index + 1) % len(first)
        quad = np.asarray((first[index], first[following], second[following], second[index]))
        if float(np.linalg.norm(np.cross(quad[1] - quad[0], quad[2] - quad[0]))) > 1.0e-12:
            target.append(quad)


def _projected_occluder_facets(
    source_polygon_lab_mm: np.ndarray,
    direction_lab: Iterable[float],
    occluder_polygons_lab_mm: Iterable[np.ndarray],
    *,
    detector_center_lab_mm: Iterable[float],
    detector_radial_lab: Iterable[float],
):
    """Build clipped, depth-aware projected facets in beam-transverse coordinates.

    A 2-D coordinate q=(u·r,v·r) identifies one parallel ray. The source
    point on that ray is obtained from the *tilted physical exit plane*; each
    triangle contributes a convex silhouette and an affine first-hit distance
    t(q). Those same records drive the detector mask and the 3-D volume split.
    """
    source = np.asarray(source_polygon_lab_mm, dtype=np.float64)
    k = np.asarray(tuple(direction_lab), dtype=np.float64)
    detector_center = np.asarray(tuple(detector_center_lab_mm), dtype=np.float64)
    radial = np.asarray(tuple(detector_radial_lab), dtype=np.float64)
    if (source.ndim != 2 or source.shape[1] != 3 or len(source) < 3
            or k.shape != (3,) or detector_center.shape != (3,) or radial.shape != (3,)
            or not np.isfinite(source).all() or not np.isfinite(k).all()
            or not np.isfinite(detector_center).all() or not np.isfinite(radial).all()):
        return [], None
    kn = float(np.linalg.norm(k))
    rn = float(np.linalg.norm(radial))
    if kn <= 1.0e-12 or rn <= 1.0e-12:
        return [], None
    k = k / kn
    radial = radial / rn
    detector_denominator = float(np.dot(radial, k))
    if detector_denominator <= 1.0e-10:
        return [], None

    source_normal = np.cross(source[1] - source[0], source[2] - source[0])
    source_normal_norm = float(np.linalg.norm(source_normal))
    if source_normal_norm <= 1.0e-12:
        return [], None
    source_normal /= source_normal_norm
    source_denominator = float(np.dot(source_normal, k))
    if source_denominator < 0.0:
        source_normal = -source_normal
        source_denominator = -source_denominator
    if source_denominator <= 1.0e-10:
        # The ray bundle is tangent to the source face: no well-conditioned
        # one-to-one mapping from transverse coordinates to that face exists.
        return [], None
    source_bound = float(np.dot(source_normal, source[0]))
    detector_bound = float(np.dot(radial, detector_center))

    reference = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    if abs(float(np.dot(reference, k))) > 0.92:
        reference = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    beam_u = np.cross(k, reference)
    beam_u /= max(float(np.linalg.norm(beam_u)), 1.0e-15)
    beam_v = np.cross(k, beam_u)

    def source_points_from_q(q_values: np.ndarray) -> np.ndarray:
        q = np.asarray(q_values, dtype=np.float64)
        base = q[:, :1] * beam_u[None, :] + q[:, 1:2] * beam_v[None, :]
        axial = (source_bound - base @ source_normal) / source_denominator
        return base + axial[:, None] * k[None, :]

    def detector_points_from_source(source_points: np.ndarray) -> np.ndarray:
        distance = (detector_bound - source_points @ radial) / detector_denominator
        return source_points + distance[:, None] * k[None, :]

    source_q = _clean_convex_polygon_2d(np.column_stack((source @ beam_u, source @ beam_v)))
    if len(source_q) < 3:
        return [], None
    source_area = abs(_signed_area_2d(source_q))
    if source_area <= 1.0e-14:
        return [], None

    records: list[dict[str, np.ndarray | float | tuple]] = []
    for face_index, face in enumerate(() if occluder_polygons_lab_mm is None else occluder_polygons_lab_mm):
        polygon = np.asarray(face, dtype=np.float64)
        if polygon.ndim != 2 or polygon.shape[1] != 3 or len(polygon) < 3:
            continue
        if not np.isfinite(polygon).all():
            raise ValueError("Поверхность препятствия содержит нечисловые координаты.")
        # Instrument surfaces in this model are planar convex facets. Fan
        # triangulation preserves the exact polygon for triangles/quads.
        for triangle_index in range(1, len(polygon) - 1):
            triangle = polygon[[0, triangle_index, triangle_index + 1]]
            normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
            normal_norm = float(np.linalg.norm(normal))
            if normal_norm <= 1.0e-12:
                continue
            normal /= normal_norm
            depth_denominator = float(np.dot(normal, k))
            if abs(depth_denominator) <= 1.0e-10:
                # An edge-on triangle has a zero-area silhouette in this view.
                continue
            clipped = _clip_polygon_to_halfspace_3d(
                triangle, source_normal, source_bound, keep_positive=True,
            )
            if len(clipped) < 3:
                continue
            clipped = _clip_polygon_to_halfspace_3d(
                clipped, radial, detector_bound, keep_positive=False,
            )
            if len(clipped) < 3:
                continue
            q_polygon = _clean_convex_polygon_2d(
                np.column_stack((clipped @ beam_u, clipped @ beam_v))
            )
            if len(q_polygon) < 3:
                continue
            q_polygon = _intersect_convex_polygons_2d(q_polygon, source_q)
            if len(q_polygon) < 3:
                continue
            if abs(_signed_area_2d(q_polygon)) <= 1.0e-13:
                continue

            plane_bound = float(np.dot(normal, triangle[0]))

            def hit_distance(q_values):
                starts = source_points_from_q(np.asarray(q_values, dtype=np.float64).reshape((-1, 2)))
                return (plane_bound - starts @ normal) / depth_denominator

            depth_origin = float(hit_distance(np.asarray(((0.0, 0.0),)))[0])
            depth_u = float(hit_distance(np.asarray(((1.0, 0.0),)))[0]) - depth_origin
            depth_v = float(hit_distance(np.asarray(((0.0, 1.0),)))[0]) - depth_origin
            coefficients = np.asarray((depth_u, depth_v, depth_origin), dtype=np.float64)
            depths = q_polygon @ coefficients[:2] + coefficients[2]
            if not np.isfinite(depths).all() or np.min(depths) < -1.0e-7:
                continue
            source_patch = source_points_from_q(q_polygon)
            detector_patch = detector_points_from_source(source_patch)
            if not np.isfinite(detector_patch).all():
                continue
            records.append({
                "q_polygon": q_polygon,
                "depth_coefficients": coefficients,
                "detector_polygon": detector_patch,
                "face_index": (int(face_index), int(triangle_index - 1)),
            })

    frame = {
        "direction": k,
        "radial": radial,
        "beam_u": beam_u,
        "beam_v": beam_v,
        "source_normal": source_normal,
        "source_bound": source_bound,
        "source_denominator": source_denominator,
        "detector_bound": detector_bound,
        "detector_denominator": detector_denominator,
        "source_q": source_q,
        "source_points_from_q": source_points_from_q,
        "detector_points_from_source": detector_points_from_source,
    }
    return records, frame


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
    """Split the beam by exact projected polygon silhouettes, not a ray grid.

    Each planar mesh facet is clipped to the finite source-face/detector slab
    and projected parallel to the beam.  Convex polygon subtraction partitions
    the source cross-section into clear regions and regions intercepted by the
    nearest opaque facet.  The 3-D green and counterfactual shadow surfaces are
    then lofted from those same polygons.  Detector masks are rasterised from
    the same projected facets by ``project_occluder_polygons_to_detector``.

    ``resolution`` is retained as a compatibility argument for old callers;
    it no longer affects the geometric boundary.  Pixelisation occurs only
    when the continuous polygons are rasterised onto the actual detector.
    """
    del resolution  # legacy setting; the polygon geometry is resolution-free
    gamma = math.radians(float(detector_azimuth_deg))
    radial = np.asarray((math.cos(gamma), math.sin(gamma), 0.0), dtype=np.float64)
    tangent = np.asarray((-math.sin(gamma), math.cos(gamma), 0.0), dtype=np.float64)
    up = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    detector_center = np.asarray(detector_center_lab_mm, dtype=np.float64)
    half_size = 0.5 * float(detector_matrix_size_mm)

    records, frame = _projected_occluder_facets(
        source_polygon_lab_mm, direction_lab, occluder_polygons_lab_mm,
        detector_center_lab_mm=detector_center,
        detector_radial_lab=radial,
    )
    source_q = np.asarray(frame["source_q"], dtype=np.float64) if frame else np.empty((0, 2))
    if frame is None or len(source_q) < 3:
        return {
            "visible_faces": (), "shadow_faces": (), "shadow_contact_faces": (),
            "visible_detector": (), "shadow_detector": (),
            "occluded_fraction": 0.0, "projected_facet_count": 0,
            "projection_model": "continuous_planar_facets",
        }

    source_from_q = frame["source_points_from_q"]
    detector_from_source = frame["detector_points_from_source"]
    k = np.asarray(frame["direction"], dtype=np.float64)
    visible_regions: list[np.ndarray] = [source_q]
    for record in records:
        silhouette = np.asarray(record["q_polygon"], dtype=np.float64)
        next_visible: list[np.ndarray] = []
        for region in visible_regions:
            next_visible.extend(_difference_convex_polygon_2d(region, silhouette))
        visible_regions = next_visible
        if not visible_regions:
            break

    # For each facet, retain only the part of its silhouette where no other
    # projected facet lies closer to the source along the same ray.  Distance
    # to a planar facet is affine in q, so this is another exact half-plane
    # clip within each convex overlap region.
    hit_regions: list[tuple[np.ndarray, np.ndarray]] = []
    bbox_cache = [
        (np.min(np.asarray(record["q_polygon"]), axis=0),
         np.max(np.asarray(record["q_polygon"]), axis=0))
        for record in records
    ]
    for index, record in enumerate(records):
        initial = np.asarray(record["q_polygon"], dtype=np.float64)
        regions = [initial]
        coefficients_i = np.asarray(record["depth_coefficients"], dtype=np.float64)
        for other_index, other in enumerate(records):
            if other_index == index or not regions:
                continue
            other_min, other_max = bbox_cache[other_index]
            this_min, this_max = bbox_cache[index]
            if np.any(this_max < other_min - 1.0e-9) or np.any(other_max < this_min - 1.0e-9):
                continue
            clipper = np.asarray(other["q_polygon"], dtype=np.float64)
            coefficients_other = np.asarray(other["depth_coefficients"], dtype=np.float64)
            difference = coefficients_other - coefficients_i  # t_other - t_this
            next_regions: list[np.ndarray] = []
            for region in regions:
                intersection = _intersect_convex_polygons_2d(region, clipper)
                if len(intersection) < 3:
                    next_regions.append(region)
                    continue
                next_regions.extend(_difference_convex_polygon_2d(region, clipper))
                delta_norm = float(np.linalg.norm(difference[:2]))
                if delta_norm <= 1.0e-12:
                    # Equal-depth coplanar overlaps are assigned once by the
                    # stable facet order; otherwise the nearer plane wins.
                    if difference[2] > 1.0e-10 or (
                        abs(float(difference[2])) <= 1.0e-10 and index < other_index
                    ):
                        next_regions.append(intersection)
                else:
                    nearer = _clip_convex_polygon_halfspace_2d(
                        intersection, difference[:2], -float(difference[2]),
                        keep_greater=True,
                    )
                    if len(nearer) >= 3:
                        next_regions.append(nearer)
            regions = next_regions
        for region in regions:
            if len(region) >= 3 and abs(_signed_area_2d(region)) > 1.0e-13:
                hit_regions.append((region, coefficients_i))

    visible_faces: list[np.ndarray] = []
    shadow_faces: list[np.ndarray] = []
    shadow_contact_faces: list[np.ndarray] = []
    visible_detector: list[np.ndarray] = []
    shadow_detector: list[np.ndarray] = []

    def detector_display_patch(source_points: np.ndarray) -> np.ndarray:
        projected = detector_from_source(source_points)
        local = np.column_stack((
            (projected - detector_center) @ tangent,
            (projected - detector_center) @ up,
        ))
        clipped = _clip_to_detector_square(local, half_size)
        if len(clipped) < 3:
            return np.empty((0, 3), dtype=np.float64)
        patch = (detector_center[None, :] + clipped[:, :1] * tangent[None, :]
                 + clipped[:, 1:2] * up[None, :])
        # Display-only offset toward the source; exact coordinates remain in
        # detector metadata and are never modified by this renderer helper.
        return patch - 0.025 * radial[None, :]

    for region in visible_regions:
        source_patch = source_from_q(region)
        detector_patch = detector_from_source(source_patch)
        _append_side_faces(visible_faces, source_patch, detector_patch)
        display_patch = detector_display_patch(source_patch)
        if len(display_patch) >= 3:
            visible_detector.append(display_patch)

    for region, depth_coefficients in hit_regions:
        source_patch = source_from_q(region)
        depths = region @ depth_coefficients[:2] + depth_coefficients[2]
        if not np.isfinite(depths).all() or np.min(depths) < -1.0e-7:
            continue
        hit_patch = source_patch + depths[:, None] * k[None, :]
        detector_patch = detector_from_source(source_patch)
        if not np.isfinite(hit_patch).all() or not np.isfinite(detector_patch).all():
            continue
        _append_side_faces(visible_faces, source_patch, hit_patch)
        _append_side_faces(shadow_faces, hit_patch, detector_patch)
        shadow_faces.append(detector_patch)
        # Small source-side offset keeps the physical interception marker
        # visible over the opaque surface without shifting its calculated hit.
        contact = hit_patch - 0.025 * k[None, :]
        shadow_contact_faces.append(contact)
        display_patch = detector_display_patch(source_patch)
        if len(display_patch) >= 3:
            shadow_detector.append(display_patch)

    source_area = abs(_signed_area_2d(source_q))
    clear_area = sum(abs(_signed_area_2d(region)) for region in visible_regions)
    occluded_fraction = min(1.0, max(0.0, 1.0 - clear_area / max(source_area, 1.0e-15)))
    return {
        "visible_faces": tuple(visible_faces),
        "shadow_faces": tuple(shadow_faces),
        "shadow_contact_faces": tuple(shadow_contact_faces),
        "visible_detector": tuple(visible_detector),
        "shadow_detector": tuple(shadow_detector),
        "occluded_fraction": float(occluded_fraction),
        "projected_facet_count": int(len(records)),
        "visible_region_count": int(len(visible_regions)),
        "first_hit_region_count": int(len(hit_regions)),
        "projection_model": "continuous_planar_facets",
    }

