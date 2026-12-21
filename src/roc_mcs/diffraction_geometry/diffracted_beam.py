"""Finite-volume geometric envelope for a selected diffracted reflection.

This module deliberately computes a *geometric support* of the outgoing beam,
not its intensity.  It clips the configured incident ray bundle by the finite
oriented specimen, then propagates the clipped convex volume parallel to the
kinematically selected elastic exit direction.  Absorption, dynamical
(diffraction) effects, coherence, extinction, mosaic spread and detector point
spread are outside this model and are not implied by the rendering.

The implementation is pure: it never mutates InstrumentGeometry or commands
hardware.  All lengths are millimetres and all directions are unit vectors in
LAB coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Iterable

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from .instrument_kinematics import InstrumentGeometry, incident_beam_point, state

_EPS = 1.0e-10
# Deprecated compatibility default. Occlusion contours are now continuous
# planar-polygon projections; this legacy setting no longer controls geometry.
DEFAULT_OCCLUSION_RESOLUTION = 14


@dataclass(frozen=True, slots=True)
class DetectorRayTarget:
    """Pose on the detector's circular orbit which centres one ray on the matrix."""

    reachable: bool
    detector_angle_deg: float | None
    detector_vertical_offset_mm: float | None
    hit_lab_mm: np.ndarray | None
    ray_distance_mm: float | None
    within_vertical_editor_range: bool
    message: str


@dataclass(frozen=True, slots=True)
class DiffractedBeamGeometry:
    """Clipped illuminated volume and its parallel outgoing beam envelope."""

    illuminated_vertices_lab_mm: np.ndarray
    illuminated_faces_lab_mm: tuple[np.ndarray, ...]
    illuminated_centroid_lab_mm: np.ndarray
    illuminated_volume_mm3: float
    finite_footprint_used: bool
    outgoing_direction_lab: np.ndarray
    outgoing_source_polygon_lab_mm: np.ndarray
    outgoing_detector_polygon_lab_mm: np.ndarray
    outgoing_beam_side_faces_lab_mm: tuple[np.ndarray, ...]
    detector_active_intersection_lab_mm: np.ndarray
    detector_target: DetectorRayTarget
    note: str
    # Visible segments terminate at the first opaque instrument surface.
    # The shadow continuation is retained separately as a counterfactual cue.
    outgoing_shadow_beam_side_faces_lab_mm: tuple[np.ndarray, ...] = ()
    detector_visible_polygons_lab_mm: tuple[np.ndarray, ...] = ()
    detector_shadow_polygons_lab_mm: tuple[np.ndarray, ...] = ()
    shadowed_ray_fraction: float = 0.0
    outgoing_shadow_contact_faces_lab_mm: tuple[np.ndarray, ...] = ()


def _unit(vector: Iterable[float], name: str) -> np.ndarray:
    value = np.asarray(tuple(vector), dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"{name}: нужен конечный 3D-вектор")
    norm = float(np.linalg.norm(value))
    if norm <= _EPS:
        raise ValueError(f"{name}: вектор не должен быть нулевым")
    return value / norm


def _box_halfspaces(center: np.ndarray, rotation: np.ndarray,
                    half_sizes: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Return six normalized inequalities n·x <= b for an oriented box."""
    result: list[tuple[np.ndarray, float]] = []
    for index in range(3):
        axis = _unit(rotation[:, index], "ось образца")
        extent = float(half_sizes[index])
        result.append((axis, float(np.dot(axis, center)) + extent))
        result.append((-axis, -float(np.dot(axis, center)) + extent))
    return result


def _prism_halfspaces(profile_polygon: np.ndarray,
                      direction: np.ndarray) -> list[tuple[np.ndarray, float]]:
    """Side-plane inequalities of the infinite prism swept along direction."""
    polygon = np.asarray(profile_polygon, dtype=np.float64)
    if polygon.ndim != 2 or polygon.shape[1] != 3 or len(polygon) < 3:
        return []
    axis = _unit(direction, "направление падающего пучка")
    center = np.mean(polygon, axis=0)
    constraints: list[tuple[np.ndarray, float]] = []
    for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = second - first
        normal = np.cross(edge, axis)
        norm = float(np.linalg.norm(normal))
        if norm <= _EPS:
            continue
        normal /= norm
        # Keep the polygon centroid on the <= side.  This also makes the
        # result independent of whether the source polygon is clockwise.
        if float(np.dot(normal, center - first)) > 0.0:
            normal = -normal
        constraints.append((normal, float(np.dot(normal, first))))
    return constraints


def _unique_points(points: list[np.ndarray] | np.ndarray, tolerance: float) -> np.ndarray:
    """Deduplicate 3-D points deterministically without quadratic pair scans."""
    values = np.asarray(points, dtype=np.float64).reshape((-1, 3))
    if not len(values):
        return np.empty((0, 3), dtype=np.float64)
    scale = max(float(tolerance), 1.0e-12)
    # Ray bundles can contribute thousands of repeated box-face intersections.
    # Quantised keys make this O(N log N), while the specified tolerance is
    # much smaller than any physical feature represented by this geometry.
    keys = np.rint(values / scale).astype(np.int64)
    _unique_keys, first_indices = np.unique(keys, axis=0, return_index=True)
    return values[np.sort(first_indices)]


def _halfspace_intersection_vertices(
    constraints: list[tuple[np.ndarray, float]], *, scale_mm: float,
) -> np.ndarray:
    """Enumerate all vertices of a bounded 3-D intersection of halfspaces."""
    normals = np.asarray([item[0] for item in constraints], dtype=np.float64)
    bounds = np.asarray([item[1] for item in constraints], dtype=np.float64)
    tolerance = max(1.0e-8, 2.0e-9 * float(scale_mm))
    candidates: list[np.ndarray] = []
    for i, j, k in combinations(range(len(normals)), 3):
        matrix = normals[[i, j, k]]
        determinant = float(np.linalg.det(matrix))
        if abs(determinant) <= 1.0e-11:
            continue
        try:
            point = np.linalg.solve(matrix, bounds[[i, j, k]])
        except np.linalg.LinAlgError:
            continue
        if np.isfinite(point).all() and np.all(normals @ point <= bounds + tolerance):
            candidates.append(point)
    return _unique_points(candidates, tolerance * 4.0)


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Deterministic monotone-chain hull; returns counter-clockwise points."""
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 3:
        return np.empty((0, 2), dtype=np.float64)
    # Collapse near-identical projected vertices before sorting.
    rounded = np.unique(np.round(values, decimals=10), axis=0)
    ordered = sorted((float(p[0]), float(p[1])) for p in rounded)
    if len(ordered) < 3:
        return np.empty((0, 2), dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 1.0e-12:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 1.0e-12:
            upper.pop()
        upper.append(point)
    result = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    return result if len(result) >= 3 else np.empty((0, 2), dtype=np.float64)



def _sample_exit_face_footprint(
    vertices_lab_mm: np.ndarray,
    sample_center_lab_mm: np.ndarray,
    illuminated_centroid_lab_mm: np.ndarray,
    sample_rotation_lab_from_local: np.ndarray,
    half_sizes_mm: np.ndarray,
    outgoing_direction_lab: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Clip the illuminated convex volume to its physically downstream specimen face.

    The return polygon lies on one of the six actual oriented-box faces.  Its
    vertex ordering is counter-clockwise in the face-local coordinates; the
    second result is the intersection of the central ray through the
    illuminated-volume centroid with that physical exit face.  A zero-area
    edge/corner grazing contact returns empty arrays rather than inventing a
    plane normal to the outgoing ray.
    """
    vertices = np.asarray(vertices_lab_mm, dtype=np.float64)
    center = np.asarray(sample_center_lab_mm, dtype=np.float64)
    illuminated_centroid = np.asarray(illuminated_centroid_lab_mm, dtype=np.float64)
    rotation = np.asarray(sample_rotation_lab_from_local, dtype=np.float64)
    half_sizes = np.asarray(half_sizes_mm, dtype=np.float64)
    if (
        vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
        or center.shape != (3,) or illuminated_centroid.shape != (3,) or rotation.shape != (3, 3)
        or half_sizes.shape != (3,) or not np.isfinite(vertices).all()
        or not np.isfinite(center).all() or not np.isfinite(illuminated_centroid).all()
        or not np.isfinite(rotation).all()
        or not np.isfinite(half_sizes).all()
    ):
        return np.empty((0, 3), dtype=np.float64), np.empty(3, dtype=np.float64)

    local = (vertices - center[None, :]) @ rotation
    outgoing = _unit(outgoing_direction_lab, "направление дифрагированного пучка")
    local_direction = rotation.T @ outgoing
    face_axis = int(np.argmax(np.abs(local_direction)))
    face_sign = 1.0 if float(local_direction[face_axis]) >= 0.0 else -1.0
    face_coordinate = face_sign * float(half_sizes[face_axis])

    scale = max(float(np.max(half_sizes)), 1.0)
    tolerance = max(1.0e-8, scale * 1.0e-9)
    on_face = np.abs(local[:, face_axis] - face_coordinate) <= tolerance
    face_vertices = local[on_face]
    other_axes = [index for index in range(3) if index != face_axis]
    if len(face_vertices) < 3:
        return np.empty((0, 3), dtype=np.float64), np.empty(3, dtype=np.float64)

    hull_2d = _convex_hull_2d(face_vertices[:, other_axes])
    if len(hull_2d) < 3:
        return np.empty((0, 3), dtype=np.float64), np.empty(3, dtype=np.float64)

    x = hull_2d[:, 0]
    y = hull_2d[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area2 = float(np.sum(cross))
    if abs(area2) <= 1.0e-12:
        return np.empty((0, 3), dtype=np.float64), np.empty(3, dtype=np.float64)
    if area2 < 0.0:
        hull_2d = hull_2d[::-1]
        x = hull_2d[:, 0]
        y = hull_2d[:, 1]
        cross = x * np.roll(y, -1) - np.roll(x, -1) * y
        area2 = float(np.sum(cross))

    local_polygon = np.zeros((len(hull_2d), 3), dtype=np.float64)
    local_polygon[:, face_axis] = face_coordinate
    local_polygon[:, other_axes[0]] = hull_2d[:, 0]
    local_polygon[:, other_axes[1]] = hull_2d[:, 1]

    # Keep the detector-centering ray on the physical centreline of the
    # illuminated volume. Its intersection is on the exact exit face, while
    # the complete polygon remains the independently clipped face footprint.
    local_source = (illuminated_centroid - center) @ rotation
    denominator = float(local_direction[face_axis])
    if abs(denominator) <= _EPS:
        return np.empty((0, 3), dtype=np.float64), np.empty(3, dtype=np.float64)
    distance = (face_coordinate - float(local_source[face_axis])) / denominator
    if distance < -tolerance:
        return np.empty((0, 3), dtype=np.float64), np.empty(3, dtype=np.float64)
    local_central_exit = local_source + max(0.0, distance) * local_direction
    central_exit_lab = center + local_central_exit @ rotation.T
    polygon_lab = center[None, :] + local_polygon @ rotation.T
    return polygon_lab, central_exit_lab

def _polyhedron_centroid(vertices: np.ndarray, hull: ConvexHull) -> np.ndarray:
    """Volume centroid via a tetrahedral fan from an interior point."""
    interior = np.mean(vertices[hull.vertices], axis=0)
    weighted = np.zeros(3, dtype=np.float64)
    total_volume = 0.0
    for simplex in hull.simplices:
        a, b, c = vertices[np.asarray(simplex, dtype=int)]
        volume = abs(float(np.dot(a - interior, np.cross(b - interior, c - interior)))) / 6.0
        if volume <= 1.0e-16:
            continue
        weighted += volume * (interior + a + b + c) / 4.0
        total_volume += volume
    if total_volume <= 1.0e-14:
        return interior
    return weighted / total_volume


def _ray_box_chord(origin: np.ndarray, direction: np.ndarray,
                   center: np.ndarray, rotation: np.ndarray,
                   half_sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Forward ray interval through an oriented specimen box."""
    local_origin = rotation.T @ (origin - center)
    local_direction = rotation.T @ direction
    t_min, t_max = -math.inf, math.inf
    for index in range(3):
        value = float(local_origin[index])
        slope = float(local_direction[index])
        half = float(half_sizes[index])
        if abs(slope) <= _EPS:
            if value < -half - 1.0e-9 or value > half + 1.0e-9:
                return None
            continue
        t0 = (-half - value) / slope
        t1 = (half - value) / slope
        t_min = max(t_min, min(t0, t1))
        t_max = min(t_max, max(t0, t1))
        if t_max < t_min:
            return None
    t_min = max(t_min, 0.0)
    if t_max <= t_min + 1.0e-9:
        return None
    return origin + t_min * direction, origin + t_max * direction


def detector_target_for_ray(
    geometry: InstrumentGeometry,
    source_lab_mm: Iterable[float],
    direction_lab: Iterable[float],
) -> DetectorRayTarget:
    """Intersect an outgoing ray with the active-centre orbit of the detector.

    The detector azimuth is an independent coordinate.  Its active centre runs
    on a circle of radius ``detector_distance_mm`` around the fixed LAB-Z
    omega-axis point; the matrix plane normal is radial.  The returned height
    is relative to the incident beam's reference height, exactly matching
    ``detector_assembly_geometry``.
    """
    source = np.asarray(tuple(source_lab_mm), dtype=np.float64)
    direction = _unit(direction_lab, "выходящий луч")
    if source.shape != (3,) or not np.isfinite(source).all():
        raise ValueError("Начало дифрагированного луча должно быть конечной 3D-точкой")
    axis_xy = np.asarray((geometry.omega_eccentricity_x_mm,
                          geometry.omega_eccentricity_y_mm), dtype=np.float64)
    radius = float(geometry.detector_distance_mm)
    relative = source[:2] - axis_xy
    planar_direction = direction[:2]
    a = float(np.dot(planar_direction, planar_direction))
    if a <= _EPS:
        return DetectorRayTarget(
            False, None, None, None, None, False,
            "Луч практически вертикален: пересечения с круговой азимутальной орбитой детектора нет.",
        )
    b = 2.0 * float(np.dot(relative, planar_direction))
    c = float(np.dot(relative, relative)) - radius * radius
    discriminant = b * b - 4.0 * a * c
    discriminant_tolerance = 1.0e-10 * max(1.0, b * b, abs(4.0 * a * c))
    if discriminant < -discriminant_tolerance:
        return DetectorRayTarget(
            False, None, None, None, None, False,
            "Выходящий луч не пересекает окружность допустимого радиуса детектора.",
        )
    root = math.sqrt(max(0.0, discriminant))
    roots = sorted(((-b - root) / (2.0 * a), (-b + root) / (2.0 * a)))
    candidates = []
    for distance in roots:
        if distance <= 1.0e-8:
            continue
        hit_xy = source[:2] + distance * planar_direction
        radial = (hit_xy - axis_xy) / radius
        if float(np.dot(radial, planar_direction)) > 1.0e-10:
            candidates.append((distance, hit_xy, radial))
    if not candidates:
        return DetectorRayTarget(
            False, None, None, None, None, False,
            "Пересечения найдены только за источником или с тыльной стороны детектора.",
        )
    distance, hit_xy, radial = candidates[0]
    hit = source + distance * direction
    angle = math.degrees(math.atan2(float(radial[1]), float(radial[0])))
    # Keep the same canonical angular range as the motor controls.
    angle = (angle + 180.0) % 360.0 - 180.0
    beam_z = float(incident_beam_point(geometry)[2])
    vertical = float(hit[2] - beam_z)
    in_editor_range = -100.0 - 1.0e-9 <= vertical <= 100.0 + 1.0e-9
    message = "Центральный луч попадает в центр активной матрицы при указанной позе детектора."
    if not in_editor_range:
        message += " Требуемый ΔZ выходит за диапазон поля редактора (−100…+100 мм)."
    return DetectorRayTarget(
        True, float(angle), vertical, hit, float(distance), bool(in_editor_range), message,
    )


def _clip_polygon_to_square(points: np.ndarray, half_size: float) -> np.ndarray:
    """Clip a 2-D polygon to the square active matrix using Sutherland–Hodgman."""
    polygon = [np.asarray(p, dtype=np.float64) for p in np.asarray(points, dtype=float)]
    if len(polygon) < 3:
        return np.empty((0, 2), dtype=np.float64)
    boundaries = (
        (0, -float(half_size), True), (0, float(half_size), False),
        (1, -float(half_size), True), (1, float(half_size), False),
    )
    for axis, boundary, keep_greater in boundaries:
        if not polygon:
            break
        clipped: list[np.ndarray] = []
        previous = polygon[-1]
        previous_inside = (previous[axis] >= boundary - 1.0e-10
                           if keep_greater else previous[axis] <= boundary + 1.0e-10)
        for current in polygon:
            current_inside = (current[axis] >= boundary - 1.0e-10
                              if keep_greater else current[axis] <= boundary + 1.0e-10)
            if current_inside != previous_inside:
                denominator = float(current[axis] - previous[axis])
                if abs(denominator) > _EPS:
                    fraction = (boundary - float(previous[axis])) / denominator
                    clipped.append(previous + fraction * (current - previous))
            if current_inside:
                clipped.append(current)
            previous, previous_inside = current, current_inside
        polygon = clipped
    result = np.asarray(polygon, dtype=np.float64).reshape((-1, 2))
    return result if len(result) >= 3 else np.empty((0, 2), dtype=np.float64)


def _direct_incident_profile(geometry: InstrumentGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Finite top-hat profile at the sample plane for the non-monochromated beam."""
    point = np.asarray(incident_beam_point(geometry), dtype=np.float64)
    angle = math.radians(float(geometry.beam_profile_azimuth_deg))
    c, s = math.cos(angle), math.sin(angle)
    axis_u = np.asarray((0.0, c, s), dtype=np.float64)
    axis_v = np.asarray((0.0, -s, c), dtype=np.float64)
    half_u = 0.5 * float(geometry.beam_input_width_mm)
    half_v = 0.5 * float(geometry.beam_input_height_mm)
    polygon = np.asarray((
        point - half_u * axis_u - half_v * axis_v,
        point + half_u * axis_u - half_v * axis_v,
        point + half_u * axis_u + half_v * axis_v,
        point - half_u * axis_u + half_v * axis_v,
    ), dtype=np.float64)
    return polygon, np.asarray((1.0, 0.0, 0.0), dtype=np.float64)


def _target_detector_footprint(
    geometry: InstrumentGeometry,
    source_polygon: np.ndarray,
    source_center: np.ndarray,
    direction: np.ndarray,
    target: DetectorRayTarget,
    *,
    detector_pose_deg: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    if detector_pose_deg is None:
        if not target.reachable or target.hit_lab_mm is None or target.detector_angle_deg is None:
            return (np.empty((0, 3), dtype=np.float64),
                    np.empty((0, 3), dtype=np.float64), ())
        gamma = math.radians(float(target.detector_angle_deg))
        active_center = np.asarray(target.hit_lab_mm, dtype=np.float64)
    else:
        gamma = math.radians(float(detector_pose_deg[0]))
        axis_xy = np.asarray((geometry.omega_eccentricity_x_mm,
                              geometry.omega_eccentricity_y_mm), dtype=np.float64)
        beam_z = float(incident_beam_point(geometry)[2])
        active_center = np.asarray((
            axis_xy[0] + float(geometry.detector_distance_mm) * math.cos(gamma),
            axis_xy[1] + float(geometry.detector_distance_mm) * math.sin(gamma),
            beam_z + float(detector_pose_deg[1]),
        ), dtype=np.float64)
    radial = np.asarray((math.cos(gamma), math.sin(gamma), 0.0), dtype=np.float64)
    tangent = np.asarray((-math.sin(gamma), math.cos(gamma), 0.0), dtype=np.float64)
    denominator = float(np.dot(direction, radial))
    if denominator <= _EPS:
        return (np.empty((0, 3), dtype=np.float64),
                np.empty((0, 3), dtype=np.float64), ())
    detector_points: list[np.ndarray] = []
    for point in source_polygon:
        distance = float(np.dot(active_center - point, radial) / denominator)
        if distance <= 0.0:
            return (np.empty((0, 3), dtype=np.float64),
                    np.empty((0, 3), dtype=np.float64), ())
        detector_points.append(point + distance * direction)
    detector_polygon = np.asarray(detector_points, dtype=np.float64)
    local = np.column_stack((
        (detector_polygon - active_center) @ tangent,
        detector_polygon[:, 2] - active_center[2],
    ))
    hull_2d = _convex_hull_2d(local)
    if len(hull_2d) < 3:
        return detector_polygon, np.empty((0, 3), dtype=np.float64), ()
    detector_polygon = (active_center[None, :] + hull_2d[:, :1] * tangent[None, :]
                        + hull_2d[:, 1:2] * np.asarray((0.0, 0.0, 1.0))[None, :])
    clipped_2d = _clip_polygon_to_square(
        hull_2d, 0.5 * float(geometry.detector_matrix_size_mm)
    )
    active_intersection = (active_center[None, :] + clipped_2d[:, :1] * tangent[None, :]
                           + clipped_2d[:, 1:2] * np.asarray((0.0, 0.0, 1.0))[None, :]
                           if len(clipped_2d) >= 3 else np.empty((0, 3), dtype=np.float64))
    side_faces = tuple(
        np.asarray((source_polygon[i], source_polygon[(i + 1) % len(source_polygon)],
                    detector_polygon[(i + 1) % len(detector_polygon)], detector_polygon[i]),
                   dtype=np.float64)
        for i in range(len(source_polygon))
    )
    return detector_polygon, active_intersection, side_faces


def configured_incident_rays(geometry: InstrumentGeometry, wavelength_A: float):
    """Return a deterministic phase-space ray sample for the selected wavelength.

    This reuses the established 25×25×angular-strata monochromator sampler,
    and uses an analogous uniform rectangle lattice for the direct beam.  The
    direct-beam divergence inputs are interpreted as half-width angular bounds
    around +X.  Returned rays are used only to account for table occlusion and
    to construct a conservative geometric hull, never as an intensity model.
    """
    geometry.validate()
    if geometry.monochromator_enabled:
        from .silicon_monochromator import trace_silicon_bragg_monochromator

        trace = trace_silicon_bragg_monochromator(
            beam_point=incident_beam_point(geometry),
            hkl=geometry.monochromator_hkl,
            asymmetry_deg=geometry.monochromator_asymmetry_deg,
            roll_deg=geometry.monochromator_roll_deg,
            wavelength_source=geometry.monochromator_line_source,
            cell_source=geometry.monochromator_cell_source,
            source_to_crystal_mm=geometry.monochromator_source_distance_mm,
            crystal_to_sample_mm=geometry.monochromator_to_sample_mm,
            crystal_length_mm=geometry.monochromator_crystal_length_mm,
            crystal_thickness_mm=geometry.monochromator_crystal_thickness_mm,
            crystal_width_mm=geometry.monochromator_crystal_width_mm,
        )
        wavelengths = (float(trace.wavelength_kalpha1_angstrom),
                       float(trace.wavelength_kalpha2_angstrom))
        index = 0 if abs(wavelengths[0] - float(wavelength_A)) <= abs(
            wavelengths[1] - float(wavelength_A)
        ) else 1
        if geometry.beam_envelope_enabled:
            from .beam_envelope import sample_beam_phase_space_rays
            bundle = sample_beam_phase_space_rays(
                geometry, trace, spatial_order=25, angular_order=5
            )[index]
            return np.asarray(bundle.origins), np.asarray(bundle.directions)
        if index == 0:
            direction = _unit(trace.exit_direction_kalpha1, "выход Si-монохроматора")
            origin = np.asarray(trace.reflection_point_kalpha1, dtype=np.float64)
        else:
            direction = _unit(trace.exit_direction_kalpha2, "выход Si-монохроматора")
            origin = np.asarray(trace.reflection_point_kalpha2, dtype=np.float64)
        return origin.reshape((1, 3)), direction.reshape((1, 3))

    st = state(geometry)
    if not geometry.beam_envelope_enabled:
        direction = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
        half_sizes = 0.5 * np.asarray((geometry.specimen_x_mm, geometry.specimen_y_mm,
                                      geometry.specimen_z_mm), dtype=np.float64)
        minimum_x = float(st.sample_center[0] - np.sum(half_sizes * np.abs(st.sample_rotation[0, :])))
        upstream_x = minimum_x - 1000.0
        origin = np.asarray(incident_beam_point(geometry), dtype=np.float64)
        origin[0] = upstream_x
        return origin.reshape((1, 3)), direction.reshape((1, 3))

    order = 41
    spatial = (np.arange(order, dtype=np.float64) + 0.5) * (2.0 / order) - 1.0
    angular_m = np.asarray((0.0,)) if geometry.beam_meridional_half_divergence_mrad <= 0.0 else np.linspace(-1.0, 1.0, 5)
    angular_s = np.asarray((0.0,)) if geometry.beam_sagittal_half_divergence_mrad <= 0.0 else np.linspace(-1.0, 1.0, 5)
    angle = math.radians(float(geometry.beam_profile_azimuth_deg))
    c, s = math.cos(angle), math.sin(angle)
    axis_u = np.asarray((0.0, c, s), dtype=np.float64)
    axis_v = np.asarray((0.0, -s, c), dtype=np.float64)
    beam_point = np.asarray(incident_beam_point(geometry), dtype=np.float64)
    half_u, half_v = (0.5 * float(geometry.beam_input_width_mm),
                      0.5 * float(geometry.beam_input_height_mm))
    half_sizes = 0.5 * np.asarray((geometry.specimen_x_mm, geometry.specimen_y_mm,
                                  geometry.specimen_z_mm), dtype=np.float64)
    minimum_x = float(st.sample_center[0] - np.sum(half_sizes * np.abs(st.sample_rotation[0, :])))
    upstream_x = minimum_x - 1000.0
    origins, directions = [], []
    for coordinate_u in spatial:
        for coordinate_v in spatial:
            sample_point = beam_point + coordinate_u * half_u * axis_u + coordinate_v * half_v * axis_v
            for angle_m in angular_m:
                for angle_s in angular_s:
                    # Divergence axes rotate together with the configured
                    # beam-profile frame; this avoids a hidden Y/Z assumption.
                    direction = _unit(
                        np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
                        + math.tan(
                            float(angle_m)
                            * float(geometry.beam_meridional_half_divergence_mrad) * 1.0e-3
                        ) * axis_u
                        + math.tan(
                            float(angle_s)
                            * float(geometry.beam_sagittal_half_divergence_mrad) * 1.0e-3
                        ) * axis_v,
                        "прямой падающий луч",
                    )
                    origin = sample_point + ((upstream_x - sample_point[0]) / direction[0]) * direction
                    origins.append(origin)
                    directions.append(direction)
    return np.asarray(origins, dtype=np.float64), np.asarray(directions, dtype=np.float64)


def _visible_sample_ray_hull(geometry: InstrumentGeometry, origins: np.ndarray,
                             directions: np.ndarray):
    """Clip sampled rays by the specimen and reject rays shadowed by the table."""
    from .sample_alignment import _current_table_box, _ray_box_intersections

    st = state(geometry)
    half_sizes = 0.5 * np.asarray((geometry.specimen_x_mm, geometry.specimen_y_mm,
                                  geometry.specimen_z_mm), dtype=np.float64)
    sample_hits, sample_entry, chords = _ray_box_intersections(
        origins, directions, st.sample_center, st.sample_rotation, half_sizes
    )
    table_center, table_axes, table_half_sizes = _current_table_box(geometry, st)
    table_hits, table_entry, _ = _ray_box_intersections(
        origins, directions, table_center, table_axes, table_half_sizes
    )
    shadowed = sample_hits & table_hits & (table_entry < sample_entry - 1.0e-7)
    visible = sample_hits & ~shadowed
    indices = np.flatnonzero(visible)
    if not len(indices):
        return (np.empty((0, 3), dtype=np.float64), (),
                np.empty(3, dtype=np.float64), 0.0, bool(np.any(shadowed)))
    entry_points = origins[indices] + sample_entry[indices, None] * directions[indices]
    exit_points = entry_points + chords[indices, None] * directions[indices]
    candidates = np.vstack((entry_points, exit_points))
    candidates = _unique_points(candidates.tolist(), 1.0e-7)
    if len(candidates) < 4:
        return (candidates, (), np.mean(candidates, axis=0), 0.0,
                bool(np.any(shadowed)))
    try:
        hull = ConvexHull(candidates)
    except QhullError:
        return (candidates, (), np.mean(candidates, axis=0), 0.0,
                bool(np.any(shadowed)))
    vertices = candidates[np.asarray(hull.vertices, dtype=int)]
    faces = tuple(candidates[np.asarray(face, dtype=int)] for face in hull.simplices)
    centroid = _polyhedron_centroid(candidates, hull)
    return vertices, faces, centroid, float(hull.volume), bool(np.any(shadowed))


def build_diffracted_beam_geometry(
    geometry: InstrumentGeometry,
    outgoing_direction_lab: Iterable[float],
    *,
    incident_profile_polygon_lab_mm: np.ndarray | None = None,
    incident_direction_lab: Iterable[float] | None = None,
    incident_ray_origin_lab_mm: Iterable[float] | None = None,
    incident_rays: tuple[np.ndarray, np.ndarray] | None = None,
    detector_pose_deg: tuple[float, float] | None = None,
    occluder_polygons_lab_mm: Iterable[np.ndarray] | None = None,
    occlusion_resolution: int = DEFAULT_OCCLUSION_RESOLUTION,
) -> DiffractedBeamGeometry:
    """Clip the finite incident bundle by the sample and project its output.

    ``incident_profile_polygon_lab_mm`` is a cross-section at any plane
    transverse to ``incident_direction_lab``.  It is swept parallel to that
    direction and clipped exactly against the finite rectangular specimen.
    If no polygon is supplied, the current central incident ray is intersected
    with the sample and used as a point-source fallback (no finite-area claim).
    Opaque instrument polygons split the outgoing beam at their first
    intersection; the counterfactual continuation and detector shadow remain
    visible in a separate warning colour.
    """
    geometry.validate()
    st = state(geometry)
    center = np.asarray(st.sample_center, dtype=np.float64)
    rotation = np.asarray(st.sample_rotation, dtype=np.float64)
    half_sizes = 0.5 * np.asarray((geometry.specimen_x_mm, geometry.specimen_y_mm,
                                  geometry.specimen_z_mm), dtype=np.float64)
    outgoing = _unit(outgoing_direction_lab, "направление дифрагированного пучка")

    profile_candidate = (None if incident_profile_polygon_lab_mm is None
                         else np.asarray(incident_profile_polygon_lab_mm, dtype=np.float64))
    finite_profile = (profile_candidate is not None and geometry.beam_envelope_enabled
                      and profile_candidate.ndim == 2 and profile_candidate.shape[1:] == (3,)
                      and len(profile_candidate) >= 3)
    shadowed_rays = False
    if incident_rays is not None:
        ray_origins = np.asarray(incident_rays[0], dtype=np.float64)
        ray_directions = np.asarray(incident_rays[1], dtype=np.float64)
        if (ray_origins.ndim != 2 or ray_origins.shape[1] != 3
                or ray_directions.shape != ray_origins.shape
                or not np.isfinite(ray_origins).all() or not np.isfinite(ray_directions).all()):
            raise ValueError("incident_rays должны содержать согласованные конечные массивы N×3")
        ray_directions = np.asarray([_unit(row, "направление луча") for row in ray_directions])
        (vertices_for_projection, faces, source_center, volume,
         shadowed_rays) = _visible_sample_ray_hull(geometry, ray_origins, ray_directions)
    elif finite_profile:
        profile = profile_candidate
        incoming = _unit(incident_direction_lab if incident_direction_lab is not None
                         else (1.0, 0.0, 0.0), "направление падающего пучка")
        constraints = _box_halfspaces(center, rotation, half_sizes)
        constraints.extend(_prism_halfspaces(profile, incoming))
        scale_mm = max(float(np.max(half_sizes)), float(geometry.detector_distance_mm), 1.0)
        vertices = _halfspace_intersection_vertices(constraints, scale_mm=scale_mm)
        if len(vertices) >= 4:
            try:
                hull = ConvexHull(vertices)
                if float(hull.volume) > 1.0e-10:
                    hull_vertices = vertices[np.asarray(hull.vertices, dtype=int)]
                    faces = tuple(
                        np.asarray(vertices[np.asarray(face, dtype=int)], dtype=np.float64)
                        for face in hull.simplices
                    )
                    volume = float(hull.volume)
                    source_center = _polyhedron_centroid(vertices, hull)
                    vertices_for_projection = hull_vertices
                else:
                    faces, volume = (), 0.0
                    source_center = np.mean(vertices, axis=0)
                    vertices_for_projection = vertices
            except QhullError:
                faces, volume = (), 0.0
                source_center = np.mean(vertices, axis=0)
                vertices_for_projection = vertices
        else:
            faces, volume = (), 0.0
            source_center = np.empty(3, dtype=np.float64)
            vertices_for_projection = np.empty((0, 3), dtype=np.float64)
    else:
        incoming = _unit(incident_direction_lab if incident_direction_lab is not None
                         else (1.0, 0.0, 0.0), "направление падающего пучка")
        if incident_ray_origin_lab_mm is not None:
            ray_origin = np.asarray(tuple(incident_ray_origin_lab_mm), dtype=np.float64)
        else:
            beam_point = np.asarray(incident_beam_point(geometry), dtype=np.float64)
            ray_origin = beam_point - 2000.0 * incoming
        chord = _ray_box_chord(ray_origin, incoming, center, rotation, half_sizes)
        if chord is None:
            vertices_for_projection = np.empty((0, 3), dtype=np.float64)
            faces, volume = (), 0.0
            source_center = np.empty(3, dtype=np.float64)
        else:
            entry, exit_point = chord
            vertices_for_projection = np.asarray((entry, exit_point), dtype=np.float64)
            source_center = 0.5 * (entry + exit_point)
            faces, volume = (), 0.0

    if not len(vertices_for_projection):
        target = DetectorRayTarget(
            False, None, None, None, None, False,
            "Падающий пучок не пересекает конечный объём образца; положение детектора не рассчитано.",
        )
        return DiffractedBeamGeometry(
            np.empty((0, 3), dtype=np.float64), (), np.empty(3, dtype=np.float64),
            0.0, bool(finite_profile), outgoing, np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64), (), np.empty((0, 3), dtype=np.float64),
            target, (
                "Пучок не достигает конечного объёма образца: он не пересекает тело "
                "или полностью затенён столиком при текущем положении s⊥."
            ),
        )

    # Anchor the outgoing envelope on the true downstream face of the finite
    # specimen, not on an artificial plane normal to k_f.  The illuminated
    # volume is clipped against the oriented sample box; intersecting its
    # vertices with the selected exit face yields the exact planar footprint
    # supported by the current polyhedral model.
    outgoing_center = np.asarray(source_center, dtype=np.float64)
    source_polygon = np.empty((0, 3), dtype=np.float64)
    if len(vertices_for_projection) >= 4 and volume > 0.0:
        source_polygon, face_centroid = _sample_exit_face_footprint(
            vertices_for_projection, center, source_center, rotation, half_sizes, outgoing,
        )
        if len(source_polygon) >= 3:
            outgoing_center = face_centroid

    target = detector_target_for_ray(geometry, outgoing_center, outgoing)
    detector_polygon, active_intersection, side_faces = _target_detector_footprint(
        geometry, source_polygon, outgoing_center, outgoing, target,
        detector_pose_deg=detector_pose_deg,
    ) if len(source_polygon) >= 3 else (
        np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), ()
    )

    shadow_side_faces: tuple[np.ndarray, ...] = ()
    shadow_contact_faces: tuple[np.ndarray, ...] = ()
    detector_visible_polygons: tuple[np.ndarray, ...] = (
        (np.asarray(active_intersection, dtype=np.float64),)
        if len(active_intersection) >= 3 else ()
    )
    # The display copy sits 0.025 mm in front of the active-window face to
    # avoid z-fighting; detector_active_intersection remains the exact plane.
    display_detector_angle = (
        float(detector_pose_deg[0]) if detector_pose_deg is not None
        else (float(target.detector_angle_deg) if target.detector_angle_deg is not None else None)
    )
    if len(active_intersection) >= 3 and display_detector_angle is not None:
        display_gamma = math.radians(display_detector_angle)
        display_radial = np.asarray((math.cos(display_gamma), math.sin(display_gamma), 0.0))
        detector_visible_polygons = (
            np.asarray(active_intersection, dtype=np.float64) - 0.025 * display_radial[None, :],
        )
    detector_shadow_polygons: tuple[np.ndarray, ...] = ()
    shadowed_ray_fraction = 0.0
    if len(source_polygon) >= 3 and occluder_polygons_lab_mm is not None:
        if detector_pose_deg is None:
            if target.reachable and target.hit_lab_mm is not None and target.detector_angle_deg is not None:
                detector_azimuth = float(target.detector_angle_deg)
                detector_center = np.asarray(target.hit_lab_mm, dtype=np.float64)
            else:
                detector_center = None
        else:
            detector_azimuth = float(detector_pose_deg[0])
            gamma = math.radians(detector_azimuth)
            axis_xy = np.asarray((geometry.omega_eccentricity_x_mm,
                                  geometry.omega_eccentricity_y_mm), dtype=np.float64)
            detector_center = np.asarray((
                axis_xy[0] + float(geometry.detector_distance_mm) * math.cos(gamma),
                axis_xy[1] + float(geometry.detector_distance_mm) * math.sin(gamma),
                float(incident_beam_point(geometry)[2]) + float(detector_pose_deg[1]),
            ), dtype=np.float64)
        if detector_center is not None:
            from .instrument_occlusion import split_parallel_beam_by_occluders

            split = split_parallel_beam_by_occluders(
                source_polygon, outgoing,
                detector_center_lab_mm=detector_center,
                detector_azimuth_deg=detector_azimuth,
                detector_matrix_size_mm=float(geometry.detector_matrix_size_mm),
                occluder_polygons_lab_mm=occluder_polygons_lab_mm,
                resolution=occlusion_resolution,
            )
            if int(split["projected_facet_count"]) > 0:
                visible_faces = tuple(split["visible_faces"])
                if visible_faces:
                    side_faces = visible_faces
                shadow_side_faces = tuple(split["shadow_faces"])
                shadow_contact_faces = tuple(split["shadow_contact_faces"])
                detector_visible_polygons = tuple(split["visible_detector"])
                detector_shadow_polygons = tuple(split["shadow_detector"])
                shadowed_ray_fraction = float(split["occluded_fraction"])

    if finite_profile and volume > 0.0:
        note = (
            "Показана геометрическая огибающая дифракции от части конечного пучка, "
            "пересекающей образец; распределение интенсивности не моделируется."
        )
        if incident_rays is not None:
            note += " Засветка проверена по детерминированной фазово-пространственной сетке с исключением лучей, перекрытых столиком."
        if shadowed_rays:
            note += " Часть входного пучка затеняется столиком; форма остаточного объёма показана выпуклой огибающей."
    else:
        note = (
            "Для выходного направления использована точка в середине хорды центрального луча; "
            "конечная площадь пучка не моделировалась."
        )
    if target.reachable and not target.within_vertical_editor_range:
        note += " Требуемое вертикальное смещение матрицы превышает диапазон редактора."
    if shadowed_ray_fraction > 0.0:
        note += (
            f" Препятствия установки перекрывают около "
            f"{100.0 * shadowed_ray_fraction:.1f}% площади геометрической огибающей; "
            "зелёным показан путь до первого препятствия, оранжево-красным — "
            "недостижимое продолжение и его след без затенения."
        )
    return DiffractedBeamGeometry(
        np.asarray(vertices_for_projection, dtype=np.float64), tuple(faces),
        np.asarray(source_center, dtype=np.float64), float(volume), bool(finite_profile),
        outgoing, np.asarray(source_polygon, dtype=np.float64),
        np.asarray(detector_polygon, dtype=np.float64), tuple(side_faces),
        np.asarray(active_intersection, dtype=np.float64), target, note,
        tuple(shadow_side_faces), tuple(detector_visible_polygons),
        tuple(detector_shadow_polygons), float(shadowed_ray_fraction),
        tuple(shadow_contact_faces),
    )


def configured_incident_bundle(geometry: InstrumentGeometry, wavelength_A: float):
    """Return (cross-section, direction, ray-origin) for the configured input beam.

    With the Si monochromator enabled the profile is taken from the existing
    Kα branch envelope nearest the requested diffraction wavelength.  Without
    the monochromator, the user-entered width/height define a uniform
    rectangular top-hat profile at the sample plane when beam envelopes are
    enabled.  If envelopes are disabled, only a central ray is returned.
    """
    geometry.validate()
    if geometry.monochromator_enabled:
        from .silicon_monochromator import trace_silicon_bragg_monochromator

        trace = trace_silicon_bragg_monochromator(
            beam_point=incident_beam_point(geometry),
            hkl=geometry.monochromator_hkl,
            asymmetry_deg=geometry.monochromator_asymmetry_deg,
            roll_deg=geometry.monochromator_roll_deg,
            wavelength_source=geometry.monochromator_line_source,
            cell_source=geometry.monochromator_cell_source,
            source_to_crystal_mm=geometry.monochromator_source_distance_mm,
            crystal_to_sample_mm=geometry.monochromator_to_sample_mm,
            crystal_length_mm=geometry.monochromator_crystal_length_mm,
            crystal_thickness_mm=geometry.monochromator_crystal_thickness_mm,
            crystal_width_mm=geometry.monochromator_crystal_width_mm,
        )
        branches = (
            (float(trace.wavelength_kalpha1_angstrom), trace.reflection_point_kalpha1,
             trace.exit_direction_kalpha1),
            (float(trace.wavelength_kalpha2_angstrom), trace.reflection_point_kalpha2,
             trace.exit_direction_kalpha2),
        )
        _branch_lambda, ray_origin, ray_direction = min(
            branches, key=lambda item: abs(item[0] - float(wavelength_A))
        )
        profile = None
        if geometry.beam_envelope_enabled:
            from .beam_envelope import build_beam_envelope

            envelope = build_beam_envelope(geometry, trace)
            branch_index = 0 if abs(branches[0][0] - float(wavelength_A)) <= abs(
                branches[1][0] - float(wavelength_A)
            ) else 1
            selected = envelope.branches[branch_index]
            profile = (np.asarray(selected.sample_plane_polygon, dtype=np.float64)
                       if len(selected.sample_plane_polygon) >= 3 else None)
            ray_direction = selected.exit_direction
            ray_origin = selected.reflection_point
        return profile, _unit(ray_direction, "выход Si-монохроматора"), np.asarray(ray_origin, dtype=float)

    if geometry.beam_envelope_enabled:
        profile, direction = _direct_incident_profile(geometry)
        return profile, direction, np.asarray(incident_beam_point(geometry), dtype=float) - 2000.0 * direction
    direction = np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
    origin = np.asarray(incident_beam_point(geometry), dtype=np.float64) - 2000.0 * direction
    return None, direction, origin
