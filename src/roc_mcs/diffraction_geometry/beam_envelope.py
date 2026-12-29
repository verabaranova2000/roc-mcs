"""Finite rectangular ray-bundle envelopes for the Si monochromator.

This is a geometric phase-space envelope, not a dynamical-diffraction solver.
It propagates a finite rectangular cross-section and bounded angular spread
through the existing central-ray solution, then intersects the bundle with
sample reference and detector planes. All dimensions are millimetres; input
half-divergences are in milliradians.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from .detector_assembly import detector_assembly_geometry
from .instrument_kinematics import InstrumentGeometry, state
from .xray_tube_source import INSTALLED_XRAY_TUBE

_EPS = 1.0e-10
_TPX3_PIXELS = 256


def _unit(vector: Iterable[float]) -> np.ndarray:
    value = np.asarray(tuple(vector), dtype=float)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(value).all() or norm <= _EPS:
        raise ValueError("Вырожденный вектор в модели огибающей пучка")
    return value / norm


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Monotonic-chain hull; returns indices in counter-clockwise order."""
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
        return np.arange(len(p), dtype=int)
    unique = sorted(set((float(x), float(y), i) for i, (x, y) in enumerate(p)))
    if len(unique) < 3:
        return np.asarray([item[2] for item in unique], dtype=int)

    def cross(o, a, b):
        return ((a[0] - o[0]) * (b[1] - o[1])
                - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[tuple[float, float, int]] = []
    for item in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], item) <= 1.0e-12:
            lower.pop()
        lower.append(item)
    upper: list[tuple[float, float, int]] = []
    for item in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], item) <= 1.0e-12:
            upper.pop()
        upper.append(item)
    return np.asarray([item[2] for item in lower[:-1] + upper[:-1]], dtype=int)


def _plane_intersection(origin: np.ndarray, direction: np.ndarray,
                        point: np.ndarray, normal: np.ndarray) -> np.ndarray | None:
    denominator = float(np.dot(direction, normal))
    if abs(denominator) <= _EPS:
        return None
    distance = float(np.dot(point - origin, normal) / denominator)
    if distance < -_EPS:
        return None
    return origin + max(distance, 0.0) * direction


def _ray_box_entry(origin: np.ndarray, direction: np.ndarray, center: np.ndarray,
                    axes: np.ndarray, half_sizes: np.ndarray):
    """Intersect a ray with an oriented specimen box; return entry and face id."""
    relative = origin - center
    local_o = axes.T @ relative
    local_d = axes.T @ direction
    near, far = -math.inf, math.inf
    near_face = -1
    for axis_index in range(3):
        component = float(local_d[axis_index])
        coordinate = float(local_o[axis_index])
        half = float(half_sizes[axis_index])
        if abs(component) <= _EPS:
            if coordinate < -half or coordinate > half:
                return None, -1
            continue
        t0 = (-half - coordinate) / component
        t1 = (+half - coordinate) / component
        face = -1 if component > 0.0 else +1
        if t0 > t1:
            t0, t1 = t1, t0
            face = +1 if component > 0.0 else -1
        if t0 > near:
            near = t0
            near_face = axis_index * 2 + (1 if face > 0 else 0)
        far = min(far, t1)
        if near > far:
            return None, -1
    if far < 0.0:
        return None, -1
    distance = max(near, 0.0)
    if not math.isfinite(distance):
        return None, -1
    return origin + distance * direction, near_face


def _hull_3d(points: np.ndarray, axis_u: np.ndarray, axis_v: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return points
    coordinates = np.column_stack((points @ axis_u, points @ axis_v))
    indices = _convex_hull_2d(coordinates)
    return points[indices]


def beam_envelope_side_facets(branch) -> tuple[np.ndarray, ...]:
    """Return the side facets of the *unclipped* incident beam envelope.

    The envelope starts at the Si exit section (``exit_corners``) and ends at
    the complete virtual specimen-reference section
    (``sample_plane_polygon``; LAB X=0).  It is deliberately independent of
    ``specimen_face_patches``: those patches describe only the part of the
    incident bundle that actually intersects the finite specimen and must not
    be used as the terminal section of the incoming beam.

    The two end caps are returned separately by the renderers.  This function
    returns only the triangulated lateral boundary of the convex ray-bundle
    envelope, so every view uses the same full-section geometry without
    drawing internal triangulation edges on the end caps.
    """
    start = np.asarray(getattr(branch, "exit_corners", ()), dtype=np.float64)
    end = np.asarray(getattr(branch, "sample_plane_polygon", ()), dtype=np.float64)
    if (start.ndim != 2 or start.shape[1:] != (3,) or len(start) < 3
            or end.ndim != 2 or end.shape[1:] != (3,) or len(end) < 3
            or not np.isfinite(start).all() or not np.isfinite(end).all()):
        return ()

    points = np.vstack((start, end))
    scale = max(float(np.max(np.abs(points))), 1.0)
    tolerance = max(1.0e-8, scale * 1.0e-10)
    # Deduplicate shared corners without quantising the coordinates used by
    # the returned mesh.
    keys = np.round(points / tolerance).astype(np.int64)
    _unique_keys, unique_indices = np.unique(keys, axis=0, return_index=True)
    points = points[np.sort(unique_indices)]
    if len(points) < 4:
        return ()

    def plane(poly: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        origin = poly[0]
        for index in range(1, len(poly) - 1):
            normal = np.cross(poly[index] - origin, poly[index + 1] - origin)
            norm = float(np.linalg.norm(normal))
            if norm > tolerance * tolerance:
                return origin, normal / norm
        return None

    start_plane = plane(start)
    end_plane = plane(end)
    if start_plane is None or end_plane is None:
        return ()

    try:
        from scipy.spatial import ConvexHull, QhullError
    except ImportError:  # pragma: no cover - SciPy is a required runtime dependency
        return ()
    try:
        hull = ConvexHull(points)
    except (QhullError, ValueError):
        return ()
    if float(hull.volume) <= tolerance ** 3:
        return ()

    facets: list[np.ndarray] = []
    for simplex in hull.simplices:
        triangle = points[np.asarray(simplex, dtype=int)]
        area2 = float(np.linalg.norm(np.cross(
            triangle[1] - triangle[0], triangle[2] - triangle[0]
        )))
        if area2 <= tolerance * tolerance:
            continue
        # Exclude the two planar end caps.  They are drawn as their original
        # polygons, preserving the full input and virtual sample sections.
        on_start = np.all(np.abs((triangle - start_plane[0]) @ start_plane[1]) <= tolerance)
        on_end = np.all(np.abs((triangle - end_plane[0]) @ end_plane[1]) <= tolerance)
        if on_start or on_end:
            continue
        facets.append(triangle.copy())
    return tuple(facets)


def _clip_polygon_to_rectangle(points: np.ndarray, half_u: float, half_v: float) -> np.ndarray:
    """Clip a 2-D convex polygon to the specimen face rectangle."""
    polygon = [np.asarray(point, dtype=float) for point in np.asarray(points, dtype=float)]
    boundaries = (
        (0, -float(half_u), True),
        (0, +float(half_u), False),
        (1, -float(half_v), True),
        (1, +float(half_v), False),
    )
    for axis, bound, keep_greater in boundaries:
        if not polygon:
            break
        output = []
        previous = polygon[-1]
        previous_inside = (previous[axis] >= bound - 1e-10 if keep_greater
                           else previous[axis] <= bound + 1e-10)
        for current in polygon:
            current_inside = (current[axis] >= bound - 1e-10 if keep_greater
                              else current[axis] <= bound + 1e-10)
            if current_inside != previous_inside:
                delta = float(current[axis] - previous[axis])
                if abs(delta) > _EPS:
                    fraction = (bound - float(previous[axis])) / delta
                    output.append(previous + fraction * (current - previous))
            if current_inside:
                output.append(current)
            previous, previous_inside = current, current_inside
        polygon = output
    if len(polygon) < 3:
        return np.empty((0, 2), dtype=float)
    result = np.asarray(polygon, dtype=float)
    # Remove consecutive duplicates introduced when a hull vertex lies on a clip edge.
    kept = [result[0]]
    for point in result[1:]:
        if np.linalg.norm(point - kept[-1]) > 1e-9:
            kept.append(point)
    if len(kept) > 2 and np.linalg.norm(kept[0] - kept[-1]) <= 1e-9:
        kept.pop()
    result = np.asarray(kept, dtype=float)
    if len(result) < 3:
        return np.empty((0, 2), dtype=float)
    area2 = float(np.dot(result[:, 0], np.roll(result[:, 1], -1))
                  - np.dot(result[:, 1], np.roll(result[:, 0], -1)))
    if abs(area2) <= 1e-10:
        return np.empty((0, 2), dtype=float)
    if area2 < 0.0:
        result = result[::-1]
    return result


def _specimen_face_footprints(
    ray_origins: np.ndarray,
    ray_directions: np.ndarray,
    center: np.ndarray,
    axes: np.ndarray,
    half_sizes: np.ndarray,
    *,
    entering: bool = True,
) -> tuple[tuple[int, np.ndarray, np.ndarray], ...]:
    """Return convex ray-bundle footprints clipped to actual specimen faces.

    ``entering=True`` selects faces crossed in the inward direction;
    ``entering=False`` selects the downstream exit faces. The finite
    phase-space bundle is sampled on a deterministic stratified lattice.
    Intersections are grouped by physical face, convex-hulled within that face,
    and clipped to its exact rectangular boundary. Each face is handled
    independently; the footprint is a geometric support approximation at the
    stated phase-space sampling density, not an intensity distribution.
    """
    origins = np.asarray(ray_origins, dtype=float).reshape((-1, 3))
    directions = np.asarray(ray_directions, dtype=float).reshape((-1, 3))
    center = np.asarray(center, dtype=float)
    axes = np.asarray(axes, dtype=float)
    half_sizes = np.asarray(half_sizes, dtype=float)
    patches: list[tuple[int, np.ndarray, np.ndarray]] = []

    for axis_index in range(3):
        other = [index for index in range(3) if index != axis_index]
        axis_normal = axes[:, axis_index]
        u_axis = axes[:, other[0]]
        v_axis = axes[:, other[1]]
        for sign in (-1.0, +1.0):
            outward_normal = sign * axis_normal
            face_center = center + sign * half_sizes[axis_index] * axis_normal
            denominators = directions @ outward_normal
            # Inward and outward crossings are separate physical boundaries.
            candidate = denominators < -_EPS if entering else denominators > _EPS
            if not np.any(candidate):
                continue
            distances = np.full(len(origins), np.nan, dtype=float)
            distances[candidate] = (
                (face_center[None, :] - origins[candidate]) @ outward_normal
            ) / denominators[candidate]
            candidate &= np.isfinite(distances) & (distances >= -_EPS)
            if np.count_nonzero(candidate) < 3:
                continue
            hits = origins[candidate] + np.maximum(distances[candidate], 0.0)[:, None] * directions[candidate]
            relative = hits - center[None, :]
            coordinates = np.column_stack((relative @ u_axis, relative @ v_axis))
            hull = coordinates[_convex_hull_2d(coordinates)]
            clipped = _clip_polygon_to_rectangle(
                hull, half_sizes[other[0]], half_sizes[other[1]]
            )
            if len(clipped) < 3:
                continue
            polygon = (
                center[None, :]
                + clipped[:, 0, None] * u_axis[None, :]
                + clipped[:, 1, None] * v_axis[None, :]
                + sign * half_sizes[axis_index] * axis_normal[None, :]
            )
            face_id = axis_index * 2 + (1 if sign > 0.0 else 0)
            patches.append((face_id, polygon, outward_normal.copy()))
    return tuple(patches)


@dataclass(frozen=True)
class BeamBranchEnvelope:
    """One wavelength-resolved rectangular ray bundle."""
    label: str
    reflection_point: np.ndarray
    exit_direction: np.ndarray
    meridional_axis: np.ndarray
    sagittal_axis: np.ndarray
    profile_width_axis: np.ndarray
    profile_height_axis: np.ndarray
    exit_corners: np.ndarray
    sample_plane_points: np.ndarray
    sample_plane_polygon: np.ndarray
    sample_edge_rays: np.ndarray
    detector_points: np.ndarray
    detector_edge_rays: np.ndarray
    detector_polygon: np.ndarray
    specimen_entry_points: np.ndarray
    specimen_entry_polygon: np.ndarray
    specimen_entry_face: int | None
    specimen_face_patches: tuple[tuple[int, np.ndarray, np.ndarray], ...]
    specimen_exit_face_patches: tuple[tuple[int, np.ndarray, np.ndarray], ...]
    output_width_mm: float
    output_height_mm: float
    equivalent_input_width_mm: float
    equivalent_input_height_mm: float
    half_divergence_meridional_mrad: float
    half_divergence_sagittal_mrad: float
    detector_center_hit: np.ndarray | None


@dataclass(frozen=True)
class BeamEnvelope:
    """Pair of Kα envelopes and detector-plane comparison metrics."""
    branches: tuple[BeamBranchEnvelope, BeamBranchEnvelope]
    detector_delta_u_mm: float | None
    detector_delta_u_px: float | None
    detector_pixel_pitch_mm: float | None
    detector_sample_coverage: tuple[bool, bool] | None
    vertical_edge_deviation_deg: float | None


@dataclass(frozen=True)
class BeamPhaseSpaceRays:
    """Deterministic uniform phase-space sample for one wavelength branch."""

    label: str
    origins: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    profile_origin: np.ndarray
    profile_axis_u: np.ndarray
    profile_axis_v: np.ndarray
    half_width_mm: float
    half_height_mm: float
    angular_directions: np.ndarray
    angular_weights: np.ndarray


def tube_focus_geometric_half_divergences_mrad(g: InstrumentGeometry) -> tuple[float, float]:
    """Return the exact rectangular-source cone in meridional/sagittal axes.

    The physical source has independent angles alpha (beam to anode plane),
    beta (focus orientation in the anode plane), and gamma (mount azimuth about
    the central ray).  The projected long/short edge vectors are resolved into
    the instrument meridional/sagittal basis; their absolute half-span sum is
    the exact axis-aligned support of the projected parallelogram.

    This is the unfiltered geometric cone subtended by the source at Si. It is
    deliberately NOT applied to the outgoing beam: dynamical diffraction must
    clip the source phase space first. The legacy 3-degree project-pitch field
    is not used by this physical calculation.
    """
    distance = float(g.monochromator_source_distance_mm)
    long_size = float(INSTALLED_XRAY_TUBE.physical_focus_long_mm)
    short_size = float(INSTALLED_XRAY_TUBE.physical_focus_short_mm)
    alpha = math.radians(float(g.source_anode_takeoff_angle_deg))
    beta = math.radians(float(g.source_focus_beta_deg))
    gamma = math.radians(float(g.monochromator_focus_azimuth_deg))
    if not all(math.isfinite(value) and value > 0.0 for value in (distance, short_size, long_size)):
        raise ValueError("Расстояние и физические размеры фокального пятна должны быть положительными")

    # In the transverse plane: p is rotated by gamma from meridional towards
    # sagittal; r = p x k gives the orthogonal in-plane transverse direction.
    p_m, p_s = math.cos(gamma), math.sin(gamma)
    r_m, r_s = math.sin(gamma), -math.cos(gamma)
    sin_alpha = math.sin(alpha)
    cos_beta, sin_beta = math.cos(beta), math.sin(beta)

    long_m = -sin_alpha * cos_beta * p_m - sin_beta * r_m
    long_s = -sin_alpha * cos_beta * p_s - sin_beta * r_s
    short_m = -sin_alpha * sin_beta * p_m + cos_beta * r_m
    short_s = -sin_alpha * sin_beta * p_s + cos_beta * r_s
    half_m = 0.5 * (long_size * abs(long_m) + short_size * abs(short_m))
    half_s = 0.5 * (long_size * abs(long_s) + short_size * abs(short_s))
    return (
        math.atan2(half_m, distance) * 1000.0,
        math.atan2(half_s, distance) * 1000.0,
    )


def _branch_beam_profile(
    g: InstrumentGeometry,
    point: np.ndarray,
    direction: np.ndarray,
    meridional_axis: np.ndarray,
    sagittal_axis: np.ndarray,
    asymmetry_factor: float,
    reference_input_sizes: tuple[float, float] | None = None,
):
    """Resolve one branch's finite section and outgoing angular support.

    ``before_si`` retains the historic input-plane contract. ``sample_plane``
    uses the requested Kα1 full widths as the reference at LAB X=0 and solves
    the inverse support problem at Si. Kα2 is propagated from exactly the same
    pre-Si section, preserving the real wavelength-dependent b₂ magnification.
    The inverse uses the same bounded rectangular phase-space model as the
    renderer; it does not infer a Darwin width or an intensity profile.
    """
    width = float(g.beam_input_width_mm)
    height = float(g.beam_input_height_mm)
    profile_angle = math.radians(float(g.beam_profile_azimuth_deg))
    cp, sp = math.cos(profile_angle), math.sin(profile_angle)
    b = abs(float(asymmetry_factor))
    if not math.isfinite(b) or b <= _EPS:
        raise ValueError("Недопустимый фактор асимметрии при построении огибающей")

    input_m = math.radians(float(g.beam_meridional_half_divergence_mrad) * 1.0e-3)
    input_s = math.radians(float(g.beam_sagittal_half_divergence_mrad) * 1.0e-3)
    if g.beam_divergence_reference == "before_si":
        divergence_m = b * input_m
        divergence_s = input_s
    else:
        divergence_m = input_m
        divergence_s = input_s

    m = _unit(meridional_axis)
    s = _unit(sagittal_axis)
    k = _unit(direction)
    profile_u = (cp / b) * m + sp * s
    profile_v = (-sp / b) * m + cp * s
    eu = cp * m + sp * s
    ev = -sp * m + cp * s

    if g.beam_profile_reference == "before_si":
        half_width = 0.5 * width
        half_height = 0.5 * height
        output_width = width * float(np.linalg.norm(profile_u))
        output_height = height * float(np.linalg.norm(profile_v))
        equivalent_input_width = width
        equivalent_input_height = height
    else:
        # Compute the exact angular fan support on the X=0 sample reference
        # plane. Every ray starts at the same Si point and intersects the same
        # plane used by the main beam-envelope projection.
        if k[0] <= _EPS or float(point[0]) >= -_EPS:
            raise ValueError(
                "Режим сечения на плоскости образца требует, чтобы точка Si "
                "находилась перед плоскостью LAB X=0 и выходящий луч шёл по +X"
            )
        central_hit = np.asarray(point, dtype=float) + (
            -float(point[0]) / float(k[0])
        ) * k
        spread_u = 0.0
        spread_v = 0.0
        for sign_m in (-1.0, 1.0):
            for sign_s in (-1.0, 1.0):
                ray = _unit(
                    k
                    + sign_m * math.tan(divergence_m) * m
                    + sign_s * math.tan(divergence_s) * s
                )
                if ray[0] <= _EPS:
                    raise ValueError(
                        "Угловая огибающая содержит луч, не пересекающий плоскость образца по +X"
                    )
                distance = -float(point[0]) / float(ray[0])
                hit = np.asarray(point, dtype=float) + distance * ray
                displacement = hit - central_hit
                spread_u = max(spread_u, abs(float(np.dot(displacement, eu))))
                spread_v = max(spread_v, abs(float(np.dot(displacement, ev))))

        remaining_u = width - 2.0 * spread_u
        remaining_v = height - 2.0 * spread_v
        if remaining_u <= 1.0e-9 or remaining_v <= 1.0e-9:
            raise ValueError(
                "Заданная полуширина углового пучка сама превышает требуемое "
                "сечение на плоскости образца; уменьшите расходимость или увеличьте сечение"
            )
        # The exit section is a parallelogram generated by the two transformed
        # rectangle axes. Solve its support widths along the requested sample
        # profile axes after accounting for the propagated angular fan.
        support_matrix = np.asarray((
            (abs(float(np.dot(eu, profile_u))), abs(float(np.dot(eu, profile_v)))),
            (abs(float(np.dot(ev, profile_u))), abs(float(np.dot(ev, profile_v)))),
        ), dtype=float)
        if reference_input_sizes is None:
            try:
                equivalent = np.linalg.solve(
                    support_matrix, np.asarray((remaining_u, remaining_v), dtype=float)
                )
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    "Не удаётся обратить геометрию прямоугольного профиля при данном азимуте"
                ) from exc
            if not np.isfinite(equivalent).all() or np.any(equivalent <= 1.0e-9):
                raise ValueError(
                    "Требуемое сечение на плоскости образца несовместимо с заданным "
                    "азимутом профиля и асимметричным увеличением Si"
                )
            equivalent_input_width = float(equivalent[0])
            equivalent_input_height = float(equivalent[1])
        else:
            # Both spectral lines traverse the same incident beam cross-section.
            # The sample-plane target is referenced to Kα1; Kα2 is propagated
            # from that same pre-Si profile and therefore keeps its own b₂ gain.
            equivalent_input_width = float(reference_input_sizes[0])
            equivalent_input_height = float(reference_input_sizes[1])
        half_width = 0.5 * equivalent_input_width
        half_height = 0.5 * equivalent_input_height
        spatial_width = float(
            abs(float(np.dot(eu, profile_u))) * equivalent_input_width
            + abs(float(np.dot(eu, profile_v))) * equivalent_input_height
        )
        spatial_height = float(
            abs(float(np.dot(ev, profile_u))) * equivalent_input_width
            + abs(float(np.dot(ev, profile_v))) * equivalent_input_height
        )
        output_width = spatial_width + 2.0 * spread_u
        output_height = spatial_height + 2.0 * spread_v

    return (
        profile_u, profile_v, eu, ev, half_width, half_height,
        divergence_m, divergence_s, output_width, output_height,
        equivalent_input_width, equivalent_input_height,
    )


def sample_beam_phase_space_rays(
    g: InstrumentGeometry,
    trace,
    *,
    spatial_order: int = 25,
    angular_order: int = 5,
) -> tuple[BeamPhaseSpaceRays, BeamPhaseSpaceRays]:
    """Stratified-sample the configured uniform rectangular Kα phase space.

    Every ray represents an equal-volume cell in the output spatial rectangle
    and the bounded meridional/sagittal angular intervals. Cell-centre sampling
    avoids the endpoint bias of an inclusive grid and, unlike low-order
    Gauss-Legendre quadrature, does not overweight central nodes when the
    objective is a discontinuous ray/solid intersection indicator.

    The model therefore estimates the intercepted *fraction* of the configured
    uniform phase space. The profile may be referenced before Si or at X=0;
    its inverse transform is shared with the rendered envelope. It does not
    invent a Gaussian profile, measured flux,
    Kα spectral ratio or attenuation weighting. This sampler is separate from
    the boundary lattice used to render specimen-face polygons.
    """
    for name, order in (("spatial_order", spatial_order), ("angular_order", angular_order)):
        if isinstance(order, bool) or int(order) != order or int(order) < 2:
            raise ValueError(f"{name} должен быть целым числом не меньше 2")
    if not g.beam_envelope_enabled:
        raise ValueError("Конечная огибающая пучка отключена")
    width = float(g.beam_input_width_mm)
    height = float(g.beam_input_height_mm)
    if not all(math.isfinite(value) and value > 0.0 for value in (width, height)):
        raise ValueError("Размеры заданного сечения пучка должны быть положительными")

    # Midpoints of equal-width strata on [-1, 1]. All spatial and angular
    # cells have equal probability under the currently configured uniform model.
    spatial_nodes = (np.arange(int(spatial_order), dtype=float) + 0.5) * (2.0 / int(spatial_order)) - 1.0
    angular_nodes = (np.arange(int(angular_order), dtype=float) + 0.5) * (2.0 / int(angular_order)) - 1.0
    # Per-branch dimensions and angular support are resolved below because
    # b differs slightly between the two characteristic wavelengths.
    # Zero divergence is represented by one exact angular state; otherwise
    # use midpoint strata to avoid endpoint bias.

    bundles: list[BeamPhaseSpaceRays] = []
    common_input_sizes: tuple[float, float] | None = None
    for label, point, direction, b_value in (
        ("Kα₁", trace.reflection_point_kalpha1, trace.exit_direction_kalpha1,
         trace.asymmetry_factor_magnitude),
        ("Kα₂", trace.reflection_point_kalpha2, trace.exit_direction_kalpha2,
         trace.asymmetry_factor_kalpha2_magnitude),
    ):
        k = _unit(direction)
        meridional = np.asarray(trace.dispersion_direction, dtype=float)
        meridional = _unit(meridional - float(np.dot(meridional, k)) * k)
        sagittal = _unit(np.cross(k, meridional))
        (
            profile_u, profile_v, _eu, _ev, half_width, half_height,
            divergence_m, divergence_s, _out_width, _out_height,
            _input_width, _input_height,
        ) = _branch_beam_profile(
            g, np.asarray(point, dtype=float), k, meridional, sagittal, b_value,
            reference_input_sizes=common_input_sizes,
        )
        if g.beam_profile_reference == "sample_plane" and common_input_sizes is None:
            common_input_sizes = (2.0 * half_width, 2.0 * half_height)
        meridional_nodes = angular_nodes if divergence_m > 1.0e-15 else np.asarray((0.0,))
        sagittal_nodes = angular_nodes if divergence_s > 1.0e-15 else np.asarray((0.0,))
        cell_weight = 1.0 / (
            int(spatial_order) ** 2 * len(meridional_nodes) * len(sagittal_nodes)
        )

        angular_directions = np.asarray([
            _unit(
                k
                + angle_m * math.tan(divergence_m) * meridional
                + angle_s * math.tan(divergence_s) * sagittal
            )
            for angle_m in meridional_nodes
            for angle_s in sagittal_nodes
        ], dtype=float)
        angular_weights = np.full(
            len(angular_directions), 1.0 / len(angular_directions), dtype=float
        )
        origins: list[np.ndarray] = []
        directions: list[np.ndarray] = []
        for coordinate_u in spatial_nodes:
            for coordinate_v in spatial_nodes:
                origin = (
                    np.asarray(point, dtype=float)
                    + coordinate_u * half_width * profile_u
                    + coordinate_v * half_height * profile_v
                )
                for ray_direction in angular_directions:
                    origins.append(origin.copy())
                    directions.append(ray_direction.copy())
        origin_array = np.asarray(origins, dtype=float).reshape((-1, 3))
        direction_array = np.asarray(directions, dtype=float).reshape((-1, 3))
        weight_array = np.full(len(origin_array), cell_weight, dtype=float)
        weight_array /= float(np.sum(weight_array))
        bundles.append(BeamPhaseSpaceRays(
            label, origin_array, direction_array, weight_array,
            np.asarray(point, dtype=float).copy(), profile_u.copy(), profile_v.copy(),
            half_width, half_height, angular_directions, angular_weights,
        ))
    return bundles[0], bundles[1]


def build_beam_envelope(g: InstrumentGeometry, trace) -> BeamEnvelope:
    """Propagate finite rectangular phase-space bounds through the Si optic.

    The default input rectangle is defined immediately before the monochromator.
    In the optional sample-plane reference mode its requested support widths are
    imposed at LAB X=0 by an inverse rectangular phase-space calculation.
    The meridional spatial coordinate scales by 1/|b|. Manual angular support
    may be referenced before Si (legacy |b| scaling in the meridional plane) or
    after Si (direct measured output half-angle). This is a geometric envelope,
    not a dynamical-diffraction/rocking-curve model.
    """
    if not g.beam_envelope_enabled:
        raise ValueError("Огибающая пучка отключена")
    if g.beam_input_width_mm <= 0 or g.beam_input_height_mm <= 0:
        raise ValueError("Размеры заданного сечения пучка должны быть положительными")
    st = state(g)
    detector = detector_assembly_geometry(g) if g.detector_enabled else None

    results: list[BeamBranchEnvelope] = []
    central_detector_hits: list[np.ndarray | None] = []
    common_input_sizes: tuple[float, float] | None = None
    for index, (label, point, direction, b_value) in enumerate((
        ("Kα₁", trace.reflection_point_kalpha1, trace.exit_direction_kalpha1,
         trace.asymmetry_factor_magnitude),
        ("Kα₂", trace.reflection_point_kalpha2, trace.exit_direction_kalpha2,
         trace.asymmetry_factor_kalpha2_magnitude),
    )):
        k = _unit(direction)
        meridional = np.asarray(trace.dispersion_direction, dtype=float)
        meridional = meridional - float(np.dot(meridional, k)) * k
        meridional = _unit(meridional)
        sagittal = _unit(np.cross(k, meridional))
        (
            profile_u, profile_v, _eu, _ev, half_width, half_height,
            divergence_m, divergence_s, output_width, output_height,
            equivalent_input_width, equivalent_input_height,
        ) = _branch_beam_profile(
            g, np.asarray(point, dtype=float), k, meridional, sagittal, b_value,
            reference_input_sizes=common_input_sizes,
        )
        if g.beam_profile_reference == "sample_plane" and common_input_sizes is None:
            common_input_sizes = (2.0 * half_width, 2.0 * half_height)
        exit_corners = np.asarray((
            point - half_width * profile_u - half_height * profile_v,
            point + half_width * profile_u - half_height * profile_v,
            point + half_width * profile_u + half_height * profile_v,
            point - half_width * profile_u + half_height * profile_v,
        ), dtype=float)

        # Four spatial corners x four independent angular corners form the
        # vertices of the bounded 4-D phase-space hyperrectangle. Their rays
        # define both the free-beam envelope and the specimen-face footprints.
        sample_hits: list[np.ndarray] = []
        detector_hits: list[np.ndarray] = []
        sample_edge_rays: list[np.ndarray] = []
        detector_edge_rays: list[np.ndarray] = []
        phase_ray_origins: list[np.ndarray] = []
        phase_ray_directions: list[np.ndarray] = []
        corner_signs = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
        for corner_index, corner in enumerate(exit_corners):
            edge_sign_m, edge_sign_s = corner_signs[corner_index]
            for sign_m in (-1.0, 1.0):
                for sign_s in (-1.0, 1.0):
                    ray_direction = _unit(
                        k + sign_m * math.tan(divergence_m) * meridional
                        + sign_s * math.tan(divergence_s) * sagittal
                    )
                    phase_ray_origins.append(np.asarray(corner, dtype=float))
                    phase_ray_directions.append(ray_direction)
                    if ray_direction[0] <= _EPS:
                        continue
                    distance_to_sample = -float(corner[0]) / float(ray_direction[0])
                    if distance_to_sample < -_EPS:
                        continue
                    sample_hit = corner + max(distance_to_sample, 0.0) * ray_direction
                    sample_hits.append(sample_hit)
                    is_edge_ray = (sign_m == edge_sign_m and sign_s == edge_sign_s)
                    if is_edge_ray:
                        sample_edge_rays.append(sample_hit)
                    if detector is not None:
                        detector_hit = _plane_intersection(
                            corner, ray_direction, detector.active_center, detector.radial
                        )
                        if detector_hit is not None:
                            detector_hits.append(detector_hit)
                            if is_edge_ray:
                                detector_edge_rays.append(detector_hit)

        specimen_half_sizes = np.asarray((
            0.5 * g.specimen_x_mm,
            0.5 * g.specimen_y_mm,
            0.5 * g.specimen_z_mm,
        ), dtype=float)
        # The free-space outlines above use only phase-space corner rays.
        # A specimen-face footprint is different: the sample clips the ray
        # bundle, so its boundary can also contain intersections generated by
        # clipping planes through the interior of the 4-D phase-space domain.
        # Use a deterministic stratified phase-space lattice for that surface
        # intersection only; this resolves such clipped boundaries without
        # adding interior ray fans to the rendered optical envelope.
        footprint_origins: list[np.ndarray] = []
        footprint_directions: list[np.ndarray] = []
        spatial_nodes = np.linspace(-1.0, 1.0, 7)
        angular_nodes = np.linspace(-1.0, 1.0, 5)
        # Keep the established rendering lattice unchanged. The separate
        # phase-space sampler above uses midpoint strata and collapses zero
        # divergence; this legacy boundary-rendering path intentionally keeps
        # its original inclusive 5x5 angular lattice for stable silhouettes.
        meridional_nodes = angular_nodes
        sagittal_nodes = angular_nodes
        for coordinate_u in spatial_nodes:
            for coordinate_v in spatial_nodes:
                origin = (
                    np.asarray(point, dtype=float)
                    + coordinate_u * half_width * profile_u
                    + coordinate_v * half_height * profile_v
                )
                for angle_m in meridional_nodes:
                    for angle_s in sagittal_nodes:
                        direction_sample = _unit(
                            k + angle_m * math.tan(divergence_m) * meridional
                            + angle_s * math.tan(divergence_s) * sagittal
                        )
                        footprint_origins.append(origin)
                        footprint_directions.append(direction_sample)
        footprint_origins_array = np.asarray(footprint_origins, dtype=float)
        footprint_directions_array = np.asarray(footprint_directions, dtype=float)
        specimen_face_patches = _specimen_face_footprints(
            footprint_origins_array,
            footprint_directions_array,
            st.sample_center, st.sample_rotation, specimen_half_sizes,
            entering=True,
        )
        specimen_exit_face_patches = _specimen_face_footprints(
            footprint_origins_array,
            footprint_directions_array,
            st.sample_center, st.sample_rotation, specimen_half_sizes,
            entering=False,
        )
        specimen_points = (
            np.vstack([patch[1] for patch in specimen_face_patches])
            if specimen_face_patches else np.empty((0, 3), dtype=float)
        )

        sample_points = np.asarray(sample_hits, dtype=float).reshape((-1, 3))
        sample_polygon = _hull_3d(sample_points, meridional, sagittal) if len(sample_points) else sample_points
        detector_points = np.asarray(detector_hits, dtype=float).reshape((-1, 3))
        if detector is not None and len(detector_points):
            detector_polygon = _hull_3d(detector_points, detector.tangent, np.array((0.0, 0.0, 1.0)))
        else:
            detector_polygon = detector_points

        face_value: int | None = None
        specimen_polygon = np.empty((0, 3), dtype=float)
        if specimen_face_patches:
            # Preserve the historical single-polygon fields as a compatibility
            # view of the largest illuminated face. Rendering uses every face
            # patch independently through ``specimen_face_patches``.
            def patch_area(patch):
                polygon = patch[1]
                if len(polygon) < 3:
                    return 0.0
                area = 0.0
                for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
                    area += float(np.linalg.norm(np.cross(first - st.sample_center,
                                                          second - st.sample_center)))
                return 0.5 * area
            selected_patch = max(specimen_face_patches, key=patch_area)
            face_value = int(selected_patch[0])
            specimen_polygon = np.asarray(selected_patch[1], dtype=float)

        centre_hit = None
        if detector is not None:
            centre_hit = _plane_intersection(
                np.asarray(point, dtype=float), k, detector.active_center, detector.radial
            )
        central_detector_hits.append(centre_hit)
        results.append(BeamBranchEnvelope(
            label=label,
            reflection_point=np.asarray(point, dtype=float),
            exit_direction=k,
            meridional_axis=meridional,
            sagittal_axis=sagittal,
            profile_width_axis=profile_u,
            profile_height_axis=profile_v,
            exit_corners=exit_corners,
            sample_plane_points=sample_points,
            sample_plane_polygon=sample_polygon,
            sample_edge_rays=np.asarray(sample_edge_rays, dtype=float).reshape((-1, 3)),
            detector_points=detector_points,
            detector_edge_rays=np.asarray(detector_edge_rays, dtype=float).reshape((-1, 3)),
            detector_polygon=detector_polygon,
            specimen_entry_points=specimen_points,
            specimen_entry_polygon=specimen_polygon,
            specimen_entry_face=face_value,
            specimen_face_patches=specimen_face_patches,
            specimen_exit_face_patches=specimen_exit_face_patches,
            output_width_mm=output_width,
            output_height_mm=output_height,
            equivalent_input_width_mm=equivalent_input_width,
            equivalent_input_height_mm=equivalent_input_height,
            half_divergence_meridional_mrad=math.degrees(divergence_m) * 1000.0,
            half_divergence_sagittal_mrad=math.degrees(divergence_s) * 1000.0,
            detector_center_hit=centre_hit,
        ))

    delta_u = None
    delta_px = None
    pitch = None
    coverage = None
    if detector is not None:
        first, second = central_detector_hits
        if first is not None and second is not None:
            delta_u = float(np.dot(second - first, detector.tangent))
            pitch = float(g.detector_matrix_size_mm) / float(_TPX3_PIXELS)
            delta_px = delta_u / pitch
            half = 0.5 * float(g.detector_matrix_size_mm)
            coverage = tuple(
                bool(np.all(np.abs((branch.detector_polygon - detector.active_center) @ detector.tangent)
                            <= half + 1.0e-8)
                     and np.all(np.abs((branch.detector_polygon - detector.active_center)[:, 2])
                                <= half + 1.0e-8))
                if len(branch.detector_polygon) else False
                for branch in results
            )

    # Deviation of the long rectangle edges from detector vertical. The edge
    # direction is the sagittal axis; its angle is evaluated after projection
    # into the detector's (tangent, LAB-Z) plane. This is a derived observable,
    # not another free ray-steering parameter.
    vertical_deviation = None
    if detector is not None:
        long_edge = _unit(results[0].profile_height_axis)
        du = float(np.dot(long_edge, detector.tangent))
        dv = float(np.dot(long_edge, np.array((0.0, 0.0, 1.0))))
        vertical_deviation = math.degrees(math.atan2(abs(du), abs(dv)))
    return BeamEnvelope(
        branches=(results[0], results[1]),
        detector_delta_u_mm=delta_u,
        detector_delta_u_px=delta_px,
        detector_pixel_pitch_mm=pitch,
        detector_sample_coverage=coverage,
        vertical_edge_deviation_deg=vertical_deviation,
    )
