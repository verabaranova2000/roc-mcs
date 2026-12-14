"""One-dimensional geometric centering of the sample under the fixed beam.

The optimizer changes only ``carrier_transverse_offset_mm``.  It never moves
or steers the LAB beam, changes motor angles, or alters the specimen pose.
For a finite Si/Kα envelope it maximizes the intercepted fraction of the
existing uniformly sampled beam phase space. On a capture plateau it prefers
the projected beam/sample centre, then the greater mean in-sample path length.
When only central beam line(s) are available it first maximizes the number of
central branches intercepted, then the material chord.

The finite beam model uses the same phase-space lattice as beam_envelope.py;
no beam width, profile or intensity distribution is invented for the legacy
non-monochromator +X line model.
"""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
import math
from typing import Iterable

import numpy as np

from .beam_envelope import BeamPhaseSpaceRays, sample_beam_phase_space_rays
from .instrument_kinematics import InstrumentGeometry, incident_beam_point, state
from .instrument_support_geometry import minimum_omega_stage_top_clearance_mm
from .silicon_monochromator import trace_silicon_bragg_monochromator

_EPS = 1.0e-10
_NUMERIC_OFFSET_LIMITS_MM = (-500.0, 500.0)  # The existing editor range, not a mechanical stroke rating.
_MIN_FINITE_BEAM_CAPTURE = 0.20
_MIN_CENTRAL_CHORD_FRACTION = 0.20
_TABLE_OCCLUSION_TOL_MM = 1.0e-7


@dataclass(frozen=True)
class SampleCenteringResult:
    """Immutable result; a failure never proposes a geometry mutation."""

    success: bool
    offset_mm: float | None
    mode: str
    beam_fraction: float
    branch_fractions: tuple[float, ...]
    mean_chord_mm: float
    chord_fraction: float | None
    current_beam_fraction: float
    search_interval_mm: tuple[float, float] | None
    message: str
    details: str


@dataclass(frozen=True)
class _RaySet:
    origins: np.ndarray
    directions: np.ndarray
    weights: np.ndarray
    branch_slices: tuple[slice, ...]
    branch_labels: tuple[str, ...]
    finite_envelope: bool
    phase_bundles: tuple[BeamPhaseSpaceRays, ...] = ()


def _unit(vector: Iterable[float]) -> np.ndarray:
    value = np.asarray(tuple(vector), dtype=float)
    norm = float(np.linalg.norm(value))
    if value.shape != (3,) or not np.isfinite(value).all() or norm <= _EPS:
        raise ValueError("В модели автоцентрирования получен вырожденный 3D-вектор")
    return value / norm


def _configured_trace(g: InstrumentGeometry):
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


def _build_ray_set(
    g: InstrumentGeometry, trace, offset_limits_mm: tuple[float, float],
) -> _RaySet:
    """Return one fixed-LAB central ray or the configured Kα ray phase space."""
    if trace is None:
        point = incident_beam_point(g)
        current_state = state(g)
        half_sizes = 0.5 * np.asarray((g.specimen_x_mm, g.specimen_y_mm, g.specimen_z_mm))
        slide = np.asarray(current_state.transverse_stage_axis_direction, dtype=float)
        current_offset = float(g.carrier_transverse_offset_mm)
        max_slide_x = max(
            abs(float(offset_limits_mm[0]) * float(slide[0])),
            abs(float(offset_limits_mm[1]) * float(slide[0])),
        )

        # Bound the upstream ray origin against every sample/table position in
        # the requested search interval, not merely against the current pose.
        # This matters when a large current offset partially cancels a negative
        # nominal X position, or when callers use a custom search interval.
        sample_base_center = current_state.sample_center - current_offset * slide
        sample_extent_x = float(np.sum(
            half_sizes * np.abs(current_state.sample_rotation[0, :])
        ))
        table_center, table_axes, table_half_sizes = _current_table_box(g, current_state)
        table_base_center = table_center - current_offset * slide
        table_extent_x = float(np.sum(
            table_half_sizes * np.abs(table_axes[0, :])
        ))
        minimum_reachable_x = min(
            float(sample_base_center[0]) - sample_extent_x,
            float(table_base_center[0]) - table_extent_x,
        ) - max_slide_x
        upstream = max(100.0, float(point[0]) - minimum_reachable_x + 100.0)
        origin = point - upstream * np.asarray((1.0, 0.0, 0.0))
        return _RaySet(
            origins=origin.reshape((1, 3)),
            directions=np.asarray(((1.0, 0.0, 0.0),), dtype=float),
            weights=np.asarray((1.0,), dtype=float),
            branch_slices=(slice(0, 1),),
            branch_labels=("Центральный луч +X",),
            finite_envelope=False,
        )

    if g.beam_envelope_enabled:
        bundles = sample_beam_phase_space_rays(g, trace)
        origins: list[np.ndarray] = []
        directions: list[np.ndarray] = []
        weights: list[np.ndarray] = []
        slices: list[slice] = []
        labels: list[str] = []
        start = 0
        # The two spectral branches have equal total weight because the current
        # installation model does not contain a measured Kα intensity ratio.
        for bundle in bundles:
            count = len(bundle.origins)
            origins.append(bundle.origins)
            directions.append(bundle.directions)
            weights.append(0.5 * bundle.weights)
            slices.append(slice(start, start + count))
            labels.append(bundle.label)
            start += count
        return _RaySet(
            origins=np.vstack(origins),
            directions=np.vstack(directions),
            weights=np.concatenate(weights),
            branch_slices=tuple(slices),
            branch_labels=tuple(labels),
            finite_envelope=True,
            phase_bundles=tuple(bundles),
        )

    # If finite beam propagation is disabled, retain the two exact central
    # Bragg rays; do not silently replace them with a fabricated beam width.
    origins = np.vstack((trace.reflection_point_kalpha1, trace.reflection_point_kalpha2))
    directions = np.vstack((trace.exit_direction_kalpha1, trace.exit_direction_kalpha2))
    return _RaySet(
        origins=origins,
        directions=np.asarray([_unit(v) for v in directions], dtype=float),
        weights=np.asarray((0.5, 0.5), dtype=float),
        branch_slices=(slice(0, 1), slice(1, 2)),
        branch_labels=("Kα₁", "Kα₂"),
        finite_envelope=False,
    )


def _ray_box_intersections(
    origins: np.ndarray,
    directions: np.ndarray,
    center: np.ndarray,
    axes: np.ndarray,
    half_sizes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized forward-ray/oriented-box slab intersection.

    ``axes`` stores local box unit axes in its columns. Returned entry and
    chord values are distances along normalized ray directions; misses have
    zero chord and an infinite entry distance.
    """
    relative = np.asarray(origins, dtype=float) - np.asarray(center, dtype=float)[None, :]
    local_origin = relative @ axes
    local_direction = np.asarray(directions, dtype=float) @ axes
    count = len(local_origin)
    entry = np.zeros(count, dtype=float)
    exit_ = np.full(count, np.inf, dtype=float)
    valid = np.ones(count, dtype=bool)

    for axis_index in range(3):
        o = local_origin[:, axis_index]
        d = local_direction[:, axis_index]
        half = float(half_sizes[axis_index])
        parallel = np.abs(d) <= _EPS
        # A ray which runs exactly along a box face does not traverse the
        # material volume. Treat parallel face/edge contact as a tangency,
        # not as useful illumination or an opaque-table intersection.
        valid &= ~(parallel & (np.abs(o) >= half - _EPS))
        nonparallel = ~parallel
        if not np.any(nonparallel):
            continue
        t0 = np.full(count, -np.inf, dtype=float)
        t1 = np.full(count, np.inf, dtype=float)
        t0[nonparallel] = (-half - o[nonparallel]) / d[nonparallel]
        t1[nonparallel] = (+half - o[nonparallel]) / d[nonparallel]
        lo = np.minimum(t0, t1)
        hi = np.maximum(t0, t1)
        entry = np.maximum(entry, lo)
        exit_ = np.minimum(exit_, hi)

    forward_entry = np.maximum(entry, 0.0)
    candidate_chord = exit_ - forward_entry
    # Requiring a positive in-material path also rejects a single-point edge
    # contact. This matters for the legacy +X beam when it is coplanar with
    # the specimen/table top: that is grazing incidence, not a full chord.
    hits = valid & (candidate_chord > _EPS) & (exit_ >= -_EPS)
    chord = np.where(hits, candidate_chord, 0.0)
    entry_out = np.where(hits, forward_entry, np.inf)
    return hits, entry_out, chord


def _current_table_box(g: InstrumentGeometry, st) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact oriented tabletop slab, used to reject rays shadowed before sample entry."""
    # The table's current local frame is the rigidly rotated reference basis.
    from .instrument_kinematics import nominal_points

    q = nominal_points(g)
    reference_axes = np.column_stack((
        q["table_arm_direction"], q["table_width_axis"], q["table_normal"]
    ))
    axes = st.rotation @ reference_axes
    x0 = -0.5 * float(g.specimen_x_mm)
    x1 = float(g.ring_to_sample_mm)
    x_center = 0.5 * (x0 + x1)
    half_sizes = np.asarray((
        0.5 * (x1 - x0),
        0.5 * float(g.table_width_mm),
        0.5 * float(g.table_thickness_mm),
    ), dtype=float)
    center = (
        st.sample_seat
        + x_center * axes[:, 0]
        - 0.5 * float(g.table_thickness_mm) * axes[:, 2]
    )
    return center, axes, half_sizes



def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Return the counter-clockwise monotone-chain hull of 2D points."""
    unique = sorted({(float(point[0]), float(point[1])) for point in np.asarray(points)})
    if len(unique) <= 1:
        return np.asarray(unique, dtype=float).reshape((-1, 2))

    def cross(origin, a, b):
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= _EPS:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= _EPS:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=float)


def _clip_polygon_to_beam_rectangle(
    polygon: np.ndarray, half_width: float, half_height: float,
) -> np.ndarray:
    """Clip a convex polygon to the uniform source aperture rectangle."""
    result = np.asarray(polygon, dtype=float).reshape((-1, 2))
    boundaries = (
        (0, -float(half_width), True),
        (0, +float(half_width), False),
        (1, -float(half_height), True),
        (1, +float(half_height), False),
    )
    for axis, bound, keep_greater in boundaries:
        if len(result) == 0:
            break
        clipped: list[np.ndarray] = []
        previous = result[-1]
        previous_inside = (
            previous[axis] >= bound - _EPS if keep_greater
            else previous[axis] <= bound + _EPS
        )
        for current in result:
            current_inside = (
                current[axis] >= bound - _EPS if keep_greater
                else current[axis] <= bound + _EPS
            )
            if current_inside != previous_inside:
                denominator = float(current[axis] - previous[axis])
                if abs(denominator) > _EPS:
                    fraction = (bound - float(previous[axis])) / denominator
                    clipped.append(previous + fraction * (current - previous))
            if current_inside:
                clipped.append(current.copy())
            previous = current
            previous_inside = current_inside
        result = np.asarray(clipped, dtype=float).reshape((-1, 2))
    return result


def _polygon_area_2d(polygon: np.ndarray) -> float:
    points = np.asarray(polygon, dtype=float).reshape((-1, 2))
    if len(points) < 3:
        return 0.0
    return 0.5 * abs(float(
        np.dot(points[:, 0], np.roll(points[:, 1], -1))
        - np.dot(points[:, 1], np.roll(points[:, 0], -1))
    ))


def _box_vertices(center: np.ndarray, axes: np.ndarray, half_sizes: np.ndarray) -> np.ndarray:
    local = np.asarray((
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ), dtype=float) * np.asarray(half_sizes, dtype=float)[None, :]
    return np.asarray(center, dtype=float)[None, :] + local @ np.asarray(axes, dtype=float).T


def _finite_spatial_capture_fractions(
    rays: _RaySet,
    sample_center: np.ndarray,
    sample_axes: np.ndarray,
    sample_half_sizes: np.ndarray,
) -> tuple[float, ...] | None:
    """Exact spatial-aperture overlap for each sampled angular state.

    For a fixed direction, the set of source-plane origins whose forward rays
    meet a convex specimen is the orthogonal silhouette of the oriented box
    projected along that ray direction onto the monochromator output plane.
    Its convex polygon is clipped against the rectangular beam aperture. This
    computes spatial capture continuously in ``s_perp``; it avoids grid-alias
    maxima caused by optimizing a discontinuous hit count on a coarse ray grid.

    ``None`` requests the conservative direct-ray fallback if part of the box
    is upstream of, or intersects, the beam's source plane.
    """
    if not rays.phase_bundles:
        return None
    vertices = _box_vertices(sample_center, sample_axes, sample_half_sizes)
    branch_capture: list[float] = []
    for bundle in rays.phase_bundles:
        k = _unit(bundle.angular_directions.mean(axis=0))
        depths = (vertices - bundle.profile_origin[None, :]) @ k
        if float(np.min(depths)) <= _EPS:
            return None
        basis = np.column_stack((bundle.profile_axis_u, bundle.profile_axis_v))
        gram = basis.T @ basis
        try:
            dual_basis = basis @ np.linalg.inv(gram)
        except np.linalg.LinAlgError:
            return None
        aperture_area = 4.0 * bundle.half_width_mm * bundle.half_height_mm
        if aperture_area <= _EPS:
            return None
        angular_fraction = 0.0
        for direction, angular_weight in zip(bundle.angular_directions, bundle.angular_weights):
            forward_cosine = float(np.dot(direction, k))
            if forward_cosine <= 1.0e-8:
                return None
            # Project all box vertices backwards along the ray onto the fixed
            # monochromator output plane. The 2D profile coefficients are the
            # exact material-space coordinates of the beam aperture.
            parameter = ((vertices - bundle.profile_origin[None, :]) @ k) / forward_cosine
            projected = vertices - parameter[:, None] * direction[None, :]
            profile_coordinates = (projected - bundle.profile_origin[None, :]) @ dual_basis
            hull = _convex_hull_2d(profile_coordinates)
            clipped = _clip_polygon_to_beam_rectangle(
                hull, bundle.half_width_mm, bundle.half_height_mm
            )
            area_fraction = min(1.0, max(0.0, _polygon_area_2d(clipped) / aperture_area))
            angular_fraction += float(angular_weight) * area_fraction
        branch_capture.append(float(angular_fraction))
    return tuple(branch_capture)

def _candidate_metric(
    g: InstrumentGeometry,
    rays: _RaySet,
    current_state,
    table_box: tuple[np.ndarray, np.ndarray, np.ndarray],
    offset_mm: float,
) -> tuple[float, tuple[float, ...], float, float]:
    delta = float(offset_mm) - float(g.carrier_transverse_offset_mm)
    center = current_state.sample_center + delta * current_state.transverse_stage_axis_direction
    half_sizes = 0.5 * np.asarray((g.specimen_x_mm, g.specimen_y_mm, g.specimen_z_mm), dtype=float)
    sample_hits, sample_entry, chords = _ray_box_intersections(
        rays.origins, rays.directions, center, current_state.sample_rotation, half_sizes
    )

    table_center, table_axes, table_half_sizes = table_box
    shifted_table_center = table_center + delta * current_state.transverse_stage_axis_direction
    table_hits, table_entry, _table_chords = _ray_box_intersections(
        rays.origins, rays.directions, shifted_table_center, table_axes, table_half_sizes
    )
    shadowed = (
        sample_hits & table_hits
        & (table_entry < sample_entry - _TABLE_OCCLUSION_TOL_MM)
    )
    useful_hits = sample_hits & ~shadowed
    weighted_hits = rays.weights * useful_hits.astype(float)
    fraction = float(np.sum(weighted_hits))
    mean_chord = float(np.dot(rays.weights, np.where(useful_hits, chords, 0.0)))
    branch_fractions = tuple(
        float(
            np.sum(rays.weights[branch_slice] * useful_hits[branch_slice])
            / max(float(np.sum(rays.weights[branch_slice])), _EPS)
        )
        for branch_slice in rays.branch_slices
    )
    if rays.finite_envelope:
        exact_capture = _finite_spatial_capture_fractions(
            rays, center, current_state.sample_rotation, half_sizes
        )
        if exact_capture is not None:
            # The polygon projection gives a continuous, exact spatial
            # aperture fraction for every angular state. The lower-resolution
            # deterministic ray sample is retained only to estimate the small
            # subset shadowed by the tabletop and to resolve mean chord length.
            visible_capture: list[float] = []
            for branch_slice, raw_capture in zip(rays.branch_slices, exact_capture):
                sampled_sample_weight = float(np.sum(
                    rays.weights[branch_slice] * sample_hits[branch_slice]
                ))
                sampled_shadow_weight = float(np.sum(
                    rays.weights[branch_slice] * shadowed[branch_slice]
                ))
                shadow_ratio = (
                    sampled_shadow_weight / sampled_sample_weight
                    if sampled_sample_weight > _EPS else 0.0
                )
                visible_capture.append(float(raw_capture) * max(0.0, 1.0 - shadow_ratio))
            branch_fractions = tuple(visible_capture)
            fraction = float(np.mean(branch_fractions))
    return fraction, branch_fractions, mean_chord, float(np.count_nonzero(useful_hits))


def _alignment_search_interval(
    rays: _RaySet,
    current_state,
    g: InstrumentGeometry,
) -> tuple[float, float, float] | None:
    """Geometric bracket where projected sample and fixed beam can overlap."""
    directions = rays.directions
    weights = rays.weights
    mean_direction = _unit(np.average(directions, axis=0, weights=weights))
    slide = _unit(current_state.transverse_stage_axis_direction)
    projected_slide = slide - float(np.dot(slide, mean_direction)) * mean_direction
    authority = float(np.linalg.norm(projected_slide))
    if authority <= 1.0e-7:
        return None
    q = projected_slide / authority

    # Intersect every sampled beam line with a plane through the current sample
    # centre, perpendicular to the mean propagation direction. Signed line
    # parameters are intentional here: this defines a search bracket only;
    # the forward-ray test below still rejects rays arriving from behind.
    denominator = directions @ mean_direction
    valid = np.abs(denominator) > 1.0e-8
    if not np.any(valid):
        return None
    plane_t = np.zeros(len(directions), dtype=float)
    plane_t[valid] = np.einsum(
        "ij,j->i", current_state.sample_center[None, :] - rays.origins[valid], mean_direction
    ) / denominator[valid]
    plane_points = rays.origins[valid] + plane_t[valid, None] * directions[valid]
    plane_weights = weights[valid]
    plane_weights = plane_weights / float(np.sum(plane_weights))
    beam_center = np.average(plane_points, axis=0, weights=plane_weights)

    q_slide = float(np.dot(q, slide))
    if abs(q_slide) <= 1.0e-8:
        return None
    center_delta = float(np.dot(q, beam_center - current_state.sample_center)) / q_slide
    target = float(g.carrier_transverse_offset_mm) + center_delta

    half_sizes = 0.5 * np.asarray((g.specimen_x_mm, g.specimen_y_mm, g.specimen_z_mm), dtype=float)
    sample_half_width = float(np.sum(half_sizes * np.abs(q @ current_state.sample_rotation)))
    beam_half_width = float(np.max(np.abs((plane_points - beam_center) @ q)))
    sample_half_depth = float(np.sum(half_sizes * np.abs(mean_direction @ current_state.sample_rotation)))
    ray_cosines = np.clip(np.abs(directions @ mean_direction), 1.0e-8, 1.0)
    transverse_components = directions - (directions @ mean_direction)[:, None] * mean_direction[None, :]
    max_tan = float(np.max(np.linalg.norm(transverse_components, axis=1) / ray_cosines))
    divergence_growth = max_tan * sample_half_depth
    margin = max(1.0, 0.02 * (sample_half_width + beam_half_width + divergence_growth))
    half_range = (sample_half_width + beam_half_width + divergence_growth + margin) / abs(q_slide)
    return target - half_range, target + half_range, target


def _central_chord_reference(
    rays: _RaySet, axes: np.ndarray, half_sizes: np.ndarray,
) -> float:
    """Mean maximum chord for lines passing through the specimen centre."""
    local_directions = rays.directions @ axes
    max_chords = []
    for direction in local_directions:
        limits = [
            float(half_sizes[index]) / abs(float(direction[index]))
            for index in range(3) if abs(float(direction[index])) > _EPS
        ]
        max_chords.append(2.0 * min(limits) if limits else 0.0)
    return float(np.dot(rays.weights, np.asarray(max_chords, dtype=float)))


def auto_center_transverse_offset(
    geometry: InstrumentGeometry,
    *,
    offset_limits_mm: tuple[float, float] = _NUMERIC_OFFSET_LIMITS_MM,
    coarse_step_mm: float = 0.5,
    fine_step_mm: float = 0.02,
) -> SampleCenteringResult:
    """Find the best admissible transverse carrier offset for the fixed beam.

    Finite-envelope mode maximizes the weighted fraction of the sampled Kα
    phase space intercepted by the specimen (minimum 20%); on a flat maximum
    plateau it prefers projected beam/sample centre coincidence and then the
    greater mean material path. Central-ray mode first maximizes the fraction
    of central spectral branches that intersect the sample, then the mean chord,
    and requires at least 20% of the theoretical maximum chord. Tangential edge
    contacts are rejected. Candidate offsets are filtered
    by the existing full-psi omega-housing clearance constraint. The numeric
    search interval is the current GUI editor range, not a claim about the
    instrument's unmeasured mechanical travel.
    """
    geometry.validate()
    low_limit, high_limit = (float(offset_limits_mm[0]), float(offset_limits_mm[1]))
    if not math.isfinite(low_limit + high_limit) or low_limit >= high_limit:
        raise ValueError("offset_limits_mm должен задавать конечный возрастающий интервал")
    if float(coarse_step_mm) <= 0.0 or float(fine_step_mm) <= 0.0:
        raise ValueError("Шаги поиска должны быть положительными")

    trace = _configured_trace(geometry)
    rays = _build_ray_set(geometry, trace, (low_limit, high_limit))
    current_state = state(geometry)
    table_box = _current_table_box(geometry, current_state)
    half_sizes = 0.5 * np.asarray((geometry.specimen_x_mm, geometry.specimen_y_mm,
                                   geometry.specimen_z_mm), dtype=float)
    current_metrics = _candidate_metric(
        geometry, rays, current_state, table_box, geometry.carrier_transverse_offset_mm
    )
    interval = _alignment_search_interval(rays, current_state, geometry)

    finite_mode = rays.finite_envelope
    mode = "finite_phase_space" if finite_mode else "central_ray"
    if interval is None:
        # The slide has no transverse authority relative to the beam. It may
        # still be correctly centred already; never invent an axial correction.
        current_fraction, current_branches, current_chord, _ = current_metrics
        reference_chord = _central_chord_reference(rays, current_state.sample_rotation, half_sizes)
        chord_fraction = current_chord / reference_chord if reference_chord > _EPS else 0.0
        good_now = (
            current_fraction >= _MIN_FINITE_BEAM_CAPTURE if finite_mode
            else chord_fraction >= _MIN_CENTRAL_CHORD_FRACTION
        )
        if good_now:
            return SampleCenteringResult(
                True, float(geometry.carrier_transverse_offset_mm), mode,
                current_fraction, current_branches, current_chord, chord_fraction,
                current_fraction, None,
                "Пучок уже проходит через образец; поперечный ход не меняет его поперечное положение относительно луча.",
                "Ось поперечного хода практически параллельна центральному направлению пучка. Сохранено текущее положение.",
            )
        return SampleCenteringResult(
            False, None, mode, current_fraction, current_branches, current_chord,
            chord_fraction, current_fraction, None,
            "Автоцентрирование невозможно: поперечный ход не меняет поперечное положение образца относительно пучка.",
            "Направление поперечного хода практически параллельно центральному лучу; требуется другая степень свободы (например, высотная или поперечная вторая ось). Текущее значение не изменено.",
        )

    search_low = max(low_limit, interval[0])
    search_high = min(high_limit, interval[1])
    if search_low > search_high + 1.0e-9:
        return SampleCenteringResult(
            False, None, mode, current_metrics[0], current_metrics[1], current_metrics[2],
            None, current_metrics[0], None,
            "Автоцентрирование невозможно в доступном диапазоне поперечного хода.",
            f"Расчётный интервал перекрытия пучка и образца [{interval[0]:+.2f}, {interval[1]:+.2f}] мм не пересекается с диапазоном редактора [{low_limit:+.1f}, {high_limit:+.1f}] мм. Текущее положение не изменено.",
        )

    if search_high - search_low <= _EPS:
        candidates = np.asarray((search_low,), dtype=float)
    else:
        count = int(math.ceil((search_high - search_low) / float(coarse_step_mm))) + 1
        count = min(max(count, 3), 2001)
        candidates = np.linspace(search_low, search_high, count, dtype=float)
        candidates = np.unique(np.concatenate((candidates, np.asarray((
            np.clip(geometry.carrier_transverse_offset_mm, search_low, search_high),
            np.clip(interval[2], search_low, search_high),
        )))))

    cache: dict[float, tuple[float, tuple[float, ...], float, float]] = {}

    def evaluate(offset: float):
        key = float(offset)
        if key not in cache:
            probe = replace(geometry, carrier_transverse_offset_mm=key)
            try:
                minimum_clearance = minimum_omega_stage_top_clearance_mm(probe)
            except (ValueError, TypeError, OverflowError):
                minimum_clearance = math.inf
            if minimum_clearance > float(geometry.omega_stage_top_clearance_mm) + 1.0e-9:
                cache[key] = (0.0, tuple(0.0 for _ in rays.branch_slices), 0.0, 0.0)
            else:
                cache[key] = _candidate_metric(
                    geometry, rays, current_state, table_box, key
                )
        return cache[key]

    def ranking(offset: float):
        fraction, _branches, mean_chord, _count = evaluate(offset)
        movement = -abs(offset - float(geometry.carrier_transverse_offset_mm))
        if finite_mode:
            # Spatial capture is integrated continuously by projected-polygon
            # overlap. On a flat maximum plateau, prefer the sample/beam
            # projected centres to coincide; the sampled mean chord is only a
            # tertiary tie-breaker and cannot pull the solution off-centre due
            # to finite diagnostic-ray discretization.
            return (fraction, -abs(offset - interval[2]), mean_chord, movement)
        # In central-ray mode the material chord is the physical objective;
        # the projected centre and movement only resolve equal chords.
        return (fraction, mean_chord, -abs(offset - interval[2]), movement)

    best_offset = max((float(value) for value in candidates), key=ranking)
    if search_high > search_low:
        local = max(float(coarse_step_mm), (search_high - search_low) / max(len(candidates) - 1, 1))
        fine_low = max(search_low, best_offset - local)
        fine_high = min(search_high, best_offset + local)
        if fine_high > fine_low:
            fine_count = min(max(int(math.ceil((fine_high - fine_low) / float(fine_step_mm))) + 1, 3), 1001)
            fine_candidates = np.linspace(fine_low, fine_high, fine_count, dtype=float)
            best_offset = max((float(value) for value in fine_candidates), key=ranking)

    fraction, branch_fractions, mean_chord, _hit_count = evaluate(best_offset)
    reference_chord = _central_chord_reference(rays, current_state.sample_rotation, half_sizes)
    chord_fraction = mean_chord / reference_chord if reference_chord > _EPS else 0.0
    accepted = (
        fraction >= _MIN_FINITE_BEAM_CAPTURE if finite_mode
        else chord_fraction >= _MIN_CENTRAL_CHORD_FRACTION
    )
    if not accepted:
        if finite_mode:
            reason = (
                f"Максимальная доля модельного пучка, перехватываемая образцом, составляет "
                f"{100.0*fraction:.1f}% при пороге {100.0*_MIN_FINITE_BEAM_CAPTURE:.0f}%. "
            )
        else:
            reason = (
                f"Максимальная длина центрального луча внутри образца составляет "
                f"{100.0*chord_fraction:.1f}% от теоретического максимума при пороге "
                f"{100.0*_MIN_CENTRAL_CHORD_FRACTION:.0f}%. "
            )
        return SampleCenteringResult(
            False, None, mode, fraction, branch_fractions, mean_chord,
            chord_fraction, current_metrics[0], (search_low, search_high),
            "Нет положения с достаточной засветкой образца.",
            reason + "Текущее значение поперечного хода не изменено.",
        )

    # The spin editor has two decimal places. Re-evaluate the rounded value so
    # the displayed setting is guaranteed to retain the accepted criterion.
    selected = round(float(best_offset), 2)
    selected_metrics = evaluate(selected)
    selected_chord_fraction = (
        selected_metrics[2] / reference_chord if reference_chord > _EPS else 0.0
    )
    selected_accepted = (
        selected_metrics[0] >= _MIN_FINITE_BEAM_CAPTURE if finite_mode
        else selected_chord_fraction >= _MIN_CENTRAL_CHORD_FRACTION
    )
    if not selected_accepted:
        selected = float(best_offset)
        selected_metrics = evaluate(selected)
        selected_chord_fraction = chord_fraction

    delta = selected - float(geometry.carrier_transverse_offset_mm)
    if finite_mode:
        message = (
            f"Оптимальный ход {selected:+.2f} мм (Δs={delta:+.2f} мм); "
            f"перехват модельного пучка {100.0*selected_metrics[0]:.1f}%"
        )
        details = (
            "Критерий: максимум доли равномерно взвешенного фазового объёма Kα₁/Kα₂, "
            "попадающего в образец; при равном максимуме — совпадение проекций центра пучка "
            "и образца, затем средняя длина пути внутри образца; "
            f"ветви: {', '.join(f'{label} {100.0*value:.1f}%' for label, value in zip(rays.branch_labels, selected_metrics[1]))}. "
            f"Средняя длина пути по всему пучку: {selected_metrics[2]:.3f} мм. "
            f"Поиск: [{search_low:+.2f}, {search_high:+.2f}] мм. "
            "Равные веса Kα₁/Kα₂ приняты потому, что измеренное отношение интенсивностей в модели не задано."
        )
    else:
        message = (
            f"Оптимальный ход {selected:+.2f} мм (Δs={delta:+.2f} мм); "
            f"центральный луч проходит {selected_metrics[2]:.2f} мм образца "
            f"({100.0*selected_chord_fraction:.1f}% максимального хорда)"
        )
        details = (
            "Критерий: максимальная длина пересечения идеальной центральной линии +X "
            "(или центральных линий Kα₁/Kα₂) с объёмом образца. Конечная ширина и "
            "интенсивность пучка не моделируются в этой конфигурации. "
            f"Поиск: [{search_low:+.2f}, {search_high:+.2f}] мм."
        )
    return SampleCenteringResult(
        True, selected, mode, selected_metrics[0], selected_metrics[1],
        selected_metrics[2], selected_chord_fraction, current_metrics[0],
        (search_low, search_high), message, details,
    )
