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
    output_width_mm: float
    output_height_mm: float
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


def build_beam_envelope(g: InstrumentGeometry, trace) -> BeamEnvelope:
    """Propagate finite rectangular phase-space bounds through the Si optic.

    The input rectangle is defined immediately before the monochromator.
    Asymmetric Bragg reflection scales the meridional coordinate by 1/|b|
    and its angular half-width by |b|; the sagittal coordinate is unchanged
    in this first-order geometric model. The independent profile azimuth
    rotates the input rectangular section relative to the diffraction plane.
    """
    if not g.beam_envelope_enabled:
        raise ValueError("Огибающая пучка отключена")
    if g.beam_input_width_mm <= 0 or g.beam_input_height_mm <= 0:
        raise ValueError("Размеры входного сечения пучка должны быть положительными")
    st = state(g)
    detector = detector_assembly_geometry(g) if g.detector_enabled else None
    profile_angle = math.radians(float(g.beam_profile_azimuth_deg))
    cp, sp = math.cos(profile_angle), math.sin(profile_angle)
    half_width = 0.5 * float(g.beam_input_width_mm)
    half_height = 0.5 * float(g.beam_input_height_mm)
    divergence_m = math.radians(float(g.beam_meridional_half_divergence_mrad) * 1.0e-3)
    divergence_s = math.radians(float(g.beam_sagittal_half_divergence_mrad) * 1.0e-3)

    results: list[BeamBranchEnvelope] = []
    central_detector_hits: list[np.ndarray | None] = []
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
        b = abs(float(b_value))
        if not math.isfinite(b) or b <= _EPS:
            raise ValueError("Недопустимый фактор асимметрии при построении огибающей")
        magnification = 1.0 / b
        # The input profile axes are rotated in the transverse plane. The
        # asymmetric crystal acts anisotropically in the meridional/sagittal
        # basis, so a non-zero profile azimuth produces a physical parallelogram
        # (not a cosmetically sheared rectangle).
        profile_u = magnification * cp * meridional + sp * sagittal
        profile_v = -magnification * sp * meridional + cp * sagittal
        output_width = float(g.beam_input_width_mm) * float(np.linalg.norm(profile_u))
        output_height = float(g.beam_input_height_mm) * float(np.linalg.norm(profile_v))
        exit_corners = np.asarray((
            point - half_width * profile_u - half_height * profile_v,
            point + half_width * profile_u - half_height * profile_v,
            point + half_width * profile_u + half_height * profile_v,
            point - half_width * profile_u + half_height * profile_v,
        ), dtype=float)

        # Four spatial corners x four independent angular corners form the
        # corners of the bounded 4-D phase-space hyperrectangle (16 edge rays).
        sample_hits: list[np.ndarray] = []
        detector_hits: list[np.ndarray] = []
        specimen_hits: list[np.ndarray] = []
        specimen_faces: list[int] = []
        sample_edge_rays: list[np.ndarray] = []
        detector_edge_rays: list[np.ndarray] = []
        corner_signs = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
        for corner_index, corner in enumerate(exit_corners):
            edge_sign_m, edge_sign_s = corner_signs[corner_index]
            for sign_m in (-1.0, 1.0):
                for sign_s in (-1.0, 1.0):
                    ray_direction = _unit(
                        k + sign_m * math.tan(b * divergence_m) * meridional
                        + sign_s * math.tan(divergence_s) * sagittal
                    )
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

        # The 16 phase-space vertices are sufficient for the free-beam hull,
        # but not for clipping against a finite specimen: all boundary rays can
        # miss a small specimen even when the specimen lies wholly inside the
        # illuminated cross-section. A modest 5x5 spatial sampling grid with
        # the four angular-extreme combinations detects this case without
        # polluting the exact free-beam contour with interior rays.
        specimen_half_sizes = np.asarray((
            0.5 * g.specimen_x_mm,
            0.5 * g.specimen_y_mm,
            0.5 * g.specimen_z_mm,
        ), dtype=float)
        for profile_u_fraction in np.linspace(-1.0, 1.0, 5):
            for profile_v_fraction in np.linspace(-1.0, 1.0, 5):
                sample_origin = (
                    np.asarray(point, dtype=float)
                    + profile_u_fraction * half_width * profile_u
                    + profile_v_fraction * half_height * profile_v
                )
                for sign_m in (-1.0, 1.0):
                    for sign_s in (-1.0, 1.0):
                        sample_direction = _unit(
                            k + sign_m * math.tan(b * divergence_m) * meridional
                            + sign_s * math.tan(divergence_s) * sagittal
                        )
                        if sample_direction[0] <= _EPS:
                            continue
                        entry, face = _ray_box_entry(
                            sample_origin, sample_direction, st.sample_center,
                            st.sample_rotation, specimen_half_sizes,
                        )
                        if entry is not None:
                            specimen_hits.append(entry)
                            specimen_faces.append(face)

        sample_points = np.asarray(sample_hits, dtype=float).reshape((-1, 3))
        sample_polygon = _hull_3d(sample_points, meridional, sagittal) if len(sample_points) else sample_points
        detector_points = np.asarray(detector_hits, dtype=float).reshape((-1, 3))
        if detector is not None and len(detector_points):
            detector_polygon = _hull_3d(detector_points, detector.tangent, np.array((0.0, 0.0, 1.0)))
        else:
            detector_polygon = detector_points

        specimen_points = np.asarray(specimen_hits, dtype=float).reshape((-1, 3))
        face_value: int | None = None
        specimen_polygon = np.empty((0, 3), dtype=float)
        if len(specimen_points) >= 3:
            unique_faces, counts = np.unique(np.asarray(specimen_faces, dtype=int), return_counts=True)
            selected = int(np.argmax(counts))
            if int(counts[selected]) >= 3:
                face_value = int(unique_faces[selected])
                if face_value // 2 == 0:
                    u_axis, v_axis = st.sample_v_direction, st.sample_normal
                elif face_value // 2 == 1:
                    u_axis, v_axis = st.sample_u_direction, st.sample_normal
                else:
                    u_axis, v_axis = st.sample_u_direction, st.sample_v_direction
                selected_points = specimen_points[np.asarray(specimen_faces) == face_value]
                specimen_polygon = _hull_3d(selected_points, u_axis, v_axis)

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
            output_width_mm=output_width,
            output_height_mm=output_height,
            half_divergence_meridional_mrad=float(g.beam_meridional_half_divergence_mrad) * b,
            half_divergence_sagittal_mrad=float(g.beam_sagittal_half_divergence_mrad),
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
