"""Laue exit-surface sampling for a single point-source Riemann response."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .physics import TTPhysics, point_source_prefactor
from .result import RiemannResult, point_source_exit_amplitude


def _unit(v, name):
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    n = np.linalg.norm(a)
    if not np.isclose(n, 1.0, atol=1e-9, rtol=1e-8):
        raise ValueError(f"{name} must be unit length")
    return a


@dataclass(frozen=True, slots=True)
class PointSourceExitProfile:
    s0_m: np.ndarray
    sh_m: np.ndarray
    points_body_m: np.ndarray
    riemann_v: np.ndarray
    complex_amplitude: np.ndarray
    relative_intensity: np.ndarray
    coordinate_m: np.ndarray
    metadata: dict[str, object]


def _linear_interpolation_stencil_is_valid(
    axes: tuple[np.ndarray, np.ndarray],
    query_points: np.ndarray,
    valid_nodes: np.ndarray,
) -> np.ndarray:
    """Return validity of every node used by bilinear interpolation.

    A nearest-neighbour mask is insufficient: RegularGridInterpolator with
    linear interpolation can combine up to four neighbouring nodes. All
    corners with nonzero interpolation weight must be valid.
    """
    points = np.asarray(query_points, dtype=np.float64)
    mask = np.asarray(valid_nodes, dtype=bool)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("query_points must have shape (N,2)")
    if mask.shape != (len(axes[0]), len(axes[1])):
        raise ValueError("valid_nodes shape must match interpolation axes")

    indices: list[tuple[np.ndarray, np.ndarray]] = []
    for axis_index, axis_values in enumerate(axes):
        axis = np.asarray(axis_values, dtype=np.float64)
        values = points[:, axis_index]
        if axis.ndim != 1 or len(axis) < 2 or np.any(np.diff(axis) <= 0.0):
            raise ValueError("interpolation axes must be strictly increasing 1D arrays")
        if np.any(values < axis[0]) or np.any(values > axis[-1]):
            raise ValueError("query point lies outside interpolation axes")
        hi = np.searchsorted(axis, values, side="right")
        hi = np.clip(hi, 1, len(axis) - 1)
        lo = hi - 1
        at_lower = values <= axis[0]
        at_upper = values >= axis[-1]
        lo[at_lower] = hi[at_lower] = 0
        lo[at_upper] = hi[at_upper] = len(axis) - 1
        indices.append((lo, hi))

    (i0, i1), (j0, j1) = indices
    return (mask[i0, j0] & mask[i0, j1] & mask[i1, j0] & mask[i1, j1])


def extract_laue_point_source_exit_profile(
    result: RiemannResult,
    *,
    thickness_m: float,
    source_origin_m: np.ndarray,
    direction_s0: np.ndarray,
    direction_sh: np.ndarray,
    inward_surface_normal: np.ndarray,
    H_angular_per_m: np.ndarray,
    physics: TTPhysics,
    sample_field,
    profile_axis: np.ndarray,
    n_points: int = 1024,
) -> PointSourceExitProfile:
    """Reconstruct one point-source complex field on a planar Laue exit face.

    This is an exit-surface profile in the Borrmann fan, not a propagated
    detector image and not a finite-source topograph. ``sample_field(points_m)``
    returns ``(u_m, grad_u)`` or an object exposing ``sample_displacement``;
    only displacement is used here because grad(u) entered W during the solve.
    """
    if not np.isfinite(thickness_m) or thickness_m <= 0.0:
        raise ValueError("thickness_m must be finite and positive")
    if isinstance(n_points, bool) or int(n_points) != n_points or n_points < 2:
        raise ValueError("n_points must be an integer >= 2")
    origin = np.asarray(source_origin_m, dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("source_origin_m must be a finite 3-vector")
    s0 = _unit(direction_s0, "direction_s0")
    sh = _unit(direction_sh, "direction_sh")
    nin = _unit(inward_surface_normal, "inward_surface_normal")
    gamma0 = float(np.dot(s0, nin))
    gammah = float(np.dot(sh, nin))
    if gamma0 <= 0.0 or gammah <= 0.0:
        raise ValueError(
            "This Carvalho--Epelboin marching/extraction implementation is Laue-only: "
            "both propagation directions must point into the crystal"
        )
    max_s0 = thickness_m / gamma0
    max_sh = thickness_m / gammah
    if result.grid.max_s0 + 1e-12 < max_s0 or result.grid.max_sh + 1e-12 < max_sh:
        raise ValueError(
            "Characteristic grid does not cover the complete Laue exit segment: "
            f"requires s0<={max_s0:.6g} m and sh<={max_sh:.6g} m"
        )

    sh_exit = np.linspace(0.0, max_sh, int(n_points), dtype=np.float64)
    s0_exit = (thickness_m - gammah * sh_exit) / gamma0
    query_coordinates = np.column_stack((s0_exit, sh_exit))
    interpolation_axes = (result.grid.s0_nodes, result.grid.sh_nodes)
    stencil_valid = _linear_interpolation_stencil_is_valid(
        interpolation_axes, query_coordinates, result.valid_nodes_mask
    )
    if not np.all(stencil_valid):
        invalid_count = int(np.count_nonzero(~stencil_valid))
        raise ValueError(
            f"{invalid_count} exit-profile samples require at least one invalid "
            "Riemann interpolation node outside the FEM domain; refine/clip the characteristic domain "
            "before reconstructing the field"
        )
    interpolator = RegularGridInterpolator(
        interpolation_axes,
        result.values,
        method="linear",
        bounds_error=True,
    )
    riemann = np.asarray(interpolator(query_coordinates), dtype=np.complex128)
    points = origin + s0_exit[:, None] * s0 + sh_exit[:, None] * sh

    if hasattr(sample_field, "sample_displacement"):
        u_exit = np.asarray(sample_field.sample_displacement(points), dtype=np.float64)
        u_source = np.asarray(sample_field.sample_displacement(origin[None, :]), dtype=np.float64)[0]
    else:
        sampled_exit = sample_field(points)
        sampled_source = sample_field(origin[None, :])
        u_exit = np.asarray(sampled_exit[0], dtype=np.float64)
        u_source = np.asarray(sampled_source[0], dtype=np.float64)[0]
    H = np.asarray(H_angular_per_m, dtype=np.float64)
    amp = point_source_exit_amplitude(
        riemann,
        u_exit,
        u_source,
        H,
        point_source_prefactor(physics),
    )
    axis = _unit(profile_axis, "profile_axis")
    coordinate = points @ axis
    return PointSourceExitProfile(
        s0_m=s0_exit,
        sh_m=sh_exit,
        points_body_m=points,
        riemann_v=riemann,
        complex_amplitude=amp,
        relative_intensity=np.abs(amp) ** 2,
        coordinate_m=coordinate,
        metadata={
            "result_kind": "single_point_source_laue_exit_surface_field",
            "warning": "Not propagated to detector; not an extended-source topograph.",
            "thickness_m": float(thickness_m),
            "gamma0": gamma0,
            "gammah": gammah,
            "n_points": int(n_points),
        },
    )
