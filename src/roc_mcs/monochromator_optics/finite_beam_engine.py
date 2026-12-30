from __future__ import annotations

"""Optional compiled ray kernel for the ROC-MCS finite-beam estimator.

The sampling distribution, Darwin estimator, and physical model are unchanged.
This module only fuses per-ray algebra into a Numba kernel.  In particular the
outgoing wavevector is obtained from exact tangential phase matching at the
crystal surface; it does not use the first-order asymmetry shortcut present in
some exploratory J-Lab code.
"""

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

try:
    import numba
    from numba import njit, prange
    NUMBA_AVAILABLE = True
    NUMBA_VERSION = numba.__version__
    NUMBA_IMPORT_ERROR = None
except Exception as exc:  # Numba remains optional; NumPy is the reference path.
    NUMBA_AVAILABLE = False
    NUMBA_VERSION = None
    NUMBA_IMPORT_ERROR = exc

_EPS = 1.0e-12


def _darwin_reflectivity_scalar(x: float) -> float:
    ax = abs(x)
    if ax <= 1.0:
        return 1.0
    root = math.sqrt(max(ax * ax - 1.0, 0.0))
    value = 1.0 / (ax + root) ** 2
    return min(1.0, max(0.0, value))


def _capsule_contains(y: float, z: float, width: float, height: float) -> bool:
    radius = 0.5 * width
    half_straight = 0.5 * max(height - width, 0.0)
    dz = max(abs(z) - half_straight, 0.0)
    return y * y + dz * dz <= radius * radius + _EPS


if NUMBA_AVAILABLE:
    _darwin_reflectivity_scalar = njit(cache=True, inline="always", fastmath=False)(_darwin_reflectivity_scalar)
    _capsule_contains = njit(cache=True, inline="always", fastmath=False)(_capsule_contains)

    @njit(cache=True, parallel=True, fastmath=False)
    def _trace_numba(
        sources, directions, base_weights,
        surface_center, surface_normal, surface_tangent, width_axis,
        crystal_half_length, crystal_half_width,
        lattice_normal, theta_bragg, sigma_width, pi_width, polarization_code,
        central_incident, central_exit, wavelength,
        slit_x, slit_width, slit_height, slit_center_y, slit_center_z,
        bore_start_x, bore_length, bore_radius,
    ):
        count = directions.shape[0]
        crystal = np.full((count, 3), np.nan, dtype=np.float64)
        exits = np.empty((count, 3), dtype=np.float64)
        slits = np.full((count, 3), np.nan, dtype=np.float64)
        weights = base_weights.copy()
        deviation = np.empty(count, dtype=np.float64)
        r_sigma = np.empty(count, dtype=np.float64)
        r_pi = np.empty(count, dtype=np.float64)
        reflectivity = np.empty(count, dtype=np.float64)
        valid_intersection = np.zeros(count, dtype=np.bool_)
        hit = np.zeros(count, dtype=np.bool_)
        passes_slit = np.zeros(count, dtype=np.bool_)
        passes_bore = np.zeros(count, dtype=np.bool_)
        clearance = np.full(count, np.nan, dtype=np.float64)

        k = 2.0 * math.pi / wavelength
        h0 = k * (central_exit[0] - central_incident[0])
        h1 = k * (central_exit[1] - central_incident[1])
        h2 = k * (central_exit[2] - central_incident[2])
        out_side = central_exit[0]*surface_normal[0] + central_exit[1]*surface_normal[1] + central_exit[2]*surface_normal[2]
        out_sign = 1.0 if out_side >= 0.0 else -1.0
        bore_end_x = bore_start_x + bore_length
        half_bore = bore_radius

        for i in prange(count):
            sx, sy, sz = sources[i, 0], sources[i, 1], sources[i, 2]
            dx, dy, dz = directions[i, 0], directions[i, 1], directions[i, 2]
            dn = math.sqrt(dx*dx + dy*dy + dz*dz)
            if dn > _EPS:
                dx /= dn; dy /= dn; dz /= dn
            else:
                dx = central_incident[0]; dy = central_incident[1]; dz = central_incident[2]
                weights[i] = 0.0

            denom = dx*surface_normal[0] + dy*surface_normal[1] + dz*surface_normal[2]
            numer = ((surface_center[0]-sx)*surface_normal[0]
                     + (surface_center[1]-sy)*surface_normal[1]
                     + (surface_center[2]-sz)*surface_normal[2])
            if abs(denom) > _EPS:
                t = numer / denom
            else:
                t = math.nan
            hx = sx + t*dx if math.isfinite(t) else math.nan
            hy = sy + t*dy if math.isfinite(t) else math.nan
            hz = sz + t*dz if math.isfinite(t) else math.nan
            if math.isfinite(t) and t > _EPS:
                crystal[i, 0] = hx; crystal[i, 1] = hy; crystal[i, 2] = hz
                valid_intersection[i] = True
                rx, ry, rz = hx-surface_center[0], hy-surface_center[1], hz-surface_center[2]
                along = rx*surface_tangent[0] + ry*surface_tangent[1] + rz*surface_tangent[2]
                across = rx*width_axis[0] + ry*width_axis[1] + rz*width_axis[2]
                hit[i] = (abs(along) <= crystal_half_length + 1.0e-9
                          and abs(across) <= crystal_half_width + 1.0e-9)

            dot_lat = abs(dx*lattice_normal[0] + dy*lattice_normal[1] + dz*lattice_normal[2])
            dot_lat = min(1.0, max(0.0, dot_lat))
            dev = math.asin(dot_lat) - theta_bragg
            deviation[i] = dev
            rs = _darwin_reflectivity_scalar(dev / sigma_width) if sigma_width > 0.0 else 0.0
            rp = _darwin_reflectivity_scalar(dev / pi_width) if pi_width > 0.0 else 0.0
            r_sigma[i] = rs; r_pi[i] = rp
            if polarization_code == 1:
                refl = rs
            elif polarization_code == 2:
                refl = rp
            else:
                refl = 0.5 * (rs + rp)

            # Exact elastic solution with surface-parallel momentum conserved.
            qx = k*dx + h0; qy = k*dy + h1; qz = k*dz + h2
            qn = qx*surface_normal[0] + qy*surface_normal[1] + qz*surface_normal[2]
            px = qx - qn*surface_normal[0]
            py = qy - qn*surface_normal[1]
            pz = qz - qn*surface_normal[2]
            n2 = k*k - (px*px + py*py + pz*pz)
            tol = 2.0e-12*k*k
            propagating = n2 >= -tol
            if propagating:
                nc = out_sign * math.sqrt(max(n2, 0.0))
                ox = (px + nc*surface_normal[0]) / k
                oy = (py + nc*surface_normal[1]) / k
                oz = (pz + nc*surface_normal[2]) / k
                on = math.sqrt(ox*ox + oy*oy + oz*oz)
                if on > _EPS:
                    ox /= on; oy /= on; oz /= on
                else:
                    ox = central_exit[0]; oy = central_exit[1]; oz = central_exit[2]
                    propagating = False
            else:
                ox = central_exit[0]; oy = central_exit[1]; oz = central_exit[2]
            exits[i, 0] = ox; exits[i, 1] = oy; exits[i, 2] = oz
            if not propagating:
                refl = 0.0
            reflectivity[i] = refl

            # The outgoing direction must reach the transition aperture and
            # traverse both end sections of the finite straight circular bore.
            if valid_intersection[i] and ox > _EPS and math.isfinite(hx):
                ts = (slit_x - hx) / ox
                if ts >= -_EPS:
                    sxp = hx + ts*ox
                    syp = hy + ts*oy
                    szp = hz + ts*oz
                    slits[i, 0] = sxp; slits[i, 1] = syp; slits[i, 2] = szp
                    passes_slit[i] = _capsule_contains(
                        syp - slit_center_y, szp - slit_center_z,
                        slit_width, slit_height,
                    )
                else:
                    slits[i, :] = math.nan

                if hx < bore_end_x - _EPS:
                    x0 = max(bore_start_x, hx)
                    x1 = bore_end_x
                    t0 = (x0 - hx) / ox
                    t1 = (x1 - hx) / ox
                    if t0 >= -_EPS and t1 >= t0:
                        y0 = hy + t0*oy; z0 = hz + t0*oz
                        y1 = hy + t1*oy; z1 = hz + t1*oz
                        r0 = math.hypot(y0, z0)
                        r1 = math.hypot(y1, z1)
                        clr = half_bore - max(r0, r1)
                        clearance[i] = clr
                        passes_bore[i] = clr >= -_EPS
            else:
                slits[i, :] = math.nan

        system = hit & passes_slit & passes_bore
        return (crystal, exits, slits, weights, deviation, r_sigma, r_pi,
                reflectivity, hit, passes_slit, passes_bore, system, clearance)


@dataclass(frozen=True)
class FiniteBeamRayTrace:
    crystal_points: np.ndarray
    exit_directions: np.ndarray
    slit_points: np.ndarray
    weights: np.ndarray
    deviation_rad: np.ndarray
    reflectivity_sigma: np.ndarray
    reflectivity_pi: np.ndarray
    reflectivity: np.ndarray
    hit_crystal: np.ndarray
    passes_slit: np.ndarray
    passes_collimator: np.ndarray
    passes_system: np.ndarray
    tube_clearance_mm: np.ndarray
    backend: str


def trace_finite_beam_rays(
    *, sources: np.ndarray, directions: np.ndarray, base_weights: np.ndarray,
    surface_center: np.ndarray, surface_normal: np.ndarray, surface_tangent: np.ndarray,
    width_axis: np.ndarray, crystal_length_mm: float, crystal_width_mm: float,
    lattice_normal: np.ndarray, theta_bragg_rad: float, sigma_width_rad: float,
    pi_width_rad: float, polarization: str, central_incident: np.ndarray,
    central_exit: np.ndarray, wavelength_angstrom: float, config: Any,
    backend: str = "auto",
) -> FiniteBeamRayTrace:
    """Trace one Sobol replicate with exact ROC-MCS physics.

    ``backend='numpy'`` is intentionally retained as a transparent reference.
    ``auto`` selects Numba only when import and compilation prerequisites exist.
    """
    arrays = [np.asarray(value, dtype=np.float64) for value in (sources, directions, base_weights)]
    src, dirs, weights = arrays
    if src.ndim != 2 or src.shape[1] != 3 or dirs.shape != src.shape or weights.shape != (len(src),):
        raise ValueError("sources/directions/weights have inconsistent shapes")
    if not all(np.isfinite(value).all() for value in arrays):
        raise ValueError("Ray inputs must be finite")
    direction_norms = np.linalg.norm(dirs, axis=1)
    if np.any(direction_norms <= _EPS):
        raise ValueError("Ray directions must be non-zero vectors")
    if np.any(weights < 0.0):
        raise ValueError("Ray weights must be non-negative")
    mode = str(backend).lower()
    if mode not in {"auto", "numba", "numpy"}:
        raise ValueError("backend must be 'auto', 'numba' or 'numpy'")
    use_numba = NUMBA_AVAILABLE and mode in {"auto", "numba"}
    if mode == "numba" and not NUMBA_AVAILABLE:
        raise RuntimeError(f"Numba is not available: {NUMBA_IMPORT_ERROR}")

    args = (
        src, dirs, weights,
        np.asarray(surface_center, dtype=np.float64),
        np.asarray(surface_normal, dtype=np.float64),
        np.asarray(surface_tangent, dtype=np.float64),
        np.asarray(width_axis, dtype=np.float64),
        0.5*float(crystal_length_mm), 0.5*float(crystal_width_mm),
        np.asarray(lattice_normal, dtype=np.float64), float(theta_bragg_rad),
        float(sigma_width_rad), float(pi_width_rad),
        1 if str(polarization).lower() == "sigma" else 2 if str(polarization).lower() == "pi" else 0,
        np.asarray(central_incident, dtype=np.float64), np.asarray(central_exit, dtype=np.float64),
        float(wavelength_angstrom), float(config.slit_position_x_mm),
        float(config.slit_opening_y_mm), float(config.slit_opening_z_mm),
        float(config.slit_center_y_mm), float(config.slit_center_z_mm),
        float(config.collimator_start_x_mm), float(config.collimator_length_mm),
        0.5*float(config.collimator_bore_diameter_mm),
    )
    if use_numba:
        result = _trace_numba(*args)
        backend_name = "numba"
    else:
        result = _trace_numpy(*args)
        backend_name = "numpy"
    return FiniteBeamRayTrace(*result, backend=backend_name)


def _trace_numpy(
    sources, directions, base_weights,
    surface_center, surface_normal, surface_tangent, width_axis,
    crystal_half_length, crystal_half_width,
    lattice_normal, theta_bragg, sigma_width, pi_width, polarization_code,
    central_incident, central_exit, wavelength,
    slit_x, slit_width, slit_height, slit_center_y, slit_center_z,
    bore_start_x, bore_length, bore_radius,
):
    """Vectorized reference used to verify the compiled kernel."""
    eps = 1.0e-12
    norm = np.linalg.norm(directions, axis=1)
    d = directions / norm[:, None]
    denom = d @ surface_normal
    numer = (surface_center @ surface_normal) - sources @ surface_normal
    t = np.full(len(d), np.nan)
    valid = np.abs(denom) > eps
    t[valid] = numer[valid] / denom[valid]
    valid &= np.isfinite(t) & (t > eps)
    crystal = np.full_like(d, np.nan)
    crystal[valid] = sources[valid] + t[valid, None] * d[valid]
    local = crystal - surface_center
    hit = valid & (np.abs(local @ surface_tangent) <= crystal_half_length + 1.0e-9) & (
        np.abs(local @ width_axis) <= crystal_half_width + 1.0e-9
    )
    mismatch = np.arcsin(np.clip(np.abs(d @ lattice_normal), 0.0, 1.0)) - theta_bragg
    def darwin(x):
        ax = np.abs(x)
        result = np.ones_like(ax)
        outer = ax > 1.0
        result[outer] = 1.0 / np.square(
            ax[outer] + np.sqrt(np.maximum(ax[outer]**2 - 1.0, 0.0))
        )
        return result
    rs = darwin(mismatch/sigma_width) if sigma_width > 0 else np.zeros(len(d))
    rp = darwin(mismatch/pi_width) if pi_width > 0 else np.zeros(len(d))
    refl = rs if polarization_code == 1 else rp if polarization_code == 2 else 0.5*(rs+rp)
    k = 2.0*math.pi/wavelength
    h = k*(central_exit-central_incident)
    q = k*d+h
    parallel = q - (q @ surface_normal)[:, None]*surface_normal
    n2 = k*k - np.sum(parallel*parallel, axis=1)
    propagating = n2 >= -2e-12*k*k
    sign = math.copysign(1.0, float(np.dot(central_exit, surface_normal)))
    mapped = (parallel + (sign*np.sqrt(np.maximum(n2, 0.0)))[:, None]*surface_normal)/k
    norms = np.linalg.norm(mapped, axis=1)
    mapped = np.where((norms > eps)[:, None], mapped/np.maximum(norms[:, None], eps), central_exit)
    refl = np.where(propagating, refl, 0.0)
    dx = mapped[:, 0]
    forward = valid & (dx > eps) & (slit_x >= crystal[:, 0] - eps)
    slit_points = np.full_like(crystal, np.nan)
    ts = np.full(len(d), np.nan)
    ts[forward] = (slit_x-crystal[forward, 0])/dx[forward]
    slit_points[forward] = crystal[forward]+ts[forward, None]*mapped[forward]
    yy = slit_points[:, 1]-slit_center_y
    zz = slit_points[:, 2]-slit_center_z
    radius = 0.5*slit_width
    half_straight = 0.5*max(slit_height-slit_width, 0.0)
    passes_slit = forward & (yy*yy + np.maximum(np.abs(zz)-half_straight, 0.0)**2 <= radius*radius+eps)
    end_x = bore_start_x+bore_length
    valid_bore = valid & (dx > eps) & (crystal[:, 0] < end_x-eps)
    x0 = np.maximum(bore_start_x, crystal[:, 0])
    t0 = (x0-crystal[:, 0])/np.where(np.abs(dx)>eps, dx, 1.0)
    t1 = (end_x-crystal[:, 0])/np.where(np.abs(dx)>eps, dx, 1.0)
    y0 = crystal[:, 1]+t0*mapped[:, 1]
    z0 = crystal[:, 2]+t0*mapped[:, 2]
    y1 = crystal[:, 1]+t1*mapped[:, 1]
    z1 = crystal[:, 2]+t1*mapped[:, 2]
    clear = bore_radius-np.maximum(np.hypot(y0,z0), np.hypot(y1,z1))
    passes_bore = valid_bore & (t0 >= -eps) & (t1 >= t0) & (clear >= -eps)
    return (crystal, mapped, slit_points, base_weights.copy(), mismatch, rs, rp, refl,
            hit, passes_slit, passes_bore, hit&passes_slit&passes_bore, clear)


__all__ = ["NUMBA_AVAILABLE", "NUMBA_VERSION", "NUMBA_IMPORT_ERROR", "FiniteBeamRayTrace", "trace_finite_beam_rays"]
