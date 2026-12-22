"""Quasi-static mechanics of a self-aligning platen on a GAC 30S seat.

Model scope
-----------
A rigid upper washer/platen and the inner ring of a GAC 30S spherical plain
bearing rotate about the bearing's spherical centre. The lower washer and
outer ring are fixed. A crystal is treated as a fixed planar contact patch;
normal compliance of the crystal/contact stack is represented by a Winkler
foundation. The model solves unilateral normal contact, force balance,
2-axis moment balance, a bearing angular stop and a Coulomb moment bound.

This is a reduced-order contact model, not a 3-D elasticity/FEM solution and
not a manufacturer's detailed bearing-rating calculation. Every parameter
not established by the GAC 30S catalogue (contact stiffness, friction,
washer dimensions and pivot-to-contact distance) is explicit and editable.

Units: mm, N, MPa, radians internally. Pressure is N/mm^2 = MPa.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class PlatenParameters:
    # Applied compressive load and load-axis orientation in the fixed LAB frame.
    load_N: float = 300.0
    load_tilt_x_deg: float = 0.0
    load_tilt_y_deg: float = 0.0

    # Crystal/contact footprint. The thickness is for the CAD view only in v1.
    crystal_x_mm: float = 10.0
    crystal_y_mm: float = 10.0
    crystal_thickness_mm: float = 2.0

    # Winkler normal stiffness per unit area: N/mm^3.
    # Must be measured/calibrated for quantitative pressure prediction.
    contact_stiffness_N_per_mm3: float = 1000.0

    # Initial inclination of the moving upper platen relative to the fixed
    # crystal plane. Positive values follow the right-hand convention.
    initial_tilt_x_deg: float = 0.8
    initial_tilt_y_deg: float = -0.4

    # Projection of spherical centre C onto the crystal contact plane.
    # Zero means centred under the footprint.
    pivot_offset_x_mm: float = 0.0
    pivot_offset_y_mm: float = 0.0
    pivot_to_contact_mm: float = 11.5

    # GAC 30S reference dimensions (Aurora/Timken GAC30S catalogue variant).
    bearing_bore_mm: float = 30.0
    bearing_outer_diameter_mm: float = 55.0
    bearing_inner_ring_width_mm: float = 17.0
    bearing_outer_ring_width_mm: float = 15.0
    bearing_spherical_diameter_mm: float = 49.5
    bearing_clearance_mm: float = 0.03
    bearing_angle_limit_deg: float = 3.0

    # Coulomb friction at the spherical sliding interface. This is a reduced-
    # order effective coefficient, not a universal GAC30S material constant.
    bearing_friction_coefficient: float = 0.0
    bearing_friction_radius_mm: float = 24.75

    # Effective friction coefficient at crystal/platen interface. The v1
    # tangential traction field is proportional to normal pressure.
    specimen_friction_coefficient: float = 0.3

    # Numerical controls.
    quadrature_order: int = 32
    max_newton_iterations: int = 40
    moment_tolerance_Nmm: float = 1.0e-7

    # CAD-only washer dimensions. These are starting values to be replaced
    # with the detail drawings; they do not affect the bearing/contact solver.
    upper_washer_outer_diameter_mm: float = 55.0
    # Default is a solid upper contact plate (d_i=0): the current v1 pressure
    # model assumes full rectangular support below the crystal. This is an
    # explicit provisional assumption, not a measured АБШВ dimension.
    upper_washer_inner_diameter_mm: float = 0.0
    upper_washer_thickness_mm: float = 3.0
    lower_washer_outer_diameter_mm: float = 55.0
    lower_washer_inner_diameter_mm: float = 30.0
    lower_washer_thickness_mm: float = 3.0

    def validate(self) -> None:
        positive = {
            "load_N": self.load_N,
            "crystal_x_mm": self.crystal_x_mm,
            "crystal_y_mm": self.crystal_y_mm,
            "crystal_thickness_mm": self.crystal_thickness_mm,
            "contact_stiffness_N_per_mm3": self.contact_stiffness_N_per_mm3,
            "pivot_to_contact_mm": self.pivot_to_contact_mm,
            "bearing_bore_mm": self.bearing_bore_mm,
            "bearing_outer_diameter_mm": self.bearing_outer_diameter_mm,
            "bearing_inner_ring_width_mm": self.bearing_inner_ring_width_mm,
            "bearing_outer_ring_width_mm": self.bearing_outer_ring_width_mm,
            "bearing_spherical_diameter_mm": self.bearing_spherical_diameter_mm,
            "bearing_friction_radius_mm": self.bearing_friction_radius_mm,
            "upper_washer_outer_diameter_mm": self.upper_washer_outer_diameter_mm,
            "lower_washer_outer_diameter_mm": self.lower_washer_outer_diameter_mm,
            "upper_washer_thickness_mm": self.upper_washer_thickness_mm,
            "lower_washer_thickness_mm": self.lower_washer_thickness_mm,
        }
        for name, value in positive.items():
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be finite and > 0")
        nonnegative = {
            "bearing_clearance_mm": self.bearing_clearance_mm,
            "bearing_friction_coefficient": self.bearing_friction_coefficient,
            "specimen_friction_coefficient": self.specimen_friction_coefficient,
        }
        for name, value in nonnegative.items():
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        for name, value in (("pivot_offset_x_mm", self.pivot_offset_x_mm),
                            ("pivot_offset_y_mm", self.pivot_offset_y_mm)):
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite (mm)")
        for name, value in (
            ("load_tilt_x_deg", self.load_tilt_x_deg),
            ("load_tilt_y_deg", self.load_tilt_y_deg),
            ("initial_tilt_x_deg", self.initial_tilt_x_deg),
            ("initial_tilt_y_deg", self.initial_tilt_y_deg),
        ):
            if not math.isfinite(float(value)) or abs(float(value)) >= 80.0:
                raise ValueError(f"{name} must be finite and have |value| < 80 deg")
        if not (0.0 < self.bearing_angle_limit_deg < 45.0):
            raise ValueError("bearing_angle_limit_deg must be between 0 and 45 degrees")
        # The manufacturer's misalignment limit is the angle between ring axes,
        # not the Euclidean norm of two Euler components.
        initial_nz = math.cos(math.radians(self.initial_tilt_x_deg)) * math.cos(
            math.radians(self.initial_tilt_y_deg)
        )
        initial_misalignment = math.degrees(math.acos(max(-1.0, min(1.0, initial_nz))))
        if initial_misalignment > self.bearing_angle_limit_deg + 1e-10:
            raise ValueError(
                "initial platen misalignment exceeds the configured GAC 30S angle limit "
                f"({initial_misalignment:.6g} > {self.bearing_angle_limit_deg:.6g} deg)"
            )
        if not math.isfinite(float(self.moment_tolerance_Nmm)) or self.moment_tolerance_Nmm <= 0.0:
            raise ValueError("moment_tolerance_Nmm must be finite and > 0")
        for name, inner_diameter, outer_diameter in (
            ("upper", self.upper_washer_inner_diameter_mm, self.upper_washer_outer_diameter_mm),
            ("lower", self.lower_washer_inner_diameter_mm, self.lower_washer_outer_diameter_mm),
        ):
            # d_i=0 is a solid disk, which is geometrically valid.  The upper
            # contact model below separately rejects a ring-shaped support
            # face because the present Winkler solver has no annular mask.
            if (not math.isfinite(float(inner_diameter)) or float(inner_diameter) < 0.0
                    or float(inner_diameter) >= float(outer_diameter)):
                raise ValueError(
                    f"{name} washer inner diameter must be finite, >= 0 and smaller than outer diameter"
                )
        if self.bearing_outer_diameter_mm <= self.bearing_bore_mm:
            raise ValueError("bearing outer diameter must exceed bore diameter")
        if self.bearing_spherical_diameter_mm <= self.bearing_bore_mm:
            raise ValueError("bearing spherical diameter must exceed bore diameter")
        if self.bearing_spherical_diameter_mm + 2.0 * self.bearing_clearance_mm >= self.bearing_outer_diameter_mm:
            raise ValueError("spherical race diameter plus clearance must be smaller than bearing outer diameter")
        if self.bearing_inner_ring_width_mm >= self.bearing_spherical_diameter_mm:
            raise ValueError("inner ring width is incompatible with spherical diameter")
        if self.bearing_outer_ring_width_mm >= self.bearing_spherical_diameter_mm:
            raise ValueError("outer ring width is incompatible with spherical diameter")
        for name, value, minimum, maximum in (
            ("quadrature_order", self.quadrature_order, 8, 128),
            ("max_newton_iterations", self.max_newton_iterations, 1, 200),
        ):
            try:
                integer_value = int(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]") from exc
            if (isinstance(value, bool) or integer_value != value
                    or not (minimum <= integer_value <= maximum)):
                raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


@dataclass(frozen=True, slots=True)
class PlatenResult:
    parameters: PlatenParameters
    initial_tilt_x_deg: float
    initial_tilt_y_deg: float
    final_tilt_x_deg: float
    final_tilt_y_deg: float
    normal_load_N: float
    tangential_load_N: float
    bearing_reaction_N: float
    bearing_friction_limit_Nmm: float
    bearing_friction_used_Nmm: float
    moment_x_Nmm: float
    moment_y_Nmm: float
    moment_z_Nmm: float
    moment_residual_Nmm: float
    compression_mm: float
    mean_pressure_MPa: float
    max_pressure_MPa: float
    min_active_pressure_MPa: float
    active_contact_fraction: float
    centre_of_pressure_x_mm: float
    centre_of_pressure_y_mm: float
    force_balance_error_N: float
    converged: bool
    angular_stop_active: bool
    bearing_stuck: bool
    specimen_slip: bool
    status: str
    iterations: int
    grid_x_mm: np.ndarray = field(repr=False)
    grid_y_mm: np.ndarray = field(repr=False)
    pressure_MPa: np.ndarray = field(repr=False)

    @property
    def tilt_magnitude_deg(self) -> float:
        return math.hypot(self.final_tilt_x_deg, self.final_tilt_y_deg)

    @property
    def pressure_uniformity_percent(self) -> float:
        if self.mean_pressure_MPa <= 0.0:
            return math.nan
        return 100.0 * (self.max_pressure_MPa - self.min_active_pressure_MPa) / self.mean_pressure_MPa


@dataclass(slots=True)
class _ContactState:
    compression_mm: float
    p_quadrature: np.ndarray
    area_weights: np.ndarray
    total_normal_N: float
    active_area_mm2: float
    moment_Nmm: np.ndarray
    centre_x_mm: float
    centre_y_mm: float
    force_resultant_N: np.ndarray


def _rotation_normal(theta_x: float, theta_y: float) -> np.ndarray:
    """Return R_y(theta_y) R_x(theta_x) e_z in the fixed crystal frame."""
    sx, cx = math.sin(theta_x), math.cos(theta_x)
    sy, cy = math.sin(theta_y), math.cos(theta_y)
    return np.array([sy * cx, -sx, cy * cx], dtype=float)


def _actual_misalignment_rad(theta: np.ndarray) -> float:
    """Exact angle between the fixed and moving platen normals."""
    normal = _rotation_normal(float(theta[0]), float(theta[1]))
    return math.atan2(float(np.hypot(normal[0], normal[1])), float(normal[2]))


def _angle_limited(theta: np.ndarray, limit_rad: float) -> tuple[np.ndarray, bool]:
    """Project Euler tilt components onto the exact spherical-seat angle stop."""
    value = np.asarray(theta, dtype=float)
    angle = _actual_misalignment_rad(value)
    if angle <= limit_rad + 1e-14 or angle <= 1e-15:
        return value.copy(), False
    lo, hi = 0.0, 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _actual_misalignment_rad(value * mid) <= limit_rad:
            lo = mid
        else:
            hi = mid
    return value * lo, True


def _gauss_grid(p: PlatenParameters):
    nodes, weights = np.polynomial.legendre.leggauss(int(p.quadrature_order))
    x = 0.5 * p.crystal_x_mm * nodes
    y = 0.5 * p.crystal_y_mm * nodes
    wx = 0.5 * p.crystal_x_mm * weights
    wy = 0.5 * p.crystal_y_mm * weights
    xx, yy = np.meshgrid(x, y, indexing="xy")
    area = np.outer(wy, wx)
    return xx, yy, area


def _gap_field(p: PlatenParameters, theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact plane gap from the rigid-body rotation about spherical centre.

    The fixed crystal interface is z = pivot_to_contact_mm at zero tilt.
    The moving platen plane is normal to n(theta), passes through
    C + h*n, with C=(pivot_offset_x, pivot_offset_y, 0). The returned gap
    is z_crystal - z_platen(x,y), in mm.
    """
    nx, ny, nz = _rotation_normal(float(theta[0]), float(theta[1]))
    if nz <= 0.0:
        raise ValueError("Platen normal points away from the contact surface")
    h = p.pivot_to_contact_mm
    cx, cy = p.pivot_offset_x_mm, p.pivot_offset_y_mm
    z_platen = (h - nx * (x - cx) - ny * (y - cy)) / nz
    return h - z_platen


def _compression_for_load(gap: np.ndarray, area: np.ndarray, load_N: float,
                          stiffness: float) -> tuple[float, np.ndarray]:
    """Solve integral(k*max(delta-gap,0)) dA = load by monotone bisection."""
    if load_N <= 0.0:
        return 0.0, np.zeros_like(gap)
    gap_min = float(np.min(gap))
    gap_max = float(np.max(gap))
    total_area = float(np.sum(area))
    lo = gap_min - max(1.0, load_N / max(stiffness * total_area, 1e-30) + 1.0)
    hi = gap_max + load_N / (stiffness * total_area) + max(1e-12, 1e-10 * abs(gap_max))

    # The upper bracket is guaranteed to carry at least the requested load;
    # the lower bracket yields zero pressure at every quadrature point.
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        pressure = stiffness * np.maximum(mid - gap, 0.0)
        force = float(np.sum(pressure * area))
        if force < load_N:
            lo = mid
        else:
            hi = mid
        if hi - lo <= max(1e-13, 1e-12 * max(abs(hi), abs(lo), 1.0)):
            break
    delta = 0.5 * (lo + hi)
    pressure = stiffness * np.maximum(delta - gap, 0.0)
    # Correct only round-off in the force integral. Scaling all active
    # pressures preserves the nonnegative active set and exact force balance.
    force = float(np.sum(pressure * area))
    if force <= 0.0:
        raise ArithmeticError("Contact solver returned zero force for positive load")
    pressure *= load_N / force
    return delta, pressure


def _contact_state(p: PlatenParameters, theta: np.ndarray, normal_load_N: float,
                   tangential_force_local_N: np.ndarray, xq: np.ndarray, yq: np.ndarray,
                   area: np.ndarray) -> _ContactState:
    gap = _gap_field(p, theta, xq, yq)
    delta, pressure = _compression_for_load(
        gap, area, normal_load_N, p.contact_stiffness_N_per_mm3,
    )
    force = float(np.sum(pressure * area))
    if force <= 0.0:
        raise ArithmeticError("Normal contact force must be positive")

    # Coulomb-compatible traction ansatz: tangential traction is proportional
    # to p, so its local shear/normal ratio is constant over the active patch.
    tangent_ratio = np.asarray(tangential_force_local_N, dtype=float) / force
    # Force on the moving washer from the specimen is +tangential - normal.
    traction = np.empty(pressure.shape + (3,), dtype=float)
    traction[..., 0] = pressure * tangent_ratio[0]
    traction[..., 1] = pressure * tangent_ratio[1]
    traction[..., 2] = -pressure

    x_rel = xq - p.pivot_offset_x_mm
    y_rel = yq - p.pivot_offset_y_mm
    z_platen = p.pivot_to_contact_mm - gap
    position = np.stack((x_rel, y_rel, z_platen), axis=-1)
    moment_density = np.cross(position, traction)
    moment = np.sum(moment_density * area[..., None], axis=(0, 1))

    active = pressure > max(float(np.max(pressure)) * 1e-12, 1e-14)
    active_area = float(np.sum(area[active]))
    centre_x = float(np.sum(xq * pressure * area) / force)
    centre_y = float(np.sum(yq * pressure * area) / force)
    force_resultant = np.sum(traction * area[..., None], axis=(0, 1))
    return _ContactState(
        compression_mm=float(delta), p_quadrature=pressure, area_weights=area,
        total_normal_N=force, active_area_mm2=active_area,
        moment_Nmm=np.asarray(moment, dtype=float), centre_x_mm=centre_x,
        centre_y_mm=centre_y, force_resultant_N=np.asarray(force_resultant, dtype=float),
    )


def _newton_free_equilibrium(p: PlatenParameters, q_start: np.ndarray,
                             normal_load_N: float, tangential_force_local_N: np.ndarray,
                             xq: np.ndarray, yq: np.ndarray, area: np.ndarray,
                             limit_rad: float) -> tuple[np.ndarray, bool, bool, int]:
    """Solve Mx(q)=My(q)=0 using finite-difference Newton and line search.

    Returns (q, converged, angular_stop_active, iterations). The spin moment
    Mz is not a degree of freedom in this v1 tilt-only model and is reported
    separately in the result.
    """
    q, clipped = _angle_limited(q_start, limit_rad)
    converged = False
    stop_active = False
    iterations = 0

    def residual(value):
        state = _contact_state(p, value, normal_load_N, tangential_force_local_N, xq, yq, area)
        return state.moment_Nmm[:2], state

    for iterations in range(1, int(p.max_newton_iterations) + 1):
        r, state = residual(q)
        norm = float(np.linalg.norm(r))
        if norm <= p.moment_tolerance_Nmm:
            converged = True
            break

        step_eps = 1e-5
        jac = np.empty((2, 2), dtype=float)
        for j in range(2):
            qp = q.copy(); qp[j] += step_eps
            qm = q.copy(); qm[j] -= step_eps
            qp, _ = _angle_limited(qp, limit_rad)
            qm, _ = _angle_limited(qm, limit_rad)
            rp, _ = residual(qp)
            rm, _ = residual(qm)
            denom = qp[j] - qm[j]
            if abs(denom) < 1e-12:
                jac[:, j] = 0.0
            else:
                jac[:, j] = (rp - rm) / denom
        try:
            delta = np.linalg.solve(jac, -r)
        except np.linalg.LinAlgError:
            delta = -np.linalg.pinv(jac, rcond=1e-12) @ r
        if not np.isfinite(delta).all() or float(np.linalg.norm(delta)) <= 1e-14:
            break

        accepted = False
        factor = 1.0
        for _ in range(24):
            candidate, was_clipped = _angle_limited(q + factor * delta, limit_rad)
            rc, _ = residual(candidate)
            if float(np.linalg.norm(rc)) < norm * (1.0 - 1e-4 * factor) or float(np.linalg.norm(rc)) < p.moment_tolerance_Nmm:
                q = candidate
                accepted = True
                break
            factor *= 0.5
        if not accepted:
            # Damped steepest-descent fallback avoids a false convergence
            # declaration when the numerical Jacobian is ill-conditioned.
            grad = jac.T @ r
            gnorm = float(np.linalg.norm(grad))
            if gnorm <= 1e-14:
                break
            candidate, was_clipped = _angle_limited(q - min(0.1, 0.25 / gnorm) * grad, limit_rad)
            rc, _ = residual(candidate)
            if float(np.linalg.norm(rc)) >= norm:
                break
            q = candidate

    r, _ = residual(q)
    final_norm = float(np.linalg.norm(r))
    converged = converged or final_norm <= max(p.moment_tolerance_Nmm, 1e-5)
    stop_active = (float(np.linalg.norm(q)) >= limit_rad * (1.0 - 1e-7)
                   and final_norm > max(p.moment_tolerance_Nmm, 1e-5))
    if stop_active:
        converged = False
    return q, converged, stop_active, iterations


def _pressure_grid(p: PlatenParameters, theta: np.ndarray, normal_load_N: float,
                   tangential_force_local_N: np.ndarray, nx: int = 65, ny: int = 65):
    x = np.linspace(-0.5 * p.crystal_x_mm, 0.5 * p.crystal_x_mm, int(nx))
    y = np.linspace(-0.5 * p.crystal_y_mm, 0.5 * p.crystal_y_mm, int(ny))
    xx, yy = np.meshgrid(x, y, indexing="xy")
    gap = _gap_field(p, theta, xx, yy)
    # Use the same closure found by the quadrature solution. Do not renormalize
    # this display grid; it is a visualization of the quadrature-defined model.
    xq, yq, area = _gauss_grid(p)
    state = _contact_state(p, theta, normal_load_N, tangential_force_local_N, xq, yq, area)
    pressure = p.contact_stiffness_N_per_mm3 * np.maximum(state.compression_mm - gap, 0.0)
    return x, y, pressure, state


def solve_self_aligning_platen(parameters: PlatenParameters) -> PlatenResult:
    """Compute the quasi-static self-alignment and unilateral pressure field.

    Static bearing friction is treated as a set-valued Coulomb moment bound.
    Starting from the specified initial orientation, the solver follows the
    straight configuration-space path towards the frictionless equilibrium
    and stops at the first state where the remaining moment fits within the
    static-friction bound. This is a reproducible quasi-static history rule;
    it is not a transient multibody/frictional FEM simulation.
    """
    p = parameters
    p.validate()
    if p.load_N <= 0.0:
        raise ValueError("load_N must be positive for compressive contact")
    if p.upper_washer_inner_diameter_mm > 0.0:
        raise ValueError(
            "current Winkler contact model requires a solid upper contact face "
            "(upper washer inner diameter = 0 mm); annular support and specimen "
            "bridging over a central opening are not represented"
        )

    # Fixed specimen surface is the XY plane. Load direction is tilted in LAB.
    tx = math.tan(math.radians(p.load_tilt_x_deg))
    ty = math.tan(math.radians(p.load_tilt_y_deg))
    d = np.array([tx, ty, -1.0], dtype=float)
    d /= float(np.linalg.norm(d))
    normal_load = -p.load_N * float(d[2])
    tangential_on_specimen = p.load_N * d[:2]
    tangential_magnitude = float(np.linalg.norm(tangential_on_specimen))
    shear_ratio = tangential_magnitude / normal_load
    specimen_slip = shear_ratio > p.specimen_friction_coefficient + 1e-12
    # Even when the Coulomb sticking condition is violated, retain a normal-
    # pressure diagnostic, but the result is explicitly marked inadmissible as
    # a static sticking equilibrium (converged=False / SLIP_AT_SPECIMEN).

    # Contact force acting on the movable washer has tangential components
    # equal to +F_t and a normal component -F_n (opposite to the load on sample).
    tangential_local = tangential_on_specimen
    xq, yq, area = _gauss_grid(p)
    q0 = np.radians([p.initial_tilt_x_deg, p.initial_tilt_y_deg])
    limit = math.radians(p.bearing_angle_limit_deg)
    q0, _initial_clipped = _angle_limited(q0, limit)

    q_free, free_converged, free_stop, iterations = _newton_free_equilibrium(
        p, q0, normal_load, tangential_local, xq, yq, area, limit,
    )
    free_state = _contact_state(p, q_free, normal_load, tangential_local, xq, yq, area)
    bearing_force = float(np.linalg.norm(free_state.force_resultant_N))
    friction_limit = (
        p.bearing_friction_coefficient * bearing_force * p.bearing_friction_radius_mm
    )

    initial_state = _contact_state(p, q0, normal_load, tangential_local, xq, yq, area)
    initial_moment = float(np.linalg.norm(initial_state.moment_Nmm))
    bearing_stuck = False
    q_final = q_free.copy()
    final_state = free_state
    friction_used = 0.0
    frictional_equilibrium = False

    if friction_limit <= 0.0:
        # An ideal frictionless spherical joint transmits force through its
        # centre but cannot transmit a couple about any axis.  Therefore the
        # full 3-component moment, not only the two tilt components, must vanish.
        residual_free = float(np.linalg.norm(free_state.moment_Nmm))
        frictional_equilibrium = (
            free_converged
            and residual_free <= max(p.moment_tolerance_Nmm, 1e-5)
        )
    elif initial_moment <= friction_limit + max(1e-9, 1e-9 * friction_limit):
        # Static friction can hold the initial configuration without motion.
        q_final = q0.copy()
        final_state = initial_state
        friction_used = initial_moment
        bearing_stuck = True
        frictional_equilibrium = True
    else:
        # Quasi-static history rule: follow the one-dimensional configuration
        # path from the initial pose towards the frictionless equilibrium, and
        # stop at the first pose where the required couple enters the Coulomb
        # admissible ball.  Sampling first avoids silently assuming that the
        # moment norm is globally monotone along the path.
        free_moment = float(np.linalg.norm(free_state.moment_Nmm))
        if free_moment <= friction_limit + max(1e-7, 1e-6 * friction_limit):
            samples = np.linspace(1.0, 0.0, 129)
            sample_moments = []
            for path_s in samples:
                q_sample = q_free + float(path_s) * (q0 - q_free)
                q_sample, _ = _angle_limited(q_sample, limit)
                sample_state = _contact_state(
                    p, q_sample, normal_load, tangential_local, xq, yq, area,
                )
                sample_moments.append(float(np.linalg.norm(sample_state.moment_Nmm)))

            crossing = None
            for idx in range(1, len(samples)):
                if (sample_moments[idx - 1] > friction_limit
                        and sample_moments[idx] <= friction_limit):
                    # At samples[idx] the state is inside the friction bound;
                    # at samples[idx-1] it is outside.
                    crossing = (float(samples[idx]), float(samples[idx - 1]))
                    break
            if crossing is not None:
                inside_s, outside_s = crossing
                for _ in range(80):
                    mid_s = 0.5 * (inside_s + outside_s)
                    q_mid = q_free + mid_s * (q0 - q_free)
                    q_mid, _ = _angle_limited(q_mid, limit)
                    state_mid = _contact_state(
                        p, q_mid, normal_load, tangential_local, xq, yq, area,
                    )
                    if float(np.linalg.norm(state_mid.moment_Nmm)) <= friction_limit:
                        inside_s = mid_s
                    else:
                        outside_s = mid_s
                q_final = q_free + inside_s * (q0 - q_free)
                q_final, _ = _angle_limited(q_final, limit)
                final_state = _contact_state(
                    p, q_final, normal_load, tangential_local, xq, yq, area,
                )
                friction_used = float(np.linalg.norm(final_state.moment_Nmm))
                frictional_equilibrium = (
                    friction_used <= friction_limit + max(1e-7, 1e-6 * friction_limit)
                )
            else:
                # No admissible point was found on the chosen physical path.
                q_final = q_free.copy()
                final_state = free_state
                friction_used = free_moment
        else:
            q_final = q_free.copy()
            final_state = free_state
            friction_used = free_moment

    final_moment = final_state.moment_Nmm
    residual_norm = float(np.linalg.norm(final_moment))
    actual_final_angle = _actual_misalignment_rad(q_final)
    angular_stop = actual_final_angle >= limit * (1.0 - 1e-7)

    x_grid, y_grid, pressure_grid, grid_state = _pressure_grid(
        p, q_final, normal_load, tangential_local,
    )
    positive = pressure_grid[pressure_grid > 0.0]
    mean_pressure = normal_load / (p.crystal_x_mm * p.crystal_y_mm)
    max_pressure = float(np.max(pressure_grid)) if pressure_grid.size else 0.0
    min_active_pressure = float(np.min(positive)) if positive.size else 0.0
    contact_fraction = min(1.0, max(0.0, grid_state.active_area_mm2 / (
        p.crystal_x_mm * p.crystal_y_mm
    )))

    # Bearing reaction equals and opposes the distributed contact resultant.
    bearing_reaction = -grid_state.force_resultant_N
    expected_contact_resultant = np.array([
        tangential_on_specimen[0], tangential_on_specimen[1], -normal_load,
    ], dtype=float)
    force_balance_error = float(np.linalg.norm(
        grid_state.force_resultant_N - expected_contact_resultant
    ))

    status_parts: list[str] = []
    if specimen_slip:
        status_parts.append("SLIP_AT_SPECIMEN")
    if angular_stop:
        status_parts.append("BEARING_ANGLE_LIMIT_ACTIVE")
    if not free_converged and not free_stop and not bearing_stuck:
        status_parts.append("MOMENT_SOLVER_NOT_CONVERGED")
    if abs(float(final_moment[2])) > max(p.moment_tolerance_Nmm, 1e-5):
        status_parts.append("UNBALANCED_SPIN_MOMENT")
    if not frictional_equilibrium:
        status_parts.append(
            "NO_STATIC_EQUILIBRIUM_WITH_BEARING_FRICTION"
            if friction_limit > 0.0 else "UNBALANCED_MOMENT_NO_FRICTION"
        )
    if contact_fraction < 0.999:
        status_parts.append("PARTIAL_CONTACT")
    if not status_parts:
        status_parts.append("STATIC_EQUILIBRIUM")

    return PlatenResult(
        parameters=p,
        initial_tilt_x_deg=float(math.degrees(q0[0])),
        initial_tilt_y_deg=float(math.degrees(q0[1])),
        final_tilt_x_deg=float(math.degrees(q_final[0])),
        final_tilt_y_deg=float(math.degrees(q_final[1])),
        normal_load_N=float(normal_load),
        tangential_load_N=tangential_magnitude,
        bearing_reaction_N=float(np.linalg.norm(bearing_reaction)),
        bearing_friction_limit_Nmm=float(friction_limit),
        bearing_friction_used_Nmm=float(friction_used),
        moment_x_Nmm=float(final_moment[0]),
        moment_y_Nmm=float(final_moment[1]),
        moment_z_Nmm=float(final_moment[2]),
        moment_residual_Nmm=residual_norm,
        compression_mm=float(grid_state.compression_mm),
        mean_pressure_MPa=float(mean_pressure),
        max_pressure_MPa=max_pressure,
        min_active_pressure_MPa=min_active_pressure,
        active_contact_fraction=float(contact_fraction),
        centre_of_pressure_x_mm=float(grid_state.centre_x_mm),
        centre_of_pressure_y_mm=float(grid_state.centre_y_mm),
        force_balance_error_N=force_balance_error,
        converged=bool(frictional_equilibrium and not specimen_slip
                       and force_balance_error <= max(1e-8, 1e-8 * p.load_N)),
        angular_stop_active=angular_stop,
        bearing_stuck=bearing_stuck,
        specimen_slip=specimen_slip,
        status=";".join(status_parts),
        iterations=int(iterations),
        grid_x_mm=x_grid,
        grid_y_mm=y_grid,
        pressure_MPa=pressure_grid,
    )


def default_parameters() -> PlatenParameters:
    """Return conservative, editable demonstration values.

    3 degrees is selected as a conservative reference angle until the exact
    installed GAC30S manufacturer/variant is verified. Washer dimensions and
    Winkler stiffness are explicitly not catalogue-certified values.
    """
    return PlatenParameters()


__all__ = [
    "PlatenParameters", "PlatenResult", "default_parameters", "solve_self_aligning_platen",
]
