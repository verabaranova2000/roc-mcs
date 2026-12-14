"""Shared geometric reconstruction of the sample-carrier support stack.

The dimensions in this module are *visual reconstruction parameters*, not
manufacturer dimensions.  They are intentionally shared by the VTK scene and
the collision-clearance calculation so that the displayed stack and the
clearance constraint cannot silently drift apart.

All coordinates are in mm.  The collision envelope is analytical for a full
360 degree sweep about the horizontal psi axis and a fixed vertical omega
cylinder.  No Qt, Matplotlib or VTK dependencies are used here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


CLEARANCE_SAFETY_MARGIN_MM = 1.0
CLEARANCE_ROUNDING_STEP_MM = 0.5
RECOMMENDED_CLEARANCE_RESERVE_MM = 2.5


@dataclass(frozen=True)
class SupportAssemblyDimensions:
    """Renderer reconstruction dimensions derived from existing table sizes."""

    base_platform_length_mm: float
    base_platform_width_mm: float
    upper_platform_length_mm: float
    upper_platform_width_mm: float
    plate_thickness_mm: float
    stack_depth_below_seat_mm: float
    sample_carrier_radius_mm: float
    bracket_thickness_mm: float
    bracket_ring_angle_deg: float
    platform_chamfer_mm: float
    disk_edge_recess_mm: float
    disk_depth_bias_mm: float


def support_assembly_dimensions(g) -> SupportAssemblyDimensions:
    """Return the common display-only support dimensions for geometry ``g``.

    Length/width proportions are a constrained reconstruction from the
    three-view annotated sketch.  Plate thickness reuses the existing table
    thickness as the only available installation scale; it is not a claim
    that the physical plates were measured to that thickness.
    """
    r = float(g.ring_radius_mm)
    table_w = float(g.table_width_mm)
    t = float(g.table_thickness_mm)
    base_length = max(0.88 * r, 3.0 * table_w)
    base_width = max(0.72 * r, 3.0 * table_w)
    upper_length = 0.88 * base_length
    upper_width = 0.84 * base_width
    disk_radius = max(0.20 * r, 1.35 * 0.5 * math.hypot(
        float(g.specimen_x_mm), float(g.specimen_y_mm)
    ))
    return SupportAssemblyDimensions(
        base_platform_length_mm=base_length,
        base_platform_width_mm=base_width,
        upper_platform_length_mm=upper_length,
        upper_platform_width_mm=upper_width,
        plate_thickness_mm=t,
        # Existing table slab + green upper plate + red lower plate.
        stack_depth_below_seat_mm=3.0 * t,
        sample_carrier_radius_mm=disk_radius,
        bracket_thickness_mm=max(1.0, 0.45 * t),
        bracket_ring_angle_deg=140.0,
        platform_chamfer_mm=max(1.2, 0.075 * min(upper_length, upper_width)),
        # The carrier disk is a shallow insert in the rendered tabletop.
        disk_edge_recess_mm=0.35,
        # Small renderer-only bias prevents coincident sample/disk faces.
        disk_depth_bias_mm=0.02,
    )


def _rectangle_swept_lower_z(
    g, *, x_min: float, x_max: float, half_width: float, depth_below_seat: float,
) -> float | None:
    """Lowest z reached by a rectangular surface during a full psi sweep.

    A point's coordinate along the horizontal psi axis is invariant.  Its
    perpendicular (v,z) coordinates describe a circle about the psi axis.
    The fixed vertical omega cylinder admits only the part of that circle
    whose horizontal distance to its axis is <= omega_stage_radius_mm.
    """
    beta = math.radians(float(g.psi_bearing_deg))
    c, s = math.cos(beta), math.sin(beta)
    # Resolve the physical omega-axis eccentricity in the psi-frame basis.
    e_u = float(g.omega_eccentricity_x_mm) * c + float(g.omega_eccentricity_y_mm) * s
    e_v = (
        -float(g.omega_eccentricity_x_mm) * s
        + float(g.omega_eccentricity_y_mm) * c
        - float(g.carrier_transverse_offset_mm)
    )

    # u is invariant under rotation about psi. Use the point of the plate
    # nearest the omega axis; it maximizes the allowed v interval.
    u_closest = min(max(e_u, float(x_min)), float(x_max))
    du = abs(u_closest - e_u)
    radius = float(g.omega_stage_radius_mm)
    if du >= radius:
        return None
    half_v_window = math.sqrt(max(0.0, radius * radius - du * du))
    v_low, v_high = e_v - half_v_window, e_v + half_v_window
    if v_low <= 0.0 <= v_high:
        v_nearest = 0.0
    elif v_low > 0.0:
        v_nearest = v_low
    else:
        v_nearest = v_high

    orbit_radius = math.hypot(
        float(g.ring_radius_mm) + float(depth_below_seat),
        float(half_width),
    )
    if abs(v_nearest) >= orbit_radius:
        # The point's circular orbit never enters the cylinder's radial
        # footprint; this rectangle contributes no collision constraint.
        return None
    z_axis = float(g.psi_axis_height_mm)
    return z_axis - math.sqrt(max(0.0, orbit_radius * orbit_radius - v_nearest * v_nearest))


def exact_minimum_omega_stage_top_clearance_mm(g) -> float:
    """Unrounded minimum stage-top clearance for a complete 360° psi sweep.

    The envelope includes the lower red platform's outer corners and the
    existing table bridge.  The platform corners dominate for the nominal
    proportions, but the bridge term keeps the result valid if the user
    edits the table width or the derived support dimensions later.
    """
    dims = support_assembly_dimensions(g)
    seat_z = float(g.psi_axis_height_mm) - float(g.ring_radius_mm)
    bracket_half = 0.5 * dims.bracket_thickness_mm
    surfaces = (
        _rectangle_swept_lower_z(
            g,
            x_min=-0.5 * dims.base_platform_length_mm,
            x_max=+0.5 * dims.base_platform_length_mm,
            half_width=0.5 * dims.base_platform_width_mm,
            depth_below_seat=dims.stack_depth_below_seat_mm,
        ),
        # Conservative bounding prism for the two gusset plates around their
        # lower attachment.  The ring-side endpoint lies on the ring radius;
        # the intermediate triangle is a convex interpolation between it and
        # the platform attachment. Expanding by half-thickness bounds the
        # renderer's symmetric extrusion as well.
        _rectangle_swept_lower_z(
            g,
            x_min=-0.5 * dims.base_platform_length_mm - bracket_half,
            x_max=+0.5 * dims.base_platform_length_mm + bracket_half,
            half_width=0.5 * dims.base_platform_width_mm + bracket_half,
            depth_below_seat=dims.stack_depth_below_seat_mm + bracket_half,
        ),
        _rectangle_swept_lower_z(
            g,
            x_min=-0.5 * float(g.specimen_x_mm),
            x_max=float(g.ring_to_sample_mm),
            half_width=0.5 * float(g.table_width_mm),
            depth_below_seat=float(g.table_thickness_mm),
        ),
    )
    swept_minima = [z for z in surfaces if z is not None]
    if not swept_minima:
        return CLEARANCE_SAFETY_MARGIN_MM
    lowest_swept_z = min(swept_minima)
    support_bottom_z = seat_z - dims.stack_depth_below_seat_mm
    geometric_sag = max(0.0, support_bottom_z - lowest_swept_z)
    return geometric_sag + CLEARANCE_SAFETY_MARGIN_MM


def minimum_omega_stage_top_clearance_mm(g) -> float:
    """Conservative allowed minimum rounded upward to the GUI's 0.5 mm step."""
    exact = exact_minimum_omega_stage_top_clearance_mm(g)
    step = CLEARANCE_ROUNDING_STEP_MM
    return math.ceil((exact - 1.0e-12) / step) * step


def recommended_omega_stage_top_clearance_mm(g) -> float:
    """Default/migration value with a visible reserve above the hard minimum."""
    minimum = minimum_omega_stage_top_clearance_mm(g)
    step = CLEARANCE_ROUNDING_STEP_MM
    target = minimum + RECOMMENDED_CLEARANCE_RESERVE_MM
    return math.ceil((target - 1.0e-12) / step) * step


def omega_stage_top_z(g) -> float:
    """LAB Z coordinate of the fixed omega-housing top, below the support stack."""
    seat_z = float(g.psi_axis_height_mm) - float(g.ring_radius_mm)
    depth = support_assembly_dimensions(g).stack_depth_below_seat_mm
    return seat_z - depth - float(g.omega_stage_top_clearance_mm)


def omega_stage_bottom_z(g) -> float:
    """LAB Z coordinate of the fixed omega-housing bottom."""
    return omega_stage_top_z(g) - float(g.omega_stage_height_mm)
