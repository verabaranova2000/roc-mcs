"""Mechanical support reconstruction shared by geometry and VTK.

The upper sample table is modelled as 100 x 95 mm; the separate lower
support platform is 107.5 x 120 mm and 20 mm thick.  The 95 mm plan dimension,
72 mm press-column pitch, 33.5 mm ring axial thickness, 20 mm lower-plate
thickness, 107.5 mm lower-assembly dimension and Ø120 mm ring envelope are
read from the supplied assembly drawing.  The ring's inner radial width, washer dimensions and press-column diameter
are not specified by part-detail drawings in the supplied archive and remain
explicit editable reconstruction estimates. No auxiliary triangular side
plates are included in the current reconstruction.

The receiving-ring lower half is represented by a rectangular mounting body
whose upper edge has a semicircular cut-out matching the inner ring radius.
It meets the lower platform directly at its top face.  The ring and lower
platform are located from an independent mechanical datum below the psi axis;
washer thickness changes only the sample-seat height, not the metal structure.
All coordinates are in mm.
"""
from __future__ import annotations

from dataclasses import dataclass
import math


CLEARANCE_SAFETY_MARGIN_MM = 1.0
CLEARANCE_ROUNDING_STEP_MM = 0.5
RECOMMENDED_CLEARANCE_RESERVE_MM = 2.5


def support_platform_top_z_lab_mm(g) -> float:
    """LAB Z of the upper face of the fixed lower support platform.

    The datum is independent of washer dimensions: the support structure is
    attached to the receiving-ring assembly, while the washer stack sits on
    the tabletop and changes only the sample-seat height.
    """
    return float(g.psi_axis_height_mm) - float(g.support_platform_top_below_psi_axis_mm)


def sample_seat_z_lab_mm(g) -> float:
    """LAB Z of the upper face of the upper washer / specimen seating plane."""
    return (
        support_platform_top_z_lab_mm(g)
        + float(g.table_thickness_mm)
        + float(g.washer_lower_thickness_mm)
        + float(g.washer_upper_thickness_mm)
    )


def sample_seat_drop_below_psi_axis_mm(g) -> float:
    """Positive vertical distance from the horizontal psi axis to the seat."""
    return float(g.psi_axis_height_mm) - sample_seat_z_lab_mm(g)


@dataclass(frozen=True)
class SupportAssemblyDimensions:
    """Physical support dimensions consumed by the renderer and clearance model."""

    base_platform_length_mm: float
    base_platform_width_mm: float
    upper_platform_length_mm: float
    upper_platform_width_mm: float
    plate_thickness_mm: float
    stack_depth_below_seat_mm: float
    sample_carrier_radius_mm: float
    support_platform_top_below_psi_axis_mm: float
    platform_chamfer_mm: float
    disk_edge_recess_mm: float
    disk_depth_bias_mm: float
    # Deprecated rectangular-web values retained for API compatibility.
    ring_web_length_mm: float
    ring_web_width_mm: float
    ring_web_thickness_mm: float
    # Lower ring mounting body, which meets the lower platform directly.
    ring_mount_width_mm: float
    ring_mount_bottom_z_mm: float
    ring_mount_axial_thickness_mm: float
    press_column_pitch_mm: float
    press_column_height_mm: float
    press_column_diameter_mm: float
    washer_lower_outer_diameter_mm: float
    washer_upper_outer_diameter_mm: float
    washer_bore_diameter_mm: float
    washer_lower_thickness_mm: float
    washer_upper_thickness_mm: float


def support_assembly_dimensions(g) -> SupportAssemblyDimensions:
    """Return the one authoritative physical support reconstruction.

    The green upper table is 100 x 95 mm.  The red lower support platform is
    modelled separately: 107.5 mm in the table-arm direction and 120 mm
    transversely, matching the receiving-ring mounting envelope. Its top face
    is a fixed offset below the psi axis and also meets the lower ring body.
    The washer stack is above the tabletop, so changing washer thickness does
    not move the table, lower platform, ring, or omega-stage clearance datum.
    """
    table_l = float(g.table_length_mm)
    table_w = float(g.table_width_mm)
    plate_l = float(g.support_plate_length_mm)
    plate_w = float(g.support_plate_width_mm)
    plate_t = float(g.support_plate_thickness_mm)
    table_t = float(g.table_thickness_mm)
    washer_lower_t = float(g.washer_lower_thickness_mm)
    washer_upper_t = float(g.washer_upper_thickness_mm)
    mount_bottom_z = -(washer_lower_t + washer_upper_t + table_t)
    return SupportAssemblyDimensions(
        base_platform_length_mm=plate_l,
        base_platform_width_mm=plate_w,
        upper_platform_length_mm=table_l,
        upper_platform_width_mm=table_w,
        plate_thickness_mm=plate_t,
        stack_depth_below_seat_mm=(
            washer_lower_t + washer_upper_t + table_t + plate_t
        ),
        sample_carrier_radius_mm=0.5 * float(g.washer_lower_outer_diameter_mm),
        # The independent platform datum is a reconstruction estimate; it is
        # not separately dimensioned on the supplied assembly drawing.
        support_platform_top_below_psi_axis_mm=float(
            g.support_platform_top_below_psi_axis_mm
        ),
        platform_chamfer_mm=max(2.0, 0.05 * min(table_l, table_w)),
        disk_edge_recess_mm=washer_lower_t,
        disk_depth_bias_mm=0.02,
        # The old rectangular web is no longer generated. Preserve its legacy
        # values so older code that reads the dataclass does not break.
        ring_web_length_mm=0.0,
        ring_web_width_mm=float(g.ring_web_width_mm),
        ring_web_thickness_mm=plate_t,
        ring_mount_width_mm=2.0 * float(g.ring_radius_mm),
        ring_mount_bottom_z_mm=mount_bottom_z,
        ring_mount_axial_thickness_mm=float(g.ring_axial_thickness_mm),
        press_column_pitch_mm=float(g.press_column_pitch_mm),
        press_column_height_mm=float(g.press_column_height_mm),
        press_column_diameter_mm=float(g.press_column_diameter_mm),
        washer_lower_outer_diameter_mm=float(g.washer_lower_outer_diameter_mm),
        washer_upper_outer_diameter_mm=float(g.washer_upper_outer_diameter_mm),
        washer_bore_diameter_mm=float(g.washer_bore_diameter_mm),
        washer_lower_thickness_mm=washer_lower_t,
        washer_upper_thickness_mm=washer_upper_t,
    )


def _rectangle_swept_lower_z(
    g, *, x_min: float, x_max: float, half_width: float, depth_below_seat: float,
) -> float | None:
    """Lowest z reached by a rectangular surface during a full psi sweep.

    The local u coordinate along the horizontal psi axis is invariant. The
    perpendicular (v,z) coordinates describe a circle around psi. Only the
    portion of the orbit that lies inside the fixed omega cylinder contributes
    to the support/collision envelope.
    """
    beta = math.radians(float(g.psi_bearing_deg))
    c, s = math.cos(beta), math.sin(beta)
    e_u = float(g.omega_eccentricity_x_mm) * c + float(g.omega_eccentricity_y_mm) * s
    e_v = (
        -float(g.omega_eccentricity_x_mm) * s
        + float(g.omega_eccentricity_y_mm) * c
        - float(g.carrier_transverse_offset_mm)
    )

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

    # The sample-seat-to-axis drop is not necessarily the physical ring
    # radius once washer thicknesses differ from the nominal reconstruction.
    # The swept surface lies this drop plus its own depth below the seat.
    orbit_radius = math.hypot(
        sample_seat_drop_below_psi_axis_mm(g) + float(depth_below_seat),
        float(half_width),
    )
    if abs(v_nearest) >= orbit_radius:
        return None
    return float(g.psi_axis_height_mm) - math.sqrt(
        max(0.0, orbit_radius * orbit_radius - v_nearest * v_nearest)
    )


def exact_minimum_omega_stage_top_clearance_mm(g) -> float:
    """Unrounded minimum clearance for a complete 360° psi sweep.

    The checked envelope includes the lower support platform, upper table
    and the rectangular lower ring-mounting body. No triangular side plates
    are generated in this reconstruction. Press columns extend
    above the table and do not contribute to the lower omega-stage envelope.
    """
    dims = support_assembly_dimensions(g)
    seat_z = sample_seat_z_lab_mm(g)
    half_table = 0.5 * dims.upper_platform_length_mm
    half_plate = 0.5 * dims.base_platform_length_mm
    half_width = 0.5 * max(dims.base_platform_width_mm, dims.upper_platform_width_mm)
    surfaces = [
        _rectangle_swept_lower_z(
            g,
            x_min=-half_plate,
            x_max=+half_plate,
            half_width=half_width,
            depth_below_seat=dims.stack_depth_below_seat_mm,
        ),
        _rectangle_swept_lower_z(
            g,
            x_min=-half_table,
            x_max=+half_table,
            half_width=0.5 * dims.upper_platform_width_mm,
            depth_below_seat=(
                float(g.washer_lower_thickness_mm) + float(g.washer_upper_thickness_mm)
                + float(g.table_thickness_mm)
            ),
        ),
    ]
    ring_half_t = 0.5 * dims.ring_mount_axial_thickness_mm
    surfaces.append(_rectangle_swept_lower_z(
        g,
        x_min=float(g.ring_to_sample_mm) - ring_half_t,
        x_max=float(g.ring_to_sample_mm) + ring_half_t,
        half_width=0.5 * dims.ring_mount_width_mm,
        depth_below_seat=max(0.0, -dims.ring_mount_bottom_z_mm),
    ))
    swept_minima = [z for z in surfaces if z is not None]
    if not swept_minima:
        return CLEARANCE_SAFETY_MARGIN_MM
    lowest_swept_z = min(swept_minima)
    support_bottom_z = seat_z - dims.stack_depth_below_seat_mm
    geometric_sag = max(0.0, support_bottom_z - lowest_swept_z)
    return geometric_sag + CLEARANCE_SAFETY_MARGIN_MM


def minimum_omega_stage_top_clearance_mm(g) -> float:
    """Conservative allowed minimum rounded upward to 0.5 mm."""
    exact = exact_minimum_omega_stage_top_clearance_mm(g)
    return math.ceil((exact - 1.0e-12) / CLEARANCE_ROUNDING_STEP_MM) * CLEARANCE_ROUNDING_STEP_MM


def recommended_omega_stage_top_clearance_mm(g) -> float:
    """Default/migration clearance with the documented 2.5 mm reserve."""
    minimum = minimum_omega_stage_top_clearance_mm(g)
    target = minimum + RECOMMENDED_CLEARANCE_RESERVE_MM
    return math.ceil((target - 1.0e-12) / CLEARANCE_ROUNDING_STEP_MM) * CLEARANCE_ROUNDING_STEP_MM


def omega_stage_top_z(g) -> float:
    """LAB Z of the fixed omega-housing top, below the complete support stack."""
    seat_z = sample_seat_z_lab_mm(g)
    depth = support_assembly_dimensions(g).stack_depth_below_seat_mm
    return seat_z - depth - float(g.omega_stage_top_clearance_mm)


def omega_stage_bottom_z(g) -> float:
    """LAB Z of the fixed omega-housing bottom."""
    return omega_stage_top_z(g) - float(g.omega_stage_height_mm)
