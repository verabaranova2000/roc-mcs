"""Parametric support-stack geometry and omega-stage clearance envelope.

Plan datum: centre of the hole in the receiving-ring front face. In the top
view, u=0 is the line where plate_lower meets the ring front face; +u points
away from the ring towards the sample, and +v is transverse to the plates.
The omega axis, plate_upper centre, and both washer centres coincide at
u=ring_face_to_omega_axis_mm, v=0.

Vertical datum: the lower face of plate_lower is measured above the top face of
the omega graduated cylinder (LAB Z=0). The complete stack is built upward
from that physical reference. All lengths are in millimetres.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

CLEARANCE_SAFETY_MARGIN_MM = 1.0
CLEARANCE_ROUNDING_STEP_MM = 0.5
RECOMMENDED_CLEARANCE_RESERVE_MM = 2.5



def support_plan_derived_values(
    plate_lower_attachment_edge_mm: float,
    plate_lower_side_length_mm: float,
    plate_upper_width_mm: float,
    plate_upper_straight_side_mm: float,
) -> dict[str, float]:
    """Derive all plan dimensions from the four measured edge lengths.

    The lower plate's two side segments define a 45-degree cut; the same
    chamfer leg is used on the upper square. The upper plate is centred so its
    far edge lies on the lower plate's far-edge line. The input values are the
    dimensions written on the supplied plan drawing, not bounding-box guesses.
    """
    lower_joint = float(plate_lower_attachment_edge_mm)
    lower_side = float(plate_lower_side_length_mm)
    upper_width = float(plate_upper_width_mm)
    upper_straight = float(plate_upper_straight_side_mm)
    lower_cut = lower_joint - lower_side
    upper_cut = 0.5 * (upper_width - upper_straight)
    if not all(math.isfinite(x) for x in (lower_joint, lower_side, upper_width, upper_straight)):
        raise ValueError("Плановые размеры пластин должны быть конечными числами")
    # Do not reject temporarily inconsistent spin-box values here: the live
    # preview must be able to display an in-progress edit. The model's
    # validate() method checks positivity and equality of the 45-degree cuts
    # before any candidate geometry is committed to the scene.
    return {
        "plate_lower_corner_cut_mm": lower_cut,
        "plate_upper_corner_cut_mm": upper_cut,
        "plate_lower_far_edge_mm": lower_joint - 2.0 * lower_cut,
        "ring_face_to_omega_axis_mm": lower_joint - 0.5 * upper_width,
    }

def plate_lower_outline_plan_mm(g) -> tuple[tuple[float, float], ...]:
    """Six-sided plate_lower outline in the ring-face plan datum (u,v)."""
    edge = float(g.plate_lower_attachment_edge_mm)
    side = float(g.plate_lower_side_length_mm)
    cut = edge - side
    far_edge = edge - 2.0 * cut
    half_front = 0.5 * edge
    half_back = 0.5 * far_edge
    return (
        (0.0, -half_front),
        (side, -half_front),
        (edge, -half_back),
        (edge, +half_back),
        (side, +half_front),
        (0.0, +half_front),
    )


def plate_upper_outline_plan_mm(g) -> tuple[tuple[float, float], ...]:
    """Eight-sided plate_upper outline; its far edge aligns with plate_lower."""
    width = float(g.plate_upper_width_mm)
    cut = 0.5 * (width - float(g.plate_upper_straight_side_mm))
    half = 0.5 * width
    centre_u = float(g.ring_face_to_omega_axis_mm)
    u0, u1 = centre_u - half, centre_u + half
    return (
        (u0, -half + cut),
        (u0 + cut, -half),
        (u1 - cut, -half),
        (u1, -half + cut),
        (u1, +half - cut),
        (u1 - cut, +half),
        (u0 + cut, +half),
        (u0, +half - cut),
    )


def _plan_to_sample_frame(g, outline: tuple[tuple[float, float], ...]) -> tuple[tuple[float, float], ...]:
    """Convert ring-face datum coordinates to carrier coordinates at sample."""
    axis = float(g.ring_face_to_omega_axis_mm)
    return tuple((axis - float(u), float(v)) for u, v in outline)


def plate_lower_outline_sample_mm(g) -> tuple[tuple[float, float], ...]:
    """plate_lower vertices in the existing carrier frame (sample origin)."""
    return _plan_to_sample_frame(g, plate_lower_outline_plan_mm(g))


def plate_upper_outline_sample_mm(g) -> tuple[tuple[float, float], ...]:
    """plate_upper vertices in the existing carrier frame (sample origin)."""
    return _plan_to_sample_frame(g, plate_upper_outline_plan_mm(g))


def plate_lower_bottom_z_lab_mm(g) -> float:
    """LAB Z of plate_lower's lower face, derived below the ring joint line."""
    return float(g.plate_lower_bottom_above_omega_top_mm)


def plate_lower_top_z_lab_mm(g) -> float:
    return plate_lower_bottom_z_lab_mm(g) + float(g.plate_lower_thickness_mm)


def plate_upper_bottom_z_lab_mm(g) -> float:
    return plate_lower_top_z_lab_mm(g)


def plate_upper_top_z_lab_mm(g) -> float:
    return plate_upper_bottom_z_lab_mm(g) + float(g.plate_upper_thickness_mm)


def sample_seat_z_lab_mm(g) -> float:
    """LAB Z of the upper face of washer_upper / sample seating plane."""
    return (
        plate_upper_top_z_lab_mm(g)
        + float(g.washer_lower_thickness_mm)
        + float(g.washer_upper_thickness_mm)
    )


def support_platform_top_z_lab_mm(g) -> float:
    """LAB Z of the upper face of plate_lower (the ring-mounting plate)."""
    return plate_lower_top_z_lab_mm(g)


def sample_seat_drop_below_psi_axis_mm(g) -> float:
    """Positive vertical distance from the ψ-axis centre to the sample seat."""
    return float(g.psi_axis_height_mm) - sample_seat_z_lab_mm(g)


@dataclass(frozen=True)
class SupportAssemblyDimensions:
    """Canonical part dimensions plus compatibility aliases for renderers."""
    base_platform_length_mm: float
    base_platform_width_mm: float
    upper_platform_length_mm: float
    upper_platform_width_mm: float
    plate_thickness_mm: float
    upper_plate_thickness_mm: float
    stack_depth_below_seat_mm: float
    sample_carrier_radius_mm: float
    support_platform_top_below_psi_axis_mm: float
    platform_chamfer_mm: float
    disk_edge_recess_mm: float
    disk_depth_bias_mm: float
    ring_web_length_mm: float
    ring_web_width_mm: float
    ring_web_thickness_mm: float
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
    plate_lower_u_min_mm: float
    plate_lower_u_max_mm: float
    plate_lower_half_width_mm: float
    plate_upper_u_min_mm: float
    plate_upper_u_max_mm: float
    plate_upper_half_width_mm: float


def support_assembly_dimensions(g) -> SupportAssemblyDimensions:
    """Return the one authoritative mechanical stack and its derived extents."""
    lower = plate_lower_outline_sample_mm(g)
    upper = plate_upper_outline_sample_mm(g)
    washer_lower_t = float(g.washer_lower_thickness_mm)
    washer_upper_t = float(g.washer_upper_thickness_mm)
    washer_stack = washer_lower_t + washer_upper_t
    upper_t = float(g.plate_upper_thickness_mm)
    lower_t = float(g.plate_lower_thickness_mm)
    lower_u = [p[0] for p in lower]
    lower_v = [p[1] for p in lower]
    upper_u = [p[0] for p in upper]
    upper_v = [p[1] for p in upper]
    ring_mount_bottom = -(washer_stack + upper_t)
    return SupportAssemblyDimensions(
        base_platform_length_mm=float(g.plate_lower_attachment_edge_mm),
        base_platform_width_mm=float(g.plate_lower_attachment_edge_mm),
        upper_platform_length_mm=float(g.plate_upper_width_mm),
        upper_platform_width_mm=float(g.plate_upper_width_mm),
        plate_thickness_mm=lower_t,
        upper_plate_thickness_mm=upper_t,
        stack_depth_below_seat_mm=lower_t + upper_t + washer_stack,
        sample_carrier_radius_mm=float(g.washer_lower_outer_radius_mm),
        support_platform_top_below_psi_axis_mm=float(g.support_platform_top_below_psi_axis_mm),
        platform_chamfer_mm=float(g.plate_lower_corner_cut_mm),
        disk_edge_recess_mm=washer_lower_t,
        disk_depth_bias_mm=0.0,
        ring_web_length_mm=0.0,
        ring_web_width_mm=float(g.ring_web_width_mm),
        ring_web_thickness_mm=lower_t,
        ring_mount_width_mm=2.0 * float(g.ring_radius_mm),
        ring_mount_bottom_z_mm=ring_mount_bottom,
        ring_mount_axial_thickness_mm=float(g.ring_axial_thickness_mm),
        press_column_pitch_mm=float(g.press_column_pitch_mm),
        press_column_height_mm=float(g.press_column_height_mm),
        press_column_diameter_mm=float(g.press_column_diameter_mm),
        washer_lower_outer_diameter_mm=float(g.washer_lower_outer_diameter_mm),
        washer_upper_outer_diameter_mm=float(g.washer_upper_outer_diameter_mm),
        washer_bore_diameter_mm=float(g.washer_bore_diameter_mm),
        washer_lower_thickness_mm=washer_lower_t,
        washer_upper_thickness_mm=washer_upper_t,
        plate_lower_u_min_mm=min(lower_u),
        plate_lower_u_max_mm=max(lower_u),
        plate_lower_half_width_mm=max(abs(v) for v in lower_v),
        plate_upper_u_min_mm=min(upper_u),
        plate_upper_u_max_mm=max(upper_u),
        plate_upper_half_width_mm=max(abs(v) for v in upper_v),
    )


def _rectangle_swept_lower_z(
    g, *, x_min: float, x_max: float, half_width: float, depth_below_seat: float,
) -> float | None:
    """Lowest point of a conservative rectangular envelope during full ψ sweep."""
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
    """Unrounded minimum clearance for a complete 360° ψ sweep.

    Bounds are conservative envelopes of the true six-/eight-sided plates and
    the lower ring foot. The physical bottom of the assembly is the lower face
    of plate_lower; the 1 mm safety allowance is applied after sweep analysis.
    """
    dims = support_assembly_dimensions(g)
    seat_z = sample_seat_z_lab_mm(g)
    surfaces = [
        _rectangle_swept_lower_z(
            g, x_min=dims.plate_lower_u_min_mm, x_max=dims.plate_lower_u_max_mm,
            half_width=dims.plate_lower_half_width_mm,
            depth_below_seat=dims.stack_depth_below_seat_mm,
        ),
        _rectangle_swept_lower_z(
            g, x_min=dims.plate_upper_u_min_mm, x_max=dims.plate_upper_u_max_mm,
            half_width=dims.plate_upper_half_width_mm,
            depth_below_seat=(dims.upper_plate_thickness_mm
                              + dims.washer_lower_thickness_mm
                              + dims.washer_upper_thickness_mm),
        ),
    ]
    half_t = 0.5 * dims.ring_mount_axial_thickness_mm
    surfaces.append(_rectangle_swept_lower_z(
        g,
        x_min=float(g.ring_to_sample_mm) - half_t,
        x_max=float(g.ring_to_sample_mm) + half_t,
        half_width=0.5 * dims.ring_mount_width_mm,
        depth_below_seat=max(0.0, -dims.ring_mount_bottom_z_mm),
    ))
    swept = [z for z in surfaces if z is not None]
    if not swept:
        return CLEARANCE_SAFETY_MARGIN_MM
    lowest_swept_z = min(swept)
    physical_bottom_z = seat_z - dims.stack_depth_below_seat_mm
    geometric_sag = max(0.0, physical_bottom_z - lowest_swept_z)
    return geometric_sag + CLEARANCE_SAFETY_MARGIN_MM


def minimum_omega_stage_top_clearance_mm(g) -> float:
    exact = exact_minimum_omega_stage_top_clearance_mm(g)
    return math.ceil((exact - 1.0e-12) / CLEARANCE_ROUNDING_STEP_MM) * CLEARANCE_ROUNDING_STEP_MM


def recommended_omega_stage_top_clearance_mm(g) -> float:
    minimum = minimum_omega_stage_top_clearance_mm(g)
    target = minimum + RECOMMENDED_CLEARANCE_RESERVE_MM
    return math.ceil((target - 1.0e-12) / CLEARANCE_ROUNDING_STEP_MM) * CLEARANCE_ROUNDING_STEP_MM


def omega_stage_top_z(g) -> float:
    """LAB Z of the upper face of the graduated omega cylinder: exactly 0."""
    return 0.0


def omega_stage_bottom_z(g) -> float:
    return omega_stage_top_z(g) - float(g.omega_stage_height_mm)
