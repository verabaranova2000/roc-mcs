"""Rigid-body geometry for the ROC-MCS sample/receiving-ring assembly.

LAB frame XYZ:
  X is parallel to the incident beam and lies in the top plane of the omega
  scale cylinder; Y is transverse; Z is the vertical omega axis.  LAB Z=0 is
  the upper face of the scale cylinder.

Ring-local frame RING (X'Y'Z'):
  Its origin O_R is the centre of the circular opening in the ring front face;
  O_R lies on the physical ψ axis. X' is parallel to the horizontal ψ axis and
  normal to the ring front face, Y' is parallel to the plate/ring joint line,
  and Z'=X'×Y' points vertically upward in the zero-motor pose. All three
  coordinate axes pass through O_R. The physical joint line is not the Y' axis:
  it is the line parallel to Y' at Z'=-h_hole, where h_hole is measured from
  the joint line to the opening centre. The frame is rigidly attached to the
  carrier and follows the established ψ → transverse-slide → ω motor chain.

The separate plan datum (u,v) uses u=0 at the attachment edge of plate_lower,
+u towards the sample, and +v transverse to the plates.  At the zero-motor
pose the plate_upper/washer centre lies on the vertical ω axis at u=61 mm.
These are distinct local conventions and are not interchangeable.

All lengths are in millimetres and all angles are in degrees.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections import OrderedDict
from threading import RLock
import math
from typing import Iterable

import numpy as np

from .kinematics import rotation_matrix

LAB_COORDINATE_SYSTEM_ID = "omega_scale_cylinder_top_surface_v1"
RING_COORDINATE_SYSTEM_ID = "ring_front_hole_center_origin_xpsi_yjoint_zvertical_v2"
LEGACY_RING_COORDINATE_SYSTEM_ID = "ring_front_joint_origin_xpsi_yjoint_zvertical_v1"

_EPS = 1.0e-12
_Z = np.array((0.0, 0.0, 1.0), dtype=float)

# Value-keyed bounded caches live outside InstrumentGeometry instances. This
# keeps runtime memoization out of dataclass.__dict__/asdict(), preserving the
# long-standing public pattern InstrumentGeometry(**geometry.__dict__).
_GEOMETRY_CACHE_LOCK = RLock()
_SUCCESSFUL_VALIDATION_CACHE: OrderedDict[tuple, None] = OrderedDict()
_SUCCESSFUL_VALIDATION_CACHE_MAXSIZE = 256
_NOMINAL_POINTS_CACHE: OrderedDict[tuple, dict[str, np.ndarray]] = OrderedDict()
_NOMINAL_POINTS_CACHE_MAXSIZE = 128


def _points_inside_convex_polygon(points: np.ndarray, polygon: np.ndarray,
                                  tolerance: float = 1.0e-9) -> bool:
    """Return True when every 2-D point lies inside/on a convex polygon."""
    pts = np.asarray(points, dtype=float)
    poly = np.asarray(polygon, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or poly.ndim != 2 or poly.shape[1] != 2:
        return False
    edges = np.roll(poly, -1, axis=0) - poly
    rel = pts[:, None, :] - poly[None, :, :]
    cross = edges[None, :, 0] * rel[:, :, 1] - edges[None, :, 1] * rel[:, :, 0]
    return bool(np.all(cross >= -tolerance) or np.all(cross <= tolerance))



def ring_profile_derived_values(
    ring_radius_mm: float,
    ring_radial_width_mm: float,
    ring_lower_web_height_mm: float,
    psi_axis_height_mm: float,
    plate_lower_thickness_mm: float,
) -> dict[str, float]:
    """Derive the measured ring profile and vertical support datums.

    This pure function is shared by the authoritative geometry model and the
    live Settings preview, so displayed read-only fields cannot drift from the
    committed mechanical equations. It deliberately does not validate
    transient editor values; :meth:`InstrumentGeometry.validate` is the
    commit-time domain boundary.
    """
    outer = float(ring_radius_mm)
    rim = float(ring_radial_width_mm)
    lower_web = float(ring_lower_web_height_mm)
    h_psi = float(psi_axis_height_mm)
    lower_plate = float(plate_lower_thickness_mm)
    hole_radius = outer - rim
    hole_centre = lower_web + hole_radius
    joint_z = h_psi - hole_centre
    lower_plate_bottom = joint_z - lower_plate
    return {
        "ring_hole_diameter_mm": 2.0 * hole_radius,
        "ring_hole_center_above_joint_mm": hole_centre,
        "ring_joint_line_height_lab_mm": joint_z,
        "ring_outer_top_above_joint_mm": hole_centre + outer,
        "plate_lower_bottom_above_omega_top_mm": lower_plate_bottom,
        "support_platform_top_below_psi_axis_mm": hole_centre,
        "omega_stage_top_clearance_mm": lower_plate_bottom,
    }


@dataclass
class InstrumentGeometry:
    # Legacy D1 name retained for renderer/API compatibility. This derived
    # value is the coordinate of the ring axial mid-plane along +X' relative
    # to the omega-axis projection in the nominal plan. It equals the distance
    # from the ring front-face datum to the omega axis plus half the ring's
    # axial thickness. It is NOT h_psi and is NOT the perpendicular distance
    # from the specimen to the psi-axis line.
    ring_to_sample_mm: float = 77.75
    # Primary LAB datum: shortest perpendicular separation from the LAB X
    # axis (the incident-beam line on the omega-cylinder top plane, Z=0) to
    # the horizontal ψ axis. At beta_psi=0 the axes are parallel and h_psi is
    # their direct translation; beta_psi controls the azimuth independently.
    # This is measured, not derived from the sample-seat stack.
    psi_axis_height_mm: float = 161.0
    ring_radius_mm: float = 53.0
    psi_bearing_deg: float = 0.0

    # Position of the vertical omega axis relative to the nominal sample-seat
    # point.  This is a true axis-line offset, not a cosmetic display shift.
    omega_eccentricity_x_mm: float = 0.0
    omega_eccentricity_y_mm: float = 0.0

    # Measured outer cylinder diameter is 260 mm; radius is shared by the
    # omega housing and detector-scale reference envelope.
    omega_stage_radius_mm: float = 130.0
    omega_stage_height_mm: float = 42.0
    omega_stage_top_clearance_mm: float = 88.0

    # Motor pose.
    omega_deg: float = 0.0
    psi_deg: float = 0.0

    # Front-face ring profile. ring_radius_mm is the outer radius;
    # ring_radial_width_mm is the radial rim thickness, so the hole radius is
    # R_outer - rim_thickness. The lower web is measured from the plate/ring
    # joint line to the lower tangent of the circular hole.
    ring_radial_width_mm: float = 22.0
    ring_axial_thickness_mm: float = 33.5
    ring_lower_web_height_mm: float = 32.0
    # Derived ring dimensions, synchronized from the three primary inputs.
    ring_hole_diameter_mm: float = 62.0
    ring_hole_center_above_joint_mm: float = 63.0
    ring_joint_line_height_lab_mm: float = 98.0
    ring_outer_top_above_joint_mm: float = 116.0
    ring_coordinate_system: str = RING_COORDINATE_SYSTEM_ID

    # Physical table footprint. +u follows the sample-to-ring direction and
    # +v is transverse to it. The upper washer face is the sample-seat plane; washers sit on the tabletop.
    table_width_mm: float = 90.0
    table_thickness_mm: float = 20.0

    # Intrinsic specimen dimensions. In its local frame x/y span the base and
    # z is the height; the local frame is yawed in the tabletop plane by chi.
    # The defaults deliberately make a visible upright block, not a thin tile.
    specimen_x_mm: float = 8.0
    specimen_y_mm: float = 8.0
    specimen_z_mm: float = 20.0

    # Deprecated legacy field. A non-None value is converted once in
    # __post_init__ from the old D2-D3 seating datum into the new LAB datum.
    # It is kept in its historical positional slot for Python API compatibility.
    incident_beam_height_offset_mm: float | None = None

    # Optional single-crystal Si Bragg monochromator. It is a display/model
    # layer only: when disabled, the historical fixed +X beam is unchanged.
    # New options are appended after all pre-existing fields to preserve the
    # positional constructor order used by earlier releases.
    monochromator_enabled: bool = False
    monochromator_hkl: str = "400"
    monochromator_asymmetry_deg: float = 0.0
    monochromator_source_distance_mm: float = 250.0
    monochromator_to_sample_mm: float = 250.0
    monochromator_crystal_length_mm: float = 36.0
    monochromator_crystal_thickness_mm: float = 3.0
    monochromator_crystal_width_mm: float = 20.0
    # Right-handed roll of the complete Si/source construction about the
    # outgoing Kα1 line (+LAB X). +90° moves the Kα2 split from −Z towards +Y.
    monochromator_roll_deg: float = 0.0
    # Oxford Xcalibur is the canonical Mo wavelength table. The legacy
    # project_calibrated token is migrated to it; xraylib remains an explicit
    # alternative using its NIST-derived transition-energy table.
    monochromator_line_source: str = "oxford_xcalibur"
    # NIST metric preserves the project's previous Si(400) calibration; the
    # xraylib database option uses the lattice metric bundled with xraylib.
    monochromator_cell_source: str = "nist_codata_2018"

    # Optional independent AdvaPIX TPX3 detector assembly. Its azimuth is an
    # independent coordinate about the fixed LAB omega axis; it is not linked
    # to the receiving ring, sample omega motor or psi motor. The scale radius
    # is derived from omega_stage_radius_mm so both cylinders remain equal.
    detector_enabled: bool = False
    detector_angle_deg: float = 0.0
    detector_distance_mm: float = 200.0
    detector_vertical_offset_mm: float = 0.0
    detector_scale_height_mm: float = 18.0
    detector_scale_gap_mm: float = 3.0
    # Deprecated fields retained for JSON compatibility with the first
    # detector preview. The current cylinder-side mount uses scale_mount_*.
    detector_hub_radius_mm: float = 12.0
    detector_hub_height_mm: float = 6.0
    # Vertical offset of the radial beam centreline from the lower scale drum's
    # mid-height; zero places the bracket attachment at the cylinder mid-plane.
    detector_arm_level_offset_mm: float = 0.0
    detector_arm_section_width_mm: float = 12.0
    detector_arm_section_height_mm: float = 10.0
    detector_arm_section_depth_mm: float = 10.0
    # AdvaPIX TPX3 legacy enclosure, 2024 manufacturer's covered mechanical drawing.
    # These fields remain serialized for backwards compatibility, but
    # __post_init__ normalizes them to the confirmed legacy TPX3 construction;
    # only the mechanical setup parameters above remain editable in the GUI.
    detector_body_height_mm: float = 125.0
    detector_body_width_mm: float = 79.0
    detector_body_depth_mm: float = 30.5
    detector_matrix_size_mm: float = 14.08
    detector_sensor_thickness_mm: float = 1.0
    detector_matrix_recess_mm: float = 1.5
    # Centre of the sensor window measured down from the upper end of the
    # legacy TPX3 enclosure. The 2024 covered drawing shows 10.96 mm to the
    # centre mark of the upper square feature; treat its identification as the
    # sensitive window as a provisional, editable interpretation.
    detector_matrix_center_from_top_mm: float = 10.96
    detector_window_frame_mm: float = 2.0
    detector_mount_plate_width_mm: float = 30.0
    detector_mount_plate_height_mm: float = 30.0
    detector_mount_plate_thickness_mm: float = 5.0
    # Side attachment of the radial detector beam to the OUTER cylindrical
    # wall of the lower detector scale.  The old hub fields above are kept
    # only so JSON files created by the first detector preview still load.
    detector_scale_mount_depth_mm: float = 8.0
    detector_scale_mount_width_mm: float = 24.0
    detector_scale_mount_height_mm: float = 14.0
    detector_scale_mount_embed_mm: float = 1.0
    # Specimen placement on the tabletop.  These are the only additional
    # specimen pose coordinates: a polar in-plane translation of its centre
    # and a yaw about the tabletop normal.  Pitch/roll are deliberately not
    # represented because the specimen base remains in full planar contact.
    specimen_position_radius_mm: float = 0.0
    specimen_position_azimuth_deg: float = 0.0
    specimen_yaw_deg: float = 0.0

    # Finite rectangular beam envelope. Width/height are full dimensions of the
    # incident cross-section immediately before the Si crystal. The profile
    # azimuth rotates that rectangle around the central ray independently of
    # the monochromator's roll (which controls the Kα dispersion direction).
    beam_envelope_enabled: bool = True
    beam_input_width_mm: float = 8.25
    beam_input_height_mm: float = 14.08
    beam_profile_azimuth_deg: float = 0.0
    beam_meridional_half_divergence_mrad: float = 0.0
    beam_sagittal_half_divergence_mrad: float = 0.0
    # Observed detector displacement is a reference measurement, never a fit
    # constraint and never used to steer the calculated optical paths.
    beam_observed_detector_dx_px: float = 17.0

    # Independent horizontal prismatic stage. Positive displacement follows
    # +v = +Z × u_psi in the installation frame. It translates the complete
    # ring/table/specimen carrier after the psi rotation and before the outer
    # omega rotation. The omega axis, detector and LAB beam remain fixed.
    # This is a linear displacement in millimetres; the handwheel angle is not
    # modelled until the real screw lead/pitch and zero convention are known.
    # Appended to preserve the positional constructor contract of older code.
    carrier_transverse_offset_mm: float = 0.0

    # Optional single-crystal reflection geometry.  These are deliberately
    # flat JSON-friendly fields: old InstrumentGeometry positional arguments
    # and saved configuration files remain compatible.  The reflection model
    # is opt-in so an existing instrument scene is visually unchanged.
    diffraction_enabled: bool = False
    diffraction_material_id: str = "alpha_quartz_metric"
    diffraction_a_A: float = 4.9137
    diffraction_b_A: float = 4.9137
    diffraction_c_A: float = 5.4047
    diffraction_alpha_deg: float = 90.0
    diffraction_beta_deg: float = 90.0
    diffraction_gamma_deg: float = 120.0
    diffraction_h: int = 1
    diffraction_k: int = 0
    diffraction_l: int = 1
    diffraction_wavelength_A: float = 0.7093187
    diffraction_azimuth_deg: float = 0.0
    diffraction_surface_h: int = 0
    diffraction_surface_k: int = 0
    diffraction_surface_l: int = 1
    diffraction_uvw_u: int = 1
    diffraction_uvw_v: int = 0
    diffraction_uvw_w: int = 0
    diffraction_in_plane_rotation_deg: float = 0.0
    diffraction_miscut_angle_deg: float = 0.0
    diffraction_miscut_azimuth_deg: float = 0.0
    # Laue transmission is the experiment mode documented for the current
    # quartz plate.  Appended for backward-compatible JSON/positional loading.
    diffraction_geometry_mode: str = "laue_transmission"

    # Finite-beam profile reference plane. "before_si" preserves the original
    # API: beam_input_width/height describe the cross-section incident on Si.
    # "sample_plane" treats those two values as the requested cross-section
    # at X=0 (after Si), and back-solves the equivalent outgoing profile at Si.
    beam_profile_reference: str = "before_si"
    # Manual angular support may be referenced to the incident side of Si
    # (legacy behaviour: meridional half-angle is multiplied by |b|) or to the
    # outgoing beam (direct measured support after Si). Tube focal-spot sizes
    # are stored separately and are diagnostic only: a Darwin/rocking-curve
    # acceptance model is required before they can define the accepted exit fan.
    beam_divergence_reference: str = "before_si"
    # Legacy serialized source-focus fields.  They are normalized to the
    # installed tube's fixed nominal anode focal-spot dimensions for old
    # JSON/API compatibility. The physical projected patch is now calculated
    # from the real anode frame, alpha and beta in diffraction_geometry.source_model.
    monochromator_focus_short_mm: float = 0.4
    monochromator_focus_long_mm: float = 12.0
    # Mounting azimuth γ of the projected short axis relative to the meridional
    # plane. 0° => short axis meridional, long focal line sagittal. Exposed in
    # fixed-geometry settings as a calibration parameter; default 0° is a
    # provisional mounting convention until verified on the actual tube.
    monochromator_focus_azimuth_deg: float = 0.0
    # Observed Kα line separation is optional validation data, never a fit input.
    beam_observed_detector_dx_enabled: bool = False
    # UI edit mode for the equivalent Si monochromator asymmetry variables.
    # α remains the canonical serialized physical parameter; b₁ is derived from
    # α and current Kα₁ Bragg angle. Default keeps legacy configs unchanged.
    monochromator_asymmetry_mode: str = "alpha"
    # Legacy 3-degree parameter used by the earlier projected-focus envelope.
    # j_lab explicitly identifies it as a project pitch, not a verified anode
    # take-off angle. Retained for old JSON/API compatibility only.
    tube_takeoff_angle_deg: float = 3.0

    # Canonical mechanical plan datum and dimensions.  The plan origin is the
    # centre of the hole in the receiving-ring front face.  Local plan u=0 is
    # the lower-plate/ring-face joint; +u points away from the ring towards the
    # sample, while v is transverse to the plates.  At the zero motor pose the
    # upper-plate and washer centres lie on the omega axis.
    support_plan_datum: str = "ring_front_face_center_u_away_v_transverse_v1"
    plate_lower_attachment_edge_mm: float = 106.0
    plate_lower_side_length_mm: float = 100.0
    plate_lower_thickness_mm: float = 10.0
    plate_upper_width_mm: float = 90.0
    plate_upper_straight_side_mm: float = 78.0
    plate_upper_thickness_mm: float = 20.0
    # Derived LAB Z of the lower face of plate_lower. The primary vertical
    # inputs are psi_axis_height_mm and ring_lower_web_height_mm; the ring-hole
    # radius then fixes the joint line, and this datum follows from the actual
    # plate_lower thickness. Kept in JSON for inspection/compatibility.
    plate_lower_bottom_above_omega_top_mm: float | None = None

    # Washer metrology from the supplied slide. The lower washer circumference
    # is the measured primary quantity; upper radius is 2.5 mm smaller.
    # Optional None defaults preserve direct-constructor compatibility with
    # older callers that still provide the legacy diameters below.
    washer_lower_circumference_mm: float | None = None
    washer_upper_radius_reduction_mm: float | None = None
    washer_lower_outer_radius_mm: float = 27.533805154897895
    washer_upper_outer_radius_mm: float = 25.033805154897895
    washer_bore_diameter_mm: float = 18.0  # legacy estimate; not dimensioned on slide
    washer_lower_thickness_mm: float = 3.0
    washer_upper_thickness_mm: float = 3.0

    # Derived plan dimensions (serialized for a transparent, auditable config;
    # sync_mechanical_datums() is the sole writer).
    plate_lower_corner_cut_mm: float = 6.0
    plate_upper_corner_cut_mm: float = 6.0
    plate_lower_far_edge_mm: float = 94.0
    ring_face_to_omega_axis_mm: float = 61.0

    # Legacy aliases retained for old project JSON and renderer callers.  They
    # are mirrors of the canonical fields above, not independent controls.
    table_length_mm: float = 90.0
    table_width_mm: float = 90.0
    table_thickness_mm: float = 20.0
    support_plate_length_mm: float = 106.0
    support_plate_width_mm: float = 106.0
    support_plate_thickness_mm: float = 20.0
    press_column_pitch_mm: float = 72.0
    press_column_height_mm: float = 491.0
    press_column_diameter_mm: float = 10.0
    show_press_columns: bool = True
    washer_lower_outer_diameter_mm: float = 55.06761030979579
    washer_upper_outer_diameter_mm: float = 50.06761030979579
    # Legacy key retained for JSON compatibility; the auxiliary web is absent.
    ring_web_width_mm: float = 33.5
    ring_gusset_thickness_mm: float = 4.0
    # Derived distance from psi axis to the top of plate_lower. It remains in
    # JSON for old code/API readers, but is no longer an operator datum.
    support_platform_top_below_psi_axis_mm: float = 63.0

    # Canonical LAB datum: Z=0 is the upper face of the graduated omega
    # cylinder. The incident beam height is measured directly above that face.
    incident_beam_height_above_omega_surface_mm: float = 145.0

    # Physical source geometry from the j_lab model. The 6-degree value is a
    # published PW2275/20 analogue, not metrology of the installed tube. The
    # line-focus beta=90 default preserves the existing ROC-MCS hardware preset;
    # the actual output window must still be confirmed on the tube.
    source_anode_takeoff_angle_deg: float = 6.0
    source_focus_beta_deg: float = 90.0

    # Canonical monochromator/collimator model.  These values are shared by
    # the main instrument workbench and the standalone optics workbench; the
    # latter must not maintain a second independent nominal configuration.
    monochromator_assembly_visible: bool = True
    monochromator_finite_beam_enabled: bool = True
    monochromator_source_long_profile_kind: str = "uniform"
    monochromator_source_short_profile_kind: str = "uniform"
    monochromator_source_long_profile_fwhm_mm: float = 0.0
    monochromator_source_short_profile_fwhm_mm: float = 0.0
    monochromator_source_long_profile_exponent: float = 4.0
    monochromator_source_short_profile_exponent: float = 4.0
    monochromator_source_angular_law: str = "isotropic_per_sr"
    monochromator_source_angular_power: float = 1.0
    monochromator_source_self_absorption_tau: float = 0.0
    monochromator_phase_space_power: int = 14
    monochromator_phase_space_replicates: int = 16
    monochromator_phase_space_seed: int = 20261223
    monochromator_darwin_span: float = 12.0
    monochromator_polarization: str = "unpolarized"
    monochromator_housing_outer_diameter_mm: float = 103.0
    monochromator_housing_height_mm: float = 71.5
    monochromator_housing_cover_width_mm: float = 62.0
    collimator_start_x_mm: float = 96.0
    collimator_length_mm: float = 255.0
    collimator_bore_diameter_mm: float = 18.0
    collimator_outer_diameter_mm: float = 24.0
    collimator_slit_position_x_mm: float = 95.0
    collimator_slit_opening_y_mm: float = 10.0
    collimator_slit_opening_z_mm: float = 27.0
    collimator_slit_center_y_mm: float = 0.0
    collimator_slit_center_z_mm: float = 0.0
    # Measured distance from the collimator outlet plane to the vertical omega
    # axis. Nominally 80 mm clearance + 130 mm omega-stage radius = 210 mm.
    collimator_exit_to_omega_axis_mm: float = 210.0
    # Derived free clearance from the outlet plane to the near rim of the omega cylinder.
    collimator_exit_to_omega_clearance_mm: float = 80.0
    monochromator_crystal_offset_x_mm: float = 0.0
    monochromator_crystal_offset_y_mm: float = 0.0
    monochromator_crystal_offset_z_mm: float = 0.0
    # Appended model-only parameter: relative emitted Kα₂/Kα₁ line weight for
    # composite detector fluence maps. Default 1.0 is a placeholder, not a
    # measured spectrum; kept last to preserve every legacy positional field.
    detector_kalpha2_relative_weight: float = 1.0

    def sync_mechanical_datums(self) -> None:
        """Rebuild dependent geometry from the measured LAB and ring datums.

        ``psi_axis_height_mm`` is the direct perpendicular separation between
        LAB X (Z=0) and the physical ψ axis. In the zero-motor pose the vector
        from LAB X to ψ is ``(0, 0, psi_axis_height_mm)``.

        RING has its origin O_R at the centre of the front-face hole, which is
        also a point on the ψ axis. The right-handed axes are X'=ψ, Y'=parallel
        to the physical joint line, and Z'=X'×Y' (vertical in the nominal pose).
        The three coordinate axes all pass through O_R. The physical joint line
        is a parallel line at Z'=-h_hole, where h_hole=lower_web+hole_radius.
        Consequently LAB Z of the joint is h_psi-h_hole. The lower face of
        plate_lower is one lower-plate thickness below that joint; the rest of
        the stack is built upward from the support datum. The outer ring radius
        does not determine the ψ-axis height.

        Plan dimensions use a separate (u,v) datum: u=0 is the joint edge,
        +u points from the ring towards the sample, and the upper plate / both
        washer centres are on the ω axis at u=61 mm in the nominal drawing.
        """
        # Infer optional canonical washer values only for direct legacy Python
        # callers. Configurations pass explicit canonical values after migration.
        if self.washer_lower_circumference_mm is None:
            self.washer_lower_circumference_mm = (
                math.pi * float(self.washer_lower_outer_diameter_mm)
            )
        if self.washer_upper_radius_reduction_mm is None:
            self.washer_upper_radius_reduction_mm = (
                0.5 * float(self.washer_lower_outer_diameter_mm)
                - 0.5 * float(self.washer_upper_outer_diameter_mm)
            )
        self.washer_lower_outer_radius_mm = (
            float(self.washer_lower_circumference_mm) / (2.0 * math.pi)
        )
        self.washer_upper_outer_radius_mm = (
            self.washer_lower_outer_radius_mm
            - float(self.washer_upper_radius_reduction_mm)
        )
        self.washer_lower_outer_diameter_mm = 2.0 * self.washer_lower_outer_radius_mm
        self.washer_upper_outer_diameter_mm = 2.0 * self.washer_upper_outer_radius_mm

        from .instrument_support_geometry import support_plan_derived_values
        self.__dict__.update(support_plan_derived_values(
            self.plate_lower_attachment_edge_mm,
            self.plate_lower_side_length_mm,
            self.plate_upper_width_mm,
            self.plate_upper_straight_side_mm,
        ))
        # The resulting centre is the omega axis and the common centre of both
        # washers at psi=omega=s⊥=0; the plate centres are deliberately not the same.

        ring_datums = ring_profile_derived_values(
            self.ring_radius_mm,
            self.ring_radial_width_mm,
            self.ring_lower_web_height_mm,
            self.psi_axis_height_mm,
            self.plate_lower_thickness_mm,
        )
        for name, value in ring_datums.items():
            setattr(self, name, value)

        # The top of plate_lower is the ring/front-face joint plane. The
        # plate_upper and washer stack continue upward from that plane.
        washer_stack = (
            float(self.washer_lower_thickness_mm)
            + float(self.washer_upper_thickness_mm)
        )
        # Sample-seat Z is exposed by sample_seat_z_lab_mm(); no duplicate
        # stored value is needed here.
        self.ring_to_sample_mm = (
            self.ring_face_to_omega_axis_mm + 0.5 * float(self.ring_axial_thickness_mm)
        )
        self.omega_stage_top_clearance_mm = float(self.plate_lower_bottom_above_omega_top_mm)

        # Keep the older geometry API as exact aliases of the new named parts.
        self.table_length_mm = float(self.plate_upper_width_mm)
        self.table_width_mm = float(self.plate_upper_width_mm)
        self.table_thickness_mm = float(self.plate_upper_thickness_mm)
        self.support_plate_length_mm = float(self.plate_lower_attachment_edge_mm)
        self.support_plate_width_mm = float(self.plate_lower_attachment_edge_mm)
        self.support_plate_thickness_mm = float(self.plate_lower_thickness_mm)

        # The mono-to-sample distance is not an independent fitted value. It
        # closes the measured mechanical chain from the crystal optical datum
        # through the collimator outlet to the omega axis.
        self.collimator_exit_to_omega_clearance_mm = (
            float(self.collimator_exit_to_omega_axis_mm) - float(self.omega_stage_radius_mm)
        )
        self.monochromator_to_sample_mm = (
            float(self.collimator_start_x_mm)
            + float(self.collimator_length_mm)
            + float(self.collimator_exit_to_omega_axis_mm)
        )

    def __post_init__(self) -> None:
        """Normalize fixed installation presets while preserving legacy config keys.

        The detector construction values are fixed to the installed TPX3
        assembly; stale values from abandoned detector selectors are migrated
        to that supported model. The two legacy focus-size fields are also
        retained only for JSON/API compatibility and normalized to the
        installed tube's physical anode spot (0.4 x 12 mm). The effective
        physical source projection is derived from ``source_anode_takeoff_angle_deg`` and
        ``source_focus_beta_deg``; the legacy pitch is not part of the source model.
        """
        # Convert legacy direct-constructor calls before normalizing the new
        # derived clearance. In the previous convention the cylinder top was
        # Z_old = H - S - t_plate - clearance, and the beam was at
        # H - R + delta. Shift the whole LAB datum by -Z_old so cylinder top
        # becomes exactly Z=0 without changing the old physical coordinates.
        if self.incident_beam_height_offset_mm is not None:
            old_h = float(self.psi_axis_height_mm)
            old_r = float(self.ring_radius_mm)
            old_top = (
                old_h
                - float(self.support_platform_top_below_psi_axis_mm)
                - float(self.support_plate_thickness_mm)
                - float(self.omega_stage_top_clearance_mm)
            )
            shift = -old_top
            old_beam = old_h - old_r + float(self.incident_beam_height_offset_mm)
            self.psi_axis_height_mm = old_h + shift
            self.incident_beam_height_above_omega_surface_mm = old_beam + shift
            self.incident_beam_height_offset_mm = None
        self.sync_mechanical_datums()

        fixed_tpx3 = {
            "detector_hub_radius_mm": 12.0,
            "detector_hub_height_mm": 6.0,
            "detector_arm_level_offset_mm": 0.0,
            "detector_arm_section_width_mm": 12.0,
            "detector_arm_section_height_mm": 10.0,
            "detector_arm_section_depth_mm": 10.0,
            "detector_body_height_mm": 125.0,
            "detector_body_width_mm": 79.0,
            "detector_body_depth_mm": 30.5,
            "detector_matrix_size_mm": 14.08,
            "detector_sensor_thickness_mm": 1.0,
            "detector_matrix_center_from_top_mm": 10.96,
            "detector_window_frame_mm": 2.0,
            "detector_mount_plate_width_mm": 30.0,
            "detector_mount_plate_height_mm": 30.0,
            "detector_mount_plate_thickness_mm": 5.0,
            "detector_scale_mount_depth_mm": 8.0,
            "detector_scale_mount_width_mm": 24.0,
            "detector_scale_mount_height_mm": 14.0,
            "detector_scale_mount_embed_mm": 1.0,
        }
        for name, value in fixed_tpx3.items():
            setattr(self, name, value)

        # Source dimensions are hardware-preset data, not free parameters.
        # Normalize legacy JSON values so old files cannot silently override
        # the OD 2275/20 Long Fine Focus anode dimensions.
        from .xray_tube_source import INSTALLED_XRAY_TUBE
        self.monochromator_focus_short_mm = INSTALLED_XRAY_TUBE.physical_focus_short_mm
        self.monochromator_focus_long_mm = INSTALLED_XRAY_TUBE.physical_focus_long_mm

        # ``project_calibrated`` was the previous serialized name for the
        # provisional project values. It now migrates to the Oxford Xcalibur
        # manual table; the old token remains accepted at the file boundary.
        if self.monochromator_line_source in {"project", "project_calibrated", "calibrated"}:
            self.monochromator_line_source = "oxford_xcalibur"

    def _validation_signature(self) -> tuple:
        """Immutable snapshot of every public model field used by validation.

        InstrumentGeometry is intentionally mutable at the UI boundary.  A
        cached successful validation is therefore reusable only while *all*
        dataclass fields are unchanged.  This exact value signature is cheap
        compared with detector/monochromator validation and automatically
        invalidates after any direct field edit; it is not a time-based cache.
        """
        # ``__dataclass_fields__`` is created once by dataclasses.  Include
        # the concrete scalar type as well as its value: Python considers
        # ``True == 1 == 1.0`` and hashes them identically, but validation must
        # still reject bools where a physical length is required.
        return tuple(
            (name, type(getattr(self, name)), getattr(self, name))
            for name in self.__dataclass_fields__
        )

    def validate(self) -> None:
        # Synchronize derived mechanical datums before making the value key.
        # The bounded module cache is shared safely by identical immutable
        # value states, while InstrumentGeometry itself remains a plain
        # dataclass whose __dict__ contains only constructor fields.
        self.sync_mechanical_datums()
        current_signature = self._validation_signature()
        with _GEOMETRY_CACHE_LOCK:
            if current_signature in _SUCCESSFUL_VALIDATION_CACHE:
                _SUCCESSFUL_VALIDATION_CACHE.move_to_end(current_signature)
                return
        for name, value in asdict(self).items():
            if value is None or isinstance(value, bool) or isinstance(value, str):
                continue
            if not math.isfinite(float(value)):
                raise ValueError(f"{name}: значение должно быть конечным")
        slide_value = self.carrier_transverse_offset_mm
        if (isinstance(slide_value, (bool, np.bool_))
                or not isinstance(slide_value, (int, float, np.integer, np.floating))):
            raise ValueError(
                "carrier_transverse_offset_mm должен быть числовым смещением в мм"
            )
        if not math.isfinite(float(slide_value)):
            raise ValueError("carrier_transverse_offset_mm должен быть конечным смещением в мм")
        if not isinstance(self.monochromator_enabled, bool):
            raise ValueError("monochromator_enabled должен быть логическим значением")
        if not isinstance(self.beam_envelope_enabled, bool):
            raise ValueError("beam_envelope_enabled должен быть логическим значением")
        if not isinstance(self.detector_enabled, bool):
            raise ValueError("detector_enabled должен быть логическим значением")
        spectral_ratio = self.detector_kalpha2_relative_weight
        if (isinstance(spectral_ratio, (bool, np.bool_))
                or not isinstance(spectral_ratio, (int, float, np.integer, np.floating))
                or not math.isfinite(float(spectral_ratio))
                or not 0.0 <= float(spectral_ratio) <= 10.0):
            raise ValueError(
                "detector_kalpha2_relative_weight должен быть числом в диапазоне 0…10"
            )
        if not isinstance(self.diffraction_enabled, bool):
            raise ValueError("diffraction_enabled должен быть логическим значением")
        if not isinstance(self.beam_observed_detector_dx_enabled, bool):
            raise ValueError("beam_observed_detector_dx_enabled должен быть логическим значением")
        if not isinstance(self.show_press_columns, bool):
            raise ValueError("show_press_columns должен быть логическим значением")
        if not isinstance(self.monochromator_assembly_visible, bool):
            raise ValueError("monochromator_assembly_visible должен быть логическим значением")
        if not isinstance(self.monochromator_finite_beam_enabled, bool):
            raise ValueError("monochromator_finite_beam_enabled должен быть логическим значением")
        if self.monochromator_source_long_profile_kind not in {"uniform", "gaussian", "super_gaussian"}:
            raise ValueError("Недопустимый профиль длинной оси анодного фокуса")
        if self.monochromator_source_short_profile_kind not in {"uniform", "gaussian", "super_gaussian"}:
            raise ValueError("Недопустимый профиль короткой оси анодного фокуса")
        if self.monochromator_source_angular_law not in {"isotropic_per_sr", "cosine_power"}:
            raise ValueError("Недопустимый закон углового излучения источника")
        for kind_key, fwhm_key in (
            ("monochromator_source_long_profile_kind", "monochromator_source_long_profile_fwhm_mm"),
            ("monochromator_source_short_profile_kind", "monochromator_source_short_profile_fwhm_mm"),
        ):
            if getattr(self, kind_key) != "uniform" and float(getattr(self, fwhm_key)) <= 0.0:
                raise ValueError(f"Для {kind_key} требуется положительный измеренный FWHM")
        for exponent_key in (
            "monochromator_source_long_profile_exponent",
            "monochromator_source_short_profile_exponent",
        ):
            if float(getattr(self, exponent_key)) <= 0.0:
                raise ValueError(f"{exponent_key} должен быть положительным")
        if float(self.monochromator_darwin_span) <= 0.0:
            raise ValueError("monochromator_darwin_span должен быть положительным")
        if self.monochromator_polarization not in {"unpolarized", "sigma", "pi"}:
            raise ValueError("monochromator_polarization должен быть unpolarized, sigma или pi")
        if self.monochromator_asymmetry_mode not in {"alpha", "b"}:
            raise ValueError("monochromator_asymmetry_mode должен быть 'alpha' или 'b'")
        if self.beam_profile_reference not in {"before_si", "sample_plane"}:
            raise ValueError("beam_profile_reference должен быть 'before_si' или 'sample_plane'")
        if self.beam_divergence_reference not in {"before_si", "after_si"}:
            raise ValueError("beam_divergence_reference должен быть 'before_si' или 'after_si'")
        if not isinstance(self.diffraction_material_id, str) or not self.diffraction_material_id.strip():
            raise ValueError("diffraction_material_id должен быть непустым идентификатором модели")
        if self.diffraction_geometry_mode not in {"laue_transmission", "bragg_reflection"}:
            raise ValueError(
                "diffraction_geometry_mode должен быть 'laue_transmission' или 'bragg_reflection'"
            )
        diffraction_indices = (
            "diffraction_h", "diffraction_k", "diffraction_l",
            "diffraction_surface_h", "diffraction_surface_k", "diffraction_surface_l",
            "diffraction_uvw_u", "diffraction_uvw_v", "diffraction_uvw_w",
        )
        for name in diffraction_indices:
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} должен быть целым индексом")
        if any(abs(int(getattr(self, name))) > 30 for name in diffraction_indices):
            raise ValueError("Индексы кристалла ограничены диапазоном −30…30")
        for name in ("diffraction_a_A", "diffraction_b_A", "diffraction_c_A"):
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name}: параметр решётки должен быть положительным")
        for name in ("diffraction_alpha_deg", "diffraction_beta_deg", "diffraction_gamma_deg"):
            if not 0.0 < float(getattr(self, name)) < 180.0:
                raise ValueError(f"{name}: угол ячейки должен лежать строго между 0° и 180°")
        if float(self.diffraction_wavelength_A) <= 0.0:
            raise ValueError("diffraction_wavelength_A должна быть положительной")
        if not 0.0 <= float(self.diffraction_miscut_angle_deg) < 90.0:
            raise ValueError("Угол miscut должен лежать в диапазоне [0°, 90°)")
        from .silicon_monochromator import parse_silicon_hkl
        parse_silicon_hkl(self.monochromator_hkl)
        if self.monochromator_line_source not in {"oxford_xcalibur", "xraylib"}:
            raise ValueError(
                "monochromator_line_source должен быть 'oxford_xcalibur' или 'xraylib'"
            )
        if self.monochromator_cell_source not in {"nist_codata_2018", "xraylib_database"}:
            raise ValueError(
                "monochromator_cell_source должен быть 'nist_codata_2018' или 'xraylib_database'"
            )
        positive = (
            "ring_to_sample_mm", "psi_axis_height_mm", "ring_radius_mm",
            "omega_stage_radius_mm", "omega_stage_height_mm",
            "ring_radial_width_mm", "ring_axial_thickness_mm",
            "ring_lower_web_height_mm", "ring_hole_diameter_mm",
            "ring_hole_center_above_joint_mm", "ring_joint_line_height_lab_mm",
            "ring_outer_top_above_joint_mm",
            "table_width_mm", "table_thickness_mm", "table_length_mm",
            "support_plate_length_mm", "support_plate_width_mm", "support_plate_thickness_mm",
            "press_column_pitch_mm", "press_column_height_mm", "press_column_diameter_mm",
            "washer_lower_outer_diameter_mm", "washer_upper_outer_diameter_mm",
            "washer_bore_diameter_mm", "washer_lower_thickness_mm", "washer_upper_thickness_mm",
            "ring_web_width_mm", "support_platform_top_below_psi_axis_mm",
            "plate_lower_attachment_edge_mm", "plate_lower_side_length_mm",
            "plate_lower_thickness_mm", "plate_upper_width_mm",
            "plate_upper_straight_side_mm", "plate_upper_thickness_mm",
            "plate_lower_bottom_above_omega_top_mm", "washer_lower_circumference_mm",
            "washer_lower_outer_radius_mm",
            "washer_upper_outer_radius_mm", "plate_lower_corner_cut_mm",
            "plate_upper_corner_cut_mm", "plate_lower_far_edge_mm",
            "ring_face_to_omega_axis_mm",
            "specimen_x_mm", "specimen_y_mm", "specimen_z_mm",
            "monochromator_source_distance_mm", "monochromator_to_sample_mm",
            "monochromator_crystal_length_mm", "monochromator_crystal_thickness_mm",
            "monochromator_crystal_width_mm", "beam_input_width_mm", "beam_input_height_mm",
            "monochromator_housing_outer_diameter_mm", "monochromator_housing_height_mm",
            "monochromator_housing_cover_width_mm", "collimator_start_x_mm",
            "collimator_length_mm", "collimator_bore_diameter_mm",
            "collimator_outer_diameter_mm", "collimator_slit_position_x_mm",
            "collimator_slit_opening_y_mm", "collimator_slit_opening_z_mm",
            "collimator_exit_to_omega_axis_mm", "collimator_exit_to_omega_clearance_mm",
        )
        for name in positive:
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name}: размер должен быть положительным")
        if self.collimator_bore_diameter_mm >= self.collimator_outer_diameter_mm:
            raise ValueError("Световой диаметр коллиматора должен быть меньше наружного диаметра")
        if not (0.0 < self.collimator_slit_position_x_mm < self.collimator_start_x_mm):
            raise ValueError("Плоскость щели должна находиться перед прямой трубой коллиматора")
        if self.collimator_slit_opening_y_mm > self.collimator_slit_opening_z_mm:
            raise ValueError("Высота капсульной щели должна быть не меньше её ширины")
        if self.collimator_exit_to_omega_axis_mm <= self.omega_stage_radius_mm:
            raise ValueError("Выход коллиматора должен находиться за ближней кромкой цилиндра омега")
        if not math.isclose(
            float(self.collimator_exit_to_omega_clearance_mm),
            float(self.collimator_exit_to_omega_axis_mm) - float(self.omega_stage_radius_mm),
            rel_tol=0.0, abs_tol=1e-10,
        ):
            raise ValueError("Зазор до ближней кромки цилиндра омега рассинхронизирован")
        if self.collimator_slit_opening_y_mm >= self.collimator_outer_diameter_mm * 2.0:
            raise ValueError("Ширина переходной щели превышает допустимую геометрию адаптера")
        for name in (
            "monochromator_source_long_profile_fwhm_mm",
            "monochromator_source_short_profile_fwhm_mm",
            "monochromator_source_long_profile_exponent",
            "monochromator_source_short_profile_exponent",
            "monochromator_source_angular_power",
            "monochromator_source_self_absorption_tau",
            "monochromator_darwin_span",
            "collimator_slit_center_y_mm", "collimator_slit_center_z_mm",
            "monochromator_crystal_offset_x_mm", "monochromator_crystal_offset_y_mm",
            "monochromator_crystal_offset_z_mm",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} должен быть конечным числом")
        if self.monochromator_source_angular_power < 0.0 or self.monochromator_source_self_absorption_tau < 0.0:
            raise ValueError("Параметры углового закона и самопоглощения не могут быть отрицательными")
        for name in ("monochromator_phase_space_power", "monochromator_phase_space_replicates", "monochromator_phase_space_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} должен быть целым числом")
        if not 8 <= int(self.monochromator_phase_space_power) <= 15:
            raise ValueError("monochromator_phase_space_power должен лежать в диапазоне 8…15")
        if not 2 <= int(self.monochromator_phase_space_replicates) <= 16:
            raise ValueError("monochromator_phase_space_replicates должен лежать в диапазоне 2…16")
        if int(self.monochromator_phase_space_seed) < 0:
            raise ValueError("monochromator_phase_space_seed не может быть отрицательным")
        if self.monochromator_darwin_span <= 1.0 or self.monochromator_darwin_span > 100.0:
            raise ValueError("monochromator_darwin_span должен лежать в диапазоне (1, 100]")
        if self.monochromator_source_long_profile_kind != "uniform" and self.monochromator_source_long_profile_fwhm_mm <= 0.0:
            raise ValueError("Для неравномерного профиля длинной оси нужен положительный FWHM")
        if self.monochromator_source_short_profile_kind != "uniform" and self.monochromator_source_short_profile_fwhm_mm <= 0.0:
            raise ValueError("Для неравномерного профиля короткой оси нужен положительный FWHM")
        if self.support_plan_datum != "ring_front_face_center_u_away_v_transverse_v1":
            raise ValueError("Неизвестная система планового отсчёта связки кольцо–пластины")
        if self.ring_coordinate_system != RING_COORDINATE_SYSTEM_ID:
            raise ValueError("Неизвестная локальная система координат приёмного кольца")
        if self.plate_lower_side_length_mm >= self.plate_lower_attachment_edge_mm:
            raise ValueError("plate_lower_side_length_mm должен быть меньше стороны стыка plate_lower")
        if self.plate_upper_straight_side_mm >= self.plate_upper_width_mm:
            raise ValueError("plate_upper_straight_side_mm должен быть меньше стороны plate_upper")
        if self.plate_lower_far_edge_mm <= 0.0 or self.washer_upper_outer_radius_mm <= 0.0:
            raise ValueError("Производные размеры пластин и шайб должны быть положительными")
        if not math.isclose(self.plate_lower_corner_cut_mm, self.plate_upper_corner_cut_mm,
                            rel_tol=0.0, abs_tol=1.0e-8):
            raise ValueError(
                "Срезы углов plate_lower и plate_upper должны иметь одинаковый катет "
                "(45° и одна конструктивная величина)."
            )
        seat_drop = (
            float(self.support_platform_top_below_psi_axis_mm)
            - float(self.table_thickness_mm)
            - float(self.washer_lower_thickness_mm)
            - float(self.washer_upper_thickness_mm)
        )
        if seat_drop <= 0.0:
            raise ValueError(
                "Верхняя плоскость образца должна оставаться ниже оси ψ: "
                "уменьшите суммарную толщину столика/шайб или увеличьте "
                "support_platform_top_below_psi_axis_mm."
            )
        for name in ("beam_meridional_half_divergence_mrad", "beam_sagittal_half_divergence_mrad"):
            value = float(getattr(self, name))
            if value < 0.0 or value > 20.0:
                raise ValueError(f"{name}: полурасходимость должна лежать в диапазоне 0–20 мрад")
        for name in ("monochromator_focus_short_mm", "monochromator_focus_long_mm"):
            value = float(getattr(self, name))
            if value <= 0.0:
                raise ValueError(f"{name}: размер физического фокуса должен быть положительным")
        legacy_pitch = float(self.tube_takeoff_angle_deg)
        if not 0.0 < legacy_pitch < 90.0:
            raise ValueError("tube_takeoff_angle_deg (legacy) должен лежать строго между 0° и 90°")
        anode_takeoff = float(self.source_anode_takeoff_angle_deg)
        if not math.isfinite(anode_takeoff) or not 0.0 < anode_takeoff < 90.0:
            raise ValueError("source_anode_takeoff_angle_deg должен лежать строго между 0° и 90°")
        focus_beta = float(self.source_focus_beta_deg)
        # beta orients the two unoriented focal-spot axes in the anode plane.
        # The physical orientation is periodic over 180°, not restricted to
        # the point/line-focus quadrant. 180° is canonicalized to 0° by the
        # installation-config adapter, so the stored range is [0, 180).
        if not math.isfinite(focus_beta) or not 0.0 <= focus_beta < 180.0:
            raise ValueError("source_focus_beta_deg должен лежать в диапазоне [0°, 180°)")
        gamma = float(self.monochromator_focus_azimuth_deg)
        if not math.isfinite(gamma) or not -180.0 <= gamma <= 180.0:
            raise ValueError("monochromator_focus_azimuth_deg должен лежать в диапазоне ±180°")
        if abs(float(self.beam_profile_azimuth_deg)) > 90.0:
            raise ValueError("beam_profile_azimuth_deg должен лежать в диапазоне ±90°")
        from .instrument_support_geometry import minimum_omega_stage_top_clearance_mm
        minimum_clearance = minimum_omega_stage_top_clearance_mm(self)
        if self.omega_stage_top_clearance_mm < minimum_clearance - 1.0e-9:
            raise ValueError(
                "Зазор над корпусом ω недостаточен для полного поворота ψ: "
                f"требуется не менее {minimum_clearance:.1f} мм по огибающей "
                "опорной платформы (с технологическим запасом 1.0 мм)."
            )
        if self.ring_radial_width_mm >= self.ring_radius_mm:
            raise ValueError("Радиальная ширина кольца должна быть меньше его радиуса")
        if self.press_column_pitch_mm + self.press_column_diameter_mm >= min(
            self.table_length_mm, self.table_width_mm, self.support_plate_length_mm,
            self.support_plate_width_mm,
        ):
            raise ValueError("Квадрат стоек пресса не помещается на опорной платформе")
        # Only the lower washer has a central bore. The upper washer is a
        # solid seating disk, so its diameter is intentionally independent of
        # the lower washer's bore diameter.
        if self.washer_bore_diameter_mm >= self.washer_lower_outer_diameter_mm:
            raise ValueError(
                "Диаметр отверстия нижней шайбы должен быть меньше её наружного диаметра"
            )
        table_min_span = min(self.table_length_mm, self.table_width_mm)
        for washer_name, washer_diameter in (
            ("нижняя", self.washer_lower_outer_diameter_mm),
            ("верхняя", self.washer_upper_outer_diameter_mm),
        ):
            if washer_diameter >= table_min_span:
                raise ValueError(
                    f"Наружный диаметр {washer_name} шайбы не помещается на поверхности столика"
                )
        if self.specimen_position_radius_mm < 0.0:
            raise ValueError("Радиус-вектор положения образца должен быть неотрицательным")
        footprint_xy = _sample_footprint_table_xy(self)
        from .instrument_support_geometry import plate_upper_outline_sample_mm
        if not _points_inside_convex_polygon(
            footprint_xy, plate_upper_outline_sample_mm(self), tolerance=1.0e-9
        ):
            raise ValueError(
                "Полное основание образца не помещается на восьмиугольной поверхности "
                "plate_upper. Уменьшите ρ, измените φ/χ или увеличьте размеры пластины."
            )
        if self.detector_enabled:
            from .detector_assembly import validate_detector_geometry
            validate_detector_geometry(self)
        if self.monochromator_enabled:
            # Validate the full ray construction before a GUI update is committed.
            from .silicon_monochromator import trace_silicon_bragg_monochromator
            beam_z = float(self.incident_beam_height_above_omega_surface_mm)
            trace_silicon_bragg_monochromator(
                beam_point=(0.0, 0.0, beam_z),
                hkl=self.monochromator_hkl,
                asymmetry_deg=self.monochromator_asymmetry_deg,
                roll_deg=self.monochromator_roll_deg,
                wavelength_source=self.monochromator_line_source,
                cell_source=self.monochromator_cell_source,
                source_to_crystal_mm=self.monochromator_source_distance_mm,
                crystal_to_sample_mm=self.monochromator_to_sample_mm,
                crystal_length_mm=self.monochromator_crystal_length_mm,
                crystal_thickness_mm=self.monochromator_crystal_thickness_mm,
                crystal_width_mm=self.monochromator_crystal_width_mm,
            )
        # Cache only successful validation. The exact signature includes all
        # dataclass fields, so any primary or derived value edit invalidates it.
        with _GEOMETRY_CACHE_LOCK:
            _SUCCESSFUL_VALIDATION_CACHE[current_signature] = None
            _SUCCESSFUL_VALIDATION_CACHE.move_to_end(current_signature)
            while len(_SUCCESSFUL_VALIDATION_CACHE) > _SUCCESSFUL_VALIDATION_CACHE_MAXSIZE:
                _SUCCESSFUL_VALIDATION_CACHE.popitem(last=False)


def geometry_from_mapping(data: dict) -> tuple[InstrumentGeometry, tuple[str, ...]]:
    """Construct geometry from JSON data and migrate an obsolete clearance.

    Older workbench configurations used the clearance only below the narrow
    tabletop and commonly stored zero. The current model includes the physical
    tabletop, lower support plate and washer stand-off; old values are migrated
    to a safe default
    here, while direct interactive edits below the new minimum are rejected.
    """
    if not isinstance(data, dict):
        raise ValueError("Файл конфигурации должен содержать JSON-объект с параметрами геометрии.")
    payload = dict(data)
    notices: list[str] = []
    if "support_plan_datum" not in payload:
        payload["support_plan_datum"] = "ring_front_face_center_u_away_v_transverse_v1"
        payload.setdefault("plate_lower_attachment_edge_mm", 106.0)
        payload.setdefault("plate_lower_side_length_mm", 100.0)
        payload.setdefault("plate_lower_thickness_mm", 20.0)
        payload.setdefault("plate_upper_width_mm", 90.0)
        payload.setdefault("plate_upper_straight_side_mm", 78.0)
        payload.setdefault("plate_upper_thickness_mm", 20.0)
        # The supplied slide says "7ю8" next to a dimension in centimetre
        # notation. It is interpreted as 7.8 cm = 78 mm, not 7.8 mm.
        payload.setdefault("plate_lower_bottom_above_omega_top_mm", 78.0)
        payload.setdefault("washer_lower_circumference_mm", 173.0)
        payload.setdefault("washer_upper_radius_reduction_mm", 2.5)
        # Preserve the un-dimensioned bore as the previous editable estimate.
        payload.setdefault("washer_bore_diameter_mm", 18.0)
        payload.setdefault("washer_lower_thickness_mm", 3.0)
        payload.setdefault("washer_upper_thickness_mm", 3.0)
        notices.append(
            "Механическая связка переведена на плановый датум центра отверстия "
            "лицевой поверхности приёмного кольца. Размер 7,8 на слайде "
            "прочитан как 7,8 см = 78 мм; проверьте единицу по месту. "
            "Диаметры шайб вычислены из окружности 173 мм и разности радиусов 2,5 мм."
        )
    if "tube_takeoff_angle_deg" not in payload:
        payload["tube_takeoff_angle_deg"] = 3.0
        notices.append(
            "Сохранён legacy-параметр прежней огибающей 3.0°. По методике j_lab он не является "
            "подтверждённым углом выхода относительно анода и не используется новой физической моделью источника."
        )
    if "source_anode_takeoff_angle_deg" not in payload:
        payload["source_anode_takeoff_angle_deg"] = 6.0
        notices.append(
            "Добавлен физический угол выхода α=6.0° из опубликованного аналога PW2275/20; "
            "это reference prior, а не измерение установленной трубки."
        )
    if "source_focus_beta_deg" not in payload:
        payload["source_focus_beta_deg"] = 90.0
        notices.append(
            "Добавлена ориентация фокуса β=90° (Line focus) из текущего профиля ROC-MCS; "
            "выбранное окно следует подтвердить по фактической трубке."
        )
    if "collimator_exit_to_omega_axis_mm" not in payload:
        payload["collimator_exit_to_omega_axis_mm"] = 80.0 + float(payload.get("omega_stage_radius_mm", 130.0))
        payload.setdefault("collimator_start_x_mm", 96.0)
        payload.setdefault("collimator_length_mm", 255.0)
        payload["monochromator_to_sample_mm"] = (
            float(payload["collimator_start_x_mm"])
            + float(payload["collimator_length_mm"])
            + float(payload["collimator_exit_to_omega_axis_mm"])
        )
        payload["collimator_exit_to_omega_clearance_mm"] = 80.0
        notices.append(
            "Геометрия монохроматора переведена на измеренную размерную цепь: "
            "выход коллиматора → ближняя кромка цилиндра омега = 80 мм; "
            "выход → ось омега = 80 мм + радиус цилиндра; "
            "Si-датум → плоскость образца вычисляется из вылета коллиматора. "
            "Длина трубы 255 мм пока остаётся масштабной реконструкцией."
        )
    # Before the explicit Laue/Bragg selector existed, the diffraction-path
    # check was hard-wired to same-side Bragg reflection.  Preserve that
    # behaviour when loading a saved diffraction configuration which has no
    # mode key; fresh InstrumentGeometry instances use the new Laue default.
    legacy_diffraction_config = (
        "diffraction_geometry_mode" not in payload
        and any(key in payload for key in (
            "diffraction_h", "diffraction_k", "diffraction_l",
            "diffraction_surface_h", "diffraction_uvw_u",
        ))
    )
    if legacy_diffraction_config:
        payload["diffraction_geometry_mode"] = "bragg_reflection"
        notices.append(
            "Для старой конфигурации дифракции сохранён прежний режим Брэгга: "
            "раньше выбор Лауэ/Брэгга отсутствовал. Для проходного эксперимента "
            "переключите «Геометрия эксперимента» на «Лауэ · прохождение»."
        )
    # Upgrade only the known schematic defaults shipped by the previous
    # instrument-kinematics configuration. Custom/non-default user dimensions
    # remain untouched. Motor angles, offsets, monochromator and detector data
    # are never changed by this migration.
    migrated_dimensions: list[str] = []
    legacy_to_physical = {
        "ring_to_sample_mm": (120.0, 67.0),
        "ring_axial_thickness_mm": (5.0, 33.5),
        "table_width_mm": (18.0, 95.0),
        "table_thickness_mm": (3.0, 10.0),
        "omega_stage_radius_mm": (96.0, 130.0),
    }
    def is_legacy_value(key: str, expected: float) -> bool:
        try:
            return key in payload and math.isclose(
                float(payload[key]), expected, rel_tol=0.0, abs_tol=1.0e-9,
            )
        except (TypeError, ValueError):
            return False

    for key, (old_value, new_value) in legacy_to_physical.items():
        if is_legacy_value(key, old_value):
            payload[key] = new_value
            migrated_dimensions.append(f"{key}: {old_value:g}→{new_value:g} мм")
    if is_legacy_value("psi_axis_height_mm", 75.0) and is_legacy_value("ring_radius_mm", 75.0):
        payload["psi_axis_height_mm"] = 60.0
        payload["ring_radius_mm"] = 60.0
        migrated_dimensions.append("кольцо: R 75→60 мм (Ø120 мм по сборочному чертежу)")
    if migrated_dimensions:
        notices.append(
            "Схематические размеры прежней модели заменены реконструкцией по чертежу: "
            + "; ".join(migrated_dimensions)
            + ". Проверьте оценочную привязку D1 по месту."
        )

    # New mechanical support dimensions are canonical and independent from
    # motor pose. The old axis-to-platform value is retained only as a derived
    # compatibility alias and is rebuilt by sync_mechanical_datums().
    payload.pop("support_platform_top_below_psi_axis_mm", None)

    # Coordinate-datum migration. All configurations without the explicit
    # marker use the former convention in which the omega cylinder top had a
    # generally non-zero Z. Translate mechanical geometry once so its cylinder
    # top is Z=0. Preserve the old drawing on open; the new 145 mm measured beam
    # value is only installed in the new marked nominal configuration.
    coordinate_system = payload.pop("lab_coordinate_system", None)
    legacy_coordinate_system = coordinate_system != LAB_COORDINATE_SYSTEM_ID
    if legacy_coordinate_system:
        old_h = float(payload.get("psi_axis_height_mm", 60.0))
        old_r = float(payload.get("ring_radius_mm", InstrumentGeometry.ring_radius_mm))
        old_support = float(payload.get("support_platform_top_below_psi_axis_mm", 80.0))
        old_plate = float(payload.get("support_plate_thickness_mm", 20.0))
        old_clearance = float(payload.get("omega_stage_top_clearance_mm", 20.5))
        old_offset = float(payload.get("incident_beam_height_offset_mm", 0.0) or 0.0)
        old_cylinder_top = old_h - old_support - old_plate - old_clearance
        datum_shift = -old_cylinder_top
        old_beam_z = old_h - old_r + old_offset
        payload["incident_beam_height_above_omega_surface_mm"] = old_beam_z + datum_shift
        payload.pop("incident_beam_height_offset_mm", None)
        # Mechanical Z is now governed by the explicit bottom-face datum, not
        # by old D2/support offsets. A fresh support datum is used here.
        payload["plate_lower_bottom_above_omega_top_mm"] = 78.0
        notices.append(
            f"Система LAB перенесена на верхнюю поверхность цилиндра ω: "
            f"старый датум смещён на {datum_shift:+.3f} мм; взаимная геометрия "
            "механических деталей и старое положение пучка сохранены."
        )
    else:
        payload.pop("incident_beam_height_offset_mm", None)

    # Migrate the former seam-origin RING frame to the canonical hole-centre
    # origin. The physical solid is unchanged: its local profile coordinates
    # are rebased by -h_hole while the frame origin is translated by +h_hole.
    # Therefore every old LAB vertex remains at exactly the same position.
    incoming_ring_frame = payload.get("ring_coordinate_system")
    if incoming_ring_frame == LEGACY_RING_COORDINATE_SYSTEM_ID:
        payload["ring_coordinate_system"] = RING_COORDINATE_SYSTEM_ID
        notices.append(
            "Локальная система RING переведена с начала на линии стыка на начало "
            "в центре отверстия O_R. Физические размеры, моторные углы и LAB-"
            "положение кольца сохранены; координаты его профиля пересчитаны в коде."
        )
    elif incoming_ring_frame is None:
        # In files predating the explicit frame marker, the lower web was
        # implicit. Reconstruct it from their old seam height so the physical
        # ring remains unchanged when the frame is upgraded.
        lower_bottom = float(payload.get("plate_lower_bottom_above_omega_top_mm", 78.0))
        lower_thickness = float(payload.get("plate_lower_thickness_mm", 20.0))
        old_joint_height = lower_bottom + lower_thickness
        old_outer = float(payload.get("ring_radius_mm", InstrumentGeometry.ring_radius_mm))
        old_width = float(payload.get("ring_radial_width_mm", InstrumentGeometry.ring_radial_width_mm))
        old_inner = old_outer - old_width
        old_psi_height = float(payload.get("psi_axis_height_mm", InstrumentGeometry.psi_axis_height_mm))
        inferred_web = old_psi_height - old_joint_height - old_inner
        if math.isfinite(inferred_web) and inferred_web > 0.0:
            payload.setdefault("ring_lower_web_height_mm", inferred_web)
        else:
            payload.setdefault("ring_lower_web_height_mm", 32.0)
        payload["ring_coordinate_system"] = RING_COORDINATE_SYSTEM_ID
        notices.append(
            "Система координат RING создана с началом O_R в центре отверстия. "
            "Для старой конфигурации без маркера восстановлена прежняя высота "
            "нижней перемычки; проверьте её по реальной детали."
        )

    geometry = InstrumentGeometry(**payload)
    if legacy_coordinate_system:
        # Old projects could place the scale cylinder with zero or insufficient
        # clearance under the support plate. That arrangement is physically
        # invalid. With the cylinder top now fixed at Z=0, repair only these
        # legacy files by lifting the complete support/psi assembly enough to
        # recover the documented recommended reserve. Canonical marked files
        # are never silently moved; their invalid geometry is rejected below.
        from .instrument_support_geometry import recommended_omega_stage_top_clearance_mm
        recommended = recommended_omega_stage_top_clearance_mm(geometry)
        actual = float(geometry.omega_stage_top_clearance_mm)
        if actual < recommended - 1.0e-9:
            lift = recommended - actual
            geometry.psi_axis_height_mm += lift
            geometry.sync_mechanical_datums()
            notices.append(
                "Исправлен недостаточный зазор в старом проекте: цилиндр ω сохранён "
                "на LAB Z=0, узел опоры и ось ψ подняты на "
                f"{lift:.3f} мм для получения рекомендуемого зазора "
                f"{recommended:.1f} мм на полном ходе ψ."
            )
    geometry.validate()
    return geometry, tuple(notices)


@dataclass(frozen=True)
class InstrumentState:
    sample_seat: np.ndarray
    sample_center: np.ndarray
    sample_base_center: np.ndarray
    sample_u_direction: np.ndarray
    sample_v_direction: np.ndarray
    sample_normal: np.ndarray
    sample_rotation: np.ndarray
    omega_axis_point: np.ndarray
    omega_axis_direction: np.ndarray
    psi_axis_point: np.ndarray
    psi_axis_direction: np.ndarray
    table_arm_direction: np.ndarray
    table_normal: np.ndarray
    rotation: np.ndarray
    arm_vertical_error_mm: float
    transverse_stage_axis_direction: np.ndarray


def _unit(vector: Iterable[float]) -> np.ndarray:
    v = np.asarray(tuple(vector), dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Ожидался конечный 3D-вектор")
    n = float(np.linalg.norm(v))
    if n <= _EPS:
        raise ValueError("Нулевой вектор не задаёт направление оси")
    return v / n


def _sample_footprint_table_xy(g: InstrumentGeometry) -> np.ndarray:
    """Return the four base corners in table-plane coordinates (u, v).

    The origin is the nominal sample-seat reference point.  The rectangle is
    translated by its polar centre offset and rotated only about +n_table.
    Its lower face therefore remains z=0 for every admissible pose.
    """
    hx = 0.5 * float(g.specimen_x_mm)
    hy = 0.5 * float(g.specimen_y_mm)
    phi = math.radians(float(g.specimen_position_azimuth_deg))
    yaw = math.radians(float(g.specimen_yaw_deg))
    rho = float(g.specimen_position_radius_mm)
    c, s = math.cos(yaw), math.sin(yaw)
    centre = np.array((rho * math.cos(phi), rho * math.sin(phi)), dtype=float)
    corners = np.array(((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)), dtype=float)
    rotation_2d = np.array(((c, -s), (s, c)), dtype=float)
    return corners @ rotation_2d.T + centre


def _sample_pose_matrix_unchecked(g: InstrumentGeometry) -> np.ndarray:
    """Internal transform builder; caller has already validated ``g``."""
    phi = math.radians(float(g.specimen_position_azimuth_deg))
    yaw = math.radians(float(g.specimen_yaw_deg))
    rho = float(g.specimen_position_radius_mm)
    c, s = math.cos(yaw), math.sin(yaw)
    matrix = np.eye(4, dtype=float)
    matrix[:3, :3] = np.array(
        ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=float
    )
    matrix[:3, 3] = (
        rho * math.cos(phi),
        rho * math.sin(phi),
        0.5 * float(g.specimen_z_mm),
    )
    return matrix


def sample_pose_matrix(g: InstrumentGeometry) -> np.ndarray:
    """Return the constrained homogeneous transform ``table <- specimen``.

    The specimen-local origin is its geometric centre. The table frame has
    axes (u along the radial arm, v across the arm, n normal to the tabletop)
    and origin at the nominal sample-seat reference point. Only translation
    in the tabletop plane and yaw about n are represented; the translation
    places the lower face at n=0 exactly. This is a constrained subset of
    SE(3), not a free six-degree-of-freedom pose.
    """
    g.validate()
    return _sample_pose_matrix_unchecked(g)


def _ring_frame_nominal_transform_unchecked(g: InstrumentGeometry) -> np.ndarray:
    """Return ``RING -> LAB`` at zero motors, rooted at the hole centre O_R.

    The basis columns form a right-handed orthonormal triad: X'=ψ, Y' is
    parallel to the physical joint line, and Z'=X'×Y' is upward at beta=0.
    All three coordinate axes intersect at O_R, the front-face hole centre.
    The physical joint line is parallel to Y' at local Z'=-h_hole. The origin
    is therefore at LAB Z=h_psi; its horizontal position is the measured
    ring-face datum relative to the ω-axis projection.
    """
    beta = math.radians(float(g.psi_bearing_deg))
    c, s = math.cos(beta), math.sin(beta)
    # The psi-axis direction is horizontal.  Writing the orthonormal basis
    # analytically avoids repeated cross-product/normalization work while
    # retaining the exact right-handed convention:
    # X'=(cosβ,sinβ,0), Y'=(-sinβ,cosβ,0), Z'=(0,0,1).
    x_prime = np.asarray((c, s, 0.0), dtype=float)
    y_prime = np.asarray((-s, c, 0.0), dtype=float)
    z_prime = _Z
    rotation = np.asarray(
        ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)), dtype=float
    )
    origin = (
        float(g.ring_face_to_omega_axis_mm) * x_prime
        + float(g.psi_axis_height_mm) * z_prime
    )
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = origin
    return transform


def ring_frame_nominal_transform(g: InstrumentGeometry) -> np.ndarray:
    """Homogeneous transform from ring-local coordinates to LAB at ψ=ω=0."""
    g.validate()
    return _ring_frame_nominal_transform_unchecked(g)


def psi_axis_offset_vector_from_lab_x(g: InstrumentGeometry) -> np.ndarray:
    """Return the nominal shortest vector from LAB X to the ψ axis.

    LAB X is the horizontal axis on the omega-cylinder top plane (Z=0).
    At zero installation azimuth (beta_psi=0), LAB X and the ψ axis are
    parallel and this is their direct translation vector. For a nonzero
    beta_psi the two horizontal lines are not parallel, but the construction
    keeps their common shortest connector vertical with the same magnitude.
    The returned vector is the primary ring/axis separation datum.
    """
    g.validate()
    return np.array((0.0, 0.0, float(g.psi_axis_height_mm)), dtype=float)


def ring_frame_lab_transform(g: InstrumentGeometry) -> np.ndarray:
    """Current ``RING -> LAB`` frame, including ψ, transverse slide and ω.

    The motor order exactly matches :func:`transform_points`: ψ about its
    horizontal axis, then the horizontal cross-slide, then outer ω about the
    fixed vertical LAB axis. This helper exposes the frame for diagnostics
    and downstream integrations without introducing a second kinematic path.
    """
    q = nominal_points(g)
    nominal = _ring_frame_nominal_transform_unchecked(g)
    rotation_psi = rotation_matrix(q["psi_axis_direction"], g.psi_deg)
    rotation_omega = rotation_matrix(q["omega_axis_direction"], g.omega_deg)
    rotation = rotation_omega @ rotation_psi @ nominal[:3, :3]
    origin_after_psi = _rotate_about_line(
        nominal[:3, 3][None, :], q["psi_axis_point"],
        q["psi_axis_direction"], g.psi_deg,
    )[0]
    origin_after_slide = origin_after_psi + (
        float(g.carrier_transverse_offset_mm) * q["table_width_axis"]
    )
    origin_lab = _rotate_about_line(
        origin_after_slide[None, :], q["omega_axis_point"],
        q["omega_axis_direction"], g.omega_deg,
    )[0]
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = rotation
    transform[:3, 3] = origin_lab
    return transform


def ring_local_points_to_lab(points: np.ndarray, g: InstrumentGeometry) -> np.ndarray:
    """Transform arbitrary ring-local points to the current LAB pose.

    This is exactly the same rigid-body path used by ``transform_points``:
    ψ rotation, transverse carrier translation, then the outer ω rotation.
    It is provided for geometry builders and for coordinate-frame audits.
    """
    values = np.asarray(points, dtype=float)
    if values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("Координаты кольца должны иметь конечную форму (..., 3)")
    frame = ring_frame_lab_transform(g)
    return values @ frame[:3, :3].T + frame[:3, 3]


def ring_local_points_to_carrier(points: np.ndarray, g: InstrumentGeometry) -> np.ndarray:
    """Map ``(...,3)`` points from the hole-centred RING frame to the carrier."""
    values = np.asarray(points, dtype=float)
    if values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("Координаты кольца должны иметь конечную форму (..., 3)")
    frame = _ring_frame_nominal_transform_unchecked(g)
    return values @ frame[:3, :3].T + frame[:3, 3]


def sample_transform_reference(g: InstrumentGeometry) -> np.ndarray:
    """Return ``LAB_reference <- specimen`` at ``psi=omega=0``.

    The local table frame is rooted at the nominal seat reference point.  Its
    basis columns are (table arm, table width, table normal).  Motor rotations
    are applied later by :func:`transform_points` / :func:`state`.
    """
    q = nominal_points(g)
    table_basis = np.column_stack((
        q["table_arm_direction"], q["table_width_axis"], q["table_normal"]
    ))
    pose = _sample_pose_matrix_unchecked(g)
    result = np.eye(4, dtype=float)
    result[:3, :3] = table_basis @ pose[:3, :3]
    result[:3, 3] = (
        q["sample_seat"] + table_basis @ pose[:3, 3]
        + float(g.carrier_transverse_offset_mm) * q["table_width_axis"]
    )
    return result


def sample_transform_lab(g: InstrumentGeometry) -> np.ndarray:
    """Return the current homogeneous transform ``LAB <- specimen frame``.

    The specimen frame origin is its geometric centre; its local z axis is
    the normal to the tabletop. The returned matrix includes carrier motor
    rotations (psi then omega), the independent transverse carrier slide,
    polar tabletop translation and specimen yaw. The slide changes the
    matrix translation but not its rotational block.
    It is a mechanical sample-body transform, not a crystal UB matrix.
    """
    st = state(g)
    transform = np.eye(4, dtype=float)
    transform[:3, :3] = st.sample_rotation
    transform[:3, 3] = st.sample_center
    return transform


def _rotate_about_line(points: np.ndarray, axis_point: np.ndarray,
                       axis_direction: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate points about an arbitrary line, including its translational effect."""
    r = rotation_matrix(axis_direction, float(angle_deg))
    p = np.asarray(points, dtype=float)
    origin = np.asarray(axis_point, dtype=float)
    return origin + np.einsum("ij,...j->...i", r, p - origin)


def incident_beam_point(g: InstrumentGeometry) -> np.ndarray:
    """Return a point on the fixed incident beam in canonical LAB coordinates.

    LAB Z=0 is the upper plane of the graduated omega cylinder. +X is the
    horizontal direction parallel to the incident beam; +Z is vertical. The
    beam height is an independent directly measured quantity above this plane
    and is unaffected by ring, table, or washer dimensions.
    """
    g.validate()
    return np.array(
        (0.0, 0.0, float(g.incident_beam_height_above_omega_surface_mm)),
        dtype=float,
    )


def _nominal_points_uncached(g: InstrumentGeometry) -> dict[str, np.ndarray]:
    """Build the immutable nominal carrier geometry for one model signature.

    LAB: +X is horizontal and parallel to the incident beam; +Z is vertical.
    Z=0 is the upper face of the graduated omega cylinder. In the zero motor
    pose and with zero measured eccentricity, the centre of plate_upper and
    both washers lies on the omega axis. Plan dimensions are derived from the
    centre of the hole in the receiving-ring front face; the lower-plate
    attachment edge is u=0 and +u points away from the ring towards the sample.
    """
    ring_midplane_offset = float(g.ring_to_sample_mm)  # legacy D1 compatibility alias
    h_psi = float(g.psi_axis_height_mm)
    beta = math.radians(g.psi_bearing_deg)
    psi_axis = _unit((math.cos(beta), math.sin(beta), 0.0))
    table_width_axis = _unit(np.cross(_Z, psi_axis))
    from .instrument_support_geometry import sample_seat_z_lab_mm
    sample_seat = np.array((0.0, 0.0, sample_seat_z_lab_mm(g)), dtype=float)
    # RING is rooted at O_R, the centre of the circular front-face opening.
    # The physical seam/joint line is the parallel line at Z'=-h_hole.
    # The mid-plane point remains separate for compatibility with the legacy
    # D1 geometry API; it must not be used as the ψ-axis datum.
    ring_frame = _ring_frame_nominal_transform_unchecked(g)
    ring_hole_center = ring_frame[:3, 3].copy()
    ring_joint_origin = (
        ring_hole_center
        - float(g.ring_hole_center_above_joint_mm) * ring_frame[:3, 2]
    )
    ring_center = np.array(
        (ring_midplane_offset * psi_axis[0], ring_midplane_offset * psi_axis[1], h_psi),
        dtype=float,
    )
    # The arm endpoint is a horizontal kinematic reference through the
    # sample-seat level, projected to the ring axial mid-plane. It is not the
    # hole centre/psi-axis point and is not used to define h_psi.
    ring_attachment = sample_seat + ring_midplane_offset * psi_axis
    # The omega axis is the actual vertical rotation axis of the graduated
    # cylinder, not the sample/table/washer axis. The cylinder's upper face is
    # the LAB Z=0 datum, so this point is its physical centre on that face.
    omega_axis_point = np.array(
        (g.omega_eccentricity_x_mm, g.omega_eccentricity_y_mm, 0.0), dtype=float
    )
    return {
        "sample_seat": sample_seat,
        "ring_center": ring_center,
        "ring_joint_origin": ring_joint_origin,
        "ring_hole_center": ring_hole_center,
        "ring_attachment": ring_attachment,
        "psi_axis_point": ring_hole_center,
        "psi_axis_direction": psi_axis,
        "table_arm_direction": psi_axis,
        "table_width_axis": table_width_axis,
        "table_normal": _Z.copy(),
        "omega_axis_point": omega_axis_point,
        "omega_axis_direction": _Z.copy(),
    }



def nominal_points(g: InstrumentGeometry) -> dict[str, np.ndarray]:
    """Return nominal carrier datums from a bounded exact value cache.

    Cache storage is immutable and keyed by every dataclass field after the
    mechanical datum synchronization. A fresh shallow mapping with writable
    vector copies is returned to callers: this preserves the original public
    API contract and prevents downstream in-place vector normalization from
    mutating shared cache data or failing on read-only arrays.
    """
    g.validate()
    signature = g._validation_signature()
    with _GEOMETRY_CACHE_LOCK:
        cached = _NOMINAL_POINTS_CACHE.get(signature)
        if cached is not None:
            _NOMINAL_POINTS_CACHE.move_to_end(signature)
            return {key: value.copy() for key, value in cached.items()}

    points = _nominal_points_uncached(g)
    stored: dict[str, np.ndarray] = {}
    for key, value in points.items():
        immutable = np.asarray(value, dtype=float).copy()
        immutable.setflags(write=False)
        stored[key] = immutable
    with _GEOMETRY_CACHE_LOCK:
        _NOMINAL_POINTS_CACHE[signature] = stored
        _NOMINAL_POINTS_CACHE.move_to_end(signature)
        while len(_NOMINAL_POINTS_CACHE) > _NOMINAL_POINTS_CACHE_MAXSIZE:
            _NOMINAL_POINTS_CACHE.popitem(last=False)
    return {key: value.copy() for key, value in stored.items()}


def sample_center_psi_locus(
    g: InstrumentGeometry, psi_angles_deg: np.ndarray | Iterable[float]
) -> np.ndarray:
    """Return specimen-centre positions for a ψ sweep using one exact vectorized transform.

    This is algebraically identical to evaluating ``state(replace(g,
    psi_deg=angle)).sample_center`` for each angle, but it composes the fixed
    sample pose once and applies Rodrigues' formula to the whole angle array.
    No geometry approximation or sampling change is introduced.
    """
    angles = np.asarray(tuple(psi_angles_deg), dtype=float)
    if angles.ndim != 1 or not np.isfinite(angles).all():
        raise ValueError("Углы ψ должны быть конечным одномерным массивом")
    g.validate()
    q = nominal_points(g)
    table_basis = np.column_stack((
        q["table_arm_direction"], q["table_width_axis"], q["table_normal"]
    ))
    pose = _sample_pose_matrix_unchecked(g)
    reference_center = q["sample_seat"] + table_basis @ pose[:3, 3]

    pivot = q["psi_axis_point"]
    axis = q["psi_axis_direction"]
    relative = reference_center - pivot
    parallel = float(np.dot(axis, relative)) * axis
    perpendicular = relative - parallel
    tangent = np.cross(axis, relative)
    theta = np.deg2rad(angles)
    c = np.cos(theta)[:, None]
    s = np.sin(theta)[:, None]
    rotated = pivot + parallel[None, :] + c * perpendicular[None, :] + s * tangent[None, :]

    shifted = rotated + float(g.carrier_transverse_offset_mm) * q["table_width_axis"]
    omega_pivot = q["omega_axis_point"]
    omega_rotation = rotation_matrix(q["omega_axis_direction"], g.omega_deg)
    return (shifted - omega_pivot) @ omega_rotation.T + omega_pivot


def transform_points(points: np.ndarray, g: InstrumentGeometry) -> np.ndarray:
    """Apply psi, the horizontal transverse slide, then the outer LAB omega.

    The input points may be table or specimen points already expressed in the
    nominal carrier reference geometry. The sample-relative pose is composed
    before this function; this function does not create any sample pivot.

    The slide follows +v = +Z × u_psi in the horizontal plane. It is applied
    after psi so that its direction stays horizontal and perpendicular to the
    current psi axis for every psi value; the outer omega rotation carries the
    slide direction around LAB Z together with the azimuthal assembly.
    """
    q = nominal_points(g)
    after_psi = _rotate_about_line(
        points, q["psi_axis_point"], q["psi_axis_direction"], g.psi_deg
    )
    after_slide = after_psi + (
        float(g.carrier_transverse_offset_mm) * q["table_width_axis"]
    )
    return _rotate_about_line(
        after_slide, q["omega_axis_point"], q["omega_axis_direction"], g.omega_deg
    )


def state(g: InstrumentGeometry) -> InstrumentState:
    q = nominal_points(g)
    r_psi = rotation_matrix(q["psi_axis_direction"], g.psi_deg)
    r_omega = rotation_matrix(q["omega_axis_direction"], g.omega_deg)
    shifted_psi_point = (
        q["psi_axis_point"]
        + float(g.carrier_transverse_offset_mm) * q["table_width_axis"]
    )
    psi_point = _rotate_about_line(
        shifted_psi_point, q["omega_axis_point"], q["omega_axis_direction"], g.omega_deg
    )
    psi_direction = _unit(r_omega @ q["psi_axis_direction"])
    transverse_direction = _unit(r_omega @ q["table_width_axis"])
    rotation = r_omega @ r_psi
    seat = transform_points(q["sample_seat"], g)
    arm_dir = _unit(rotation @ q["table_arm_direction"])
    normal = _unit(rotation @ q["table_normal"])
    table_basis = np.column_stack((
        q["table_arm_direction"], q["table_width_axis"], q["table_normal"]
    ))
    pose = _sample_pose_matrix_unchecked(g)
    sample_center_reference = q["sample_seat"] + table_basis @ pose[:3, 3]
    sample_center = transform_points(sample_center_reference, g)
    sample_base_center = sample_center - 0.5 * g.specimen_z_mm * normal
    sample_rotation = rotation @ table_basis @ pose[:3, :3]
    sample_u = _unit(sample_rotation[:, 0])
    sample_v = _unit(sample_rotation[:, 1])
    sample_normal = _unit(sample_rotation[:, 2])
    ring_attach = transform_points(q["ring_attachment"], g)
    arm_dz = float(ring_attach[2] - seat[2])
    return InstrumentState(
        sample_seat=seat,
        sample_center=sample_center,
        sample_base_center=sample_base_center,
        sample_u_direction=sample_u,
        sample_v_direction=sample_v,
        sample_normal=sample_normal,
        sample_rotation=sample_rotation,
        omega_axis_point=q["omega_axis_point"],
        omega_axis_direction=q["omega_axis_direction"],
        psi_axis_point=psi_point,
        psi_axis_direction=psi_direction,
        table_arm_direction=arm_dir,
        table_normal=normal,
        rotation=rotation,
        arm_vertical_error_mm=arm_dz,
        transverse_stage_axis_direction=transverse_direction,
    )


def transverse_stage_axis(g: InstrumentGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(point, direction)`` of the current horizontal cross-slide axis.

    The line passes through the current sample-seat datum and is perpendicular
    to the current horizontal psi axis. It is a kinematic reference, not a
    rendered physical rail. Its direction is independent of psi and follows
    the outer omega azimuth.
    """
    current = state(g)
    return current.sample_seat.copy(), current.transverse_stage_axis_direction.copy()


def ring_paths(g: InstrumentGeometry, samples: int = 181) -> list[np.ndarray]:
    """Ring outlines in the hole-centred RING frame.

    RING origin O_R=(0,0,0) is the centre of the circular opening. X' follows
    the ψ axis and is normal to the front face; Y' follows the joint direction;
    Z' is vertical. The physical joint line is at Z'=-h_hole. The front and
    rear faces are X'=0 and X'=ring_axial_thickness_mm respectively.
    """
    g.validate()
    outer = float(g.ring_radius_mm)
    inner = 0.5 * float(g.ring_hole_diameter_mm)
    centre_above_joint = float(g.ring_hole_center_above_joint_mm)
    seam_z = -centre_above_joint
    thickness = float(g.ring_axial_thickness_mm)
    theta = np.linspace(0.0, math.pi, max(17, int(samples)))
    paths: list[np.ndarray] = []
    for axial in (0.0, thickness):
        outer_profile = np.column_stack((
            np.full(len(theta) + 3, axial),
            np.concatenate((outer * np.cos(theta), (-outer, +outer, outer))),
            np.concatenate((outer * np.sin(theta), (seam_z, seam_z, 0.0))),
        ))
        # Trace the crown from right to left, descend to the measured seam,
        # follow the seam edge and return to the right spring line.
        outer_profile[-1, 1:] = outer_profile[0, 1:]
        paths.append(ring_local_points_to_carrier(outer_profile, g))
        bore_angles = np.linspace(0.0, 2.0 * math.pi, max(33, int(samples)))
        bore = np.column_stack((
            np.full(len(bore_angles), axial),
            inner * np.cos(bore_angles),
            inner * np.sin(bore_angles),
        ))
        paths.append(ring_local_points_to_carrier(bore, g))

    # Axial witness edges at the crown, spring lines, seam corners and hole
    # cardinal points. Every local Z' value is measured from O_R.
    for y_value, z_value in (
        (0.0, outer), (-outer, 0.0), (+outer, 0.0),
        (-outer, seam_z), (+outer, seam_z),
        (0.0, inner), (-inner, 0.0), (+inner, 0.0), (0.0, -inner),
    ):
        local = np.asarray(((0.0, y_value, z_value),
                            (thickness, y_value, z_value)), dtype=float)
        paths.append(ring_local_points_to_carrier(local, g))
    return paths


def ring_surface_polygons(g: InstrumentGeometry, samples: int = 64) -> list[np.ndarray]:
    """Closed ring facets in the hole-centred RING frame.

    The through-hole centre is O_R=(0,0,0). The upper annular arch has its
    circular boundaries centred at O_R. The lower mounting web extends down
    to the physical joint plane Z'=-h_hole; its circular notch is the lower
    half of the same hole. These facets are shared by VTK, occlusion and plots.
    """
    g.validate()
    outer = float(g.ring_radius_mm)
    inner = 0.5 * float(g.ring_hole_diameter_mm)
    centre_above_joint = float(g.ring_hole_center_above_joint_mm)
    seam_z = -centre_above_joint
    thickness = float(g.ring_axial_thickness_mm)
    count = max(17, int(samples))
    angles = np.linspace(0.0, math.pi, count)
    notch_y = np.linspace(-inner, inner, count)
    notch_z = -np.sqrt(np.maximum(0.0, inner * inner - notch_y * notch_y))

    def face(axial: float, points: Iterable[tuple[float, float]]) -> np.ndarray:
        values = np.asarray([(axial, y, z) for y, z in points], dtype=float)
        return ring_local_points_to_carrier(values, g)

    def wall(a: tuple[float, float], b: tuple[float, float]) -> np.ndarray:
        y0, z0 = a
        y1, z1 = b
        return ring_local_points_to_carrier(np.asarray((
            (0.0, y0, z0), (0.0, y1, z1),
            (thickness, y1, z1), (thickness, y0, z0),
        ), dtype=float), g)

    outer_arc = [
        (outer * math.cos(float(a)), outer * math.sin(float(a)))
        for a in angles
    ]
    inner_arc = [
        (inner * math.cos(float(a)), inner * math.sin(float(a)))
        for a in angles
    ]
    polygons: list[np.ndarray] = []
    for axial in (0.0, thickness):
        for i in range(len(angles) - 1):
            polygons.append(face(axial, (
                outer_arc[i], outer_arc[i + 1], inner_arc[i + 1], inner_arc[i],
            )))
        # Lateral shoulders extend from the spring line Z'=0 to the physical
        # attachment line Z'=-h_hole; the middle remains open around the bore.
        polygons.append(face(axial, (
            (-outer, seam_z), (-inner, seam_z), (-inner, 0.0), (-outer, 0.0),
        )))
        polygons.append(face(axial, (
            (inner, seam_z), (outer, seam_z), (outer, 0.0), (inner, 0.0),
        )))
        for i in range(len(notch_y) - 1):
            polygons.append(face(axial, (
                (float(notch_y[i]), seam_z),
                (float(notch_y[i + 1]), seam_z),
                (float(notch_y[i + 1]), float(notch_z[i + 1])),
                (float(notch_y[i]), float(notch_z[i])),
            )))
    # Outer and bore cylindrical walls, segmented into convex quads.
    for i in range(len(angles) - 1):
        polygons.append(wall(outer_arc[i], outer_arc[i + 1]))
        polygons.append(wall(inner_arc[i], inner_arc[i + 1]))
    # Radial spring-line faces close the two annular ends through thickness.
    polygons.append(wall((-outer, 0.0), (-inner, 0.0)))
    polygons.append(wall((inner, 0.0), (outer, 0.0)))
    # Axial side and bottom surfaces of the lower web, on the measured seam.
    polygons.append(wall((-outer, seam_z), (+outer, seam_z)))
    polygons.append(wall((-outer, seam_z), (-outer, 0.0)))
    polygons.append(wall((+outer, seam_z), (+outer, 0.0)))
    # Inner lower semicircle wall closes the through-hole boundary.
    for i in range(len(notch_y) - 1):
        polygons.append(wall(
            (float(notch_y[i]), float(notch_z[i])),
            (float(notch_y[i + 1]), float(notch_z[i + 1])),
        ))
    return polygons


def plate_lower_vertices(g: InstrumentGeometry) -> np.ndarray:
    """Vertices of the six-sided lower plate prism in the moving carrier frame."""
    from .instrument_support_geometry import plate_lower_outline_sample_mm, sample_seat_z_lab_mm
    q = nominal_points(g)
    u, v, n = q["table_arm_direction"], q["table_width_axis"], q["table_normal"]
    seat = q["sample_seat"]
    washer_stack = float(g.washer_lower_thickness_mm + g.washer_upper_thickness_mm)
    upper_plate_bottom = -washer_stack - float(g.plate_upper_thickness_mm)
    z_top = upper_plate_bottom
    z_bottom = z_top - float(g.plate_lower_thickness_mm)
    outline = plate_lower_outline_sample_mm(g)
    bottom = np.asarray([seat + x*u + y*v + z_bottom*n for x, y in outline], dtype=float)
    top = np.asarray([seat + x*u + y*v + z_top*n for x, y in outline], dtype=float)
    return np.vstack((bottom, top))


def plate_upper_vertices(g: InstrumentGeometry) -> np.ndarray:
    """Vertices of the chamfered octagonal ``plate_upper`` prism.

    Coordinates are in the moving carrier frame. Vertex order is the eight
    lower-outline vertices followed by the eight corresponding upper-outline
    vertices; both washer centres lie on the plate centre / omega axis at the
    zero-motor pose.
    """
    from .instrument_support_geometry import plate_upper_outline_sample_mm
    q = nominal_points(g)
    u, v, n = q["table_arm_direction"], q["table_width_axis"], q["table_normal"]
    seat = q["sample_seat"]
    washer_stack = float(g.washer_lower_thickness_mm + g.washer_upper_thickness_mm)
    z_top = -washer_stack
    z_bottom = z_top - float(g.plate_upper_thickness_mm)
    outline = plate_upper_outline_sample_mm(g)
    bottom = np.asarray([seat + x*u + y*v + z_bottom*n for x, y in outline], dtype=float)
    top = np.asarray([seat + x*u + y*v + z_top*n for x, y in outline], dtype=float)
    return np.vstack((bottom, top))


def table_vertices(g: InstrumentGeometry) -> np.ndarray:
    """Backward-compatible alias for :func:`plate_upper_vertices`."""
    return plate_upper_vertices(g)


def sample_vertices(g: InstrumentGeometry) -> np.ndarray:
    """Return the upright specimen prism with a fully supported base.

    Vertices are expressed in the nominal reference geometry.  The base is
    generated by the constrained homogeneous sample-seat-to-specimen transform:
    polar in-plane translation + yaw about the sample-seat normal. No pitch or
    roll is permitted, so all four lower corners remain coplanar with the
    upper washer face; validation guarantees that the complete footprint is
    inside the tabletop footprint.
    """
    q = nominal_points(g)
    table_basis = np.column_stack((
        q["table_arm_direction"], q["table_width_axis"], q["table_normal"]
    ))
    pose = _sample_pose_matrix_unchecked(g)
    hx, hy, hz = (0.5 * g.specimen_x_mm,
                  0.5 * g.specimen_y_mm,
                  0.5 * g.specimen_z_mm)
    local_vertices = np.asarray((
        (-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
    ), dtype=float)
    # Column-vector homogeneous convention, then convert table-frame
    # coordinates to the nominal LAB reference geometry.
    specimen_table = local_vertices @ pose[:3, :3].T + pose[:3, 3]
    return q["sample_seat"] + specimen_table @ table_basis.T


def omega_stage_bounds(g: InstrumentGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Opposite corners of the fixed omega housing below the full support stack."""
    from .instrument_support_geometry import omega_stage_bottom_z, omega_stage_top_z

    q = nominal_points(g)
    c = q["omega_axis_point"]
    top = omega_stage_top_z(g)
    bottom = omega_stage_bottom_z(g)
    r = g.omega_stage_radius_mm
    return np.array((c[0] - r, c[1] - r, bottom)), np.array((c[0] + r, c[1] + r, top))


def arm_endpoints(g: InstrumentGeometry) -> np.ndarray:
    """Current LAB positions of sample-seat centre and ring attachment point."""
    q = nominal_points(g)
    return transform_points(np.vstack((q["sample_seat"], q["ring_attachment"])), g)


def self_test() -> None:
    """Verify rigid-body, motor-axis and transverse-slide invariants numerically."""
    tol = 2.0e-9
    for beta in (-73.0, -17.0, 0.0, 39.0, 112.0):
        for psi in (-88.0, -31.0, 0.0, 18.0, 67.0):
            for omega in (-145.0, -27.0, 0.0, 43.0, 179.0):
                g = InstrumentGeometry(
                    psi_bearing_deg=beta, psi_deg=psi, omega_deg=omega,
                    omega_eccentricity_x_mm=2.3, omega_eccentricity_y_mm=-1.4,
                )
                g.validate()
                q = nominal_points(g)
                endpoints = arm_endpoints(g)
                assert abs(float(endpoints[1, 2] - endpoints[0, 2])) < tol
                st = state(g)
                assert abs(float(st.table_arm_direction[2])) < tol
                assert abs(float(st.psi_axis_direction[2])) < tol
                assert np.allclose(st.rotation.T @ st.rotation, np.eye(3), atol=1e-10)
                assert math.isclose(float(np.linalg.det(st.rotation)), 1.0, abs_tol=1e-10)

                # The sample rests on the upper washer; the tabletop is one
                # washer-stack height below the sample-seat datum.
                specimen = transform_points(sample_vertices(g), g)
                table = transform_points(plate_upper_vertices(g), g)
                n = st.table_normal
                seat = st.sample_seat
                washer_stack = float(g.washer_lower_thickness_mm + g.washer_upper_thickness_mm)
                bottom_residual = (specimen[:4] - seat) @ n
                table_top_residual = (table[8:] - seat) @ n
                assert np.allclose(bottom_residual, 0.0, atol=tol)
                assert np.allclose(table_top_residual, -washer_stack, atol=tol)

                # All distances within the ring/table/specimen rigid body are invariant.
                refs = np.vstack((
                    q["sample_seat"], q["ring_attachment"], q["ring_center"],
                    plate_upper_vertices(g), sample_vertices(g),
                ))
                moved = transform_points(refs, g)
                d0 = np.linalg.norm(refs[:, None, :] - refs[None, :, :], axis=2)
                d1 = np.linalg.norm(moved[:, None, :] - moved[None, :, :], axis=2)
                assert np.allclose(d0, d1, atol=2e-8)

    # The independent prismatic coordinate translates the complete carrier
    # without changing its attitude, and its LAB direction remains horizontal
    # and perpendicular to the current (possibly omega-rotated) psi axis.
    for beta in (-73.0, -11.0, 0.0, 47.0, 139.0):
        for psi in (-81.0, -23.0, 0.0, 36.0, 79.0):
            for omega in (-151.0, -32.0, 0.0, 58.0, 173.0):
                base = InstrumentGeometry(
                    psi_bearing_deg=beta, psi_deg=psi, omega_deg=omega,
                    omega_eccentricity_x_mm=2.3, omega_eccentricity_y_mm=-1.4,
                )
                shifted = InstrumentGeometry(
                    **{
                        **asdict(base),
                        "carrier_transverse_offset_mm": 7.25,
                    }
                )
                base_state, shifted_state = state(base), state(shifted)
                slide_direction = shifted_state.transverse_stage_axis_direction
                assert abs(float(slide_direction[2])) < tol
                assert abs(float(np.dot(slide_direction, shifted_state.psi_axis_direction))) < tol
                assert math.isclose(
                    float(np.linalg.norm(slide_direction)), 1.0, abs_tol=tol
                )
                expected_translation = 7.25 * slide_direction
                assert np.allclose(
                    shifted_state.sample_seat - base_state.sample_seat,
                    expected_translation, atol=tol,
                )
                assert np.allclose(
                    shifted_state.sample_center - base_state.sample_center,
                    expected_translation, atol=tol,
                )
                assert np.allclose(
                    shifted_state.sample_rotation, base_state.sample_rotation, atol=tol,
                )
                assert np.allclose(
                    shifted_state.psi_axis_point - base_state.psi_axis_point,
                    expected_translation, atol=tol,
                )
                assert np.allclose(
                    shifted_state.psi_axis_direction, base_state.psi_axis_direction, atol=tol,
                )
                assert np.allclose(
                    shifted_state.omega_axis_point, base_state.omega_axis_point, atol=tol,
                )
                assert np.allclose(
                    incident_beam_point(shifted), incident_beam_point(base), atol=tol,
                )

    # Specimen placement is a constrained tabletop pose: no tilt, full base
    # contact and full support for translation/yaw combinations.
    for rho, phi, yaw in ((2.0, 0.0, 45.0), (18.0, 0.0, 30.0),
                          (12.0, 12.0, -25.0), (5.0, -35.0, 90.0)):
        g = InstrumentGeometry(
            specimen_position_radius_mm=rho,
            specimen_position_azimuth_deg=phi,
            specimen_yaw_deg=yaw,
            psi_deg=31.0,
            omega_deg=-47.0,
        )
        g.validate()
        st = state(g)
        verts = transform_points(sample_vertices(g), g)
        table = transform_points(plate_upper_vertices(g), g)
        # Lower face is coplanar with the current tabletop plane.
        signed_base = (verts[:4] - st.sample_base_center) @ st.table_normal
        assert np.allclose(signed_base, 0.0, atol=tol)
        # Every base corner lies on the finite tabletop rectangle in local
        # table coordinates (full support, not a point or edge contact).
        q = nominal_points(g)
        ref_xy = (sample_vertices(g)[:4] - q["sample_seat"]) @ np.column_stack((
            q["table_arm_direction"], q["table_width_axis"]
        ))
        assert np.all(ref_xy[:, 0] >= -0.5*g.table_length_mm-tol)
        assert np.all(ref_xy[:, 0] <= +0.5*g.table_length_mm+tol)
        assert np.all(np.abs(ref_xy[:, 1]) <= 0.5*g.table_width_mm+tol)
        assert np.allclose(st.sample_rotation[:, 2], st.table_normal, atol=tol)

    # The auto-centering command changes only the prismatic carrier coordinate.
    # Exercise one reachable pose and one vertical-miss pose in the CLI self-test;
    # this remains independent of xraylib because the non-monochromator model is
    # the legacy fixed +X central line.
    from .sample_alignment import auto_center_transverse_offset
    reachable = auto_center_transverse_offset(InstrumentGeometry(
        # The self-test uses a synthetic central plane through the revised
        # sample-seat datum at psi=0. The installed 145 mm beam calibration in
        # the user's nominal configuration is deliberately not changed.
        psi_deg=0.0, incident_beam_height_above_omega_surface_mm=134.0,
    ))
    assert reachable.success and reachable.offset_mm is not None
    assert reachable.chord_fraction is not None and reachable.chord_fraction >= 0.999
    unreachable = auto_center_transverse_offset(InstrumentGeometry(
        psi_deg=30.0, incident_beam_height_above_omega_surface_mm=300.0,
        carrier_transverse_offset_mm=7.25,
    ))
    assert not unreachable.success and unreachable.offset_mm is None

    # The orientation composition is identical to the ROC-MCS shared motor core.
    from .kinematics import MotorAxis, apply_motor_angles
    g = InstrumentGeometry(psi_bearing_deg=23.0, psi_deg=18.0, omega_deg=-37.0)
    q = nominal_points(g)
    psi_motor = MotorAxis("psi", tuple(q["psi_axis_direction"]), "stage", -720, 720, g.psi_deg)
    omega_motor = MotorAxis("omega", (0.0, 0.0, 1.0), "lab", -720, 720, g.omega_deg)
    expected = apply_motor_angles(np.eye(3), (psi_motor, omega_motor), (g.psi_deg, g.omega_deg))
    assert np.allclose(state(g).rotation, expected, atol=1e-10)
