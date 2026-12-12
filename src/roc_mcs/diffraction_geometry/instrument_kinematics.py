"""Rigid-body geometry for the ROC-MCS sample/receiving-ring assembly.

The receiving ring, table and specimen are one rigid body.  The table's
longitudinal reference line joins the sample-seat centre to the ring-side
attachment point.  In the nominal reconstruction this line is parallel to
the horizontal azimuth axis; it therefore remains horizontal under the
specified psi rotation and the outer vertical omega rotation.

All lengths are mm; all angles are degrees.  Numeric dimensions are editable
illustrative values, not measurements inferred from the concept sketch.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable

import numpy as np

from .kinematics import rotation_matrix

_EPS = 1.0e-12
_Z = np.array((0.0, 0.0, 1.0), dtype=float)


@dataclass
class InstrumentGeometry:
    # Kinematic dimensions. D1 is sample-seat to ring-side attachment.
    ring_to_sample_mm: float = 120.0
    psi_axis_height_mm: float = 75.0
    ring_radius_mm: float = 75.0
    psi_bearing_deg: float = 0.0

    # Position of the vertical omega axis relative to the nominal sample-seat
    # point.  This is a true axis-line offset, not a cosmetic display shift.
    omega_eccentricity_x_mm: float = 0.0
    omega_eccentricity_y_mm: float = 0.0

    # Schematic envelope of the omega-stage housing; dimensions are not known.
    omega_stage_radius_mm: float = 96.0
    omega_stage_height_mm: float = 42.0
    omega_stage_top_clearance_mm: float = 0.0

    # Motor pose.
    omega_deg: float = 0.0
    psi_deg: float = 0.0

    # Drawing dimensions of the receiving ring.
    ring_radial_width_mm: float = 4.0
    ring_axial_thickness_mm: float = 5.0

    # Table dimensions. The table top is the sample-seat plane.
    table_width_mm: float = 18.0
    table_thickness_mm: float = 3.0

    # Specimen footprint and height in the carrier/table frame:
    # x = along table arm, y = across table, z = up from the table top.
    # The defaults deliberately make a visible upright block, not a thin tile.
    specimen_x_mm: float = 8.0
    specimen_y_mm: float = 8.0
    specimen_z_mm: float = 20.0

    # Fixed LAB beam height is an offset from the nominal table-top plane at psi=0.
    # Keep this field in its historical positional slot for API compatibility.
    incident_beam_height_offset_mm: float = 0.0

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
    # Compatibility default preserves the quartz-notebook wavelengths. The
    # explicit xraylib option obtains Mo Kα energies from LineEnergy().
    monochromator_line_source: str = "project_calibrated"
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

    def __post_init__(self) -> None:
        """Normalize legacy detector-construction fields to the confirmed TPX3 model.

        These fields remain in the dataclass only so configurations saved by
        intermediate previews continue to load. They are not user-adjustable
        installation parameters. The detector version is the legacy TPX3
        covered enclosure; stale values from the abandoned MAGIC/custom-size
        selector are intentionally migrated to this single supported model.
        """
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

    def validate(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or isinstance(value, str):
                continue
            if not math.isfinite(float(value)):
                raise ValueError(f"{name}: значение должно быть конечным")
        if not isinstance(self.monochromator_enabled, bool):
            raise ValueError("monochromator_enabled должен быть логическим значением")
        if not isinstance(self.detector_enabled, bool):
            raise ValueError("detector_enabled должен быть логическим значением")
        from .silicon_monochromator import parse_silicon_hkl
        parse_silicon_hkl(self.monochromator_hkl)
        if self.monochromator_line_source not in {"project_calibrated", "xraylib"}:
            raise ValueError(
                "monochromator_line_source должен быть 'project_calibrated' или 'xraylib'"
            )
        if self.monochromator_cell_source not in {"nist_codata_2018", "xraylib_database"}:
            raise ValueError(
                "monochromator_cell_source должен быть 'nist_codata_2018' или 'xraylib_database'"
            )
        positive = (
            "ring_to_sample_mm", "psi_axis_height_mm", "ring_radius_mm",
            "omega_stage_radius_mm", "omega_stage_height_mm",
            "ring_radial_width_mm", "ring_axial_thickness_mm",
            "table_width_mm", "table_thickness_mm",
            "specimen_x_mm", "specimen_y_mm", "specimen_z_mm",
            "monochromator_source_distance_mm", "monochromator_to_sample_mm",
            "monochromator_crystal_length_mm", "monochromator_crystal_thickness_mm",
            "monochromator_crystal_width_mm",
        )
        for name in positive:
            if float(getattr(self, name)) <= 0.0:
                raise ValueError(f"{name}: размер должен быть положительным")
        if self.omega_stage_top_clearance_mm < 0.0:
            raise ValueError("Зазор между корпусом ω и нижней плоскостью столика должен быть неотрицательным")
        if self.ring_radial_width_mm >= self.ring_radius_mm:
            raise ValueError("Радиальная ширина кольца должна быть меньше его радиуса")
        if self.specimen_y_mm > self.table_width_mm + 1e-9:
            raise ValueError(
                "Ширина основания образца превышает ширину столика; "
                "уменьшите specimen_y_mm или увеличьте table_width_mm"
            )
        if 0.5 * self.specimen_x_mm > self.ring_to_sample_mm + 1e-9:
            raise ValueError(
                "Основание образца не помещается на длине столика; "
                "ring_to_sample_mm должно быть не меньше specimen_x_mm / 2"
            )
        if self.detector_enabled:
            from .detector_assembly import validate_detector_geometry
            validate_detector_geometry(self)
        if self.monochromator_enabled:
            # Validate the full ray construction before a GUI update is committed.
            from .silicon_monochromator import trace_silicon_bragg_monochromator
            beam_z = self.psi_axis_height_mm - self.ring_radius_mm + self.incident_beam_height_offset_mm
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


@dataclass(frozen=True)
class InstrumentState:
    sample_seat: np.ndarray
    sample_center: np.ndarray
    omega_axis_point: np.ndarray
    omega_axis_direction: np.ndarray
    psi_axis_point: np.ndarray
    psi_axis_direction: np.ndarray
    table_arm_direction: np.ndarray
    table_normal: np.ndarray
    rotation: np.ndarray
    arm_vertical_error_mm: float


def _unit(vector: Iterable[float]) -> np.ndarray:
    v = np.asarray(tuple(vector), dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("Ожидался конечный 3D-вектор")
    n = float(np.linalg.norm(v))
    if n <= _EPS:
        raise ValueError("Нулевой вектор не задаёт направление оси")
    return v / n


def _rotate_about_line(points: np.ndarray, axis_point: np.ndarray,
                       axis_direction: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate points about an arbitrary line, including its translational effect."""
    r = rotation_matrix(axis_direction, float(angle_deg))
    p = np.asarray(points, dtype=float)
    origin = np.asarray(axis_point, dtype=float)
    return origin + np.einsum("ij,...j->...i", r, p - origin)


def incident_beam_point(g: InstrumentGeometry) -> np.ndarray:
    """Return a reference point on the fixed incident beam in LAB coordinates.

    ``incident_beam_height_offset_mm`` is measured from the nominal upper
    table surface (the sample-seat plane) at the reference pose ``psi = 0``.
    The beam is parallel to +X and remains fixed in LAB while the table and
    specimen move under the instrument's psi/omega kinematics.
    """
    g.validate()
    nominal_table_top_z = float(g.psi_axis_height_mm - g.ring_radius_mm)
    return np.array(
        (0.0, 0.0, nominal_table_top_z + float(g.incident_beam_height_offset_mm)),
        dtype=float,
    )


def nominal_points(g: InstrumentGeometry) -> dict[str, np.ndarray]:
    """Reference geometry in the carrier frame before motor rotations.

    LAB: +X is the incident-beam propagation direction; +Z is vertical.
    The table-arm reference line is parallel to the nominal horizontal psi axis.
    The sample-seat point lies on the upper surface of the table.
    """
    g.validate()
    L, H, R = g.ring_to_sample_mm, g.psi_axis_height_mm, g.ring_radius_mm
    beta = math.radians(g.psi_bearing_deg)
    psi_axis = _unit((math.cos(beta), math.sin(beta), 0.0))
    table_width_axis = _unit(np.cross(_Z, psi_axis))
    sample_seat = np.array((0.0, 0.0, H - R), dtype=float)
    # The ring centre and table attachment must lie on the same horizontal
    # azimuth direction as the psi axis. Rotating only the axis vector while
    # keeping the ring at (L,0,H) would introduce a false vertical arm component.
    ring_center = sample_seat + L * psi_axis + R * _Z
    ring_attachment = ring_center - R * _Z
    omega_axis_point = sample_seat + np.array(
        (g.omega_eccentricity_x_mm, g.omega_eccentricity_y_mm, 0.0), dtype=float
    )
    return {
        "sample_seat": sample_seat,
        "ring_center": ring_center,
        "ring_attachment": ring_attachment,
        "psi_axis_point": ring_center,
        "psi_axis_direction": psi_axis,
        "table_arm_direction": psi_axis,
        "table_width_axis": table_width_axis,
        "table_normal": _Z.copy(),
        "omega_axis_point": omega_axis_point,
        "omega_axis_direction": _Z.copy(),
    }


def transform_points(points: np.ndarray, g: InstrumentGeometry) -> np.ndarray:
    """Apply psi about the carrier's horizontal axis, then outer LAB omega."""
    q = nominal_points(g)
    after_psi = _rotate_about_line(
        points, q["psi_axis_point"], q["psi_axis_direction"], g.psi_deg
    )
    return _rotate_about_line(
        after_psi, q["omega_axis_point"], q["omega_axis_direction"], g.omega_deg
    )


def state(g: InstrumentGeometry) -> InstrumentState:
    q = nominal_points(g)
    r_psi = rotation_matrix(q["psi_axis_direction"], g.psi_deg)
    r_omega = rotation_matrix(q["omega_axis_direction"], g.omega_deg)
    psi_point = _rotate_about_line(
        q["psi_axis_point"], q["omega_axis_point"], q["omega_axis_direction"], g.omega_deg
    )
    psi_direction = _unit(r_omega @ q["psi_axis_direction"])
    rotation = r_omega @ r_psi
    seat = transform_points(q["sample_seat"], g)
    arm_dir = _unit(rotation @ q["table_arm_direction"])
    normal = _unit(rotation @ q["table_normal"])
    sample_center = seat + 0.5 * g.specimen_z_mm * normal
    ring_attach = transform_points(q["ring_attachment"], g)
    arm_dz = float(ring_attach[2] - seat[2])
    return InstrumentState(
        sample_seat=seat,
        sample_center=sample_center,
        omega_axis_point=q["omega_axis_point"],
        omega_axis_direction=q["omega_axis_direction"],
        psi_axis_point=psi_point,
        psi_axis_direction=psi_direction,
        table_arm_direction=arm_dir,
        table_normal=normal,
        rotation=rotation,
        arm_vertical_error_mm=arm_dz,
    )


def ring_paths(g: InstrumentGeometry, samples: int = 181) -> list[np.ndarray]:
    """Outer/inner loops on both ring faces and four axial edge connectors."""
    q = nominal_points(g)
    u = q["psi_axis_direction"]
    v = q["table_width_axis"]
    theta = np.linspace(0.0, 2.0 * math.pi, samples)
    paths: list[np.ndarray] = []
    for axial in (-0.5 * g.ring_axial_thickness_mm, 0.5 * g.ring_axial_thickness_mm):
        face_center = q["ring_center"] + axial * u
        for radius in (g.ring_radius_mm, g.ring_radius_mm - g.ring_radial_width_mm):
            path = face_center + (
                radius * np.cos(theta)[:, None] * _Z[None, :]
                + radius * np.sin(theta)[:, None] * v[None, :]
            )
            paths.append(path)
    for angle in (0.0, 90.0, 180.0, 270.0):
        t = math.radians(angle)
        radial = g.ring_radius_mm * (math.cos(t) * _Z + math.sin(t) * v)
        paths.append(np.vstack((
            q["ring_center"] - 0.5 * g.ring_axial_thickness_mm * u + radial,
            q["ring_center"] + 0.5 * g.ring_axial_thickness_mm * u + radial,
        )))
    return paths


def table_vertices(g: InstrumentGeometry) -> np.ndarray:
    """Eight table corners; upper face coincides with the sample-seat plane.

    The plate extends half the specimen footprint beyond the seat centre so
    that the complete specimen base is supported by the table.
    """
    q = nominal_points(g)
    u, v, n = q["table_arm_direction"], q["table_width_axis"], q["table_normal"]
    seat = q["sample_seat"]
    x0 = -0.5 * g.specimen_x_mm
    x1 = g.ring_to_sample_mm
    half_w = 0.5 * g.table_width_mm
    points = []
    # Standard prism ordering: four corners on lower face, then upper face.
    for x in (x0, x1):
        for y in (-half_w, half_w):
            for z in (-g.table_thickness_mm, 0.0):
                points.append(seat + x * u + y * v + z * n)
    # Reorder to match the shared box edge/face topology.
    return np.asarray(points, dtype=float)[[0, 2, 6, 4, 1, 3, 7, 5]]


def sample_vertices(g: InstrumentGeometry) -> np.ndarray:
    """Upright rectangular block; its lower face lies exactly on table top."""
    q = nominal_points(g)
    u, v, n = q["table_arm_direction"], q["table_width_axis"], q["table_normal"]
    seat = q["sample_seat"]
    hx, hy = 0.5 * g.specimen_x_mm, 0.5 * g.specimen_y_mm
    vertices = []
    for h in (0.0, g.specimen_z_mm):
        for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            vertices.append(seat + x * u + y * v + h * n)
    return np.asarray(vertices, dtype=float)


def omega_stage_bounds(g: InstrumentGeometry) -> tuple[np.ndarray, np.ndarray]:
    """Opposite corners of the schematic fixed omega-housing envelope."""
    q = nominal_points(g)
    c = q["omega_axis_point"]
    seat_z = q["sample_seat"][2]
    top = seat_z - g.table_thickness_mm - g.omega_stage_top_clearance_mm
    bottom = top - g.omega_stage_height_mm
    r = g.omega_stage_radius_mm
    return np.array((c[0] - r, c[1] - r, bottom)), np.array((c[0] + r, c[1] + r, top))


def arm_endpoints(g: InstrumentGeometry) -> np.ndarray:
    """Current LAB positions of sample-seat centre and ring attachment point."""
    q = nominal_points(g)
    return transform_points(np.vstack((q["sample_seat"], q["ring_attachment"])), g)


def self_test() -> None:
    """Verify rigid-body, table-seat and horizontal-arm invariants numerically."""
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

                # The specimen bottom and table top are the same geometric plane.
                specimen = transform_points(sample_vertices(g), g)
                table = transform_points(table_vertices(g), g)
                n = st.table_normal
                seat = st.sample_seat
                bottom_residual = (specimen[:4] - seat) @ n
                table_top_residual = (table[[4, 5, 6, 7]] - seat) @ n
                assert np.allclose(bottom_residual, 0.0, atol=tol)
                assert np.allclose(table_top_residual, 0.0, atol=tol)

                # All distances within the ring/table/specimen rigid body are invariant.
                refs = np.vstack((
                    q["sample_seat"], q["ring_attachment"], q["ring_center"],
                    table_vertices(g), sample_vertices(g),
                ))
                moved = transform_points(refs, g)
                d0 = np.linalg.norm(refs[:, None, :] - refs[None, :, :], axis=2)
                d1 = np.linalg.norm(moved[:, None, :] - moved[None, :, :], axis=2)
                assert np.allclose(d0, d1, atol=2e-8)

    # The orientation composition is identical to the ROC-MCS shared motor core.
    from .kinematics import MotorAxis, apply_motor_angles
    g = InstrumentGeometry(psi_bearing_deg=23.0, psi_deg=18.0, omega_deg=-37.0)
    q = nominal_points(g)
    psi_motor = MotorAxis("psi", tuple(q["psi_axis_direction"]), "stage", -720, 720, g.psi_deg)
    omega_motor = MotorAxis("omega", (0.0, 0.0, 1.0), "lab", -720, 720, g.omega_deg)
    expected = apply_motor_angles(np.eye(3), (psi_motor, omega_motor), (g.psi_deg, g.omega_deg))
    assert np.allclose(state(g).rotation, expected, atol=1e-10)
