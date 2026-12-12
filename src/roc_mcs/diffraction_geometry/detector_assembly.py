"""Parametric independent AdvaPIX TPX3 detector support and housing.

The detector is an independent azimuthal assembly rotating about the same
fixed LAB Z-axis as omega.  Its support is an L-shaped radial bracket: a
horizontal radial beam leaves the lower detector scale, then a vertical riser
places the centre of the recessed sensor window at the incident-beam height.
All dimensions are schematic unless identified as manufacturer data.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .instrument_kinematics import InstrumentGeometry

_EPS = 1.0e-10
_Z = np.array((0.0, 0.0, 1.0), dtype=float)


@dataclass(frozen=True)
class DetectorAssembly:
    axis_point: np.ndarray
    radial: np.ndarray
    tangent: np.ndarray
    scale_radius_mm: float
    scale_bottom_z_mm: float
    scale_top_z_mm: float
    scale_center: np.ndarray
    scale_mount_center: np.ndarray
    scale_mount_vertices: np.ndarray
    arm_start: np.ndarray
    arm_elbow: np.ndarray
    riser_top: np.ndarray
    active_center: np.ndarray
    sample_to_active_distance_mm: float
    front_center: np.ndarray
    front_panel_center: np.ndarray
    rear_center: np.ndarray
    body_center: np.ndarray
    body_vertices: np.ndarray
    front_panel_corners: np.ndarray
    service_panel_corners: np.ndarray
    window_frame_corners: np.ndarray
    active_area_corners: np.ndarray
    sensor_volume_vertices: np.ndarray
    mount_plate_vertices: np.ndarray
    connector_vertices: tuple[np.ndarray, ...]
    horizontal_arm_vertices: np.ndarray
    vertical_arm_vertices: np.ndarray
    elbow_vertices: np.ndarray
    extent_points: np.ndarray

    @property
    def hub_center(self) -> np.ndarray:
        """Deprecated alias for the cylinder-side mounting shoe centre."""
        return self.scale_mount_center

    @property
    def hub_vertices(self) -> np.ndarray:
        """Deprecated alias for the cylinder-side mounting shoe solid."""
        return self.scale_mount_vertices


def _unit2(angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    angle = math.radians(float(angle_deg))
    radial = np.array((math.cos(angle), math.sin(angle), 0.0), dtype=float)
    tangent = np.array((-math.sin(angle), math.cos(angle), 0.0), dtype=float)
    return radial, tangent


def _box_vertices(center: np.ndarray, axis0: np.ndarray, axis1: np.ndarray,
                  axis2: np.ndarray, size0: float, size1: float,
                  size2: float) -> np.ndarray:
    """Eight corners in the canonical plotting topology (0..3, 4..7)."""
    c = np.asarray(center, dtype=float)
    a0 = 0.5 * float(size0) * np.asarray(axis0, dtype=float)
    a1 = 0.5 * float(size1) * np.asarray(axis1, dtype=float)
    a2 = 0.5 * float(size2) * np.asarray(axis2, dtype=float)
    # IMPORTANT: this vertex order is paired with BOX_FACES/BOX_EDGES in
    # gui.instrument_kinematics.plotting.  Each group of four vertices must
    # follow the perimeter of a face.  The previous order interleaved the
    # +/- axis2 corners; BOX_FACES then connected opposite corners and
    # produced self-crossing quads (the apparent triangular-prism artifacts).
    return np.asarray((
        c-a0-a1-a2, c-a0+a1-a2, c-a0+a1+a2, c-a0-a1+a2,
        c+a0-a1-a2, c+a0+a1-a2, c+a0+a1+a2, c+a0-a1+a2,
    ), dtype=float)


def detector_alignment_for_beam(g: "InstrumentGeometry") -> tuple[float, float]:
    """Return (detector azimuth, vertical offset) that centres the matrix on +X.

    The detector sensitive-centre orbit has radius detector_distance_mm about
    the fixed omega axis.  Its centre is placed on y=0, on the +X branch of the
    central LAB beam.  The vertical offset is zero by construction.
    """
    axis = np.array((g.omega_eccentricity_x_mm, g.omega_eccentricity_y_mm,
                    g.psi_axis_height_mm - g.ring_radius_mm), dtype=float)
    radius = float(g.detector_distance_mm)
    dy = -float(axis[1])
    if radius <= 0.0 or abs(dy) >= radius:
        raise ValueError(
            "Невозможно совместить центр матрицы с пучком: расстояние детектора "
            "должно быть больше поперечного эксцентриситета оси ω."
        )
    dx = math.sqrt(max(0.0, radius*radius - dy*dy))
    angle = math.degrees(math.atan2(dy, dx))
    return angle, 0.0


def detector_assembly_geometry(g: "InstrumentGeometry") -> DetectorAssembly:
    """Build the complete detector support and AdvaPIX enclosure in LAB."""
    axis = np.array((g.omega_eccentricity_x_mm, g.omega_eccentricity_y_mm,
                     g.psi_axis_height_mm - g.ring_radius_mm), dtype=float)
    radial, tangent = _unit2(g.detector_angle_deg)
    radius = float(g.omega_stage_radius_mm)  # intentionally identical to omega housing

    stage_bottom = (g.psi_axis_height_mm - g.ring_radius_mm
                    - g.table_thickness_mm - g.omega_stage_top_clearance_mm
                    - g.omega_stage_height_mm)
    scale_top = float(stage_bottom - g.detector_scale_gap_mm)
    scale_bottom = scale_top - float(g.detector_scale_height_mm)
    scale_center_z = 0.5 * (scale_top + scale_bottom)
    # All z coordinates below are absolute LAB heights; axis[2] is the
    # reference height of the rotation line and must not be added twice.
    scale_center = np.array((axis[0], axis[1], scale_center_z), dtype=float)

    # The horizontal support is attached to the OUTER SIDE of the lower
    # graduated cylinder.  Its centreline is radial, and its inner end is
    # carried by a compact mounting shoe which slightly overlaps the curved
    # cylinder envelope to avoid a visual/mechanical gap.
    arm_z = scale_center_z + float(g.detector_arm_level_offset_mm)
    mount_depth = float(g.detector_scale_mount_depth_mm)
    mount_embed = float(g.detector_scale_mount_embed_mm)
    mount_radial_center = radius + 0.5*mount_depth - mount_embed
    scale_mount_center = np.array((
        axis[0] + mount_radial_center*radial[0],
        axis[1] + mount_radial_center*radial[1],
        arm_z,
    ), dtype=float)
    scale_mount_vertices = _box_vertices(
        scale_mount_center, radial, tangent, _Z,
        mount_depth, float(g.detector_scale_mount_width_mm),
        float(g.detector_scale_mount_height_mm),
    )
    # The beam begins at the outer face of the side-mounting shoe.  It does
    # not originate at the rotation axis and does not cross the scale drum.
    arm_start_radius = radius + mount_depth - mount_embed
    arm_start = np.array((
        axis[0] + arm_start_radius*radial[0],
        axis[1] + arm_start_radius*radial[1],
        arm_z,
    ), dtype=float)

    beam_z = float(g.psi_axis_height_mm - g.ring_radius_mm
                   + g.incident_beam_height_offset_mm)
    active_z = beam_z + float(g.detector_vertical_offset_mm)
    active_xy = axis[:2] + float(g.detector_distance_mm) * radial[:2]
    active_center = np.array((active_xy[0], active_xy[1], active_z), dtype=float)
    beam_reference = np.array((0.0, 0.0, beam_z), dtype=float)
    sample_to_active_distance = float(np.linalg.norm(active_center-beam_reference))

    body_depth = float(g.detector_body_depth_mm)
    recess = float(g.detector_matrix_recess_mm)
    front_center = active_center - recess * radial
    rear_center = front_center + body_depth * radial
    matrix_offset_from_body_center = (0.5*float(g.detector_body_height_mm)
                                      - float(g.detector_matrix_center_from_top_mm))
    body_center = front_center + 0.5 * body_depth * radial - matrix_offset_from_body_center * _Z

    body = _box_vertices(
        body_center, radial, tangent, _Z,
        body_depth, g.detector_body_width_mm, g.detector_body_height_mm,
    )
    frame_size = float(g.detector_matrix_size_mm + 2.0*g.detector_window_frame_mm)
    frame_corners = np.asarray((
        front_center - 0.5*frame_size*tangent - 0.5*frame_size*_Z,
        front_center + 0.5*frame_size*tangent - 0.5*frame_size*_Z,
        front_center + 0.5*frame_size*tangent + 0.5*frame_size*_Z,
        front_center - 0.5*frame_size*tangent + 0.5*frame_size*_Z,
    ))
    active_half = 0.5 * float(g.detector_matrix_size_mm)
    active_corners = np.asarray((
        active_center - active_half*tangent - active_half*_Z,
        active_center + active_half*tangent - active_half*_Z,
        active_center + active_half*tangent + active_half*_Z,
        active_center - active_half*tangent + active_half*_Z,
    ))
    # CdTe sensor layer extends inward from the recessed sensitive surface.
    # This is a separate thin solid so the 1 mm sensor thickness is not
    # confused with the editable 1.5 mm setback of the front window.
    sensor_volume_center = active_center + 0.5*float(g.detector_sensor_thickness_mm)*radial
    sensor_volume = _box_vertices(
        sensor_volume_center, radial, tangent, _Z,
        float(g.detector_sensor_thickness_mm),
        float(g.detector_matrix_size_mm), float(g.detector_matrix_size_mm),
    )
    front_panel_center = front_center + (body_center[2] - active_z) * _Z
    # The front cover occupies the full outer face. A previous 3 mm inset
    # on this panel made the upper matrix aperture protrude beyond its face
    # (the legacy drawing places the active window close to the top edge).
    panel_half_y = 0.5 * float(g.detector_body_width_mm)
    panel_half_z = 0.5 * float(g.detector_body_height_mm)
    panel_corners = np.asarray((
        front_panel_center - panel_half_y*tangent - panel_half_z*_Z,
        front_panel_center + panel_half_y*tangent - panel_half_z*_Z,
        front_panel_center + panel_half_y*tangent + panel_half_z*_Z,
        front_panel_center - panel_half_y*tangent + panel_half_z*_Z,
    ))
    # A large lower service/cover panel and a small upper sensor window are
    # visible on the manufacturer's front drawing. The panel is cosmetic;
    # only the square active area is used for beam alignment.
    # The lower service/cover panel is mounted flush to the external front
    # cover.  Placing it at body_center (as in the old sketch) put a polygon
    # inside the housing; mplot3d then showed it through unrelated faces as
    # false triangular seams.
    service_center = front_panel_center - 0.02*radial - 25.0*_Z
    service_half_y = min(0.30*float(g.detector_body_width_mm), 23.0)
    service_half_z = min(0.28*float(g.detector_body_height_mm), 36.0)
    service_panel = np.asarray((
        service_center - service_half_y*tangent - service_half_z*_Z,
        service_center + service_half_y*tangent - service_half_z*_Z,
        service_center + service_half_y*tangent + service_half_z*_Z,
        service_center - service_half_y*tangent + service_half_z*_Z,
    ))

    # The radial support starts at the centre of the lower detector scale,
    # runs horizontally outwards, and turns upward behind the detector.
    # A separate mounting plate sits against the rear housing face; the riser
    # starts immediately behind that plate, making the L-profile visible in
    # side/isometric views instead of burying the vertical leg inside the box.
    mount_center = rear_center + 0.5 * float(g.detector_mount_plate_thickness_mm) * radial
    mount_radius = float(np.dot(mount_center-axis, radial))
    riser_radius = (float(np.dot(rear_center-axis, radial))
                    + float(g.detector_mount_plate_thickness_mm)
                    + 0.5*float(g.detector_arm_section_depth_mm))
    elbow_xy = axis[:2] + riser_radius * radial[:2]
    arm_elbow = np.array((elbow_xy[0], elbow_xy[1], arm_z), dtype=float)
    riser_bottom = arm_elbow + 0.5*float(g.detector_arm_section_height_mm) * _Z
    riser_top = np.array((elbow_xy[0], elbow_xy[1], active_z), dtype=float)
    h_len = float(np.dot(arm_elbow-arm_start, radial))
    horizontal = _box_vertices(
        0.5*(arm_start+arm_elbow), radial, tangent, _Z,
        max(h_len, _EPS), g.detector_arm_section_width_mm, g.detector_arm_section_height_mm,
    )
    v_len = active_z-float(riser_bottom[2])
    vertical = _box_vertices(
        0.5*(riser_bottom+riser_top), radial, tangent, _Z,
        g.detector_arm_section_depth_mm, g.detector_arm_section_width_mm,
        max(v_len, _EPS),
    )
    elbow = _box_vertices(
        riser_bottom, radial, tangent, _Z,
        1.8*g.detector_arm_section_depth_mm,
        1.8*g.detector_arm_section_width_mm,
        1.8*g.detector_arm_section_height_mm,
    )
    mount_plate = _box_vertices(
        mount_center, radial, tangent, _Z,
        g.detector_mount_plate_thickness_mm,
        g.detector_mount_plate_width_mm,
        g.detector_mount_plate_height_mm,
    )
    # Two small connector housings on the upper short end reproduce the
    # connector cluster visible in the manufacturer's mechanical drawing.
    connectors = tuple(
        _box_vertices(
            body_center + offset*tangent + (0.5*float(g.detector_body_height_mm)+2.0)*_Z,
            radial, tangent, _Z, 8.0, 13.0 if i == 0 else 8.0, 4.0,
        )
        for i, offset in enumerate((-9.0, 9.0))
    )

    scale_points = np.asarray([
        (axis[0] + radius*math.cos(t), axis[1] + radius*math.sin(t), z)
        for z in (scale_bottom, scale_top)
        for t in np.linspace(0.0, 2.0*math.pi, 48, endpoint=False)
    ], dtype=float)
    points = np.vstack((
        body, panel_corners, service_panel, frame_corners, active_corners,
        sensor_volume,
        mount_plate, *connectors, horizontal, vertical, elbow, scale_mount_vertices, scale_points,
        arm_start, arm_elbow, riser_bottom, riser_top, active_center,
    ))
    return DetectorAssembly(
        axis_point=axis.copy(), radial=radial, tangent=tangent,
        scale_radius_mm=radius, scale_bottom_z_mm=scale_bottom,
        scale_top_z_mm=scale_top, scale_center=scale_center,
        scale_mount_center=scale_mount_center, scale_mount_vertices=scale_mount_vertices,
        arm_start=arm_start, arm_elbow=arm_elbow, riser_top=riser_top,
        active_center=active_center,
        sample_to_active_distance_mm=sample_to_active_distance,
        front_center=front_center,
        front_panel_center=front_panel_center,
        rear_center=rear_center, body_center=body_center,
        body_vertices=body, front_panel_corners=panel_corners,
        service_panel_corners=service_panel,
        window_frame_corners=frame_corners, active_area_corners=active_corners,
        sensor_volume_vertices=sensor_volume,
        mount_plate_vertices=mount_plate, connector_vertices=connectors,
        horizontal_arm_vertices=horizontal, vertical_arm_vertices=vertical,
        elbow_vertices=elbow, extent_points=points,
    )


def validate_detector_geometry(g: "InstrumentGeometry") -> None:
    """Validate dimensions and prevent an impossible/inverted L bracket."""
    numeric_positive = (
        "detector_distance_mm", "detector_scale_height_mm", "detector_scale_gap_mm",
        "detector_scale_mount_depth_mm", "detector_scale_mount_width_mm",
        "detector_scale_mount_height_mm", "detector_scale_mount_embed_mm",
        "detector_body_height_mm", "detector_body_width_mm", "detector_body_depth_mm",
        "detector_matrix_size_mm", "detector_sensor_thickness_mm", "detector_matrix_recess_mm",
        "detector_window_frame_mm", "detector_arm_section_width_mm",
        "detector_arm_section_height_mm", "detector_arm_section_depth_mm",
        "detector_mount_plate_width_mm", "detector_mount_plate_height_mm",
        "detector_mount_plate_thickness_mm",
    )
    for name in numeric_positive:
        value = float(getattr(g, name))
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name}: размер должен быть положительным и конечным")
    if float(g.detector_matrix_recess_mm) >= float(g.detector_body_depth_mm):
        raise ValueError("Заглубление матрицы должно быть меньше глубины корпуса")
    if (float(g.detector_matrix_recess_mm) + float(g.detector_sensor_thickness_mm)
            >= float(g.detector_body_depth_mm)):
        raise ValueError("Заглубление и толщина сенсорного слоя не помещаются в глубину корпуса")
    if float(g.detector_matrix_size_mm) + 2.0*float(g.detector_window_frame_mm) >= min(
        float(g.detector_body_width_mm), float(g.detector_body_height_mm)
    ):
        raise ValueError("Окно матрицы с рамкой не помещается на передней панели")
    matrix_from_top = float(g.detector_matrix_center_from_top_mm)
    half_matrix = 0.5*float(g.detector_matrix_size_mm)
    frame_half = half_matrix + float(g.detector_window_frame_mm)
    if (not math.isfinite(matrix_from_top)
            or matrix_from_top <= frame_half
            or matrix_from_top >= float(g.detector_body_height_mm)-frame_half):
        raise ValueError(
            "Окно матрицы с рамкой должно целиком помещаться между верхним и нижним торцами корпуса"
        )
    if not math.isfinite(float(g.detector_arm_level_offset_mm)):
        raise ValueError("Высота крепления балки должна быть конечной")
    axis = np.array((g.omega_eccentricity_x_mm, g.omega_eccentricity_y_mm,
                    g.psi_axis_height_mm - g.ring_radius_mm), dtype=float)
    mount_depth = float(g.detector_scale_mount_depth_mm)
    mount_embed = float(g.detector_scale_mount_embed_mm)
    if mount_embed >= mount_depth:
        raise ValueError("Заглубление бокового крепления должно быть меньше его радиальной толщины")
    if mount_embed < 0.0:
        raise ValueError("Заглубление бокового крепления не может быть отрицательным")
    scale_radius = float(g.omega_stage_radius_mm)
    half_mount_width = 0.5*float(g.detector_scale_mount_width_mm)
    if half_mount_width >= scale_radius:
        raise ValueError("Ширина бокового крепления превышает допустимую хорду шкального цилиндра")
    cylinder_sagitta = scale_radius - math.sqrt(
        scale_radius*scale_radius-half_mount_width*half_mount_width
    )
    if mount_embed < cylinder_sagitta:
        raise ValueError(
            "Перекрытие бокового крепления недостаточно для контакта по всей ширине с цилиндром"
        )
    if float(g.detector_scale_mount_height_mm) < float(g.detector_arm_section_height_mm):
        raise ValueError("Боковое крепление должно быть не ниже высоты горизонтальной балки")
    if (abs(float(g.detector_arm_level_offset_mm))
            + 0.5*float(g.detector_scale_mount_height_mm)
            > 0.5*float(g.detector_scale_height_mm)):
        raise ValueError("Боковое крепление не помещается по высоте на нижнем цилиндре шкалы")
    if float(g.detector_distance_mm) <= (
        float(g.omega_stage_radius_mm) + mount_depth - mount_embed
        + float(g.detector_body_depth_mm) + float(g.detector_mount_plate_thickness_mm)
    ):
        raise ValueError("Детектор слишком близко к оси: радиальная консоль не имеет положительной длины")
    beam_z = float(g.psi_axis_height_mm - g.ring_radius_mm
                   + g.incident_beam_height_offset_mm + g.detector_vertical_offset_mm)
    stage_bottom = (g.psi_axis_height_mm - g.ring_radius_mm
                    - g.table_thickness_mm - g.omega_stage_top_clearance_mm
                    - g.omega_stage_height_mm)
    scale_top = stage_bottom - float(g.detector_scale_gap_mm)
    scale_bottom = scale_top - float(g.detector_scale_height_mm)
    scale_center_z = 0.5*(scale_top + scale_bottom)
    arm_z = scale_center_z + float(g.detector_arm_level_offset_mm)
    if beam_z <= arm_z + 0.5*float(g.detector_arm_section_height_mm):
        raise ValueError("Матрица должна располагаться выше горизонтальной балки Г-образной опоры")
    if abs(float(axis[1])) >= float(g.detector_distance_mm):
        raise ValueError("Поперечный эксцентриситет оси ω превышает радиус детекторной ступени")
    # The detector must stay on the +X side of the sample in the nominal
    # central-beam alignment configuration; a negative intersection would put
    # the sensor behind the sample while still satisfying y=0 algebraically.
    radial_x = math.sqrt(max(0.0, float(g.detector_distance_mm)**2-float(axis[1])**2))
    if float(axis[0]) + radial_x <= 0.0:
        raise ValueError("При заданном эксцентриситете детектор оказывается не на стороне +X от образца")
    # Construct once to catch any remaining geometric inconsistencies.
    detector_assembly_geometry(g)
