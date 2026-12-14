from __future__ import annotations

"""VTK renderer for the interactive instrument-kinematics 3D panel.

All coordinates originate in ``diffraction_geometry`` and the shared geometry
helpers in ``plotting``.  This module owns only scene assembly, VTK actors,
lighting, camera state and interaction-facing commands; it does not contain a
second kinematic model.
"""

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class InstrumentSceneData:
    """Geometry-only scene payload, independent of Qt and the VTK renderer."""

    solids: dict[str, tuple[np.ndarray, ...]]
    translucent: dict[str, tuple[np.ndarray, ...]]
    lines: dict[str, tuple[np.ndarray, ...]]
    markers: tuple[tuple[np.ndarray, str, float], ...]
    labels: tuple[tuple[np.ndarray, str, str], ...]
    bounds: tuple[float, float, float, float, float, float]
    caption: str
    initial_camera_direction: tuple[float, float, float]


def _polygon(points) -> np.ndarray:
    result = np.asarray(points, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < 3:
        raise ValueError("VTK scene polygon must have at least three 3D vertices")
    if not np.all(np.isfinite(result)):
        raise ValueError("VTK scene polygon contains non-finite coordinates")
    return result.copy()


def _line(points) -> np.ndarray:
    result = np.asarray(points, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or len(result) < 2:
        raise ValueError("VTK scene line must contain at least two 3D points")
    if not np.all(np.isfinite(result)):
        raise ValueError("VTK scene line contains non-finite coordinates")
    return result.copy()


def build_instrument_scene_data(geometry, theme: str = "light") -> InstrumentSceneData:
    """Build exact render primitives from the shared, validated instrument model.

    The 3D presentation deliberately follows the established Matplotlib scene:
    it retains the same physical parts, reference paths, monochromator rays,
    finite beam envelopes and detector assembly.  No display-only geometry is
    fed back into the domain model.
    """
    from dataclasses import replace

    from roc_mcs.diffraction_geometry.instrument_kinematics import (
        arm_endpoints, incident_beam_point, nominal_points, omega_stage_bounds,
        ring_paths, sample_vertices, state, table_vertices, transform_points,
    )
    from roc_mcs.gui.instrument_kinematics.plotting import (
        BOX_FACES, _beam_envelope_extent_points, _beam_envelope_for,
        _detector_front_panel_frame_faces, _detector_geometry,
        _monochromator_extent_points, _plot_theme, _silicon_monochromator_trace,
        _psi_sample_locus,
    )

    geometry.validate()
    style = _plot_theme(theme)
    q = nominal_points(geometry)
    st = state(geometry)
    table = transform_points(table_vertices(geometry), geometry)
    specimen = transform_points(sample_vertices(geometry), geometry)
    ring_paths_now = tuple(transform_points(path, geometry) for path in ring_paths(geometry))

    solids: dict[str, list[np.ndarray]] = {
        "ring_face": [], "table": [], "sample": [], "detector_scale": [],
        "detector_metal": [], "detector_body": [], "detector_face": [],
        "detector_glass": [], "monochromator": [],
    }
    translucent: dict[str, list[np.ndarray]] = {"beam": [], "kalpha2": [], "sensor": []}
    lines: dict[str, list[np.ndarray]] = {
        "housing": [], "psi": [], "arm": [], "omega": [], "beam": [],
        "kalpha2": [], "detector_metal": [], "monochromator": [], "muted": [],
    }
    markers: list[tuple[np.ndarray, str, float]] = []
    labels: list[tuple[np.ndarray, str, str]] = []

    def add_solid(material: str, points) -> None:
        solids[material].append(_polygon(points))

    def add_translucent(material: str, points) -> None:
        translucent[material].append(_polygon(points))

    def add_line(material: str, points) -> None:
        lines[material].append(_line(points))

    def add_box(material: str, vertices, *, skip_faces=()) -> None:
        vertices = np.asarray(vertices, dtype=float)
        if vertices.shape != (8, 3):
            raise ValueError(f"Expected 8 box vertices for {material}, got {vertices.shape}")
        for face_id, face in enumerate(BOX_FACES):
            if face_id not in skip_faces:
                add_solid(material, vertices[list(face)])

    # Receiving ring: cylindrical walls and both annular end faces, using the
    # same basis and dimensions as the established 3D view.
    ring_u = q["psi_axis_direction"]
    ring_v = q["table_width_axis"]
    ring_center = q["ring_center"]
    theta = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    outer = float(geometry.ring_radius_mm)
    inner = outer - float(geometry.ring_radial_width_mm)
    half_t = 0.5 * float(geometry.ring_axial_thickness_mm)
    for radius in (outer, inner):
        for index, angle in enumerate(theta):
            next_angle = theta[(index + 1) % len(theta)]

            def ring_point(a, axial):
                return ring_center + axial * ring_u + radius * (
                    math.cos(a) * np.asarray((0.0, 0.0, 1.0)) + math.sin(a) * ring_v
                )

            face = np.asarray((
                ring_point(angle, -half_t), ring_point(next_angle, -half_t),
                ring_point(next_angle, half_t), ring_point(angle, half_t),
            ))
            add_solid("ring_face", transform_points(face, geometry))
    for axial in (-half_t, half_t):
        for index, angle in enumerate(theta):
            next_angle = theta[(index + 1) % len(theta)]

            def annulus_point(a, radius):
                return ring_center + axial * ring_u + radius * (
                    math.cos(a) * np.asarray((0.0, 0.0, 1.0)) + math.sin(a) * ring_v
                )

            face = np.asarray((
                annulus_point(angle, inner), annulus_point(next_angle, inner),
                annulus_point(next_angle, outer), annulus_point(angle, outer),
            ))
            add_solid("ring_face", transform_points(face, geometry))

    # Main support surfaces.  The specimen underside is coincident with the
    # tabletop and is intentionally omitted to prevent z-fighting.
    add_box("table", table)
    add_box("sample", specimen, skip_faces=(0,))

    # Open cylindrical omega-stage envelope: no fictitious top cap or hidden
    # pivot is introduced.  It remains a visual envelope, not a solid part.
    omega_center = q["omega_axis_point"]
    stage_radius = float(geometry.omega_stage_radius_mm)
    seat_z = float(q["sample_seat"][2])
    stage_top = seat_z - geometry.table_thickness_mm - geometry.omega_stage_top_clearance_mm
    stage_bottom = stage_top - geometry.omega_stage_height_mm
    cylinder_angles = np.linspace(0.0, 2.0 * math.pi, 128)
    circle = np.column_stack((
        omega_center[0] + stage_radius * np.cos(cylinder_angles),
        omega_center[1] + stage_radius * np.sin(cylinder_angles),
    ))
    add_line("housing", np.column_stack((circle, np.full(len(circle), stage_bottom))))
    add_line("housing", np.column_stack((circle, np.full(len(circle), stage_top))))
    for angle in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False):
        x = omega_center[0] + stage_radius * math.cos(angle)
        y = omega_center[1] + stage_radius * math.sin(angle)
        add_line("housing", ((x, y, stage_bottom), (x, y, stage_top)))

    # Actual sample-centre locus and axis references; the dashed locus is a
    # kinematic trace, not a physical bar or suspension.
    psi_locus = _psi_sample_locus(geometry)
    add_line("psi", psi_locus)
    psi_reference = state(replace(geometry, psi_deg=0.0)).sample_center
    markers.append((psi_reference, "psi", 2.1))
    endpoints = arm_endpoints(geometry)
    add_line("arm", endpoints)
    for point in endpoints:
        markers.append((point, "arm", 2.8))
    if geometry.specimen_position_radius_mm > 1.0e-9:
        markers.append((st.sample_seat, "muted", 2.2))

    omega_extent = max(
        0.72 * geometry.omega_stage_height_mm,
        0.62 * geometry.ring_radius_mm,
        28.0,
    )
    psi_extent = max(0.62 * geometry.ring_radius_mm, 28.0)
    omega_axis = np.asarray((
        st.omega_axis_point + (0.0, 0.0, -omega_extent),
        st.omega_axis_point + (0.0, 0.0, omega_extent),
    ))
    psi_axis = np.asarray((
        st.psi_axis_point - psi_extent * st.psi_axis_direction,
        st.psi_axis_point + psi_extent * st.psi_axis_direction,
    ))
    add_line("omega", omega_axis)
    add_line("psi", psi_axis)
    labels.extend((
        (omega_axis[1], "ω · LAB Z", "omega"),
        (psi_axis[1], f"ψ · LAB {math.degrees(math.atan2(st.psi_axis_direction[1], st.psi_axis_direction[0])):+.1f}°", "psi"),
    ))

    # Monochromator, finite Kα envelopes and wavelength-resolved rays are the
    # exact outputs of the existing Bragg/beam-envelope calculation modules.
    beam_point = incident_beam_point(geometry)
    monochromator_trace = _silicon_monochromator_trace(geometry)
    beam_envelope = _beam_envelope_for(geometry, monochromator_trace)
    optical_points = np.empty((0, 3), dtype=float)
    beam_points = np.empty((0, 3), dtype=float)
    if monochromator_trace is None:
        beam_span = max(1.7 * geometry.ring_to_sample_mm, 180.0)
        beam_start = np.asarray((-beam_span, 0.0, beam_point[2]), dtype=float)
        add_line("beam", (beam_start, beam_point))
        beam_points = np.vstack((beam_start, beam_point))
        labels.append((beam_point, "kᵢ · +X", "beam"))
    else:
        trace = monochromator_trace
        add_box("monochromator", trace.crystal_vertices)
        mono_rays = (
            (trace.source_point, trace.reflection_point_kalpha1, "beam"),
            (trace.source_point, trace.reflection_point_kalpha2, "kalpha2"),
            (trace.reflection_point_kalpha1, trace.exit_endpoint_kalpha1, "beam"),
            (trace.reflection_point_kalpha2, trace.exit_endpoint_kalpha2, "kalpha2"),
        )
        for start, end, material in mono_rays:
            add_line(material, (start, end))
        markers.append((trace.source_point, "beam", 3.8))
        markers.extend((
            (trace.reflection_point_kalpha1, "beam", 2.2),
            (trace.reflection_point_kalpha2, "kalpha2", 2.2),
        ))
        labels.extend((
            (trace.source_point, "Mo · условный фокус", "beam"),
            (trace.reflection_point_kalpha1, "Kα₁", "beam"),
            (trace.reflection_point_kalpha2, "Kα₂", "kalpha2"),
        ))
        optical_parts = [
            _monochromator_extent_points(trace),
            _beam_envelope_extent_points(beam_envelope),
        ]
        optical_points = np.vstack([part for part in optical_parts if len(part)])

    # Finite volume envelopes: exit plane, sample plane, side rays and detector
    # plane are the surfaces returned by build_beam_envelope(), not an arbitrary
    # cone/beam approximation.  The incidence decal offset is visual-only.
    if beam_envelope is not None:
        for branch, material in zip(beam_envelope.branches, ("beam", "kalpha2")):
            surfaces = [branch.exit_corners]
            if len(branch.sample_plane_polygon) >= 3:
                surfaces.append(branch.sample_plane_polygon)
            if len(branch.sample_edge_rays) == 4:
                for index in range(4):
                    nxt = (index + 1) % 4
                    surfaces.append(np.asarray((
                        branch.exit_corners[index], branch.exit_corners[nxt],
                        branch.sample_edge_rays[nxt], branch.sample_edge_rays[index],
                    )))
            if len(branch.detector_polygon) >= 3:
                surfaces.append(branch.detector_polygon)
            for surface in surfaces:
                add_translucent(material, surface)
            if len(branch.sample_edge_rays) == 4:
                for start, end in zip(branch.exit_corners, branch.sample_edge_rays):
                    add_line(material, (start, end))
            for polygon in (branch.exit_corners, branch.sample_plane_polygon, branch.detector_polygon):
                if len(polygon) >= 3:
                    add_line(material, np.vstack((polygon, polygon[0])))
            for _face_id, polygon, normal in branch.specimen_face_patches:
                add_translucent(material, np.asarray(polygon) + 0.05 * np.asarray(normal))

    # Detector assembly is a separate kinematic object around LAB Z. Every
    # supporting block and sensor surface uses detector_assembly_geometry().
    detector = _detector_geometry(geometry)
    detector_points = np.empty((0, 3), dtype=float)
    if detector is not None:
        theta_d = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
        c = detector.axis_point
        r = detector.scale_radius_mm
        z0, z1 = detector.scale_bottom_z_mm, detector.scale_top_z_mm
        low = np.column_stack((c[0] + r * np.cos(theta_d), c[1] + r * np.sin(theta_d), np.full_like(theta_d, z0)))
        high = np.column_stack((c[0] + r * np.cos(theta_d), c[1] + r * np.sin(theta_d), np.full_like(theta_d, z1)))
        for index in range(len(theta_d)):
            nxt = (index + 1) % len(theta_d)
            add_solid("detector_scale", (low[index], low[nxt], high[nxt], high[index]))
        add_solid("detector_scale", high)
        add_solid("detector_scale", low[::-1])

        add_box("detector_metal", detector.scale_mount_vertices)
        add_box("detector_metal", detector.horizontal_arm_vertices)
        add_box("detector_metal", detector.vertical_arm_vertices)
        add_box("detector_metal", detector.elbow_vertices)
        add_box("detector_metal", detector.mount_plate_vertices)
        add_box("detector_body", detector.body_vertices, skip_faces=(0,))
        for face in _detector_front_panel_frame_faces(detector):
            add_solid("detector_face", face)
        add_solid("detector_body", detector.service_panel_corners)
        frame = np.asarray(detector.window_frame_corners, dtype=float)
        active = np.asarray(detector.active_area_corners, dtype=float)
        for index in range(4):
            nxt = (index + 1) % 4
            add_solid("detector_metal", (frame[index], frame[nxt], active[nxt], active[index]))
        sensor_vertices = np.asarray(detector.sensor_volume_vertices, dtype=float)
        for face in BOX_FACES:
            add_translucent("sensor", sensor_vertices[list(face)])
        add_solid("detector_glass", active)
        for connector in detector.connector_vertices:
            add_box("detector_metal", connector)
        half_y = 0.5 * geometry.detector_body_width_mm - 6.0
        half_z = 0.5 * geometry.detector_body_height_mm - 6.0
        screw_points = [
            detector.front_panel_center + sy * half_y * detector.tangent + sz * half_z * np.asarray((0.0, 0.0, 1.0))
            for sy in (-1, 1) for sz in (-1, 1)
        ]
        markers.extend((point, "detector_metal", 1.5) for point in screw_points)
        # Engraved graduations on the top rim, consistent with the 2D scale.
        z_tick = detector.scale_top_z_mm + 0.02
        for degree in range(0, 360, 5):
            angle = math.radians(degree)
            length = (0.11 if degree % 15 == 0 else 0.055) * r
            p0 = c + np.asarray(((r - length) * math.cos(angle), (r - length) * math.sin(angle), z_tick - c[2]))
            p1 = c + np.asarray((r * math.cos(angle), r * math.sin(angle), z_tick - c[2]))
            add_line("detector_metal", (p0, p1))
        detector_points = np.asarray(detector.extent_points, dtype=float)
        labels.append((detector.active_center, "AdvaPIX TPX3 · CdTe", "detector_metal"))

    # Include all visible geometry in the same bounds calculation as the
    # existing Matplotlib scene, including the schematic omega-stage envelope.
    all_parts = [
        np.vstack(ring_paths_now), table, specimen, endpoints, psi_locus,
        beam_points, beam_point.reshape(1, 3), optical_points, detector_points,
    ]
    all_parts = [part for part in all_parts if np.asarray(part).size]
    all_points = np.vstack(all_parts)
    low = np.min(all_points, axis=0)
    high = np.max(all_points, axis=0)
    housing_low = np.asarray((omega_center[0] - stage_radius, omega_center[1] - stage_radius, stage_bottom))
    housing_high = np.asarray((omega_center[0] + stage_radius, omega_center[1] + stage_radius, stage_top))
    low = np.minimum(low, housing_low)
    high = np.maximum(high, housing_high)
    span = max(float(np.max(high - low)), 80.0)
    midpoint = 0.5 * (low + high)
    padding = 0.10 * span
    low = midpoint - 0.5 * span - padding
    high = midpoint + 0.5 * span + padding
    bounds = (float(low[0]), float(high[0]), float(low[1]), float(high[1]), float(low[2]), float(high[2]))

    # Human-readable scene caption. Coordinates and values are directly from
    # the validated model and optical trace; this text is informative only.
    caption = (
        f"βψ={geometry.psi_bearing_deg:+.2f}°  ·  ω={geometry.omega_deg:+.2f}°  ·  "
        f"ψ={geometry.psi_deg:+.2f}°\n"
        f"Пучок: ΔZ={geometry.incident_beam_height_offset_mm:+.2f} мм  ·  LAB +X"
    )
    if monochromator_trace is not None:
        from roc_mcs.diffraction_geometry.silicon_monochromator import format_silicon_hkl
        caption += (
            f"\nSi({format_silicon_hkl(monochromator_trace.hkl)}), "
            f"α={monochromator_trace.asymmetry_deg:+.2f}°; "
            f"roll={monochromator_trace.roll_deg:+.1f}°"
        )
    if detector is not None:
        caption += (
            f"\nAdvaPIX TPX3: γD={geometry.detector_angle_deg:+.2f}°; "
            f"r={geometry.detector_distance_mm:.1f} мм; "
            f"CdTe={geometry.detector_sensor_thickness_mm:.1f} мм"
        )

    initial_direction = (-2.1, -1.6, 1.5) if geometry.detector_enabled else (1.7, -2.3, 1.6)
    return InstrumentSceneData(
        solids={key: tuple(value) for key, value in solids.items()},
        translucent={key: tuple(value) for key, value in translucent.items()},
        lines={key: tuple(value) for key, value in lines.items()},
        markers=tuple(markers), labels=tuple(labels), bounds=bounds,
        caption=caption, initial_camera_direction=initial_direction,
    )


def _vtk_modules():
    """Import the minimal VTK rendering surface lazily."""
    try:
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkPolyDataNormals
        from vtkmodules.vtkRenderingCore import (
            vtkActor, vtkBillboardTextActor3D, vtkPolyDataMapper,
            vtkRenderer, vtkTextActor,
        )
        from vtkmodules.vtkRenderingAnnotation import vtkCubeAxesActor
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
        from vtkmodules.vtkRenderingAnnotation import vtkAxesActor
        return locals()
    except Exception as exc:  # pragma: no cover - depends on installation
        raise RuntimeError(
            "Для интерактивной 3D-сцены требуется VTK с модулем vtkmodules.qt "
            "и Qt 6. Установите совместимую сборку vtk в используемое окружение."
        ) from exc


def _rgb(hex_color: str) -> tuple[float, float, float]:
    value = str(hex_color).lstrip("#")
    if len(value) != 6:
        return (0.5, 0.5, 0.5)
    return tuple(int(value[index:index + 2], 16) / 255.0 for index in (0, 2, 4))


class InstrumentKinematicsVTKScene:
    """Transactional VTK scene with persistent, scale-aware camera controls."""

    def __init__(self, render_window, interactor, geometry, theme: str = "light"):
        self._vtk = _vtk_modules()
        self._render_window = render_window
        self._interactor = interactor
        self._renderer = self._vtk["vtkRenderer"]()
        self._render_window.AddRenderer(self._renderer)
        self._renderer.SetUseDepthPeeling(1)
        self._renderer.SetMaximumNumberOfPeels(100)
        self._renderer.SetOcclusionRatio(0.05)
        self._actors: list[Any] = []
        self._scene_data: InstrumentSceneData | None = None
        self._geometry = None
        self._theme = "light"
        self._axes_widget = None
        self._cube_axes = None
        self._caption_actor = None
        self._initial_camera_direction = (1.7, -2.3, 1.6)
        self._camera_state = None

        # Small orientation triad is an independent VTK widget. It never
        # intercepts scene navigation and remains in the same LAB convention.
        try:
            axes = self._vtk["vtkAxesActor"]()
            axes.SetTotalLength(1.0, 1.0, 1.0)
            axes.SetShaftTypeToCylinder()
            axes.SetCylinderRadius(0.025)
            widget = self._vtk["vtkOrientationMarkerWidget"]()
            widget.SetOrientationMarker(axes)
            widget.SetInteractor(interactor)
            widget.SetViewport(0.82, 0.02, 0.98, 0.18)
            widget.SetEnabled(1)
            widget.InteractiveOff()
            self._axes_widget = widget
        except Exception:
            self._axes_widget = None

        prepared = self.prepare(geometry, theme)
        self.commit(prepared, preserve_camera=False)

    @property
    def renderer(self):
        return self._renderer

    def prepare(self, geometry, theme: str | None = None):
        """Build all numerical primitives and VTK actors without changing the live scene."""
        theme_key = str(theme or self._theme).strip().lower()
        if theme_key not in {"light", "dark"}:
            theme_key = "light"
        data = build_instrument_scene_data(geometry, theme_key)
        from roc_mcs.gui.instrument_kinematics.plotting import _plot_theme
        colors = _plot_theme(theme_key)
        actors = []
        material_colors = {"monochromator": "mono"}
        for material, polygons in data.solids.items():
            if polygons:
                color_key = material_colors.get(material, material)
                actors.append(self._poly_actor(
                    polygons, colors.get(color_key, colors["muted"]), opacity=1.0,
                    ambient=0.24, diffuse=0.72, specular=0.16,
                ))
        opacity = {"beam": 0.11, "kalpha2": 0.11, "sensor": 0.42}
        for material, polygons in data.translucent.items():
            if polygons:
                color = colors.get(material, colors["beam"])
                actors.append(self._poly_actor(
                    polygons, color, opacity=opacity[material],
                    ambient=0.55, diffuse=0.40, specular=0.02,
                ))
        line_width = {
            "housing": 1.0, "psi": 1.55, "arm": 2.2, "omega": 1.55,
            "beam": 1.65, "kalpha2": 1.55, "detector_metal": 1.0,
            "monochromator": 1.45, "muted": 1.0,
        }
        for material, paths in data.lines.items():
            if paths:
                actors.append(self._line_actor(
                    paths, colors.get(material, colors["muted"]),
                    width=line_width.get(material, 1.0), opacity=0.94,
                ))
        for point, material, radius in data.markers:
            color = colors.get(material, colors["muted"])
            actors.append(self._sphere_actor(point, radius, color))
        for point, label, material in data.labels:
            actors.append(self._label_actor(
                point, label, colors.get(material, colors["text"]),
                font_size=13,
            ))

        # A 2D overlay keeps the explanatory text legible without moving with
        # the camera or consuming physical scene bounds.
        caption = self._vtk["vtkTextActor"]()
        caption.SetInput(data.caption)
        caption.SetDisplayPosition(12, 12)
        caption.GetTextProperty().SetFontSize(12)
        caption.GetTextProperty().SetColor(*_rgb(colors["muted"]))
        caption.GetTextProperty().SetFontFamilyToArial()
        caption.GetTextProperty().SetLineSpacing(1.1)
        actors.append(caption)

        cube_axes = self._vtk["vtkCubeAxesActor"]()
        cube_axes.SetBounds(*data.bounds)
        cube_axes.SetXTitle("X, мм")
        cube_axes.SetYTitle("Y, мм")
        cube_axes.SetZTitle("Z, мм")
        cube_axes.SetFlyModeToClosestTriad()
        cube_axes.SetCamera(self._renderer.GetActiveCamera())
        cube_axes.GetTitleTextProperty(0).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetTitleTextProperty(1).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetTitleTextProperty(2).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetLabelTextProperty(0).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetLabelTextProperty(1).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetLabelTextProperty(2).SetColor(*_rgb(colors["muted"]))
        cube_axes.GetXAxesLinesProperty().SetColor(*_rgb(colors["border"]))
        cube_axes.GetYAxesLinesProperty().SetColor(*_rgb(colors["border"]))
        cube_axes.GetZAxesLinesProperty().SetColor(*_rgb(colors["border"]))
        cube_axes.SetGridLineLocation(cube_axes.VTK_GRID_LINES_FURTHEST)
        cube_axes.SetInertia(0)
        actors.append(cube_axes)
        return {
            "geometry": geometry, "theme": theme_key, "data": data,
            "actors": actors, "cube_axes": cube_axes,
            "caption": caption,
        }

    def commit(self, prepared, *, preserve_camera: bool = True) -> None:
        """Atomically replace the actor set, rolling back if rendering fails.

        The old actors remain attached but hidden until the new scene has been
        rendered successfully.  This avoids both a blank scene on failure and
        a one-frame overlap/z-fighting while the replacement is prepared.
        """
        if not prepared or not isinstance(prepared, dict):
            raise TypeError("VTK scene preparation payload is invalid")

        old_actors = list(self._actors)
        old_visibility = [(actor, int(actor.GetVisibility())) for actor in old_actors]
        old_camera = self._capture_camera_state() if self._scene_data is not None else None
        old_scene = (
            self._scene_data, self._geometry, self._theme, self._cube_axes,
            self._caption_actor, self._initial_camera_direction,
        )
        old_background = tuple(self._renderer.GetBackground())
        new_actors = list(prepared["actors"])
        added = []
        try:
            for actor in old_actors:
                actor.SetVisibility(0)
            for actor in new_actors:
                if actor is prepared["caption"]:
                    self._renderer.AddActor2D(actor)
                else:
                    self._renderer.AddActor(actor)
                added.append(actor)

            self._actors = new_actors
            self._scene_data = prepared["data"]
            self._geometry = prepared["geometry"]
            self._theme = prepared["theme"]
            self._cube_axes = prepared["cube_axes"]
            self._caption_actor = prepared["caption"]
            self._initial_camera_direction = self._scene_data.initial_camera_direction
            self._renderer.SetBackground(*_rgb(self._get_theme_color("canvas")))

            if preserve_camera and old_camera is not None:
                self._restore_camera_state(old_camera, self._scene_data.bounds)
            else:
                self._set_initial_camera()
            self._render_window.Render()
        except Exception:
            for actor in added:
                try:
                    self._renderer.RemoveActor(actor)
                except Exception:
                    pass
            (
                self._scene_data, self._geometry, self._theme, self._cube_axes,
                self._caption_actor, self._initial_camera_direction,
            ) = old_scene
            self._actors = old_actors
            self._renderer.SetBackground(*old_background)
            for actor, visibility in old_visibility:
                try:
                    actor.SetVisibility(visibility)
                except Exception:
                    pass
            if old_camera is not None and self._scene_data is not None:
                self._restore_camera_state(old_camera, self._scene_data.bounds)
            try:
                self._render_window.Render()
            except Exception:
                pass
            raise

        # The replacement has made it through a render. Removing the hidden
        # previous actors is now a non-rendering cleanup operation.
        for actor in old_actors:
            self._renderer.RemoveActor(actor)

    def update_geometry(self, geometry) -> None:
        self.commit(self.prepare(geometry, self._theme), preserve_camera=True)

    def apply_theme(self, theme: str) -> None:
        self.commit(self.prepare(self._geometry, theme), preserve_camera=True)

    def _get_theme_color(self, key: str) -> str:
        from roc_mcs.gui.instrument_kinematics.plotting import _plot_theme
        return _plot_theme(self._theme)[key]

    def _poly_actor(self, polygons, color: str, *, opacity=1.0,
                    ambient=0.22, diffuse=0.74, specular=0.12):
        vtk = self._vtk
        points = vtk["vtkPoints"]()
        cells = vtk["vtkCellArray"]()
        for polygon in polygons:
            points_in_cell = []
            for point in polygon:
                points_in_cell.append(points.InsertNextPoint(*map(float, point)))
            cells.InsertNextCell(len(points_in_cell))
            for point_id in points_in_cell:
                cells.InsertCellPoint(point_id)
        polydata = vtk["vtkPolyData"]()
        polydata.SetPoints(points)
        polydata.SetPolys(cells)
        normals = vtk["vtkPolyDataNormals"]()
        normals.SetInputData(polydata)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.SplittingOff()
        normals.Update()
        mapper = vtk["vtkPolyDataMapper"]()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtk["vtkActor"]()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*_rgb(color))
        prop.SetOpacity(float(opacity))
        prop.SetAmbient(float(ambient))
        prop.SetDiffuse(float(diffuse))
        prop.SetSpecular(float(specular))
        prop.SetSpecularPower(24.0)
        prop.SetInterpolationToPhong()
        prop.BackfaceCullingOff()
        prop.FrontfaceCullingOff()
        return actor

    def _line_actor(self, paths, color: str, *, width=1.0, opacity=1.0):
        points = self._vtk["vtkPoints"]()
        cells = self._vtk["vtkCellArray"]()
        for path in paths:
            ids = [points.InsertNextPoint(*map(float, point)) for point in path]
            cells.InsertNextCell(len(ids))
            for point_id in ids:
                cells.InsertCellPoint(point_id)
        polydata = self._vtk["vtkPolyData"]()
        polydata.SetPoints(points)
        polydata.SetLines(cells)
        mapper = self._vtk["vtkPolyDataMapper"]()
        mapper.SetInputData(polydata)
        actor = self._vtk["vtkActor"]()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*_rgb(color))
        prop.SetLineWidth(float(width))
        prop.SetOpacity(float(opacity))
        prop.SetRenderLinesAsTubes(True)
        prop.SetLighting(False)
        return actor

    def _sphere_actor(self, point, radius: float, color: str):
        source = self._vtk["vtkSphereSource"]()
        source.SetCenter(*map(float, point))
        source.SetRadius(max(0.15, float(radius)))
        source.SetThetaResolution(16)
        source.SetPhiResolution(12)
        mapper = self._vtk["vtkPolyDataMapper"]()
        mapper.SetInputConnection(source.GetOutputPort())
        actor = self._vtk["vtkActor"]()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*_rgb(color))
        actor.GetProperty().SetAmbient(0.30)
        actor.GetProperty().SetDiffuse(0.70)
        return actor

    def _label_actor(self, point, label: str, color: str, *, font_size=12):
        actor = self._vtk["vtkBillboardTextActor3D"]()
        actor.SetInput(str(label))
        actor.SetPosition(*map(float, point))
        prop = actor.GetTextProperty()
        prop.SetFontFamilyToArial()
        prop.SetFontSize(int(font_size))
        prop.SetColor(*_rgb(color))
        prop.SetBold(False)
        prop.SetShadow(False)
        return actor

    def _set_initial_camera(self, *, preserve_projection: bool = False):
        camera = self._renderer.GetActiveCamera()
        parallel_projection = bool(camera.GetParallelProjection())
        bounds = self._scene_data.bounds
        low = np.asarray((bounds[0], bounds[2], bounds[4]), dtype=float)
        high = np.asarray((bounds[1], bounds[3], bounds[5]), dtype=float)
        focal = 0.5 * (low + high)
        span = max(float(np.linalg.norm(high - low)), 1.0)
        direction = np.asarray(self._initial_camera_direction, dtype=float)
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        camera.SetFocalPoint(*map(float, focal))
        camera.SetPosition(*map(float, focal + direction * (span * 1.85)))
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.SetViewAngle(30.0)
        if preserve_projection and parallel_projection:
            camera.ParallelProjectionOn()
            camera.SetParallelScale(max(span * 0.50, 1.0))
        else:
            camera.ParallelProjectionOff()
        self._renderer.ResetCameraClippingRange()

    def _capture_camera_state(self):
        camera = self._renderer.GetActiveCamera()
        position = np.asarray(camera.GetPosition(), dtype=float)
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        direction = position - focal
        distance = max(float(np.linalg.norm(direction)), 1e-9)
        direction /= distance
        bounds = self._scene_data.bounds
        low = np.asarray((bounds[0], bounds[2], bounds[4]), dtype=float)
        high = np.asarray((bounds[1], bounds[3], bounds[5]), dtype=float)
        extents = np.maximum(high - low, 1.0e-9)
        span = max(float(np.linalg.norm(extents)), 1.0)
        return {
            "direction": direction,
            "view_up": np.asarray(camera.GetViewUp(), dtype=float),
            "distance_ratio": distance / span,
            "view_angle": float(camera.GetViewAngle()),
            "parallel": bool(camera.GetParallelProjection()),
            "parallel_scale_ratio": float(camera.GetParallelScale()) / span,
            # Preserve a deliberate pan when geometry is recomputed. Fractions
            # may lie outside [0, 1]; that is valid for a user-panned camera.
            "focal_fraction": (focal - low) / extents,
        }

    def _restore_camera_state(self, state, bounds):
        camera = self._renderer.GetActiveCamera()
        low = np.asarray((bounds[0], bounds[2], bounds[4]), dtype=float)
        high = np.asarray((bounds[1], bounds[3], bounds[5]), dtype=float)
        extents = np.maximum(high - low, 1.0e-9)
        fraction = state.get("focal_fraction")
        focal = (low + np.asarray(fraction, dtype=float) * extents
                 if fraction is not None else 0.5 * (low + high))
        span = max(float(np.linalg.norm(high - low)), 1.0)
        distance = max(1e-6, state["distance_ratio"] * span)
        direction = np.asarray(state["direction"], dtype=float)
        camera.SetFocalPoint(*map(float, focal))
        camera.SetPosition(*map(float, focal + direction * distance))
        camera.SetViewUp(*map(float, state["view_up"]))
        camera.SetViewAngle(state["view_angle"])
        if state["parallel"]:
            camera.ParallelProjectionOn()
            camera.SetParallelScale(max(1e-6, state["parallel_scale_ratio"] * span))
        else:
            camera.ParallelProjectionOff()
        self._renderer.ResetCameraClippingRange()

    def fit_view(self) -> None:
        if self._scene_data is None:
            return
        self._set_initial_camera(preserve_projection=True)
        self._render_window.Render()

    def set_camera_axis(self, axis: str, polarity: int = 1) -> None:
        axis = str(axis).lower()
        if axis not in {"x", "y", "z"}:
            raise ValueError("Camera axis must be x, y or z")
        camera = self._renderer.GetActiveCamera()
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        position = np.asarray(camera.GetPosition(), dtype=float)
        distance = max(float(np.linalg.norm(position - focal)), 1e-6)
        direction = np.zeros(3, dtype=float)
        direction[{"x": 0, "y": 1, "z": 2}[axis]] = 1.0 if int(polarity) >= 0 else -1.0
        world_up = np.asarray((0.0, 1.0, 0.0) if axis == "z" else (0.0, 0.0, 1.0))
        camera.SetPosition(*map(float, focal + direction * distance))
        camera.SetViewUp(*map(float, world_up))
        camera.OrthogonalizeViewUp()
        self._renderer.ResetCameraClippingRange()
        self._render_window.Render()

    def set_isometric_view(self) -> None:
        self._set_initial_camera(preserve_projection=True)
        self._render_window.Render()

    def set_projection(self, perspective: bool) -> None:
        camera = self._renderer.GetActiveCamera()
        if perspective:
            camera.ParallelProjectionOff()
        else:
            distance = max(float(np.linalg.norm(
                np.asarray(camera.GetPosition()) - np.asarray(camera.GetFocalPoint())
            )), 1e-6)
            camera.ParallelProjectionOn()
            camera.SetParallelScale(distance * math.tan(math.radians(camera.GetViewAngle()) * 0.5))
        self._renderer.ResetCameraClippingRange()
        self._render_window.Render()

    def finalize(self) -> None:
        """Release the orientation widget and render resources on widget teardown."""
        if self._axes_widget is not None:
            try:
                self._axes_widget.SetEnabled(0)
                self._axes_widget.SetInteractor(None)
            except Exception:
                pass
            self._axes_widget = None
        for actor in self._actors:
            self._renderer.RemoveActor(actor)
        self._actors.clear()
        self._scene_data = None
        self._geometry = None
