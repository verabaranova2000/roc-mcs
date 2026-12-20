"""Compact specimen-orientation VTK panel for Crystal Mechanics MDI window C.

The visual style intentionally follows the specimen-detail inset in
``instrument_kinematics.vtk_scene``: translucent sample body, restrained cut
planes, crisp silhouette and one compact caption.  It is an embedded scene,
not a top-level window and not a second application.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class _Preview:
    dimensions_mm: tuple[float, float, float]
    body_to_crystal: np.ndarray
    load_face: str
    pressure_mpa: float
    cut_normal_body: np.ndarray | None = None
    cut_label: str = ""
    reflection_label: str = ""
    reference_direction_body: np.ndarray | None = None
    reference_label: str = ""
    reflection_polygons_body: tuple[np.ndarray, ...] = ()
    body_to_lab: np.ndarray | None = None
    cell_geometry: Any = None




def support_plate_bounds(dimensions_mm, load_face: str, thickness_mm: float):
    """Return a thin support plate directly outside the face opposite the load."""
    dims = np.asarray(dimensions_mm, dtype=float)
    face = str(load_face).lower()
    thickness = float(thickness_mm)
    if (dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0.0)
            or face not in {f"{axis}{sign}" for axis in "xyz" for sign in "+-"}
            or not math.isfinite(thickness) or thickness <= 0.0):
        raise ValueError("Некорректные размеры, грань нагрузки или толщина опорной площадки")
    half = 0.5 * dims
    low = -half * 1.06
    high = half * 1.06
    axis = "xyz".index(face[0])
    support_sign = -1.0 if face[1] == "+" else 1.0
    if support_sign > 0.0:
        low[axis], high[axis] = half[axis], half[axis] + thickness
    else:
        low[axis], high[axis] = -half[axis] - thickness, -half[axis]
    return (float(low[0]), float(high[0]),
            float(low[1]), float(high[1]),
            float(low[2]), float(high[2]))


def support_plate_center(dimensions_mm, load_face: str, thickness_mm: float):
    """Return the centre of the local support plate in specimen Body coordinates."""
    dims = np.asarray(dimensions_mm, dtype=float)
    bounds = support_plate_bounds(dims, load_face, thickness_mm)
    center = np.zeros(3, dtype=float)
    axis = "xyz".index(str(load_face).lower()[0])
    center[axis] = 0.5 * (bounds[2 * axis] + bounds[2 * axis + 1])
    return center


class SpecimenOrientationScene:
    """Small, continuously updated orientation scene embedded in workspace C."""

    def __init__(self, render_window, interactor, *, theme: str = "light"):
        import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
        from vtkmodules.vtkRenderingCore import vtkRenderer
        from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
        from vtkmodules.vtkRenderingAnnotation import vtkAxesActor

        self._render_window = render_window
        self._interactor = interactor
        self.theme = "dark" if str(theme).lower() == "dark" else "light"
        self._renderer = vtkRenderer()
        self._render_window.AddRenderer(self._renderer)
        self._renderer.SetBackground(*self._background())
        self._renderer.SetUseDepthPeeling(1)
        self._renderer.SetMaximumNumberOfPeels(100)
        self._renderer.SetOcclusionRatio(0.05)
        self._axes_widget = vtkOrientationMarkerWidget()
        axes = vtkAxesActor()
        axes.SetTotalLength(0.72, 0.72, 0.72)
        axes.SetShaftTypeToCylinder()
        axes.SetCylinderRadius(0.025)
        axes.SetXAxisLabelText("X_B")
        axes.SetYAxisLabelText("Y_B")
        axes.SetZAxisLabelText("Z_B")
        self._axes_widget.SetOrientationMarker(axes)
        self._axes_widget.SetInteractor(interactor)
        self._axes_widget.SetViewport(0.84, 0.025, 0.975, 0.17)
        self._axes_widget.SetEnabled(1)
        self._axes_widget.InteractiveOff()
        self._preview: _Preview | None = None
        self._objects: tuple[dict, ...] = ()
        self._actors: list[Any] = []
        self._caption = None
        self._has_camera = False
        self._closed = False

    def _background(self):
        return (0.075, 0.09, 0.115) if self.theme == "dark" else (0.96, 0.97, 0.985)

    @staticmethod
    def _rgb(value: str):
        text = str(value).strip().lstrip("#")
        if len(text) != 6:
            return (0.5, 0.5, 0.5)
        return tuple(int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4))

    @staticmethod
    def _validate_rotation(matrix, name):
        value = np.asarray(matrix, dtype=float)
        if value.shape != (3, 3) or not np.isfinite(value).all():
            raise ValueError(f"{name}: требуется конечная матрица 3×3")
        if not np.allclose(value.T @ value, np.eye(3), atol=2e-8, rtol=0.0):
            raise ValueError(f"{name}: матрица не ортогональна")
        if not math.isclose(float(np.linalg.det(value)), 1.0, rel_tol=0.0, abs_tol=2e-8):
            raise ValueError(f"{name}: требуется det=+1")
        return np.array(value, dtype=float, copy=True)

    @staticmethod
    def _unit(value, name):
        vector = np.asarray(value, dtype=float)
        norm = float(np.linalg.norm(vector))
        if vector.shape != (3,) or not np.isfinite(vector).all() or norm <= 1e-12:
            raise ValueError(f"{name}: ожидается ненулевой конечный 3D-вектор")
        return vector / norm

    def set_preview(self, payload: dict):
        """Replace the live preview from current left-panel values."""
        if not isinstance(payload, dict):
            raise TypeError("Данные ориентации должны быть словарём")
        dimensions = tuple(float(v) for v in payload.get("dimensions_mm", ()))
        if len(dimensions) != 3 or not all(math.isfinite(v) and v > 0 for v in dimensions):
            raise ValueError("dimensions_mm: нужны три положительных размера")
        matrix = self._validate_rotation(payload.get("body_to_crystal", np.eye(3)), "Body→crystal")
        face = str(payload.get("load_face", "z+")).lower()
        if face not in {f"{axis}{sign}" for axis in "xyz" for sign in "+-"}:
            raise ValueError(f"Неизвестная нагружаемая грань: {face}")
        pressure = float(payload.get("pressure_MPa", 0.0))
        if not math.isfinite(pressure) or pressure < 0:
            raise ValueError("Давление должно быть неотрицательным и конечным")
        cut_normal = payload.get("cut_normal_body")
        reference = payload.get("reference_direction_body")
        reflection = tuple(np.asarray(p, dtype=float) for p in payload.get("reflection_polygons_body", ()))
        for polygon in reflection:
            if polygon.ndim != 2 or polygon.shape[1] != 3 or len(polygon) < 3 or not np.isfinite(polygon).all():
                raise ValueError("Полигон отражающей плоскости имеет неверную форму")
        body_to_lab = payload.get("body_to_lab")
        preview = _Preview(
            dimensions_mm=dimensions,
            body_to_crystal=matrix,
            load_face=face,
            pressure_mpa=pressure,
            cut_normal_body=self._unit(cut_normal, "Нормаль среза") if cut_normal is not None else None,
            cut_label=str(payload.get("cut_label", "")),
            reflection_label=str(payload.get("reflection_label", "")),
            reference_direction_body=self._unit(reference, "Опорное направление") if reference is not None else None,
            reference_label=str(payload.get("reference_label", "")),
            reflection_polygons_body=reflection,
            body_to_lab=self._validate_rotation(body_to_lab, "Body→LAB") if body_to_lab is not None else None,
            cell_geometry=payload.get("cell_geometry"),
        )
        self._preview = preview
        self._rebuild(preserve_camera=self._has_camera)

    def clear_preview(self):
        """Clear stale geometry when the left-panel orientation becomes invalid."""
        self._preview = None
        self._remove_scene_actors()
        self._render()

    def set_objects(self, objects):
        """Set user-defined crystallographic plane/direction overlays."""
        clean = []
        for item in objects or ():
            if not isinstance(item, dict):
                continue
            kind = str(item.get("kind", ""))
            if kind not in {"plane", "direction"}:
                raise ValueError(f"Неизвестный тип дополнительного объекта: {kind}")
            indices = tuple(int(v) for v in item.get("indices", ()))
            if len(indices) != 3 or indices == (0, 0, 0):
                raise ValueError("Плоскость/направление требует трёх ненулевых индексов")
            color = str(item.get("color", "#e6a23c"))
            self._rgb(color)
            opacity = float(item.get("opacity", 0.24))
            if not 0.0 <= opacity <= 1.0:
                raise ValueError("Прозрачность должна быть от 0 до 1")
            visible = bool(item.get("visible", True))
            record = {"kind": kind, "indices": indices, "color": color,
                      "opacity": opacity, "visible": visible}
            if kind == "plane":
                record["offset_mm"] = float(item.get("offset_mm", 0.0))
                if not math.isfinite(record["offset_mm"]):
                    raise ValueError("Смещение плоскости должно быть конечным")
            else:
                origin = tuple(float(v) for v in item.get("origin_mm", (0.0, 0.0, 0.0)))
                length = float(item.get("length_mm", 1.0))
                if len(origin) != 3 or not all(math.isfinite(v) for v in origin):
                    raise ValueError("Начало направления должно содержать три конечные координаты")
                if not math.isfinite(length) or length <= 0:
                    raise ValueError("Длина направления должна быть положительной")
                record["origin_mm"] = origin
                record["length_mm"] = length
            clean.append(record)
        self._objects = tuple(clean)
        self._rebuild(preserve_camera=self._has_camera)

    def _add_poly_actor(self, points, *, color, opacity, line_width=None, wire=False,
                        ambient=0.22, diffuse=0.74, specular=0.12):
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkPolyDataNormals
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        pts = vtkPoints()
        for point in np.asarray(points, dtype=float):
            pts.InsertNextPoint(*map(float, point))
        cell = vtkCellArray()
        cell.InsertNextCell(len(points))
        for i in range(len(points)):
            cell.InsertCellPoint(i)
        poly = vtkPolyData()
        poly.SetPoints(pts)
        if wire:
            poly.SetLines(cell)
        else:
            poly.SetPolys(cell)
        normals = vtkPolyDataNormals()
        normals.SetInputData(poly)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.SplittingOff()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.ScalarVisibilityOff()
        actor = vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*self._rgb(color))
        prop.SetOpacity(float(opacity))
        prop.SetAmbient(float(ambient))
        prop.SetDiffuse(float(diffuse))
        prop.SetSpecular(float(specular))
        prop.SetSpecularPower(24.0)
        prop.BackfaceCullingOff()
        prop.FrontfaceCullingOff()
        if line_width is not None:
            prop.SetLineWidth(float(line_width))
        if wire:
            prop.SetRepresentationToWireframe()
        else:
            prop.SetInterpolationToPhong()
        self._renderer.AddActor(actor)
        self._actors.append(actor)
        return actor

    def _add_line(self, start, end, color, width=1.2):
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
        points = vtkPoints()
        points.InsertNextPoint(*map(float, start))
        points.InsertNextPoint(*map(float, end))
        lines = vtkCellArray()
        lines.InsertNextCell(2)
        lines.InsertCellPoint(0)
        lines.InsertCellPoint(1)
        poly = vtkPolyData()
        poly.SetPoints(points)
        poly.SetLines(lines)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*self._rgb(color))
        actor.GetProperty().SetLineWidth(float(width))
        actor.GetProperty().SetRenderLinesAsTubes(True)
        actor.GetProperty().SetLighting(False)
        self._renderer.AddActor(actor)
        self._actors.append(actor)
        return actor

    def _add_arrow(self, start, end, color, scale):
        from vtkmodules.vtkFiltersSources import vtkConeSource
        direction = self._unit(np.asarray(end) - np.asarray(start), "Ось стрелки")
        length = float(np.linalg.norm(np.asarray(end) - np.asarray(start)))
        head = max(scale * 0.12, length * 0.18)
        base = np.asarray(end, dtype=float) - direction * head
        self._add_line(start, base, color, max(1.0, scale * 0.025))
        cone = vtkConeSource()
        cone.SetCenter(*(np.asarray(end, dtype=float) - direction * 0.5 * head))
        cone.SetDirection(*map(float, direction))
        cone.SetHeight(head)
        cone.SetRadius(max(scale * 0.06, head * 0.28))
        cone.SetResolution(18)
        cone.CappingOn()
        cone.Update()
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(cone.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*self._rgb(color))
        actor.GetProperty().SetSpecular(0.15)
        self._renderer.AddActor(actor)
        self._actors.append(actor)

    def _remove_scene_actors(self):
        for actor in self._actors:
            self._renderer.RemoveActor(actor)
        self._actors.clear()
        if self._caption is not None:
            self._renderer.RemoveViewProp(self._caption)
            self._caption = None

    def _rebuild(self, *, preserve_camera=False):
        if self._closed or self._preview is None:
            return
        from vtkmodules.vtkFiltersSources import vtkCubeSource
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
        from vtkmodules.vtkRenderingCore import vtkTextActor

        camera_state = None
        camera = self._renderer.GetActiveCamera()
        if preserve_camera and self._has_camera:
            camera_state = (camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp(),
                            camera.GetParallelProjection(), camera.GetParallelScale())
        self._remove_scene_actors()
        p = self._preview
        dims = np.asarray(p.dimensions_mm, dtype=float)
        half = 0.5 * dims
        span = float(np.max(dims))
        # The sample is rendered with the same restrained translucency and
        # silhouette weight as Instrument Kinematics' detail viewport.
        # Use the exact palette and actor weights from the Instrument Kinematics
        # specimen-detail inset rather than inventing a second visual language.
        from roc_mcs.gui.instrument_kinematics.plotting import _plot_theme
        colors = _plot_theme(self.theme)
        sample_color = colors["sample"]
        sample_edge = colors["text"]
        plane_color = colors["diffraction_plane"]
        cut_color = colors["psi"]
        support_color = colors["table"]
        arrow_color = colors["omega"]
        reference_color = colors["diffracted_beam"]
        text_color = self._rgb(colors["text"])

        cube = vtkCubeSource()
        cube.SetBounds(-half[0], half[0], -half[1], half[1], -half[2], half[2])
        cube.Update()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(cube.GetOutputPort())
        sample = vtkActor()
        sample.SetMapper(mapper)
        prop = sample.GetProperty()
        prop.SetColor(*self._rgb(sample_color))
        prop.SetOpacity(0.16)
        prop.SetAmbient(0.48)
        prop.SetDiffuse(0.48)
        prop.SetSpecular(0.04)
        prop.SetInterpolationToPhong()
        self._renderer.AddActor(sample)
        self._actors.append(sample)

        # Crisp specimen silhouette, independently controllable from surface fill.
        corners = np.array([
            [-half[0], -half[1], -half[2]], [half[0], -half[1], -half[2]],
            [half[0], half[1], -half[2]], [-half[0], half[1], -half[2]],
            [-half[0], -half[1], half[2]], [half[0], -half[1], half[2]],
            [half[0], half[1], half[2]], [-half[0], half[1], half[2]],
        ])
        edges = ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))
        for a, b in edges:
            self._add_line(corners[a], corners[b], sample_edge, 1.4)

        # A compact seating plate is shown immediately below the specimen.
        plate_t = max(0.10, min(float(np.min(dims)) * 0.10, 0.35))
        plate = vtkCubeSource()
        plate.SetBounds(*support_plate_bounds(dims, p.load_face, plate_t))
        plate.Update()
        plate_mapper = vtkPolyDataMapper()
        plate_mapper.SetInputConnection(plate.GetOutputPort())
        plate_actor = vtkActor()
        plate_actor.SetMapper(plate_mapper)
        plate_actor.GetProperty().SetColor(*self._rgb(support_color))
        plate_actor.GetProperty().SetOpacity(0.72)
        plate_actor.GetProperty().SetSpecular(0.08)
        self._renderer.AddActor(plate_actor)
        self._actors.append(plate_actor)

        # Physical cut plane; it is deliberately not confused with the loaded face.
        if p.cut_normal_body is not None:
            from roc_mcs.diffraction_geometry.plane_intersections import plane_box_intersection
            polygon = plane_box_intersection(p.cut_normal_body, 0.0, np.eye(3), dims)
            if len(polygon) >= 3:
                self._add_poly_actor(polygon, color=cut_color, opacity=0.13,
                                     ambient=0.66, diffuse=0.30, specular=0.02)
                self._add_poly_actor(np.vstack((polygon, polygon[:1])), color=cut_color,
                                     opacity=1.0, line_width=2.35, wire=True)

        # Exact selected Bragg plane sections from Instrument Kinematics, now
        # expressed in specimen Body coordinates. They are a separate layer.
        for index, polygon in enumerate(p.reflection_polygons_body):
            self._add_poly_actor(polygon, color=plane_color, opacity=0.24,
                                 ambient=0.66, diffuse=0.30, specular=0.02)
            self._add_poly_actor(np.vstack((polygon, polygon[:1])), color=plane_color,
                                 opacity=1.0, line_width=2.35 if index == len(p.reflection_polygons_body)//2 else 1.25,
                                 wire=True)

        # The reference [uvw] is one restrained line/arrow, not a second full triad.
        if p.reference_direction_body is not None:
            vector = p.reference_direction_body * (0.42 * span)
            start = np.zeros(3)
            end = vector
            self._add_arrow(start, end, reference_color, span * 0.045)

        # Three small arrows indicate a uniformly distributed pressure on the
        # selected face. They point along the inward face normal.
        axis = "xyz".index(p.load_face[0])
        sign = 1.0 if p.load_face[1] == "+" else -1.0
        outward = np.zeros(3); outward[axis] = sign
        inward = -outward
        tangential = [i for i in range(3) if i != axis]
        arrow_len = max(0.28 * span, 0.4)
        for a, b in ((-0.26, -0.22), (0.0, 0.0), (0.26, 0.22)):
            point = np.zeros(3)
            point[axis] = sign * half[axis]
            point[tangential[0]] = a * dims[tangential[0]]
            point[tangential[1]] = b * dims[tangential[1]]
            end = point - inward * 0.015 * span
            start = point - inward * arrow_len
            self._add_arrow(start, end, arrow_color, span * 0.045)

        # User-defined planes/directions are visual overlays only; they never
        # alter the FEM material, mesh or boundary conditions.
        if self._objects:
            cell = p.cell_geometry
            for item in self._objects:
                if not item.get("visible", True):
                    continue
                if cell is None:
                    continue
                if item["kind"] == "plane":
                    normal_crystal = cell.plane_normal(item["indices"])
                    normal_body = p.body_to_crystal.T @ normal_crystal
                    from roc_mcs.diffraction_geometry.plane_intersections import plane_box_intersection
                    poly = plane_box_intersection(normal_body, item.get("offset_mm", 0.0), np.eye(3), dims)
                    if len(poly) >= 3:
                        self._add_poly_actor(poly, color=item["color"], opacity=item["opacity"],
                                             ambient=0.66, diffuse=0.30, specular=0.02)
                        self._add_poly_actor(np.vstack((poly, poly[:1])), color=item["color"],
                                             opacity=1.0, line_width=1.6, wire=True)
                else:
                    direction_crystal = cell.direct_direction(item["indices"])
                    direction_body = p.body_to_crystal.T @ direction_crystal
                    origin = np.asarray(item.get("origin_mm", (0, 0, 0)), dtype=float)
                    end = origin + self._unit(direction_body, "Пользовательское направление") * float(item["length_mm"])
                    self._add_arrow(origin, end, item["color"], span * 0.035)

        self._caption = vtkTextActor()
        cut_label = p.cut_label or "срез не задан"
        reflection_label = f" · отражение {p.reflection_label}" if p.reflection_label else ""
        reference_label = f" · r={p.reference_label}" if p.reference_label else ""
        load_axis = "XYZ"["xyz".index(p.load_face[0])]
        load_sign = "−" if p.load_face[1] == "+" else "+"
        self._caption.SetInput(
            f"ОБРАЗЕЦ · {dims[0]:g} × {dims[1]:g} × {dims[2]:g} мм\n"
            f"{cut_label}{reflection_label}{reference_label}\n"
            f"p={p.pressure_mpa:g} MPa · нагрузка {load_sign}{load_axis}body"
        )
        self._caption.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self._caption.SetPosition(0.035, 0.965)
        text = self._caption.GetTextProperty()
        text.SetFontFamilyToArial(); text.SetFontSize(10); text.SetBold(True)
        text.SetColor(*text_color); text.SetVerticalJustificationToTop()
        text.SetLineSpacing(0.95)
        self._renderer.AddViewProp(self._caption)

        if camera_state is None:
            self._set_default_camera()
        else:
            camera = self._renderer.GetActiveCamera()
            pos, focal, up, parallel, scale = camera_state
            camera.SetPosition(*pos); camera.SetFocalPoint(*focal); camera.SetViewUp(*up)
            camera.SetParallelProjection(parallel); camera.SetParallelScale(scale)
            self._renderer.ResetCameraClippingRange()
        self._has_camera = True
        self._render()

    def _set_default_camera(self):
        if self._preview is None:
            return
        dims = np.asarray(self._preview.dimensions_mm, dtype=float)
        plate_t = max(0.10, min(float(np.min(dims)) * 0.10, 0.35))
        center = 0.5 * support_plate_center(dims, self._preview.load_face, plate_t)
        span = float(np.linalg.norm(dims))
        direction = np.array((1.7, -2.3, 1.6), dtype=float)
        direction /= np.linalg.norm(direction)
        camera = self._renderer.GetActiveCamera()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + direction * 2.8 * span))
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.ParallelProjectionOn()
        self._renderer.ResetCamera()
        camera.ParallelProjectionOn()
        camera.SetParallelScale(max(span * 0.62, 1e-6))
        self._renderer.ResetCameraClippingRange()

    def fit_view(self):
        if self._preview is None:
            return
        # ResetCamera changes distance/fitting while retaining view direction and roll.
        self._renderer.ResetCamera()
        self._renderer.ResetCameraClippingRange()
        self._render()

    def set_camera_axis(self, axis: str, polarity: int = 1):
        axis = str(axis).lower()
        if axis not in "xyz" or self._preview is None:
            return
        camera = self._renderer.GetActiveCamera()
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        distance = max(float(np.linalg.norm(np.asarray(camera.GetPosition()) - focal)), 1e-6)
        direction = np.zeros(3); direction["xyz".index(axis)] = 1.0 if int(polarity) >= 0 else -1.0
        camera.SetPosition(*(focal + direction * distance))
        camera.SetViewUp(0.0, 1.0, 0.0) if axis == "z" else camera.SetViewUp(0.0, 0.0, 1.0)
        camera.OrthogonalizeViewUp()
        self._renderer.ResetCameraClippingRange()
        self._render()

    def set_isometric_view(self):
        if self._preview is None:
            return
        self._set_default_camera()
        self._render()

    def set_theme(self, theme: str):
        self.theme = "dark" if str(theme).lower() == "dark" else "light"
        self._renderer.SetBackground(*self._background())
        if self._preview is not None:
            self._rebuild(preserve_camera=True)

    def _render(self):
        if self._closed:
            return
        try:
            self._render_window.Render()
        except Exception:
            # A render can race QWidget teardown. It must not unwind Qt's close event.
            return

    def finalize(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._axes_widget is not None:
                self._axes_widget.SetEnabled(0)
                self._axes_widget.SetInteractor(None)
        except Exception:
            pass
        self._axes_widget = None
        try:
            self._remove_scene_actors()
            self._render_window.RemoveRenderer(self._renderer)
        except Exception:
            pass
        self._preview = None
        self._interactor = None
        self._render_window = None


__all__ = ["SpecimenOrientationScene", "support_plate_bounds", "support_plate_center"]
