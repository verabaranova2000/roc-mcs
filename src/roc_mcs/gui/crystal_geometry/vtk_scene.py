"""VTK-сцена геометрии монокристальной дифракции."""
from __future__ import annotations

from itertools import product

import numpy as np
import vtk


def _unit(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if not np.isfinite(norm) or norm <= 1e-14:
        raise ValueError("Нулевой или неконечный вектор сцены")
    return value / norm


def plane_box_intersection(normal, offset, basis, dimensions, tolerance=1e-10):
    """Вершины точного сечения ориентированного параллелепипеда плоскостью."""
    n = _unit(np.asarray(normal, dtype=np.float64))
    B = np.asarray(basis, dtype=np.float64)
    dims = np.asarray(dimensions, dtype=np.float64)
    offset = float(offset)
    tolerance = float(tolerance)
    if not np.isfinite(offset):
        raise ValueError("Смещение плоскости должно быть конечным")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Допуск сечения должен быть конечным и неотрицательным")
    if B.shape != (3, 3) or dims.shape != (3,) or not np.isfinite(B).all() or not np.isfinite(dims).all() or np.any(dims <= 0):
        raise ValueError("Для сечения нужны конечный базис 3×3 и три положительных размера")
    if abs(float(np.linalg.det(B))) <= 1e-12:
        raise ValueError("Базис образца вырожден: объём параллелепипеда равен нулю")
    half = 0.5 * dims
    signs = np.asarray(list(product((-1.0, 1.0), repeat=3)), dtype=np.float64)
    vertices = (B @ (signs * half).T).T
    signed = vertices @ n - float(offset)
    scale = max(float(np.max(dims)), 1.0)
    eps = max(float(tolerance) * scale, np.finfo(float).eps * scale * 32)
    points = []
    edges = []
    for i, si in enumerate(signs):
        for j in range(i + 1, len(signs)):
            if np.count_nonzero(si != signs[j]) == 1:
                edges.append((i, j))
    for i, j in edges:
        d0, d1 = float(signed[i]), float(signed[j])
        if abs(d0) <= eps and abs(d1) <= eps:
            points.extend((vertices[i], vertices[j]))
        elif abs(d0) <= eps:
            points.append(vertices[i])
        elif abs(d1) <= eps:
            points.append(vertices[j])
        elif d0 * d1 < 0.0:
            fraction = d0 / (d0 - d1)
            points.append(vertices[i] + fraction * (vertices[j] - vertices[i]))
    unique = []
    for point in points:
        if not any(float(np.linalg.norm(point - old)) <= eps * 4 for old in unique):
            unique.append(np.asarray(point, dtype=np.float64))
    if len(unique) < 3:
        return np.empty((0, 3), dtype=np.float64)
    polygon = np.asarray(unique, dtype=np.float64)
    center = polygon.mean(axis=0)
    seed = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    u = _unit(seed - n * float(np.dot(seed, n)))
    v = _unit(np.cross(n, u))
    relative = polygon - center
    angles = np.arctan2(relative @ v, relative @ u)
    return polygon[np.argsort(angles)]


class CrystalGeometryScene:
    """Владеет геометрией, камерой и двумя независимыми индикаторами СК."""
    _AXIS_COLORS = ((0.90, 0.29, 0.29), (0.25, 0.68, 0.42), (0.28, 0.48, 0.88))

    def __init__(self, render_window, interactor=None, theme="light"):
        self.render_window = render_window
        self.interactor = interactor
        self.renderer = vtk.vtkRenderer()
        if self.render_window is not None:
            self.render_window.AddRenderer(self.renderer)
        self.interactor_style = None
        if interactor is not None:
            self.interactor_style = vtk.vtkInteractorStyleTrackballCamera()
            self.interactor_style.SetMotionFactor(10.0)
            self.interactor_style.SetMouseWheelMotionFactor(1.0)
            self.interactor_style.SetDefaultRenderer(self.renderer)
            self.interactor.SetInteractorStyle(self.interactor_style)
        self._closed = False
        self._last_snapshot = None
        self._planes_extended = True
        self._lab_axes_visible = True
        self._crystal_axes_visible = False
        self._lab_axes_widget = None
        self._crystal_axes_widget = None
        self._crystal_axes_assembly = None
        self._crystal_axes_bounds_proxy = None
        self._crystal_axis_transforms = []
        self._crystal_axis_labels = []
        self.set_theme(theme)
        if interactor is not None:
            self._build_lab_axes_marker()
            self._build_crystal_axes_marker()

    def set_theme(self, theme):
        self.theme = "dark" if str(theme).lower() == "dark" else "light"
        if self.theme == "dark":
            self.renderer.SetBackground(0.045, 0.060, 0.080)
            self.renderer.SetBackground2(0.105, 0.135, 0.175)
            self._foreground = (0.88, 0.91, 0.95)
            self._muted = (0.52, 0.62, 0.72)
        else:
            self.renderer.SetBackground(0.955, 0.968, 0.982)
            self.renderer.SetBackground2(0.84, 0.885, 0.93)
            self._foreground = (0.13, 0.18, 0.24)
            self._muted = (0.36, 0.44, 0.53)
        self.renderer.GradientBackgroundOn()
        # Существующие текстовые акторы получают цвета темы при пересоздании сцены.
        if self._last_snapshot is not None:
            self.update(self._last_snapshot)
        else:
            self._request_render()

    def _request_render(self):
        if not self._closed and self.render_window is not None:
            self.render_window.Render()

    def _build_lab_axes_marker(self):
        axes = vtk.vtkAxesActor()
        axes.SetTotalLength(1.0, 1.0, 1.0)
        axes.SetXAxisLabelText("X_LAB")
        axes.SetYAxisLabelText("Y_LAB")
        axes.SetZAxisLabelText("Z_LAB")
        for method in ("SetShaftTypeToLine",):
            getattr(axes, method, lambda: None)()
        widget = vtk.vtkOrientationMarkerWidget()
        widget.SetOrientationMarker(axes)
        widget.SetInteractor(self.interactor)
        widget.SetDefaultRenderer(self.renderer)
        widget.SetViewport(0.0, 0.015, 0.18, 0.215)
        widget.SetEnabled(1)
        widget.SetInteractive(0)
        if not self._lab_axes_visible:
            widget.SetEnabled(0)
        self._lab_axes_widget = widget

    @staticmethod
    def _rotation_from_x(direction, length=0.88):
        """Матрица, переводящая локальную ось X в заданное направление."""
        d = _unit(direction)
        seed = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.88 else np.array([0.0, 1.0, 0.0])
        y = _unit(np.cross(seed, d))
        z = _unit(np.cross(d, y))
        matrix = vtk.vtkMatrix4x4()
        columns = (d * length, y * length, z * length)
        for row in range(3):
            for col in range(3):
                matrix.SetElement(row, col, float(columns[col][row]))
        matrix.SetElement(3, 3, 1.0)
        return matrix

    def _build_crystal_axes_marker(self):
        """Создать три положительных направления a/b/c в угловом индикаторе.

        У vtkOrientationMarkerWidget границы marker-пропа должны быть симметричны
        относительно начала координат. Прозрачный proxy обеспечивает это, не
        добавляя видимых стрелок в отрицательных направлениях.
        """
        assembly = vtk.vtkPropAssembly()
        self._crystal_axis_transforms = []
        self._crystal_axis_labels = []
        for index, (label, color) in enumerate(zip(("a", "b", "c"), self._AXIS_COLORS)):
            arrow = vtk.vtkArrowSource()
            arrow.SetTipLength(0.25)
            arrow.SetTipRadius(0.075)
            arrow.SetShaftRadius(0.022)
            arrow.SetShaftResolution(12)
            arrow.SetTipResolution(16)
            transform = vtk.vtkTransform()
            transform.SetMatrix(self._rotation_from_x((1.0, 0.0, 0.0)))
            transform_filter = vtk.vtkTransformPolyDataFilter()
            transform_filter.SetInputConnection(arrow.GetOutputPort())
            transform_filter.SetTransform(transform)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputConnection(transform_filter.GetOutputPort())
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*color)
            actor.GetProperty().SetLighting(False)
            assembly.AddPart(actor)
            self._crystal_axis_transforms.append((transform, index))

            text = vtk.vtkBillboardTextActor3D()
            text.SetInput(label)
            text.SetPosition(0.98, 0.0, 0.0)
            prop = text.GetTextProperty()
            prop.SetColor(*color)
            prop.SetFontSize(13)
            prop.SetBold(True)
            prop.SetShadow(True)
            assembly.AddPart(text)
            self._crystal_axis_labels.append((text, index))

        # Прозрачная геометрия с симметричными bounds нужна только для корректной
        # синхронизации ориентации marker-камеры; она не видна в viewport.
        bounds = vtk.vtkCubeSource()
        bounds.SetBounds(-1.5, 1.5, -1.5, 1.5, -1.5, 1.5)
        bounds_mapper = vtk.vtkPolyDataMapper()
        bounds_mapper.SetInputConnection(bounds.GetOutputPort())
        bounds_actor = vtk.vtkActor()
        bounds_actor.SetMapper(bounds_mapper)
        bounds_actor.GetProperty().SetOpacity(0.0)
        bounds_actor.PickableOff()
        bounds_actor.DragableOff()
        assembly.AddPart(bounds_actor)
        self._crystal_axes_bounds_proxy = bounds_actor

        widget = vtk.vtkOrientationMarkerWidget()
        widget.SetOrientationMarker(assembly)
        widget.SetInteractor(self.interactor)
        widget.SetDefaultRenderer(self.renderer)
        widget.SetViewport(0.82, 0.015, 1.0, 0.215)
        widget.SetEnabled(1)
        widget.SetInteractive(0)
        widget.SetEnabled(0)
        self._crystal_axes_assembly = assembly
        self._crystal_axes_widget = widget

    def _update_crystal_axes_marker(self, direct_basis_lab):
        basis = np.asarray(direct_basis_lab, dtype=np.float64)
        if basis.shape != (3, 3) or not np.isfinite(basis).all():
            raise ValueError("Лабораторный кристаллографический базис должен быть конечной матрицей 3×3")
        for transform, index in self._crystal_axis_transforms:
            transform.SetMatrix(self._rotation_from_x(basis[:, index]))
            transform.Modified()
        for text, index in self._crystal_axis_labels:
            text.SetPosition(*map(float, _unit(basis[:, index]) * 0.98))
            text.Modified()
        if self._crystal_axes_assembly is not None:
            self._crystal_axes_assembly.Modified()

    def set_lab_axes_visible(self, visible):
        self._lab_axes_visible = bool(visible)
        if self._lab_axes_widget is not None:
            self._lab_axes_widget.SetEnabled(int(self._lab_axes_visible))
        self._request_render()

    def set_crystal_axes_visible(self, visible):
        self._crystal_axes_visible = bool(visible)
        if self._crystal_axes_widget is not None:
            self._crystal_axes_widget.SetEnabled(int(self._crystal_axes_visible and self._last_snapshot is not None))
        self._request_render()

    def set_planes_extended(self, visible):
        value = bool(visible)
        if value == self._planes_extended:
            return
        self._planes_extended = value
        if self._last_snapshot is not None:
            self.update(self._last_snapshot)

    @staticmethod
    def _add_poly_actor(renderer, points, *, color, opacity, edge_color=None, line_width=1.0):
        pts = vtk.vtkPoints()
        for point in np.asarray(points, dtype=np.float64):
            pts.InsertNextPoint(*map(float, point))
        polygon = vtk.vtkPolygon()
        polygon.GetPointIds().SetNumberOfIds(len(points))
        for index in range(len(points)):
            polygon.GetPointIds().SetId(index, index)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(polygon)
        data = vtk.vtkPolyData()
        data.SetPoints(pts)
        data.SetPolys(cells)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(data)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*color)
        prop.SetOpacity(float(opacity))
        prop.SetLighting(False)
        prop.SetAmbient(1.0)
        prop.SetDiffuse(0.0)
        if edge_color is not None:
            prop.SetEdgeVisibility(True)
            prop.SetEdgeColor(*edge_color)
            prop.SetLineWidth(float(line_width))
        prop.SetBackfaceCulling(False)
        renderer.AddActor(actor)
        return actor

    @staticmethod
    def _add_loop(renderer, points, color, width=2.0):
        values = np.asarray(points, dtype=np.float64)
        if len(values) < 3:
            return None
        vtk_points = vtk.vtkPoints()
        for point in np.vstack((values, values[0])):
            vtk_points.InsertNextPoint(*map(float, point))
        line = vtk.vtkPolyLine()
        line.GetPointIds().SetNumberOfIds(len(values) + 1)
        for index in range(len(values) + 1):
            line.GetPointIds().SetId(index, index)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(line)
        data = vtk.vtkPolyData()
        data.SetPoints(vtk_points)
        data.SetLines(cells)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(data)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetLineWidth(float(width))
        actor.GetProperty().SetLighting(False)
        renderer.AddActor(actor)
        return actor

    def _line(self, start, end, color, width=2.2, opacity=1.0):
        source = vtk.vtkLineSource()
        source.SetPoint1(*map(float, start))
        source.SetPoint2(*map(float, end))
        tube = vtk.vtkTubeFilter()
        tube.SetInputConnection(source.GetOutputPort())
        tube.SetRadius(float(width) * 0.0018)
        tube.SetNumberOfSides(10)
        tube.CappingOn()
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(tube.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetOpacity(float(opacity))
        actor.GetProperty().SetLighting(False)
        self.renderer.AddActor(actor)
        return actor

    def _text(self, text, position, color=None, size=15):
        actor = vtk.vtkBillboardTextActor3D()
        actor.SetInput(str(text))
        actor.SetPosition(*map(float, position))
        prop = actor.GetTextProperty()
        prop.SetColor(*(color or self._foreground))
        prop.SetFontSize(int(size))
        prop.SetBold(False)
        prop.SetShadow(True)
        prop.SetFontFamilyToArial()
        self.renderer.AddActor(actor)
        return actor

    def _arrow(self, start, direction, length, color, label, width=2.5, label_offset=0.08):
        start = np.asarray(start, dtype=np.float64)
        direction = _unit(direction)
        end = start + direction * float(length)
        head = min(float(length) * 0.17, 0.16)
        self._line(start, end - direction * head * 0.72, color, width)
        cone = vtk.vtkConeSource()
        cone.SetCenter(*(end - direction * head * 0.45))
        cone.SetDirection(*direction)
        cone.SetHeight(head)
        cone.SetRadius(head * 0.34)
        cone.SetResolution(18)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(cone.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetSpecular(0.25)
        actor.GetProperty().SetSpecularPower(25)
        self.renderer.AddActor(actor)
        self._text(label, end + direction * label_offset, color, 14)

    def _plane_quad(self, center, normal, size):
        n = _unit(normal)
        seed = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.82 else np.array([0.0, 1.0, 0.0])
        u = _unit(seed - n * float(np.dot(seed, n)))
        v = _unit(np.cross(n, u))
        c = np.asarray(center, dtype=np.float64)
        half = float(size) / 2.0
        return np.asarray([c + sx * half * u + sy * half * v for sx, sy in ((-1,-1),(1,-1),(1,1),(-1,1))])

    def _plate(self, basis, width, height, thickness):
        cube = vtk.vtkCubeSource()
        cube.SetXLength(float(width))
        cube.SetYLength(float(height))
        cube.SetZLength(float(thickness))
        matrix = vtk.vtkMatrix4x4()
        for row in range(3):
            for col in range(3):
                matrix.SetElement(row, col, float(basis[row, col]))
        transform = vtk.vtkTransform()
        transform.SetMatrix(matrix)
        filt = vtk.vtkTransformPolyDataFilter()
        filt.SetInputConnection(cube.GetOutputPort())
        filt.SetTransform(transform)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputConnection(filt.GetOutputPort())
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(0.53, 0.62, 0.72)
        prop.SetOpacity(0.22 if self.theme == "dark" else 0.28)
        prop.SetEdgeVisibility(True)
        prop.SetEdgeColor(*(self._muted if self.theme == "dark" else (0.28, 0.35, 0.43)))
        prop.SetLineWidth(1.0)
        prop.SetSpecular(0.25)
        prop.SetSpecularPower(24)
        self.renderer.AddActor(actor)

    def _add_plane_family(self, Ghat, basis, dimensions, scale):
        support = sum(abs(float(np.dot(Ghat, basis[:, i]))) * dimensions[i] * 0.5 for i in range(3))
        gap = min(max(support * 0.12, scale * 0.018), support * 0.20)
        offsets = tuple(index * gap for index in (-2, -1, 0, 1, 2))
        muted = (0.20, 0.42, 0.56) if self.theme == "dark" else (0.22, 0.43, 0.57)
        accent = (0.24, 0.72, 0.86) if self.theme == "dark" else (0.02, 0.42, 0.62)
        for offset in offsets:
            section = plane_box_intersection(Ghat, offset, basis, dimensions)
            if len(section) < 3:
                continue
            section_display = section
            if self._planes_extended:
                # Внешние продолжения схематичны; сечение вырезано точно.
                quad = self._plane_quad(Ghat * offset, Ghat, scale * 1.55)
                self._add_poly_actor(
                    self.renderer, quad, color=accent if offset == 0 else muted,
                    opacity=0.16 if offset == 0 else 0.055,
                )
                camera = self.renderer.GetActiveCamera()
                if getattr(self, "_camera_initialized", False):
                    view_direction = np.asarray(camera.GetPosition()) - np.asarray(camera.GetFocalPoint())
                else:
                    view_direction = np.array((2.4, -3.2, 2.5), dtype=np.float64)
                side = 1.0 if float(np.dot(view_direction, Ghat)) >= 0.0 else -1.0
                section_display = section + Ghat * (scale * 1.0e-4 * side)
            section_opacity = 0.38 if offset == 0 else 0.18
            self._add_poly_actor(
                self.renderer, section_display, color=accent if offset == 0 else muted,
                opacity=section_opacity,
                edge_color=accent if offset == 0 else None,
                line_width=1.2,
            )
            if offset == 0:
                self._add_loop(self.renderer, section, accent, 2.6)

    def _camera_bounds(self):
        bounds = np.asarray(self.renderer.ComputeVisiblePropBounds(), dtype=np.float64)
        if bounds.shape != (6,) or not np.isfinite(bounds).all() or bounds[0] > bounds[1] or bounds[2] > bounds[3] or bounds[4] > bounds[5]:
            return None
        return bounds

    def _recover_camera_interaction(self):
        interactor = self.interactor
        style = self.interactor_style
        if interactor is None or style is None:
            return
        try:
            if int(style.GetState()) != 0:
                style.StopState()
            style.ReleaseFocus()
            style.SetDefaultRenderer(self.renderer)
            style.SetCurrentRenderer(self.renderer)
            current = tuple(map(int, interactor.GetEventPosition()))
            interactor.SetLastEventPosition(*current)
        except Exception:
            pass

    def fit_view(self):
        bounds = self._camera_bounds()
        if bounds is None:
            return
        self._recover_camera_interaction()
        camera = self.renderer.GetActiveCamera()
        old_position = np.asarray(camera.GetPosition(), dtype=np.float64)
        old_focal = np.asarray(camera.GetFocalPoint(), dtype=np.float64)
        old_up = np.asarray(camera.GetViewUp(), dtype=np.float64)
        direction = old_position - old_focal
        if np.linalg.norm(direction) <= 1e-12:
            direction = np.array([1.0, -1.0, 1.0])
        direction = _unit(direction)
        parallel = int(camera.GetParallelProjection())
        self.renderer.ResetCamera(*bounds.tolist())
        focal = np.asarray(camera.GetFocalPoint(), dtype=np.float64)
        distance = max(float(np.linalg.norm(np.asarray(camera.GetPosition()) - focal)), 1.0)
        camera.SetFocalPoint(*map(float, focal))
        camera.SetPosition(*map(float, focal + direction * distance))
        camera.SetViewUp(*map(float, old_up))
        camera.OrthogonalizeViewUp()
        camera.SetParallelProjection(parallel)
        self.renderer.ResetCameraClippingRange(*bounds.tolist())
        self._recover_camera_interaction()
        self._request_render()

    def set_perspective_view(self):
        bounds = self._camera_bounds()
        if bounds is None:
            return
        self._recover_camera_interaction()
        center = np.array([(bounds[0]+bounds[1])*0.5, (bounds[2]+bounds[3])*0.5, (bounds[4]+bounds[5])*0.5])
        diagonal = max(float(np.linalg.norm([bounds[1]-bounds[0], bounds[3]-bounds[2], bounds[5]-bounds[4]])), 1.0)
        direction = _unit(np.array([1.7, -2.3, 1.6]))
        camera = self.renderer.GetActiveCamera()
        camera.SetFocalPoint(*map(float, center))
        camera.SetPosition(*map(float, center + direction * diagonal))
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.OrthogonalizeViewUp()
        camera.SetParallelProjection(0)
        self.renderer.ResetCamera(*bounds.tolist())
        camera.SetViewUp(0.0, 0.0, 1.0)
        camera.OrthogonalizeViewUp()
        camera.SetParallelProjection(0)
        self.renderer.ResetCameraClippingRange(*bounds.tolist())
        self._recover_camera_interaction()
        self._request_render()

    def set_camera_axis(self, axis, polarity=1):
        axis = str(axis).lower()
        if axis not in ("x", "y", "z") or int(polarity) not in (-1, 1):
            raise ValueError("Вид задаётся осью x/y/z и направлением ±1")
        bounds = self._camera_bounds()
        if bounds is None:
            return
        self._recover_camera_interaction()
        center = np.array([(bounds[0]+bounds[1])*0.5, (bounds[2]+bounds[3])*0.5, (bounds[4]+bounds[5])*0.5])
        radius = max(float(bounds[1]-bounds[0]), float(bounds[3]-bounds[2]), float(bounds[5]-bounds[4]), 1.0)
        directions = {"x": (np.array([1.0,0.0,0.0]), np.array([0.0,0.0,1.0])), "y": (np.array([0.0,1.0,0.0]), np.array([0.0,0.0,1.0])), "z": (np.array([0.0,0.0,1.0]), np.array([0.0,1.0,0.0]))}
        direction, up = directions[axis]
        camera = self.renderer.GetActiveCamera()
        projection = int(camera.GetParallelProjection())
        camera.SetFocalPoint(*map(float, center))
        camera.SetPosition(*map(float, center + direction * int(polarity) * radius * 2.8))
        camera.SetViewUp(*map(float, up))
        camera.OrthogonalizeViewUp()
        self.renderer.ResetCamera(*bounds.tolist())
        camera.SetViewUp(*map(float, up))
        camera.OrthogonalizeViewUp()
        camera.SetParallelProjection(projection)
        self.renderer.ResetCameraClippingRange(*bounds.tolist())
        self._recover_camera_interaction()
        self._request_render()

    def update(self, snapshot: dict) -> None:
        self._last_snapshot = snapshot
        self.renderer.RemoveAllViewProps()
        cell = snapshot["cell"]
        R = np.asarray(snapshot["orientation"], dtype=np.float64)
        C = np.asarray(snapshot["sample_basis_crystal"], dtype=np.float64)
        plate_basis = R @ C
        width, height, thickness = map(float, snapshot["plate_size_mm"])
        dimensions = np.array([width, height, thickness], dtype=np.float64)
        scale = max(width, height, thickness, 1.0)
        self._plate(plate_basis, width, height, thickness)

        G = np.asarray(snapshot["g_lab"], dtype=np.float64)
        Ghat = _unit(G)
        self._add_plane_family(Ghat, plate_basis, dimensions, scale)

        ki = _unit(snapshot["incident_lab"])
        kf = _unit(snapshot["exit_lab"])
        self._arrow(-ki * scale * 1.22, ki, scale * 1.22, (0.95, 0.58, 0.18), "kᵢ", 3.0)
        self._arrow(np.zeros(3), kf, scale * 1.22, (0.92, 0.69, 0.25), "k_f", 3.0)
        self._arrow(np.zeros(3), Ghat, scale * 0.70, (0.87, 0.30, 0.58), "G(hkl)", 2.8, 0.12)
        self._arrow(np.zeros(3), _unit(snapshot["q_lab"]), scale * 0.84, (0.13, 0.67, 0.64), "Q = k_f − kᵢ", 2.8, 0.12)
        self._arrow(np.zeros(3), snapshot["surface_normal_lab"], scale * 0.82, (0.95, 0.48, 0.18), "nпов", 2.2)

        A = np.asarray(cell.direct_basis_A, dtype=np.float64)
        B = np.asarray(cell.reciprocal_basis_Ainv, dtype=np.float64)
        for i, name in enumerate(("a", "b", "c")):
            self._arrow(np.zeros(3), R @ A[:, i], scale * 0.40, self._AXIS_COLORS[i], name, 1.6, 0.045)
        for i, name in enumerate(("a*", "b*", "c*")):
            color = tuple(min(1.0, 0.68 + 0.12 * value) for value in self._AXIS_COLORS[i])
            self._arrow(np.zeros(3), R @ B[:, i], scale * 0.52, color, name, 1.3, 0.04)
        self._text(f"{snapshot['hkl_text']}  ·  {snapshot['mode']}", (0.0, 0.0, -thickness * 0.8 - 0.12), size=14)
        plane_label = "Внешние продолжения плоскостей показаны схематично" if self._planes_extended else "Показаны только сечения плоскостей внутри образца"
        self._text(plane_label, (-0.55*scale, 0.62*scale, 0.48*scale), self._muted, 10)
        self._text("Контур и заливка центрального сечения соответствуют точной геометрии образца", (-0.55*scale, 0.62*scale, 0.42*scale), self._muted, 9)
        self._text("G и Q показаны по направлению; их модули см. в численном отчёте", (-0.55*scale, 0.62*scale, 0.36*scale), self._muted, 9)

        self._update_crystal_axes_marker(R @ A)
        if self._crystal_axes_widget is not None:
            self._crystal_axes_widget.SetEnabled(int(self._crystal_axes_visible))
        self.renderer.ResetCameraClippingRange()
        if not getattr(self, "_camera_initialized", False):
            self.renderer.ResetCamera()
            camera = self.renderer.GetActiveCamera()
            camera.SetPosition(scale * 2.4, -scale * 3.2, scale * 2.5)
            camera.SetFocalPoint(0.0, 0.0, 0.0)
            camera.SetViewUp(0.0, 0.0, 1.0)
            camera.ParallelProjectionOn()
            camera.SetParallelScale(scale * 1.85)
            self._camera_initialized = True
        self.renderer.ResetCameraClippingRange()
        self._request_render()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.render_window is not None:
            try:
                self.render_window.MakeCurrent()
            except Exception:
                pass
        for widget in (self._crystal_axes_widget, self._lab_axes_widget):
            if widget is None:
                continue
            try:
                widget.SetEnabled(0)
                widget.SetInteractor(None)
                widget.SetOrientationMarker(None)
            except Exception:
                pass
        if self.interactor is not None and self.interactor_style is not None:
            try:
                self.interactor_style.StopState()
                self.interactor_style.ReleaseFocus()
                self.interactor_style.SetDefaultRenderer(None)
                self.interactor.SetInteractorStyle(None)
            except Exception:
                pass
        if self.render_window is not None and self.renderer is not None:
            try:
                self.render_window.RemoveRenderer(self.renderer)
            except Exception:
                pass
        self._crystal_axes_widget = None
        self._lab_axes_widget = None
        self._crystal_axes_assembly = None
        self.renderer = None
        self.interactor = None
        self.interactor_style = None
        self.render_window = None
