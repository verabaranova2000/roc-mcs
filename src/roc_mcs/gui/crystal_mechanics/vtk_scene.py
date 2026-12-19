"""Interactive VTK scene for FEM mechanics fields and orthogonal sections."""
from __future__ import annotations

import math

import numpy as np


class CrystalMechanicsVTKScene:
    """One independent 3-D or orthogonal-slice VTK renderer."""

    def __init__(self, render_window, interactor, *, view_kind: str = "3d", theme: str = "dark"):
        import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
        from vtkmodules.vtkRenderingCore import vtkRenderer
        from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
        from vtkmodules.vtkRenderingAnnotation import vtkAxesActor

        self._render_window = render_window
        self._interactor = interactor
        self.view_kind = str(view_kind)
        self.theme = "dark" if str(theme).lower() == "dark" else "light"
        self.dataset = None
        self.fields = ()
        self.field_name = None
        self.warp_enabled = False
        self.warp_scale = 1.0
        self.show_edges = False
        self.slice_position = 0.0
        self._renderer = vtkRenderer()
        self._render_window.AddRenderer(self._renderer)
        self._renderer.SetBackground(*self._background_rgb())
        self._mapper = None
        self._actor = None
        self._lut = None
        self._scalar_bar = None
        self._warp = None
        self._cutter = None
        self._plane = None
        self._outline_actor = None
        self._axes_widget = None
        if self.view_kind == "3d":
            axes = vtkAxesActor()
            self._axes_widget = vtkOrientationMarkerWidget()
            self._axes_widget.SetOrientationMarker(axes)
            self._axes_widget.SetInteractor(interactor)
            self._axes_widget.SetViewport(0.0, 0.0, 0.18, 0.28)
            self._axes_widget.SetEnabled(1)
            self._axes_widget.InteractiveOff()

    def _background_rgb(self):
        return (0.075, 0.09, 0.115) if self.theme == "dark" else (0.96, 0.97, 0.985)

    def set_theme(self, theme: str):
        self.theme = "dark" if str(theme).lower() == "dark" else "light"
        self._renderer.SetBackground(*self._background_rgb())
        self._render()

    def set_dataset(self, dataset, fields, *, field_name: str | None = None):
        self.dataset = dataset
        self.fields = tuple(fields)
        available = {item.name for item in self.fields}
        if field_name not in available:
            field_name = self.fields[0].name if self.fields else None
        self.field_name = field_name
        self._rebuild()

    def set_field(self, name: str):
        if name not in {item.name for item in self.fields}:
            return
        self.field_name = name
        self._rebuild(preserve_camera=True)

    def set_warp(self, enabled: bool, scale: float):
        self.warp_enabled = bool(enabled)
        self.warp_scale = float(scale)
        self._rebuild(preserve_camera=True)

    def set_edges(self, enabled: bool):
        self.show_edges = bool(enabled)
        if self._actor is not None:
            prop = self._actor.GetProperty()
            prop.SetEdgeVisibility(self.show_edges)
            prop.SetLineWidth(0.75)
            self._render()

    def set_slice_position(self, value: float):
        self.slice_position = float(value)
        if self.view_kind != "3d" and self.dataset is not None:
            if self._plane is not None:
                origin = list(self._plane.GetOrigin())
                axis = {"x": 0, "y": 1, "z": 2}[self.view_kind]
                origin[axis] = self.slice_position
                self._plane.SetOrigin(*origin)
                self._rebuild(preserve_camera=True)

    def _current_input_port(self):
        if self.dataset is None:
            return None
        if self.warp_enabled and self._has_point_array(self._displacement_array_name()):
            from vtkmodules.vtkFiltersGeneral import vtkWarpVector
            from vtkmodules.vtkCommonDataModel import vtkDataObject
            self._warp = vtkWarpVector()
            self._warp.SetInputData(self.dataset)
            self._warp.SetInputArrayToProcess(
                0, 0, 0, vtkDataObject.FIELD_ASSOCIATION_POINTS, self._displacement_array_name()
            )
            self._warp.SetScaleFactor(self.warp_scale)
            self._warp.Update()
            return self._warp.GetOutputPort()
        self._warp = None
        return None

    def _displacement_array_name(self):
        if self.dataset is None:
            return "u"
        point_data = self.dataset.GetPointData()
        for name in ("u", "displacement"):
            array = point_data.GetArray(name)
            if array is not None and array.GetNumberOfComponents() == 3:
                return name
        return "u"

    def _has_point_array(self, name: str) -> bool:
        return self.dataset is not None and self.dataset.GetPointData().GetArray(name) is not None

    def _source_for_render(self):
        port = self._current_input_port()
        if self.view_kind == "3d":
            return port
        from vtkmodules.vtkFiltersCore import vtkCutter
        from vtkmodules.vtkCommonDataModel import vtkPlane
        if self._plane is None:
            self._plane = vtkPlane()
        axis = {"x": 0, "y": 1, "z": 2}[self.view_kind]
        normal = [0.0, 0.0, 0.0]
        normal[axis] = 1.0
        bounds = self.dataset.GetBounds()
        center = [0.5 * (bounds[2*i] + bounds[2*i+1]) for i in range(3)]
        center[axis] = self.slice_position
        self._plane.SetNormal(*normal)
        self._plane.SetOrigin(*center)
        cutter = vtkCutter()
        cutter.SetCutFunction(self._plane)
        if port is not None:
            cutter.SetInputConnection(port)
        else:
            cutter.SetInputData(self.dataset)
        cutter.GenerateTrianglesOn()
        cutter.Update()
        self._cutter = cutter
        return cutter.GetOutputPort()

    def _field_association(self, name):
        for field in self.fields:
            if field.name == name:
                return field.association
        return "cell"

    def _build_lookup_table(self, data_range, signed):
        from vtkmodules.vtkCommonCore import vtkLookupTable
        low, high = map(float, data_range)
        if not math.isfinite(low) or not math.isfinite(high):
            low, high = 0.0, 1.0
        if abs(high - low) < 1e-30:
            pad = max(abs(high) * 0.05, 1e-12)
            low, high = low - pad, high + pad
        if signed:
            limit = max(abs(low), abs(high), 1e-12)
            low, high = -limit, limit
        lut = vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        lut.SetRange(low, high)
        lut.Build()
        for i in range(256):
            t = i / 255.0
            if signed:
                # Blue -> near-white -> red diverging palette, centred on zero.
                if t < 0.5:
                    q = t * 2.0
                    rgb = (0.12 + 0.76*q, 0.30 + 0.65*q, 0.78 + 0.20*q)
                else:
                    q = (t - 0.5) * 2.0
                    rgb = (0.88 + 0.10*q, 0.95 - 0.73*q, 0.98 - 0.78*q)
            else:
                # Deep blue -> cyan -> warm yellow; sequential and perceptually ordered.
                if t < 0.55:
                    q = t / 0.55
                    rgb = (0.08 + 0.05*q, 0.18 + 0.60*q, 0.42 + 0.47*q)
                else:
                    q = (t - 0.55) / 0.45
                    rgb = (0.13 + 0.83*q, 0.78 + 0.14*q, 0.89 - 0.72*q)
            lut.SetTableValue(i, *rgb, 1.0)
        return lut

    def _rebuild(self, *, preserve_camera: bool = False):
        if self.dataset is None or self.field_name is None:
            return
        from vtkmodules.vtkRenderingCore import vtkDataSetMapper, vtkActor
        from vtkmodules.vtkFiltersModeling import vtkOutlineFilter
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper
        from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor

        old_camera = None
        if preserve_camera:
            camera = self._renderer.GetActiveCamera()
            old_camera = (
                camera.GetPosition(), camera.GetFocalPoint(), camera.GetViewUp(),
                camera.GetParallelProjection(), camera.GetParallelScale(), camera.GetViewAngle(),
            )
        self._renderer.RemoveAllViewProps()
        # The orientation widget is a separate overlay and survives renderer props cleanup.
        source = self._source_for_render()
        mapper = vtkDataSetMapper()
        if source is not None:
            mapper.SetInputConnection(source)
        else:
            mapper.SetInputData(self.dataset)
        association = self._field_association(self.field_name)
        if association == "point":
            mapper.SetScalarModeToUsePointFieldData()
            attrs = self.dataset.GetPointData()
        else:
            mapper.SetScalarModeToUseCellFieldData()
            attrs = self.dataset.GetCellData()
        array = attrs.GetArray(self.field_name)
        if array is None:
            raise ValueError(f"В VTK не найден массив {self.field_name!r}.")
        mapper.SelectColorArray(self.field_name)
        mapper.SetColorModeToMapScalars()
        info = next((item for item in self.fields if item.name == self.field_name), None)
        data_range = array.GetRange()
        self._lut = self._build_lookup_table(data_range, bool(info.signed if info else False))
        mapper.SetLookupTable(self._lut)
        mapper.SetScalarRange(*self._lut.GetRange())
        mapper.ScalarVisibilityOn()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetInterpolationToPhong()
        actor.GetProperty().SetEdgeVisibility(self.show_edges)
        actor.GetProperty().SetLineWidth(0.75)
        self._renderer.AddActor(actor)

        self._scalar_bar = vtkScalarBarActor()
        self._scalar_bar.SetLookupTable(self._lut)
        self._scalar_bar.SetTitle(f"{info.label if info else self.field_name}\n{info.unit if info else ''}")
        self._scalar_bar.SetNumberOfLabels(5)
        self._scalar_bar.SetWidth(0.12)
        self._scalar_bar.SetHeight(0.68)
        self._scalar_bar.SetPosition(0.86, 0.16)
        self._renderer.AddActor2D(self._scalar_bar)

        if self.view_kind == "3d":
            outline = vtkOutlineFilter()
            if source is not None:
                outline.SetInputConnection(source)
            else:
                outline.SetInputData(self.dataset)
            outline.Update()
            outline_mapper = vtkPolyDataMapper()
            outline_mapper.SetInputConnection(outline.GetOutputPort())
            outline_actor = vtkActor()
            outline_actor.SetMapper(outline_mapper)
            outline_actor.GetProperty().SetColor(0.52, 0.57, 0.64)
            outline_actor.GetProperty().SetLineWidth(1.0)
            self._renderer.AddActor(outline_actor)
            self._outline_actor = outline_actor
        self._mapper, self._actor = mapper, actor
        self._renderer.ResetCameraClippingRange()
        if old_camera is None:
            self._set_default_camera()
        else:
            camera = self._renderer.GetActiveCamera()
            pos, focal, up, parallel, scale, angle = old_camera
            camera.SetPosition(*pos)
            camera.SetFocalPoint(*focal)
            camera.SetViewUp(*up)
            camera.SetParallelProjection(parallel)
            camera.SetParallelScale(scale)
            camera.SetViewAngle(angle)
            self._renderer.ResetCameraClippingRange()
        self._render()

    def _set_default_camera(self):
        bounds = self.dataset.GetBounds()
        center = np.array([0.5*(bounds[2*i]+bounds[2*i+1]) for i in range(3)], dtype=float)
        span = max(float(np.linalg.norm([bounds[1]-bounds[0], bounds[3]-bounds[2], bounds[5]-bounds[4]])), 1.0)
        camera = self._renderer.GetActiveCamera()
        if self.view_kind == "3d":
            direction = np.array((1.0, -1.5, 1.15), dtype=float)
            direction /= np.linalg.norm(direction)
            camera.SetFocalPoint(*center)
            camera.SetPosition(*(center + direction * 2.8 * span))
            camera.SetViewUp(0.0, 0.0, 1.0)
            camera.SetViewAngle(30.0)
            camera.ParallelProjectionOff()
        else:
            axis = {"x": 0, "y": 1, "z": 2}[self.view_kind]
            direction = np.zeros(3); direction[axis] = 1.0
            up = (0.0, 0.0, 1.0) if axis in (0, 1) else (0.0, 1.0, 0.0)
            camera.SetFocalPoint(*center)
            camera.SetPosition(*(center + direction * 3.0 * span))
            camera.SetViewUp(*up)
            camera.ParallelProjectionOn()
        self._renderer.ResetCamera()
        if self.view_kind != "3d":
            camera.SetParallelProjection(True)
            camera.SetParallelScale(max(span * 0.55, 1e-6))
        self._renderer.ResetCameraClippingRange()

    def fit_view(self):
        if self.dataset is None:
            return
        # vtkRenderer.ResetCamera preserves viewing direction and view-up while
        # recomputing focal point/distance to fit the complete active geometry.
        self._renderer.ResetCamera()
        self._renderer.ResetCameraClippingRange()
        self._render()

    def set_camera_axis(self, axis: str, polarity: int = 1):
        if self.view_kind != "3d":
            return
        axis = str(axis).lower()
        if axis not in "xyz":
            raise ValueError("Ось камеры должна быть x, y или z.")
        camera = self._renderer.GetActiveCamera()
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        distance = max(float(np.linalg.norm(np.asarray(camera.GetPosition()) - focal)), 1e-6)
        direction = np.zeros(3); direction["xyz".index(axis)] = 1.0 if int(polarity) >= 0 else -1.0
        up = (0.0, 1.0, 0.0) if axis == "z" else (0.0, 0.0, 1.0)
        camera.SetPosition(*(focal + direction * distance))
        camera.SetViewUp(*up)
        camera.OrthogonalizeViewUp()
        self._renderer.ResetCameraClippingRange()
        self._render()

    def set_isometric_view(self):
        if self.dataset is None:
            return
        self._set_default_camera()
        self._render()

    def finalize(self):
        if self._axes_widget is not None:
            try:
                self._axes_widget.SetEnabled(0)
                self._axes_widget.SetInteractor(None)
            except Exception:
                pass
            self._axes_widget = None
        try:
            self._render_window.RemoveRenderer(self._renderer)
        except Exception:
            pass
        self.dataset = None

    def _render(self):
        try:
            if self._render_window is not None:
                self._render_window.Render()
        except Exception:
            pass
