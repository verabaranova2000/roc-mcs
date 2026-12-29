from __future__ import annotations

"""VTK scene for the standalone monochromator assembly and central rays."""

from typing import Any
import math

import numpy as np

from roc_mcs.monochromator_optics.model import MonochromatorOpticsResult, OpticalRay
from roc_mcs.monochromator_optics.parametric_assembly import build_parametric_assembly


class MonochromatorVTKScene:
    """Renderer-only adapter. All geometry is supplied by the pure optics model."""

    def __init__(self, render_window, interactor=None):
        import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
        from vtkmodules.vtkRenderingCore import vtkRenderer

        self.render_window = render_window
        self.interactor = interactor
        self.renderer = vtkRenderer()
        self.renderer.SetBackground(0.965, 0.975, 0.985)
        self.renderer.SetBackground2(0.83, 0.88, 0.93)
        self.renderer.SetGradientBackground(True)
        self.render_window.AddRenderer(self.renderer)
        self._actors: list[Any] = []
        self._result: MonochromatorOpticsResult | None = None
        self._assembly = None
        from roc_mcs.gui.instrument_kinematics.beam_appearance_model import normalize_beam_appearance
        self._beam_appearance = normalize_beam_appearance({
            "kalpha1_color": "#D1495B", "kalpha2_color": "#277DA1",
            "kalpha1_opacity": 0.95, "kalpha2_opacity": 0.95,
        })
        self._closed = False
        self.render_window.SetMultiSamples(0)
        self.render_window.SetAlphaBitPlanes(1)

    def _add_actor(self, actor) -> None:
        self.renderer.AddActor(actor)
        self._actors.append(actor)

    @staticmethod
    def _property(actor, color, opacity=1.0, *, ambient=0.22, diffuse=0.78):
        prop = actor.GetProperty()
        prop.SetColor(*color)
        prop.SetOpacity(float(opacity))
        prop.SetAmbient(float(ambient))
        prop.SetDiffuse(float(diffuse))
        prop.SetSpecular(0.12)
        prop.SetSpecularPower(18.0)
        return actor

    def _cylinder(self, radius: float, length: float, center, axis: str,
                  color, opacity: float, *, wireframe: bool = False):
        from vtkmodules.vtkFiltersSources import vtkCylinderSource
        from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
        from vtkmodules.vtkCommonTransforms import vtkTransform
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper, vtkActor

        source = vtkCylinderSource()
        source.SetRadius(float(radius))
        source.SetHeight(float(length))
        source.SetResolution(96)
        source.CappingOn()
        transform = vtkTransform()
        # PreMultiply is VTK's default: queue the translation first so that
        # rotation acts on the local cylinder before it is moved to its centre.
        transform.Translate(*map(float, center))
        if axis == "z":
            transform.RotateX(90.0)  # vtkCylinderSource axis is +Y
        elif axis == "x":
            transform.RotateZ(-90.0)  # +Y -> +X
        elif axis != "y":
            raise ValueError(f"Неизвестная ось цилиндра: {axis}")
        transform_filter = vtkTransformPolyDataFilter()
        transform_filter.SetTransform(transform)
        transform_filter.SetInputConnection(source.GetOutputPort())
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(transform_filter.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        self._property(actor, color, opacity)
        if wireframe:
            actor.GetProperty().SetRepresentationToWireframe()
            actor.GetProperty().SetLineWidth(1.0)
        self._add_actor(actor)
        return actor


    def _mesh_actor(self, part):
        """Convert one validated pure-mechanics mesh into a lit VTK actor."""
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkFiltersCore import vtkPolyDataNormals
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper, vtkActor

        points = vtkPoints()
        for point in part.vertices:
            points.InsertNextPoint(*map(float, point))
        cells = vtkCellArray()
        for triangle in part.triangles:
            cells.InsertNextCell(3)
            for index in triangle:
                cells.InsertCellPoint(int(index))
        poly = vtkPolyData()
        poly.SetPoints(points)
        poly.SetPolys(cells)
        normals = vtkPolyDataNormals()
        normals.SetInputData(poly)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        normals.SplittingOff()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        self._property(actor, part.color, part.opacity,
                       ambient=0.28 if part.metallic else 0.22,
                       diffuse=0.72 if part.metallic else 0.78)
        prop = actor.GetProperty()
        prop.SetSpecular(0.42 if part.metallic else 0.24)
        prop.SetSpecularPower(34.0 if part.metallic else 24.0)
        prop.SetEdgeVisibility(False)
        self._add_actor(actor)
        return actor

    def _draw_degree_scale(self, radius: float, z: float) -> None:
        """Draw circumferential graduations on the vertical outer scale band."""
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper, vtkActor

        points = vtkPoints()
        lines = vtkCellArray()
        scale_base_z = float(z) - 6.0
        for degree in range(360):
            theta = math.radians(float(degree))
            major = degree % 10 == 0
            medium = degree % 5 == 0
            tick_height = 3.4 if major else 2.2 if medium else 1.1
            x, y = float(radius) * math.cos(theta), float(radius) * math.sin(theta)
            first = points.InsertNextPoint(x, y, scale_base_z)
            second = points.InsertNextPoint(x, y, scale_base_z + tick_height)
            lines.InsertNextCell(2)
            lines.InsertCellPoint(first)
            lines.InsertCellPoint(second)

        # A continuous datum line makes the graduation legible in oblique view.
        baseline_ids = []
        baseline_radius = float(radius) + 0.25
        for degree in range(361):
            theta = math.radians(float(degree))
            baseline_ids.append(points.InsertNextPoint(
                baseline_radius * math.cos(theta),
                baseline_radius * math.sin(theta),
                scale_base_z,
            ))
        lines.InsertNextCell(len(baseline_ids))
        for point_id in baseline_ids:
            lines.InsertCellPoint(point_id)

        poly = vtkPolyData()
        poly.SetPoints(points)
        poly.SetLines(lines)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(0.30, 0.20, 0.10)
        prop.SetLineWidth(1.0)
        prop.SetOpacity(0.88)
        self._add_actor(actor)

    def _line(self, start, end, color, width=2.0, opacity=1.0):
        from vtkmodules.vtkFiltersSources import vtkLineSource
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper, vtkActor

        source = vtkLineSource()
        source.SetPoint1(*map(float, start))
        source.SetPoint2(*map(float, end))
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*color)
        prop.SetLineWidth(float(width))
        prop.SetOpacity(float(opacity))
        self._add_actor(actor)
        return actor

    def _sphere(self, center, radius, color, opacity=1.0):
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper, vtkActor

        source = vtkSphereSource()
        source.SetCenter(*map(float, center))
        source.SetRadius(float(radius))
        source.SetThetaResolution(32)
        source.SetPhiResolution(24)
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(source.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        self._property(actor, color, opacity)
        self._add_actor(actor)
        return actor

    def _source_patch(self, corners_world_mm: np.ndarray, center_world_mm: np.ndarray):
        """Draw the finite rectangular anode patch in its physical world pose."""
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper, vtkActor

        corners = np.asarray(corners_world_mm, dtype=float)
        center = np.asarray(center_world_mm, dtype=float)
        if corners.shape != (4, 3) or center.shape != (3,) or not np.isfinite(corners).all():
            raise ValueError("Геометрия анодного пятна должна иметь форму 4×3 и конечные координаты")
        points = vtkPoints()
        for point in corners:
            points.InsertNextPoint(*map(float, point))
        polygons = vtkCellArray()
        polygons.InsertNextCell(4)
        for index in (0, 1, 3, 2):
            polygons.InsertCellPoint(index)
        poly = vtkPolyData()
        poly.SetPoints(points)
        poly.SetPolys(polygons)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtkActor()
        actor.SetMapper(mapper)
        self._property(actor, (0.82, 0.40, 0.16), 0.72, ambient=0.45, diffuse=0.55)
        actor.GetProperty().SetEdgeVisibility(True)
        actor.GetProperty().SetEdgeColor(0.25, 0.13, 0.07)
        actor.GetProperty().SetLineWidth(2.0)
        self._add_actor(actor)
        # The marker is deliberately sub-mm: the patch outline, not an enlarged
        # bead, carries the physical focal-spot dimensions.
        self._sphere(center, 0.18, (0.18, 0.16, 0.14), 1.0)
        for first, second in ((0, 1), (1, 3), (3, 2), (2, 0)):
            self._line(corners[first], corners[second], (0.24, 0.12, 0.05), 1.5, 0.95)

    def _crystal(self, vertices: np.ndarray):
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper, vtkActor

        points = vtkPoints()
        for point in np.asarray(vertices, dtype=float):
            points.InsertNextPoint(*map(float, point))
        faces = vtkCellArray()
        for face in ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
                     (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
            faces.InsertNextCell(4)
            for index in face:
                faces.InsertCellPoint(index)
        poly = vtkPolyData()
        poly.SetPoints(points)
        poly.SetPolys(faces)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtkActor()
        actor.SetMapper(mapper)
        self._property(actor, (0.76, 0.57, 0.32), 0.95)
        actor.GetProperty().SetEdgeVisibility(True)
        actor.GetProperty().SetEdgeColor(0.28, 0.20, 0.12)
        actor.GetProperty().SetLineWidth(1.2)
        self._add_actor(actor)

    def _text(self, position, text, color=(0.12, 0.16, 0.2)):
        from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

        actor = vtkBillboardTextActor3D()
        actor.SetInput(str(text))
        actor.SetPosition(*map(float, position))
        prop = actor.GetTextProperty()
        prop.SetColor(*color)
        prop.SetFontSize(15)
        prop.SetBold(True)
        prop.SetShadow(True)
        self._add_actor(actor)
        return actor

    def _ray(self, ray: OpticalRay, result: MonochromatorOpticsResult):
        is_kalpha1 = ray.name == "Kα₁"
        prefix = "kalpha1" if is_kalpha1 else "kalpha2"
        style = self._beam_appearance
        if not style[f"{prefix}_visible"]:
            return
        raw_color = style[f"{prefix}_color"].lstrip("#")
        color = tuple(int(raw_color[index:index + 2], 16) / 255.0 for index in (0, 2, 4))
        opacity = float(style[f"{prefix}_opacity"])
        cfg = result.config
        x_end = max(cfg.collimator_start_x_mm + cfg.collimator_length_mm + 80.0,
                    cfg.crystal_to_reference_mm, float(ray.crystal_point[0]) + 80.0)
        dx = float(ray.direction[0])
        end = ray.crystal_point + (x_end - float(ray.crystal_point[0])) / dx * ray.direction
        # Incoming source-to-crystal segment.
        self._line(ray.source_point, ray.crystal_point, color, 1.4, opacity * 0.60)
        # The complete geometrical central path is always displayed. A ray not
        # transmitted by the aperture is rendered lighter/dashed by short dashes.
        if ray.passes_system:
            self._line(ray.crystal_point, end, color, 2.4, opacity)
        else:
            direction = (end - ray.crystal_point)
            length = float(np.linalg.norm(direction))
            unit = direction / max(length, 1e-12)
            period, dash = 8.0, 4.0
            s = 0.0
            while s < length:
                e = min(s + dash, length)
                self._line(ray.crystal_point + s * unit, ray.crystal_point + e * unit,
                           color, 1.8, opacity * 0.45)
                s += period
        self._sphere(ray.crystal_point, 1.5, color, 1.0)

    def _bundle_ray(self, bundle, index: int, result: MonochromatorOpticsResult):
        """Draw one representative weighted finite-source ray without actor explosion."""
        is_kalpha1 = bundle.name == "Kα₁"
        prefix = "kalpha1" if is_kalpha1 else "kalpha2"
        style = self._beam_appearance
        if not style[f"{prefix}_visible"] or not bool(bundle.hit_crystal[index]):
            return
        source = bundle.source_points[index]
        crystal = bundle.crystal_points[index]
        direction = bundle.exit_directions[index]
        if not (np.isfinite(source).all() and np.isfinite(crystal).all() and np.isfinite(direction).all()):
            return
        dx = float(direction[0])
        if dx <= 1.0e-12:
            return
        cfg = result.config
        x_end = max(cfg.collimator_start_x_mm + cfg.collimator_length_mm + 80.0,
                    cfg.crystal_to_reference_mm, float(crystal[0]) + 80.0)
        end = crystal + (x_end - float(crystal[0])) / dx * direction
        raw_color = style[f"{prefix}_color"].lstrip("#")
        color = tuple(int(raw_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        reflectivity = float(bundle.reflectivity[index])
        opacity = float(style[f"{prefix}_opacity"]) * (0.18 + 0.82 * math.sqrt(max(0.0, reflectivity)))
        if not bool(bundle.passes_system[index]):
            opacity *= 0.40
        self._line(source, crystal, color, 0.75, opacity * 0.45)
        self._line(crystal, end, color, 1.1, opacity)

    def _draw_finite_bundle(self, bundle, result: MonochromatorOpticsResult, maximum: int = 28):
        """Select a deterministic spread of weighted rays across the slit footprint."""
        candidates = np.flatnonzero(
            bundle.hit_crystal & np.isfinite(bundle.slit_points).all(axis=1)
            & (bundle.reflectivity > 1.0e-8)
        )
        if candidates.size == 0:
            return
        candidates = candidates[np.argsort(bundle.slit_points[candidates, 1])]
        if candidates.size > maximum:
            selected_positions = np.linspace(0, candidates.size - 1, maximum).round().astype(int)
            candidates = candidates[selected_positions]
        for index in candidates:
            self._bundle_ray(bundle, int(index), result)

    def set_result(self, result: MonochromatorOpticsResult, *, reset_camera: bool = True):
        if self._closed:
            return
        self.renderer.RemoveAllViewProps()
        self._actors.clear()
        self._result = result
        cfg = result.config
        housing_r = cfg.housing_outer_diameter_mm / 2.0
        tube_start = cfg.collimator_start_x_mm
        tube_end = tube_start + cfg.collimator_length_mm
        tube_r = cfg.collimator_outer_diameter_mm / 2.0
        optical_shift = np.array((cfg.crystal_offset_x_mm,
                                  cfg.crystal_offset_y_mm,
                                  cfg.crystal_offset_z_mm), dtype=float)

        # Сборка и её параметры живут вне VTK; здесь только отображение компонентов.
        crystal_vertices = np.asarray(result.bragg_trace.crystal_vertices, dtype=float) + optical_shift
        self._assembly = build_parametric_assembly(cfg, crystal_vertices)
        for component in self._assembly.components:
            self._mesh_actor(component.mesh)

        z_top = cfg.housing_height_mm / 2.0
        # Деления и крепёж не дорисовываются: они должны поступать из отдельных
        # деталей сборки после восстановления их размеров по чертежам.

        crystal_center = np.mean(crystal_vertices, axis=0)
        self._crystal(crystal_vertices)
        if result.source_patch_corners_world_mm is not None and result.source_frame is not None:
            self._source_patch(
                result.source_patch_corners_world_mm,
                result.source_frame.center_mm,
            )
            # Keep the physical emission axis and anode normal explicit. The
            # central Bragg ray is a distinct actor; the two are not silently
            # conflated if a future installation pose model adds misalignment.
            frame = result.source_frame
            self._line(frame.center_mm, frame.center_mm + 22.0 * frame.beam_axis,
                       (0.86, 0.34, 0.08), 2.0, 0.92)
            self._line(frame.center_mm, frame.center_mm + 15.0 * frame.target_normal,
                       (0.18, 0.58, 0.72), 1.5, 0.88)
            self._sphere(frame.center_mm, 0.18, (0.18, 0.16, 0.14), 1.0)
            source_cfg = result.config.source_model_config()
            self._text(
                result.source_frame.center_mm + result.source_frame.target_normal * 2.0,
                (
                    "Анод · физическое пятно "
                    f"{source_cfg.focal_short_mm:.3f}×{source_cfg.focal_long_mm:.3f} мм"
                ),
                (0.32, 0.17, 0.08),
            )
        else:
            self._sphere(result.bragg_trace.source_point + optical_shift, 0.25,
                         (0.22, 0.28, 0.34), 1.0)
        for ray in result.rays:
            self._ray(ray, result)
        if result.finite_beam is not None:
            for bundle in result.finite_beam.bundles:
                self._draw_finite_bundle(bundle, result)

        # Concise annotations distinguish the drawing-derived assembly from
        # uncertain dimensions without crowding the open-top view.
        self._text((0.0, -housing_r-13.0, z_top+7.0),
                   "Открытый корпус · Ø103* · без крышки", (0.35, 0.22, 0.08))
        self._text((housing_r+22.0, -30.0, 25.0),
                   "Экран · сектор ±45° · R=95*", (0.35, 0.22, 0.08))
        self._text((tube_end+8.0, -18.0, 0.0),
                   "Круглая труба · Ø24 / проход Ø18 · L≈255", (0.20, 0.22, 0.25))
        self._text((cfg.slit_position_x_mm+2.0, -18.0, 18.0),
                   "Переходный адаптер · 27×63 / окно-капсула 10×27", (0.20, 0.22, 0.25))
        self._text((crystal_center[0]-28.0,
                    crystal_center[1]+18.0,
                    crystal_center[2]+30.0),
                   "Кристаллодержатель · сборочный envelope 62×53", (0.20, 0.24, 0.28))
        self._text((cfg.slit_position_x_mm+2.0,
                    cfg.slit_center_y_mm+5.0,
                    cfg.slit_center_z_mm+7.0),
                   "Капсульное окно 10×27 · по чертежу", (0.28, 0.22, 0.12))
        if result.finite_beam is not None:
            self._text((tube_start+8.0, tube_r+8.0, 2.0),
                       "Darwin-weighted finite-focus bundle", (0.18, 0.24, 0.30))

        self.renderer.SetUseDepthPeeling(True)
        self.renderer.SetMaximumNumberOfPeels(80)
        self.renderer.SetOcclusionRatio(0.08)
        self.renderer.ResetCameraClippingRange()
        if reset_camera:
            self.set_isometric_view()
        else:
            self.render_window.Render()


    def mechanical_diagnostics(self, *, exact_collision_check: bool = False) -> dict:
        """Размерные цепи и диагностика; точную SAT-проверку можно включить отдельно."""
        if self._assembly is None:
            return {"dimensions": {}, "interferences": ()}
        return {"dimensions": self._assembly.dimension_report(),
                "interferences": self._assembly.collision_report(broad_phase_only=not exact_collision_check)}

    def set_beam_appearance(self, values: dict | None) -> None:
        """Apply the shared toolbar's wavelength-specific central-ray styles."""
        if self._closed:
            return
        from roc_mcs.gui.instrument_kinematics.beam_appearance_model import normalize_beam_appearance
        normalized = normalize_beam_appearance(values)
        if normalized == self._beam_appearance:
            return
        self._beam_appearance = normalized
        if self._result is not None:
            # Keep camera orientation while rebuilding only the current scene.
            self.set_result(self._result, reset_camera=False)

    def fit_view(self):
        if self._closed:
            return
        self.renderer.ResetCamera()
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    def set_isometric_view(self):
        if self._closed:
            return
        camera = self.renderer.GetActiveCamera()
        # Centre the full assembly (including the projecting collimator and the
        # lower mounting spindle), not only the optical reflection point.
        focal = np.asarray((155.0, 0.0, -38.0), dtype=float)
        camera.SetFocalPoint(*map(float, focal))
        # View direction is chosen so +X appears to the left on screen, matching
        # the supplied drawing's output direction and keeping the bore visible.
        direction = np.asarray((0.0, -1.0, -0.20), dtype=float)
        direction /= np.linalg.norm(direction)
        distance = 520.0
        camera.SetPosition(*(focal - distance * direction))
        right = np.asarray((-1.0, 0.0, 0.0), dtype=float)
        up = np.cross(right, direction)
        up /= np.linalg.norm(up)
        camera.SetViewUp(*map(float, up))
        camera.ParallelProjectionOn()
        camera.SetParallelScale(150.0)
        camera.OrthogonalizeViewUp()
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    def set_camera_axis(self, axis: str, polarity: int = 1):
        if self._closed:
            return
        axis = str(axis).lower()
        if axis not in {"x", "y", "z"}:
            return
        camera = self.renderer.GetActiveCamera()
        focal = np.asarray(camera.GetFocalPoint(), dtype=float)
        vector = np.zeros(3, dtype=float)
        vector["xyz".index(axis)] = 1.0 if int(polarity) >= 0 else -1.0
        camera.SetPosition(*(focal + vector * 280.0))
        camera.SetViewUp(0.0, 0.0, 1.0) if axis != "z" else camera.SetViewUp(0.0, 1.0, 0.0)
        camera.ParallelProjectionOn()
        camera.SetParallelScale(150.0)
        camera.OrthogonalizeViewUp()
        self.renderer.ResetCameraClippingRange()
        self.render_window.Render()

    def close(self):
        self._closed = True
        try:
            self.renderer.RemoveAllViewProps()
            self.render_window.RemoveRenderer(self.renderer)
        except Exception:
            pass
        self._actors.clear()
