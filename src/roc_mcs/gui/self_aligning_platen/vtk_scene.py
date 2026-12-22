"""VTK renderer for the standalone self-aligning platen workbench."""
from __future__ import annotations

import math

import numpy as np


def _revolved_profile(profile, *, resolution: int = 128):
    """Create a closed axisymmetric solid from an (r,z) cross-section polygon."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkQuad

    points = vtkPoints()
    polys = vtkCellArray()
    count_profile = len(profile)
    for r, z in profile:
        for j in range(resolution):
            phi = 2.0 * math.pi * j / resolution
            points.InsertNextPoint(float(r * math.cos(phi)), float(r * math.sin(phi)), float(z))
    for i in range(count_profile):
        ni = (i + 1) % count_profile
        for j in range(resolution):
            nj = (j + 1) % resolution
            quad = vtkQuad()
            ids = (i * resolution + j, i * resolution + nj,
                   ni * resolution + nj, ni * resolution + j)
            for k, point_id in enumerate(ids):
                quad.GetPointIds().SetId(k, point_id)
            polys.InsertNextCell(quad)
    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(polys)
    return poly


def _washer_polydata(outer_d: float, inner_d: float, thickness: float):
    """Return a Z-axis washer; an inner diameter of zero is a solid disk."""
    ro, ri, half = outer_d * 0.5, inner_d * 0.5, thickness * 0.5
    if ri <= 1.0e-12:
        # vtkCylinderSource is centred on and aligned with Y by default.
        # Convert its solid capped cylinder to the instrument's Z axis.
        from vtkmodules.vtkFiltersSources import vtkCylinderSource
        from vtkmodules.vtkCommonTransforms import vtkTransform
        from vtkmodules.vtkFiltersGeneral import vtkTransformPolyDataFilter
        source = vtkCylinderSource()
        source.SetRadius(ro)
        source.SetHeight(2.0 * half)
        source.SetResolution(128)
        source.CappingOn()
        source.SetCenter(0.0, 0.0, 0.0)
        transform = vtkTransform()
        transform.RotateX(90.0)
        orient = vtkTransformPolyDataFilter()
        orient.SetTransform(transform)
        orient.SetInputConnection(source.GetOutputPort())
        orient.Update()
        return orient.GetOutput()
    return _revolved_profile([(ri, -half), (ro, -half), (ro, half), (ri, half)])


def _axisymmetric_section_polydata(profile):
    """Filled meridional section at y=0 for an axisymmetric r-z profile."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkPolygon

    points = vtkPoints()
    cells = vtkCellArray()
    for sign in (1.0, -1.0):
        contour = list(profile) if sign > 0 else list(reversed(profile))
        polygon = vtkPolygon()
        polygon.GetPointIds().SetNumberOfIds(len(contour))
        for i, (radius, z) in enumerate(contour):
            point_id = points.InsertNextPoint(float(sign * radius), 0.0, float(z))
            polygon.GetPointIds().SetId(i, point_id)
        cells.InsertNextCell(polygon)
    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return poly


def _rectangular_section_polydata(width: float, height: float):
    """Filled rectangular X-Z section, centered on its local origin."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkQuad

    points = vtkPoints()
    half_w, half_h = 0.5 * float(width), 0.5 * float(height)
    for x, z in ((-half_w, -half_h), (half_w, -half_h),
                 (half_w, half_h), (-half_w, half_h)):
        points.InsertNextPoint(x, 0.0, z)
    quad = vtkQuad()
    for i in range(4):
        quad.GetPointIds().SetId(i, i)
    cells = vtkCellArray()
    cells.InsertNextCell(quad)
    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    return poly


def _inner_ring_polydata(p):
    radius = 0.5 * p.bearing_spherical_diameter_mm
    half = 0.5 * p.bearing_inner_ring_width_mm
    bore = 0.5 * p.bearing_bore_mm
    zvals = np.linspace(-half, half, 81)
    profile = [(bore, -half), (math.sqrt(max(radius * radius - half * half, 0.0)), -half)]
    profile.extend((math.sqrt(max(radius * radius - float(z) ** 2, 0.0)), float(z)) for z in zvals[1:])
    profile.extend([(bore, half)])
    return _revolved_profile(profile)


def _outer_ring_polydata(p):
    radius = 0.5 * p.bearing_spherical_diameter_mm + p.bearing_clearance_mm
    half = 0.5 * p.bearing_outer_ring_width_mm
    outer = 0.5 * p.bearing_outer_diameter_mm
    zvals = np.linspace(half, -half, 81)
    profile = [(math.sqrt(max(radius * radius - half * half, 0.0)), half), (outer, half),
               (outer, -half),
               (math.sqrt(max(radius * radius - half * half, 0.0)), -half)]
    profile.extend((math.sqrt(max(radius * radius - float(z) ** 2, 0.0)), float(z)) for z in zvals[1:-1])
    return _revolved_profile(profile)


def _matrix_for_rotation(theta_x_deg: float, theta_y_deg: float, cx: float, cy: float):
    from vtkmodules.vtkCommonMath import vtkMatrix4x4
    x, y = math.radians(theta_x_deg), math.radians(theta_y_deg)
    sx, cxr = math.sin(x), math.cos(x)
    sy, cyr = math.sin(y), math.cos(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cxr, -sx], [0.0, sx, cxr]])
    ry = np.array([[cyr, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cyr]])
    rotation = ry @ rx
    mat = vtkMatrix4x4()
    mat.Identity()
    for i in range(3):
        for j in range(3):
            mat.SetElement(i, j, float(rotation[i, j]))
    mat.SetElement(0, 3, float(cx))
    mat.SetElement(1, 3, float(cy))
    return mat


def _load_direction(parameters) -> np.ndarray:
    tx = math.tan(math.radians(parameters.load_tilt_x_deg))
    ty = math.tan(math.radians(parameters.load_tilt_y_deg))
    direction = np.array([tx, ty, -1.0], dtype=float)
    return direction / float(np.linalg.norm(direction))


def _force_arrow_transform(parameters):
    """Place a vtkArrowSource (+X axis) along the applied compressive force."""
    from vtkmodules.vtkCommonTransforms import vtkTransform

    direction = _load_direction(parameters)
    source_axis = np.array([1.0, 0.0, 0.0])
    axis = np.cross(source_axis, direction)
    axis_norm = float(np.linalg.norm(axis))
    dot = float(np.clip(np.dot(source_axis, direction), -1.0, 1.0))
    transform = vtkTransform()  # PreMultiply: T · R · S maps the local +X arrow correctly.
    head_top = parameters.pivot_to_contact_mm + parameters.crystal_thickness_mm + 3.5
    arrow_length = max(10.0, 0.22 * parameters.bearing_outer_diameter_mm)
    # Keep the arrow tip visibly above (not embedded in) the loading head.
    transform.Translate(0.0, 0.0, head_top + arrow_length + 2.0)
    if axis_norm > 1e-12:
        transform.RotateWXYZ(math.degrees(math.atan2(axis_norm, dot)), *(axis / axis_norm))
    elif dot < 0.0:
        transform.RotateWXYZ(180.0, 0.0, 1.0, 0.0)
    transform.Scale(arrow_length, 4.0, 4.0)
    return transform


class SelfAligningPlatenVTKScene:
    """Independent renderer for 2-D elevations, pressure map and 3-D assembly."""

    def __init__(self, render_window, interactor, *, view_kind: str = "3d", theme: str = "dark"):
        import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper, vtkRenderer
        from vtkmodules.vtkRenderingAnnotation import vtkAxesActor
        from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget

        self._render_window = render_window
        self._interactor = interactor
        self.view_kind = str(view_kind)
        self.theme = "dark" if str(theme).lower() == "dark" else "light"
        self._renderer = vtkRenderer()
        self._render_window.AddRenderer(self._renderer)
        self._actors: dict[str, object] = {}
        self._section_actors: dict[str, object] = {}
        self._pipelines: list[object] = []
        self._result = None
        self._parameters = None
        self._scalar_bar = None
        self._orientation_widget = None
        self._axes_actor = None
        self._renderer.SetBackground(*self._background())

        axes = vtkAxesActor()
        self._axes_actor = axes
        self._orientation_widget = vtkOrientationMarkerWidget()
        self._orientation_widget.SetOrientationMarker(axes)
        self._orientation_widget.SetInteractor(interactor)
        self._orientation_widget.SetViewport(0.0, 0.0, 0.16, 0.24)
        self._orientation_widget.SetEnabled(1)
        self._orientation_widget.InteractiveOff()

        self._build_scene()
        self._set_default_camera()

    def _background(self):
        return (0.075, 0.09, 0.115) if self.theme == "dark" else (0.965, 0.972, 0.985)

    def _actor_from_polydata(self, name, polydata, color, *, opacity=1.0, edge=False):
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
        from vtkmodules.vtkFiltersCore import vtkPolyDataNormals

        normals = vtkPolyDataNormals()
        normals.SetInputData(polydata)
        normals.ConsistencyOn()
        normals.AutoOrientNormalsOn()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(*color)
        actor.GetProperty().SetOpacity(float(opacity))
        actor.GetProperty().SetInterpolationToPhong()
        actor.GetProperty().SetSpecular(0.24)
        actor.GetProperty().SetSpecularPower(24.0)
        actor.GetProperty().SetEdgeVisibility(bool(edge))
        self._renderer.AddActor(actor)
        self._actors[name] = actor
        self._pipelines.extend([normals, mapper])
        return actor

    def _build_scene(self, parameters=None):
        from vtkmodules.vtkFiltersSources import vtkCubeSource, vtkCylinderSource, vtkArrowSource
        from vtkmodules.vtkRenderingCore import vtkPolyDataMapper, vtkActor, vtkTextActor
        from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor
        from vtkmodules.vtkCommonCore import vtkPoints, vtkFloatArray
        from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray, vtkQuad
        from vtkmodules.vtkCommonTransforms import vtkTransform

        p = parameters if parameters is not None else self._default_geometry_parameters()
        self._parameters = p
        dark = self.theme == "dark"
        steel = (0.72, 0.76, 0.82) if dark else (0.48, 0.53, 0.60)
        lower = (0.30, 0.47, 0.67) if dark else (0.25, 0.43, 0.65)
        upper = (0.92, 0.62, 0.20) if dark else (0.80, 0.47, 0.10)
        crystal_color = (0.20, 0.70, 0.86) if dark else (0.08, 0.49, 0.68)
        base_color = (0.34, 0.39, 0.46) if dark else (0.56, 0.60, 0.66)

        # GAC 30S two rings. The spherical interfaces use catalogue dk and an
        # explicit radial clearance; the remaining edge/lip profile is idealized.
        outer_pd = _outer_ring_polydata(p)
        inner_pd = _inner_ring_polydata(p)
        self._actor_from_polydata("bearing_outer", outer_pd, steel, opacity=0.58)
        self._actor_from_polydata("bearing_inner", inner_pd, (0.90, 0.72, 0.38), opacity=1.0)

        # Thin washers: editable nominal dimensions, not asserted drawing data.
        lower_pd = _washer_polydata(p.lower_washer_outer_diameter_mm,
                                    p.lower_washer_inner_diameter_mm,
                                    p.lower_washer_thickness_mm)
        upper_pd = _washer_polydata(p.upper_washer_outer_diameter_mm,
                                    p.upper_washer_inner_diameter_mm,
                                    p.upper_washer_thickness_mm)
        self._actor_from_polydata("washer_lower", lower_pd, lower, opacity=1.0)
        self._actor_from_polydata("washer_upper", upper_pd, upper, opacity=1.0)

        # Fixed support pedestal under the lower washer.
        base = vtkCylinderSource()
        base.SetRadius(0.5 * p.bearing_outer_diameter_mm * 0.82)
        base.SetHeight(5.0)
        base.SetResolution(96)
        base.SetCenter(0.0, 0.0, 0.0)
        base.Update()
        base_actor = self._actor_from_polydata("support_base", base.GetOutput(), base_color)
        # vtkCylinderSource is natively aligned with +Y.  The press axis is Z.
        base_actor.SetOrientation(90.0, 0.0, 0.0)
        self._pipelines.append(base)

        # The spherical centre is a kinematic reference, not a physical part.
        from vtkmodules.vtkFiltersSources import vtkSphereSource
        pivot = vtkSphereSource()
        pivot.SetRadius(0.85)
        pivot.SetThetaResolution(24)
        pivot.SetPhiResolution(16)
        pivot.Update()
        self._actor_from_polydata("pivot_center", pivot.GetOutput(), (0.95, 0.24, 0.18), opacity=1.0)
        self._pipelines.append(pivot)

        # Crystal is fixed to the press axis; the moving upper washer pivots
        # beneath it. This is the intended self-aligning-platen contact layout.
        crystal = vtkCubeSource()
        crystal.SetXLength(p.crystal_x_mm)
        crystal.SetYLength(p.crystal_y_mm)
        crystal.SetZLength(p.crystal_thickness_mm)
        crystal.SetCenter(0.0, 0.0, p.pivot_to_contact_mm + 0.5 * p.crystal_thickness_mm)
        crystal.Update()
        self._actor_from_polydata("crystal", crystal.GetOutput(), crystal_color, opacity=0.90, edge=True)
        self._pipelines.append(crystal)

        # Axial loading head is schematic (no manufacturer geometry is assumed).
        ram = vtkCylinderSource()
        ram.SetRadius(6.0)
        ram.SetHeight(7.0)
        ram.SetResolution(64)
        ram.SetCenter(0.0, 0.0, 0.0)
        ram.Update()
        ram_actor = self._actor_from_polydata("loading_head", ram.GetOutput(), steel, opacity=0.9)
        # As for the support pedestal, the ram cylinder must run along Z.
        ram_actor.SetOrientation(90.0, 0.0, 0.0)
        self._pipelines.append(ram)

        # Panel A is a true meridional cut through the bearing centre.  It uses
        # filled X-Z profiles so the spherical interface is visible instead of
        # being hidden by the near wall of the outer ring.
        self._section_actors = {}
        if self.view_kind == "section":
            section_specs = (
                ("bearing_outer", _axisymmetric_section_polydata([
                    (math.sqrt(max((0.5 * p.bearing_spherical_diameter_mm + p.bearing_clearance_mm) ** 2
                                   - (0.5 * p.bearing_outer_ring_width_mm) ** 2, 0.0)),
                     0.5 * p.bearing_outer_ring_width_mm),
                    (0.5 * p.bearing_outer_diameter_mm, 0.5 * p.bearing_outer_ring_width_mm),
                    (0.5 * p.bearing_outer_diameter_mm, -0.5 * p.bearing_outer_ring_width_mm),
                    (math.sqrt(max((0.5 * p.bearing_spherical_diameter_mm + p.bearing_clearance_mm) ** 2
                                   - (0.5 * p.bearing_outer_ring_width_mm) ** 2, 0.0)),
                     -0.5 * p.bearing_outer_ring_width_mm),
                    *[(math.sqrt(max((0.5 * p.bearing_spherical_diameter_mm + p.bearing_clearance_mm) ** 2
                                      - z ** 2, 0.0)), z)
                      for z in np.linspace(-0.5 * p.bearing_outer_ring_width_mm,
                                           0.5 * p.bearing_outer_ring_width_mm, 81)[1:-1]],
                ]), steel),
                ("bearing_inner", _axisymmetric_section_polydata([
                    (0.5 * p.bearing_bore_mm, -0.5 * p.bearing_inner_ring_width_mm),
                    (math.sqrt(max((0.5 * p.bearing_spherical_diameter_mm) ** 2
                                   - (0.5 * p.bearing_inner_ring_width_mm) ** 2, 0.0)),
                     -0.5 * p.bearing_inner_ring_width_mm),
                    *[(math.sqrt(max((0.5 * p.bearing_spherical_diameter_mm) ** 2 - z ** 2, 0.0)), z)
                      for z in np.linspace(-0.5 * p.bearing_inner_ring_width_mm,
                                           0.5 * p.bearing_inner_ring_width_mm, 81)[1:]],
                    (0.5 * p.bearing_bore_mm, 0.5 * p.bearing_inner_ring_width_mm),
                ]), (0.90, 0.72, 0.38)),
                ("washer_lower", _axisymmetric_section_polydata([
                    (0.5 * p.lower_washer_inner_diameter_mm, -0.5 * p.lower_washer_thickness_mm),
                    (0.5 * p.lower_washer_outer_diameter_mm, -0.5 * p.lower_washer_thickness_mm),
                    (0.5 * p.lower_washer_outer_diameter_mm, 0.5 * p.lower_washer_thickness_mm),
                    (0.5 * p.lower_washer_inner_diameter_mm, 0.5 * p.lower_washer_thickness_mm),
                ]), lower),
                ("washer_upper", (
                    _rectangular_section_polydata(
                        p.upper_washer_outer_diameter_mm, p.upper_washer_thickness_mm
                    ) if p.upper_washer_inner_diameter_mm <= 1.0e-12 else
                    _axisymmetric_section_polydata([
                        (0.5 * p.upper_washer_inner_diameter_mm, -0.5 * p.upper_washer_thickness_mm),
                        (0.5 * p.upper_washer_outer_diameter_mm, -0.5 * p.upper_washer_thickness_mm),
                        (0.5 * p.upper_washer_outer_diameter_mm, 0.5 * p.upper_washer_thickness_mm),
                        (0.5 * p.upper_washer_inner_diameter_mm, 0.5 * p.upper_washer_thickness_mm),
                    ])
                ), upper),
                ("support_base", _rectangular_section_polydata(
                    p.bearing_outer_diameter_mm * 0.82, 5.0), base_color),
                ("crystal", _rectangular_section_polydata(
                    p.crystal_x_mm, p.crystal_thickness_mm), crystal_color),
                ("loading_head", _rectangular_section_polydata(12.0, 7.0), steel),
            )
            for key, poly, color in section_specs:
                # EdgeVisibility on a concave cross-section polygon makes VTK
                # draw its internal tessellation diagonals.  Use clean filled
                # regions here; material boundaries provide the visible edges.
                actor = self._actor_from_polydata(f"section_{key}", poly, color, opacity=1.0, edge=False)
                actor.GetProperty().SetLighting(False)
                self._section_actors[key] = actor

        # Force arrow along -Z. It is a diagrammatic vector, not a component.
        arrow = vtkArrowSource()
        arrow.SetTipLength(0.25)
        arrow.SetTipRadius(0.12)
        arrow.SetShaftRadius(0.035)
        arrow.SetShaftResolution(16)
        arrow.SetTipResolution(24)
        arrow.Update()
        arrow_mapper = vtkPolyDataMapper()
        arrow_mapper.SetInputConnection(arrow.GetOutputPort())
        arrow_actor = vtkActor()
        arrow_actor.SetMapper(arrow_mapper)
        arrow_actor.GetProperty().SetColor(0.88, 0.28, 0.22)
        arrow_transform = _force_arrow_transform(p)
        arrow_actor.SetUserTransform(arrow_transform)
        self._renderer.AddActor(arrow_actor)
        self._actors["force_arrow"] = arrow_actor
        self._arrow_transform = arrow_transform
        self._pipelines.extend([arrow, arrow_mapper])

        # Contact-pressure map: one quad per cell, point scalar interpolation.
        self._pressure_points = vtkPoints()
        self._pressure_cells = vtkCellArray()
        self._pressure_scalars = vtkFloatArray()
        self._pressure_scalars.SetName("Contact pressure [MPa]")
        self._pressure_poly = vtkPolyData()
        self._pressure_poly.SetPoints(self._pressure_points)
        self._pressure_poly.SetPolys(self._pressure_cells)
        self._pressure_poly.GetPointData().SetScalars(self._pressure_scalars)
        pressure_mapper = vtkPolyDataMapper()
        pressure_mapper.SetInputData(self._pressure_poly)
        pressure_mapper.SetScalarModeToUsePointData()
        pressure_mapper.SetColorModeToMapScalars()
        pressure_mapper.SetScalarRange(0.0, 1.0)
        from vtkmodules.vtkCommonCore import vtkLookupTable
        self._pressure_lut = vtkLookupTable()
        self._pressure_lut.SetNumberOfTableValues(256)
        self._pressure_lut.SetHueRange(0.667, 0.0)
        self._pressure_lut.SetSaturationRange(0.9, 0.95)
        self._pressure_lut.SetValueRange(0.95, 0.95)
        self._pressure_lut.Build()
        pressure_mapper.SetLookupTable(self._pressure_lut)
        pressure_actor = vtkActor()
        pressure_actor.SetMapper(pressure_mapper)
        pressure_actor.GetProperty().SetOpacity(0.98)
        pressure_actor.GetProperty().SetLighting(False)
        pressure_actor.GetProperty().SetEdgeVisibility(False)
        self._renderer.AddActor(pressure_actor)
        self._actors["pressure_map"] = pressure_actor
        self._pipelines.extend([pressure_mapper, self._pressure_lut])

        scalar_bar = vtkScalarBarActor()
        scalar_bar.SetLookupTable(self._pressure_lut)
        scalar_bar.SetTitle("p, MPa")
        scalar_bar.SetNumberOfLabels(5)
        scalar_bar.SetWidth(0.10)
        scalar_bar.SetHeight(0.42)
        scalar_bar.SetPosition(0.86, 0.28)
        self._renderer.AddActor2D(scalar_bar)
        self._scalar_bar = scalar_bar
        # No synthetic all-ones field: until a successful solve there is no
        # pressure result to display.  A neutral placeholder is shown instead.
        self._build_pressure_polydata(np.array([-5.0, 5.0]), np.array([-5.0, 5.0]), np.zeros((2, 2)))

        # Readable in-view explanation.  The section panel is a projection in
        # X-Z (camera looks along -Y), not a manufacturing drawing.
        self._legend_actor = vtkTextActor()
        legend_prop = self._legend_actor.GetTextProperty()
        legend_prop.SetFontSize(12)
        legend_prop.SetBold(True)
        legend_prop.SetShadow(True)
        legend_prop.SetBackgroundOpacity(0.56)
        legend_prop.SetBackgroundColor(0.06, 0.08, 0.11)
        legend_prop.SetColor(0.97, 0.98, 1.0)
        legend_prop.SetJustificationToLeft()
        legend_prop.SetVerticalJustificationToTop()
        legend_prop.SetFrame(False)
        self._legend_actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self._legend_actor.GetPositionCoordinate().SetValue(0.018, 0.975)
        self._renderer.AddActor2D(self._legend_actor)

        self._placeholder_actor = vtkTextActor()
        self._placeholder_actor.SetInput("NO PRESSURE RESULT YET\nRun the calculation to display p(x,y).")
        placeholder_prop = self._placeholder_actor.GetTextProperty()
        placeholder_prop.SetFontSize(15)
        placeholder_prop.SetBold(True)
        placeholder_prop.SetJustificationToCentered()
        placeholder_prop.SetVerticalJustificationToCentered()
        placeholder_prop.SetColor(0.35, 0.40, 0.47)
        self._placeholder_actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self._placeholder_actor.GetPositionCoordinate().SetValue(0.50, 0.50)
        self._renderer.AddActor2D(self._placeholder_actor)
        self._model_error_actor = vtkTextActor()
        error_prop = self._model_error_actor.GetTextProperty()
        error_prop.SetFontSize(12)
        error_prop.SetBold(True)
        error_prop.SetColor(0.9, 0.25, 0.20)
        error_prop.SetBackgroundOpacity(0.62)
        error_prop.SetBackgroundColor(0.06, 0.08, 0.11)
        error_prop.SetJustificationToLeft()
        error_prop.SetVerticalJustificationToTop()
        self._model_error_actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self._model_error_actor.GetPositionCoordinate().SetValue(0.018, 0.80)
        self._renderer.AddActor2D(self._model_error_actor)

        # Apply the initial mechanical assembly pose even before the solver has
        # produced a result.  An invalid input must never leave every part at
        # the origin as an unassembled pile.
        self._apply_assembly_transforms(p, p.initial_tilt_x_deg, p.initial_tilt_y_deg)
        self._update_overlay_text()

        # View-specific visibility and camera.
        self._set_default_visibility()

    @staticmethod
    def _default_geometry_parameters():
        from roc_mcs.mechanics.self_aligning_platen import default_parameters
        return default_parameters()

    def _set_default_visibility(self):
        visible = {
            "bearing_outer": True, "bearing_inner": True, "washer_lower": True,
            "washer_upper": True, "support_base": True, "crystal": True,
            "loading_head": True, "force_arrow": True,
            "pressure_map": False,
            "pivot_center": self.view_kind != "pressure",
        }
        if self.view_kind == "section":
            # A true meridional section must not be overlaid with the original
            # 3-D solids: that causes z-fighting / moire-like lines and hides
            # the spherical contact profile.  Keep only section polygons,
            # the kinematic centre marker and the applied-load arrow.
            for name in (
                "bearing_outer", "bearing_inner", "washer_lower", "washer_upper",
                "support_base", "crystal", "loading_head",
            ):
                visible[name] = False
            for actor in self._section_actors.values():
                actor.SetVisibility(True)
        if self.view_kind == "pressure":
            for name in ("bearing_outer", "bearing_inner", "washer_lower", "washer_upper",
                         "support_base", "crystal", "loading_head", "force_arrow", "pivot_center"):
                visible[name] = False
        # Do not call Render() during scene construction.  In Qt/VTK the
        # canvas is not yet inserted into its final widget hierarchy here;
        # the first frame is rendered after the caller applies a model result.
        for name, state in visible.items():
            actor = self._actors.get(name)
            if actor is not None:
                actor.SetVisibility(bool(state))
        if self._scalar_bar is not None:
            self._scalar_bar.SetVisibility(False)
        if hasattr(self, "_legend_actor"):
            self._legend_actor.SetVisibility(self.view_kind in {"section", "3d", "pressure"})
        if hasattr(self, "_placeholder_actor"):
            self._placeholder_actor.SetVisibility(self.view_kind == "pressure")
        if hasattr(self, "_model_error_actor"):
            self._model_error_actor.SetVisibility(False)

    def _update_overlay_text(self):
        if self.view_kind == "section":
            text = (
                "X-Z SECTION THROUGH GAC 30S (view along -Y)\n"
                "CYAN: CRYSTAL | AMBER: MOVING UPPER PLATE + INNER RACE\n"
                "BLUE: LOWER SUPPORT | GREY: OUTER RACE / BASE\n"
                "RED DOT: SPHERICAL CENTRE | RED ARROW: LOAD. Schematic, not a drawing."
            )
        elif self.view_kind == "3d":
            text = (
                "3D ASSEMBLY SCHEMATIC - NOT A MANUFACTURING DRAWING\n"
                "CYAN: CRYSTAL | AMBER: MOVING UPPER PLATE / INNER RACE\n"
                "BLUE: LOWER SUPPORT | GREY: OUTER RACE / BASE\n"
                "RED DOT: SPHERICAL CENTRE | RED ARROW: LOAD. Schematic, not a drawing."
            )
        elif self.view_kind == "pressure":
            if self._result is None:
                text = "CONTACT PRESSURE p(x,y) [MPa] | X HORIZONTAL, Y VERTICAL"
            else:
                values = np.asarray(self._result.pressure_MPa, dtype=float)
                mean_p = float(np.mean(values)) if values.size else 0.0
                max_p = float(np.max(values)) if values.size else 0.0
                rel_span = (float(np.ptp(values)) / max(abs(mean_p), 1.0e-15)) if values.size else 0.0
                if rel_span < 1.0e-3:
                    field_note = "NEARLY UNIFORM FIELD: the same pressure acts over almost the whole footprint."
                else:
                    field_note = "Colour represents local normal pressure; see the scale at right."
                text = (
                    "CONTACT PRESSURE p(x,y) [MPa] | X HORIZONTAL, Y VERTICAL\n"
                    f"Fn = {self._result.normal_load_N:.4g} N | mean = {mean_p:.5g} MPa | max = {max_p:.5g} MPa\n"
                    f"{field_note}"
                )
        else:
            text = ""
        if hasattr(self, "_legend_actor"):
            self._legend_actor.SetInput(text)
            self._legend_actor.GetTextProperty().SetColor(0.97, 0.98, 1.0)

    def _apply_assembly_transforms(self, p, tilt_x_deg: float, tilt_y_deg: float):
        """Place every component about the spherical centre C in millimetres."""
        from vtkmodules.vtkCommonTransforms import vtkTransform

        cx, cy = p.pivot_offset_x_mm, p.pivot_offset_y_mm
        inner_mat = _matrix_for_rotation(tilt_x_deg, tilt_y_deg, cx, cy)
        inner_transform = vtkTransform()
        inner_transform.SetMatrix(inner_mat)
        self._actors["bearing_inner"].SetUserTransform(inner_transform)

        x, y = math.radians(tilt_x_deg), math.radians(tilt_y_deg)
        sx, cxr = math.sin(x), math.cos(x)
        sy, cyr = math.sin(y), math.cos(y)
        rotation = np.array([[cyr, sy * sx, sy * cxr],
                             [0.0, cxr, -sx],
                             [-sy, cyr * sx, cyr * cxr]], dtype=float)
        upper_local_z = p.pivot_to_contact_mm - 0.5 * p.upper_washer_thickness_mm
        upper_translation = np.array([cx, cy, 0.0]) + rotation @ np.array([0.0, 0.0, upper_local_z])
        upper_mat = _matrix_for_rotation(tilt_x_deg, tilt_y_deg,
                                         float(upper_translation[0]), float(upper_translation[1]))
        upper_mat.SetElement(2, 3, float(upper_translation[2]))
        upper_transform = vtkTransform()
        upper_transform.SetMatrix(upper_mat)
        self._actors["washer_upper"].SetUserTransform(upper_transform)

        fixed = vtkTransform()
        fixed.Translate(cx, cy, 0.0)
        self._actors["bearing_outer"].SetUserTransform(fixed)

        lower_z = -0.5 * p.bearing_outer_ring_width_mm - 0.5 * p.lower_washer_thickness_mm
        lower_transform = vtkTransform()
        lower_transform.Translate(cx, cy, lower_z)
        self._actors["washer_lower"].SetUserTransform(lower_transform)

        support_z = -0.5 * p.bearing_outer_ring_width_mm - p.lower_washer_thickness_mm - 2.5
        self._actors["support_base"].SetPosition(cx, cy, support_z)
        self._actors["pivot_center"].SetPosition(cx, cy, 0.0)
        loading_head_z = p.pivot_to_contact_mm + p.crystal_thickness_mm + 3.5
        self._actors["loading_head"].SetPosition(0.0, 0.0, loading_head_z)

        # Keep the section profile actors registered to the same rigid bodies.
        if self._section_actors:
            for key, transform in (("bearing_inner", inner_transform),
                                   ("washer_upper", upper_transform),
                                   ("bearing_outer", fixed),
                                   ("washer_lower", lower_transform)):
                self._section_actors[key].SetUserTransform(transform)
            self._section_actors["support_base"].SetPosition(cx, cy, support_z)
            self._section_actors["crystal"].SetPosition(
                0.0, 0.0, p.pivot_to_contact_mm + 0.5 * p.crystal_thickness_mm)
            self._section_actors["loading_head"].SetPosition(0.0, 0.0, loading_head_z)

        self._arrow_transform = _force_arrow_transform(p)
        self._actors["force_arrow"].SetUserTransform(self._arrow_transform)

    def _build_pressure_polydata(self, x, y, pressure):
        from vtkmodules.vtkCommonCore import vtkPoints, vtkFloatArray
        from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray, vtkQuad
        points = vtkPoints()
        scalars = vtkFloatArray()
        scalars.SetName("Contact pressure [MPa]")
        ny, nx = pressure.shape
        z = (self._parameters.pivot_to_contact_mm + 0.025) if self._parameters else 0.0
        for j, yy in enumerate(y):
            for i, xx in enumerate(x):
                points.InsertNextPoint(float(xx), float(yy), z)
                scalars.InsertNextValue(float(pressure[j, i]))
        cells = vtkCellArray()
        for j in range(ny - 1):
            for i in range(nx - 1):
                q = vtkQuad()
                ids = (j * nx + i, j * nx + i + 1,
                       (j + 1) * nx + i + 1, (j + 1) * nx + i)
                for k, idx in enumerate(ids):
                    q.GetPointIds().SetId(k, idx)
                cells.InsertNextCell(q)
        self._pressure_points = points
        self._pressure_cells = cells
        self._pressure_scalars = scalars
        self._pressure_poly.SetPoints(points)
        self._pressure_poly.SetPolys(cells)
        self._pressure_poly.GetPointData().SetScalars(scalars)
        if self._result is not None:
            values = np.asarray(pressure, dtype=float)
            pmin = max(float(np.min(values)), 0.0) if values.size else 0.0
            pmax = max(float(np.max(values)), 1e-12) if values.size else 1.0
            mean_p = float(np.mean(values)) if values.size else 0.0
            if values.size and (pmax - pmin) <= 1.0e-3 * max(abs(mean_p), 1.0e-12) and pmin > 0.0:
                # A perfectly uniform field should render as a neutral, clearly
                # identified colour, not saturate the entire map at the red end.
                scale_min, scale_max = 0.5 * mean_p, 1.5 * mean_p
            elif values.size and pmin > 0.0:
                padding = max(0.08 * (pmax - pmin), 0.04 * mean_p)
                scale_min, scale_max = max(0.0, pmin - padding), pmax + padding
            else:
                scale_min, scale_max = 0.0, pmax
            mapper = self._actors["pressure_map"].GetMapper()
            mapper.SetScalarRange(scale_min, scale_max)
            self._pressure_lut.SetTableRange(scale_min, scale_max)
            self._pressure_lut.Build()
            mapper.SetLookupTable(self._pressure_lut)
        self._pressure_poly.Modified()

    def _geometry_signature(self, p):
        return tuple(float(getattr(p, name)) for name in (
            "crystal_x_mm", "crystal_y_mm", "crystal_thickness_mm",
            "bearing_bore_mm", "bearing_outer_diameter_mm", "bearing_inner_ring_width_mm",
            "bearing_outer_ring_width_mm", "bearing_spherical_diameter_mm", "bearing_clearance_mm",
            "pivot_to_contact_mm", "upper_washer_outer_diameter_mm", "upper_washer_inner_diameter_mm",
            "upper_washer_thickness_mm", "lower_washer_outer_diameter_mm",
            "lower_washer_inner_diameter_mm", "lower_washer_thickness_mm",
        ))

    def _rebuild_geometry(self, parameters):
        """Rebuild CAD actors after a valid geometry edit, preserving visibility."""
        saved_visibility = self.get_visibility_state()
        for actor in tuple(self._actors.values()):
            try:
                self._renderer.RemoveActor(actor)
            except Exception:
                pass
        for actor2d in (self._scalar_bar, getattr(self, "_legend_actor", None),
                        getattr(self, "_placeholder_actor", None),
                        getattr(self, "_model_error_actor", None)):
            if actor2d is not None:
                try:
                    self._renderer.RemoveActor2D(actor2d)
                except Exception:
                    pass
        self._actors.clear()
        self._section_actors.clear()
        self._pipelines.clear()
        self._scalar_bar = None
        self._legend_actor = None
        self._placeholder_actor = None
        self._model_error_actor = None
        self._build_scene(parameters=parameters)
        # Preserve the user's visibility choices across geometry edits.
        self.set_visibility({k: v for k, v in saved_visibility.items() if k in self._actors})

    def set_result(self, result):
        p = result.parameters
        old_signature = self._geometry_signature(self._parameters)
        new_signature = self._geometry_signature(p)
        if old_signature != new_signature:
            self._rebuild_geometry(p)
        self._result = result
        self._parameters = p

        self._apply_assembly_transforms(p, result.final_tilt_x_deg, result.final_tilt_y_deg)
        self._update_overlay_text()
        self._model_error_actor.SetVisibility(False)
        self._placeholder_actor.SetVisibility(False)

        self._build_pressure_polydata(result.grid_x_mm, result.grid_y_mm, result.pressure_MPa)
        if self.view_kind == "pressure":
            self._actors["pressure_map"].SetVisibility(True)
            self._scalar_bar.SetVisibility(True)
        else:
            self._actors["pressure_map"].SetVisibility(False)
            self._scalar_bar.SetVisibility(False)
        self._render()

    def set_model_error(self, message: str, parameters=None):
        """Invalidate result views; show current valid geometry, never a stale pressure field."""
        self._result = None
        if parameters is not None:
            old_signature = self._geometry_signature(self._parameters)
            new_signature = self._geometry_signature(parameters)
            if old_signature != new_signature:
                self._rebuild_geometry(parameters)
            self._parameters = parameters
            self._apply_assembly_transforms(
                parameters, parameters.initial_tilt_x_deg, parameters.initial_tilt_y_deg
            )
            self._update_overlay_text()
        self._actors["pressure_map"].SetVisibility(False)
        self._scalar_bar.SetVisibility(False)
        self._model_error_actor.SetInput("MODEL NOT CALCULATED\nCorrect the highlighted model condition.")
        self._model_error_actor.SetVisibility(self.view_kind in {"section", "3d"})
        self._placeholder_actor.SetInput("PRESSURE MAP NOT AVAILABLE\nSee the model diagnostics.")
        self._placeholder_actor.SetVisibility(self.view_kind == "pressure")
        self._render()

    def get_visibility_state(self) -> dict[str, bool]:
        state = {name: bool(actor.GetVisibility()) for name, actor in self._actors.items()
                 if not name.startswith("section_")}
        if self.view_kind == "section":
            for name, actor in self._section_actors.items():
                state[name] = bool(actor.GetVisibility())
        return state

    def set_visibility(self, values: dict[str, bool]):
        for name, visible in values.items():
            key = str(name)
            section_actor = self._section_actors.get(key) if self.view_kind == "section" else None
            actor = section_actor if section_actor is not None else self._actors.get(key)
            if actor is not None:
                requested = bool(visible)
                if key == "pressure_map" and self._result is None:
                    requested = False
                actor.SetVisibility(requested)
                if key == "pressure_map" and self._placeholder_actor is not None:
                    self._placeholder_actor.SetVisibility(
                        self.view_kind == "pressure" and self._result is None
                    )
            if key == "pressure_map" and self._scalar_bar is not None:
                self._scalar_bar.SetVisibility(bool(visible) and self.view_kind == "pressure")
        self._render()

    def set_theme(self, theme: str):
        self.theme = "dark" if str(theme).lower() == "dark" else "light"
        self._renderer.SetBackground(*self._background())
        self._update_overlay_text()
        self._render()

    def _set_default_camera(self):
        bounds = self._renderer.ComputeVisiblePropBounds()
        if not bounds or not np.isfinite(np.asarray(bounds, dtype=float)).all():
            center = np.zeros(3); span = 100.0
        else:
            center = np.array([(bounds[0]+bounds[1])*0.5,
                               (bounds[2]+bounds[3])*0.5,
                               (bounds[4]+bounds[5])*0.5])
            span = max(float(np.linalg.norm([bounds[1]-bounds[0],
                                             bounds[3]-bounds[2],
                                             bounds[5]-bounds[4]])), 10.0)
        camera = self._renderer.GetActiveCamera()
        if self.view_kind == "pressure":
            direction = np.array([0.0, 0.0, 1.0])
            up = (0.0, 1.0, 0.0)
            camera.SetParallelProjection(True)
            camera.SetParallelScale(max(0.52 * span, 1.0))
        elif self.view_kind == "section":
            direction = np.array([0.0, -1.0, 0.0])
            up = (0.0, 0.0, 1.0)
            camera.SetParallelProjection(True)
            camera.SetParallelScale(max(0.50 * span, 1.0))
        else:
            direction = np.array([1.0, -1.45, 1.1], dtype=float)
            direction /= np.linalg.norm(direction)
            up = (0.0, 0.0, 1.0)
            camera.ParallelProjectionOff()
        camera.SetFocalPoint(*center)
        camera.SetPosition(*(center + direction * 2.05 * span))
        camera.SetViewUp(*up)
        camera.OrthogonalizeViewUp()
        self._renderer.ResetCameraClippingRange()

    def fit_view(self):
        self._renderer.ResetCamera()
        self._renderer.ResetCameraClippingRange()
        self._render()

    def set_camera_axis(self, axis: str, polarity: int = 1):
        axis = str(axis).lower()
        if axis not in "xyz":
            raise ValueError("Ось камеры должна быть x, y или z")
        focal = np.asarray(self._renderer.GetActiveCamera().GetFocalPoint(), dtype=float)
        camera = self._renderer.GetActiveCamera()
        distance = max(float(np.linalg.norm(np.asarray(camera.GetPosition()) - focal)), 1.0)
        direction = np.zeros(3)
        direction["xyz".index(axis)] = 1.0 if int(polarity) >= 0 else -1.0
        up = (0.0, 1.0, 0.0) if axis == "z" else (0.0, 0.0, 1.0)
        camera.SetPosition(*(focal + direction * distance))
        camera.SetViewUp(*up)
        camera.OrthogonalizeViewUp()
        self._renderer.ResetCameraClippingRange()
        self._render()

    def set_isometric_view(self):
        self._set_default_camera()
        self._renderer.ResetCamera()
        self._render()

    def finalize(self):
        if self._orientation_widget is not None:
            try:
                self._orientation_widget.SetEnabled(0)
                self._orientation_widget.SetInteractor(None)
            except Exception:
                pass
            self._orientation_widget = None
        try:
            self._render_window.RemoveRenderer(self._renderer)
        except Exception:
            pass
        self._actors.clear()
        self._pipelines.clear()
        self._result = None

    def _render(self):
        try:
            if self._render_window is not None:
                self._render_window.Render()
        except Exception:
            # Render can race with Qt finalization; explicit finalize is used
            # before widgets are destroyed, so shutdown remains deterministic.
            pass
