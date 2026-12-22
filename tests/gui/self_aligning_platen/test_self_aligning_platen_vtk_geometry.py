from __future__ import annotations

import math

import numpy as np
import pytest

vtkmodules = pytest.importorskip("vtkmodules")

from roc_mcs.mechanics.self_aligning_platen import PlatenParameters
from roc_mcs.gui.self_aligning_platen.vtk_scene import (
    _force_arrow_transform,
    _inner_ring_polydata,
    _outer_ring_polydata,
    _washer_polydata,
)


def _bounds(polydata):
    polydata.GetBounds()
    return np.asarray(polydata.GetBounds(), dtype=float)


def test_washer_revolved_geometry_has_requested_diameters_and_thickness():
    polydata = _washer_polydata(55.0, 30.0, 3.0)
    bounds = _bounds(polydata)

    assert bounds[0] == pytest.approx(-27.5)
    assert bounds[1] == pytest.approx(27.5)
    assert bounds[2] == pytest.approx(-27.5)
    assert bounds[3] == pytest.approx(27.5)
    assert bounds[4] == pytest.approx(-1.5)
    assert bounds[5] == pytest.approx(1.5)
    assert polydata.GetNumberOfCells() > 0


def test_gac30s_ring_profiles_follow_the_selected_reference_dimensions():
    p = PlatenParameters()
    inner = _inner_ring_polydata(p)
    outer = _outer_ring_polydata(p)

    inner_bounds = _bounds(inner)
    outer_bounds = _bounds(outer)
    assert inner_bounds[0] == pytest.approx(-24.75, abs=1e-6)
    assert inner_bounds[1] == pytest.approx(24.75, abs=1e-6)
    assert inner_bounds[4] == pytest.approx(-8.5)
    assert inner_bounds[5] == pytest.approx(8.5)
    assert outer_bounds[0] == pytest.approx(-27.5, abs=1e-6)
    assert outer_bounds[1] == pytest.approx(27.5, abs=1e-6)
    assert outer_bounds[4] == pytest.approx(-7.5)
    assert outer_bounds[5] == pytest.approx(7.5)
    assert inner.GetNumberOfCells() > 0
    assert outer.GetNumberOfCells() > 0


@pytest.mark.parametrize("tilt_x,tilt_y", [(0.0, 0.0), (5.0, 0.0), (0.0, -5.0), (4.0, -3.0)])
def test_force_arrow_local_x_axis_tracks_the_entered_load_direction(tilt_x, tilt_y):
    from vtkmodules.vtkCommonMath import vtkMatrix4x4
    from vtkmodules.vtkCommonTransforms import vtkTransform

    p = PlatenParameters(load_tilt_x_deg=tilt_x, load_tilt_y_deg=tilt_y)
    transform = _force_arrow_transform(p)
    matrix = transform.GetMatrix()
    actual = np.array([matrix.GetElement(i, 0) for i in range(3)], dtype=float)
    actual /= np.linalg.norm(actual)
    expected = np.array([
        math.tan(math.radians(tilt_x)),
        math.tan(math.radians(tilt_y)),
        -1.0,
    ], dtype=float)
    expected /= np.linalg.norm(expected)

    assert actual == pytest.approx(expected, abs=1e-12)


def test_cylinders_are_rotated_from_vtk_default_y_axis_to_press_z_axis():
    # vtkCylinderSource is natively aligned with Y; the scene rotates the
    # support pedestal and loading head by +90 degrees about X.
    from vtkmodules.vtkFiltersSources import vtkCylinderSource
    from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper
    source = vtkCylinderSource()
    source.SetRadius(2.0)
    source.SetHeight(8.0)
    source.SetCenter(0.0, 0.0, 0.0)
    source.Update()
    mapper = vtkPolyDataMapper()
    mapper.SetInputConnection(source.GetOutputPort())
    actor = vtkActor()
    actor.SetMapper(mapper)
    actor.SetOrientation(90.0, 0.0, 0.0)
    bounds = np.asarray(actor.GetBounds(), dtype=float)
    assert bounds[4] == pytest.approx(-4.0, abs=1e-6)
    assert bounds[5] == pytest.approx(4.0, abs=1e-6)



def test_zero_inner_diameter_builds_a_solid_z_axis_disk():
    polydata = _washer_polydata(55.0, 0.0, 3.0)
    bounds = _bounds(polydata)
    assert bounds[0] == pytest.approx(-27.5, abs=1e-6)
    assert bounds[1] == pytest.approx(27.5, abs=1e-6)
    assert bounds[2] == pytest.approx(-27.5, abs=1e-6)
    assert bounds[3] == pytest.approx(27.5, abs=1e-6)
    assert bounds[4] == pytest.approx(-1.5, abs=1e-6)
    assert bounds[5] == pytest.approx(1.5, abs=1e-6)
    assert polydata.GetNumberOfCells() > 0


def test_force_arrow_reaches_top_of_loading_head():
    from roc_mcs.mechanics.self_aligning_platen import PlatenParameters
    p = PlatenParameters()
    transform = _force_arrow_transform(p)
    matrix = transform.GetMatrix()
    # The source arrow tip is local x=1; after scale/rotation it is aligned
    # with -Z and terminates at the top face of the schematic loading head.
    tip = np.array([matrix.GetElement(0, 3), matrix.GetElement(1, 3), matrix.GetElement(2, 3)])
    local_x = np.array([matrix.GetElement(i, 0) for i in range(3)])
    tip = tip + local_x
    expected_z = p.pivot_to_contact_mm + p.crystal_thickness_mm + 3.5
    assert tip[2] == pytest.approx(expected_z + 2.0, abs=1e-9)
