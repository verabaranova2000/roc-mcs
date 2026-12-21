import numpy as np
import pytest

vtk = pytest.importorskip("vtkmodules")
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkStructuredGrid
from vtkmodules.util.numpy_support import numpy_to_vtk

from roc_mcs.diffraction.takagi_taupin.vtk_adapter import VTKDisplacementFieldSampler


def _affine_grid():
    points = vtkPoints()
    for k in range(3):
        for j in range(3):
            for i in range(3):
                points.InsertNextPoint(float(i), float(j), float(k))
    grid = vtkStructuredGrid()
    grid.SetDimensions(3, 3, 3)
    grid.SetPoints(points)
    coords = np.array([points.GetPoint(i) for i in range(points.GetNumberOfPoints())])
    A = np.array([[0.2, 0.3, 0.5], [0.7, 1.1, 1.3], [1.7, 1.9, 2.3]])
    u_mm = coords @ A.T
    data = numpy_to_vtk(u_mm, deep=True)
    data.SetName("u")
    grid.GetPointData().AddArray(data)
    return grid, A


def test_vtk_gradient_and_probe_recover_affine_displacement_field_in_si():
    grid, A = _affine_grid()
    sampler = VTKDisplacementFieldSampler.from_dataset(grid)
    # The VTK dataset coordinates are mm; query API takes metres.
    points_m = np.array([[0.5e-3, 0.5e-3, 0.5e-3], [1.25e-3, 1.0e-3, 0.75e-3]])
    u_m, grad = sampler.sample(points_m)
    np.testing.assert_allclose(grad, np.broadcast_to(A, (2,3,3)), rtol=1e-10, atol=1e-10)
    expected_u_m = (points_m * 1.0e3) @ A.T * 1.0e-3
    np.testing.assert_allclose(u_m, expected_u_m, rtol=1e-6, atol=1e-10)


def test_vtk_probe_rejects_points_outside_mesh():
    grid, _ = _affine_grid()
    sampler = VTKDisplacementFieldSampler.from_dataset(grid)
    with pytest.raises(ValueError, match="outside the FEM mesh"):
        sampler.sample(np.array([[10e-3, 0.5e-3, 0.5e-3]]))


def test_vtk_sampler_can_report_outside_mask_without_extrapolating():
    grid, _ = _affine_grid()
    sampler = VTKDisplacementFieldSampler.from_dataset(grid)
    points_m = np.array([[0.5e-3, 0.5e-3, 0.5e-3], [10e-3, 0.5e-3, 0.5e-3]])
    u_m, grad, valid = sampler.sample_with_mask(points_m)
    np.testing.assert_array_equal(valid, [True, False])
    assert np.isfinite(u_m[0]).all() and np.isfinite(grad[0]).all()
    assert np.isnan(u_m[1]).all() and np.isnan(grad[1]).all()
