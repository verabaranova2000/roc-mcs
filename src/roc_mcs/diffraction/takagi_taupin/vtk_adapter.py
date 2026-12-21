"""VTK sampler for FEM displacement u and its full gradient grad(u).

Coordinates and displacement stored by the current Crystal Mechanics VTK
writer are in mm. Query coordinates and returned displacements use SI m;
spatial gradients are dimensionless. Points outside the FEM domain are
reported through an explicit validity mask and are never silently extrapolated.
"""
from __future__ import annotations

import numpy as np


class VTKDisplacementFieldSampler:
    def __init__(self, probed_dataset, *, displacement_name: str, gradient_name: str):
        self._dataset = probed_dataset
        self.displacement_name = displacement_name
        self.gradient_name = gradient_name

    @classmethod
    def from_dataset(cls, dataset, displacement_name: str = "u"):
        try:
            from vtkmodules.vtkCommonDataModel import vtkDataObject
            from vtkmodules.vtkFiltersGeneral import vtkGradientFilter
            from vtkmodules.util.numpy_support import vtk_to_numpy
        except ImportError as exc:  # pragma: no cover - optional runtime dep
            raise RuntimeError("VTKDisplacementFieldSampler requires VTK") from exc
        point_data = dataset.GetPointData()
        u_array = point_data.GetArray(displacement_name)
        if u_array is None:
            raise ValueError(f"VTK point-data array {displacement_name!r} was not found")
        u = np.asarray(vtk_to_numpy(u_array), dtype=np.float64)
        if u.shape != (dataset.GetNumberOfPoints(), 3) or not np.isfinite(u).all():
            raise ValueError(f"VTK {displacement_name!r} must be finite point data with shape (N,3)")

        gradient = vtkGradientFilter()
        gradient.SetInputData(dataset)
        gradient.SetInputScalars(vtkDataObject.FIELD_ASSOCIATION_POINTS, displacement_name)
        gradient.SetResultArrayName("tt_grad_u")
        gradient.SetFasterApproximation(False)
        gradient.Update()
        output = gradient.GetOutput()
        if output is None or output.GetNumberOfPoints() != dataset.GetNumberOfPoints():
            raise RuntimeError("VTK gradient filter did not produce a point-wise result")
        grad_array = output.GetPointData().GetArray("tt_grad_u")
        if grad_array is None:
            raise RuntimeError("VTK gradient filter did not produce 'tt_grad_u'")
        grad = np.asarray(vtk_to_numpy(grad_array), dtype=np.float64)
        if grad.shape != (dataset.GetNumberOfPoints(), 9) or not np.isfinite(grad).all():
            raise ValueError(f"VTK gradient must have shape (N,9), got {grad.shape}")
        return cls(output, displacement_name=displacement_name, gradient_name="tt_grad_u")

    def _probe(self, points_m: np.ndarray):
        try:
            from vtkmodules.vtkCommonCore import vtkPoints
            from vtkmodules.vtkCommonDataModel import vtkPolyData
            from vtkmodules.vtkFiltersCore import vtkProbeFilter
            from vtkmodules.util.numpy_support import vtk_to_numpy
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("VTK sampling requires VTK") from exc
        points = np.asarray(points_m, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("points_m must be a finite (N,3) array in metres")
        query_points = vtkPoints()
        for point_mm in points * 1.0e3:
            query_points.InsertNextPoint(float(point_mm[0]), float(point_mm[1]), float(point_mm[2]))
        query = vtkPolyData()
        query.SetPoints(query_points)

        probe = vtkProbeFilter()
        probe.SetInputData(query)
        probe.SetSourceData(self._dataset)
        probe.Update()
        sampled = probe.GetOutput().GetPointData()
        valid_array = sampled.GetArray("vtkValidPointMask")
        if valid_array is None:
            raise RuntimeError("VTK probe did not provide vtkValidPointMask")
        valid = np.asarray(vtk_to_numpy(valid_array), dtype=np.uint8).reshape(-1).astype(bool)
        u_array = sampled.GetArray(self.displacement_name)
        grad_array = sampled.GetArray(self.gradient_name)
        if u_array is None or grad_array is None:
            raise RuntimeError("VTK probe did not return displacement and gradient arrays")
        u_mm = np.asarray(vtk_to_numpy(u_array), dtype=np.float64)
        grad_flat = np.asarray(vtk_to_numpy(grad_array), dtype=np.float64)
        if u_mm.shape != (len(points), 3) or grad_flat.shape != (len(points), 9):
            raise RuntimeError("VTK probe returned unexpected displacement/gradient shapes")
        return u_mm, grad_flat, valid

    def sample_with_mask(self, points_m: np.ndarray):
        """Return `(u_m, grad_u, valid)`; invalid field samples are NaN-filled."""
        points = np.asarray(points_m, dtype=np.float64)
        u_mm, grad_flat, valid = self._probe(points)
        u_m = np.full((len(points), 3), np.nan, dtype=np.float64)
        grad = np.full((len(points), 3, 3), np.nan, dtype=np.float64)
        u_m[valid] = u_mm[valid] * 1.0e-3
        grad[valid] = grad_flat[valid].reshape(-1, 3, 3)
        return u_m, grad, valid

    def sample(self, points_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(u_m, grad_u)` and raise if any query point is outside FEM."""
        u_m, grad, valid = self.sample_with_mask(points_m)
        if not valid.all():
            bad = np.flatnonzero(~valid)
            raise ValueError(
                f"{bad.size} of {len(valid)} TT query points lie outside the FEM mesh; "
                f"first invalid indices: {bad[:8].tolist()}"
            )
        return u_m, grad

    def sample_gradient(self, points_m: np.ndarray) -> np.ndarray:
        return self.sample(points_m)[1]

    def sample_displacement(self, points_m: np.ndarray) -> np.ndarray:
        return self.sample(points_m)[0]

    def sample_gradient_with_mask(self, points_m: np.ndarray):
        """Return `(grad_u, valid)` for clipped characteristic domains."""
        _u, grad, valid = self.sample_with_mask(points_m)
        return grad, valid

    def sample_valid_mask(self, points_m: np.ndarray) -> np.ndarray:
        """Test query points against the actual FEM domain without extrapolation."""
        _u, _grad, valid = self.sample_with_mask(points_m)
        return valid
