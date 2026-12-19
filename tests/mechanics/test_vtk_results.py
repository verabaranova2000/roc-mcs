import numpy as np
import pytest

from roc_mcs.mechanics.vtk_results import (
    add_mechanical_derived_fields,
    read_vtk_dataset,
    summarize_result_field,
)


def _make_one_hex_grid():
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkHexahedron, vtkUnstructuredGrid
    from vtkmodules.util.numpy_support import numpy_to_vtk

    points = vtkPoints()
    for xyz in (
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    ):
        points.InsertNextPoint(*xyz)
    grid = vtkUnstructuredGrid()
    grid.SetPoints(points)
    cell = vtkHexahedron()
    for i in range(8):
        cell.GetPointIds().SetId(i, i)
    grid.InsertNextCell(cell.GetCellType(), cell.GetPointIds())

    def add_array(attributes, name, values, ncomp=1):
        array = numpy_to_vtk(np.asarray(values, dtype=np.float64), deep=True)
        array.SetName(name)
        array.SetNumberOfComponents(ncomp)
        attributes.AddArray(array)

    # SfePy convention: [xx, yy, zz, gamma_xy, gamma_xz, gamma_yz].
    add_array(grid.GetCellData(), "cauchy_strain", [[0.01, 0.02, 0.03, 0.04, 0.06, 0.08]], 6)
    add_array(grid.GetCellData(), "cauchy_stress", [[10, 20, 30, 4, 5, 6]], 6)
    add_array(grid.GetPointData(), "u", np.tile([[3.0, 4.0, 0.0]], (8, 1)), 3)
    return grid


def test_derived_strain_components_respect_engineering_shear_convention():
    grid = _make_one_hex_grid()
    fields = add_mechanical_derived_fields(grid)
    cell = grid.GetCellData()
    get = lambda name: cell.GetArray(name).GetTuple1(0)

    eps = np.array([
        [0.01, 0.02, 0.03],
        [0.02, 0.02, 0.04],
        [0.03, 0.04, 0.03],
    ])
    principal = np.linalg.eigvalsh(eps)
    assert get("epsilon_xx") == pytest.approx(0.01)
    assert get("gamma_xy") == pytest.approx(0.04)
    assert get("volumetric_strain") == pytest.approx(0.06)
    assert get("principal_strain_min") == pytest.approx(principal[0])
    assert get("principal_strain_mid") == pytest.approx(principal[1])
    assert get("principal_strain_max") == pytest.approx(principal[2])
    assert any(item.name == "principal_strain_max" for item in fields)


def test_derived_stress_and_strain_energy_are_physically_consistent():
    grid = _make_one_hex_grid()
    add_mechanical_derived_fields(grid)
    cell = grid.GetCellData()
    get = lambda name: cell.GetArray(name).GetTuple1(0)

    sigma = np.array([
        [10.0, 4.0, 5.0],
        [4.0, 20.0, 6.0],
        [5.0, 6.0, 30.0],
    ])
    principal = np.linalg.eigvalsh(sigma)
    assert get("principal_stress_min") == pytest.approx(principal[0])
    assert get("principal_stress_max") == pytest.approx(principal[2])
    assert get("mean_normal_stress") == pytest.approx(20.0)
    assert get("hydrostatic_pressure") == pytest.approx(-20.0)
    expected_energy = 0.5 * (10*.01 + 20*.02 + 30*.03 + 4*.04 + 5*.06 + 6*.08)
    assert get("strain_energy_density") == pytest.approx(expected_energy)
    assert get("von_mises_equivalent_stress") > 0.0


def test_point_displacements_and_cell_volume_weighted_statistics():
    grid = _make_one_hex_grid()
    add_mechanical_derived_fields(grid)
    point = grid.GetPointData()
    assert point.GetArray("displacement_magnitude").GetTuple1(0) == pytest.approx(5.0)

    stats = summarize_result_field(grid, "volumetric_strain")
    assert stats["association"] == "cell"
    assert stats["count"] == 1
    assert stats["mean"] == pytest.approx(0.06)
    assert stats["statistics_method"] == "volume-weighted cell statistics"

    disp_stats = summarize_result_field(grid, "displacement_magnitude")
    assert disp_stats["association"] == "point"
    assert disp_stats["mean"] == pytest.approx(5.0)
    assert disp_stats["statistics_method"] == "nodal arithmetic statistics"


def test_derived_field_generation_is_idempotent():
    grid = _make_one_hex_grid()
    first = add_mechanical_derived_fields(grid)
    n_first = grid.GetCellData().GetNumberOfArrays()
    second = add_mechanical_derived_fields(grid)
    assert grid.GetCellData().GetNumberOfArrays() == n_first
    assert {item.name for item in first} == {item.name for item in second}


def test_legacy_vtk_reader_loads_mesh_and_builds_derived_fields(tmp_path):
    from vtkmodules.vtkIOLegacy import vtkUnstructuredGridWriter

    grid = _make_one_hex_grid()
    path = tmp_path / "sample.vtk"
    writer = vtkUnstructuredGridWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(grid)
    writer.SetFileTypeToBinary()
    assert writer.Write() == 1

    loaded = read_vtk_dataset(path)
    assert loaded.GetNumberOfPoints() == 8
    assert loaded.GetNumberOfCells() == 1
    assert loaded.GetCellData().GetArray("principal_stress_max") is not None
