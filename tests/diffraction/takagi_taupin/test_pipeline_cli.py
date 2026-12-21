import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

vtk = pytest.importorskip("vtkmodules")
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkStructuredGrid
from vtkmodules.vtkIOLegacy import vtkStructuredGridWriter
from vtkmodules.util.numpy_support import numpy_to_vtk

ROOT = Path(__file__).resolve().parents[3]


def _write_zero_displacement_vtk(path: Path):
    points = vtkPoints()
    for k in range(3):
        for j in range(3):
            for i in range(3):
                points.InsertNextPoint(float(i), float(j), float(k))  # mm
    grid = vtkStructuredGrid()
    grid.SetDimensions(3, 3, 3)
    grid.SetPoints(points)
    displacement = numpy_to_vtk(np.zeros((27, 3), dtype=np.float64), deep=True)
    displacement.SetName("u")
    grid.GetPointData().AddArray(displacement)
    writer = vtkStructuredGridWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(grid)
    writer.SetFileTypeToASCII()
    assert writer.Write() == 1


def test_cli_fem_vtk_to_riemann_map_end_to_end(tmp_path):
    script = ROOT / "tools" / "run_takagi_taupin.py"
    spec = importlib.util.spec_from_file_location("run_takagi_taupin_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    vtk_path = tmp_path / "zero_u.vtk"
    _write_zero_displacement_vtk(vtk_path)
    config = {
        "schema": "roc_mcs.takagi_taupin.v1",
        "input_vtk": str(vtk_path),
        "output_dir": str(tmp_path / "out"),
        "geometry": {
            "body_to_crystal": np.eye(3).tolist(),
            "direction_s0_crystal": [1, 0, 0],
            "direction_sh_crystal": [0, 1, 0],
            "H_angular_per_m_crystal": [0, 0, 2e10],
            "source_origin_body_m": [0.2e-3, 0.2e-3, 0.2e-3],
        },
        "physics": {
            "energy_eV": 17479.34,
            "chi_h_re_im": [1e-6, 0.0],
            "chi_minus_h_re_im": [1e-6, 0.0],
            "theta_bragg_rad": 0.2,
            "polarization": "sigma",
        },
        "grid": {"max_s0_m": 0.5e-3, "max_sh_m": 0.5e-3, "n_s0": 8, "n_sh": 7},
    }
    config_path = tmp_path / "run.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    outputs = module.run_config(config_path)
    assert Path(outputs["riemann_npz"]).is_file()
    assert Path(outputs["riemann_map"]).is_file()
    assert Path(outputs["numerical_diagnostics"]).is_file()
    assert Path(outputs["ideal_reference_comparison"]).is_file()
    assert Path(outputs["summary"]).is_file()
    numerical = json.loads(Path(outputs["numerical_diagnostics"]).read_text(encoding="utf-8"))
    assert numerical["resolution"]["analytic_reference"]["available"] is True
    summary = json.loads(Path(outputs["summary"]).read_text(encoding="utf-8"))
    assert "numerical_status" in summary
    assert "bragg_geometry_status" in summary
    with np.load(outputs["riemann_npz"]) as data:
        np.testing.assert_allclose(data["W_cells"], 0.0, atol=1e-14)
        assert data["riemann"].shape == (9, 8)


def test_cli_marks_recurrence_descendants_invalid_when_characteristic_grid_exits_fem(tmp_path):
    script = ROOT / "tools" / "run_takagi_taupin.py"
    spec = importlib.util.spec_from_file_location("run_takagi_taupin_partial_domain_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    vtk_path = tmp_path / "zero_u.vtk"
    _write_zero_displacement_vtk(vtk_path)  # 0..2 mm in each Cartesian coordinate.
    config = {
        "schema": "roc_mcs.takagi_taupin.v1",
        "input_vtk": str(vtk_path),
        "output_dir": str(tmp_path / "out_partial"),
        "geometry": {
            "body_to_crystal": np.eye(3).tolist(),
            "direction_s0_crystal": [1, 0, 0],
            "direction_sh_crystal": [0, 1, 0],
            "H_angular_per_m_crystal": [0, 0, 2e10],
            "source_origin_body_m": [0.2e-3, 0.2e-3, 0.2e-3],
        },
        "physics": {
            "energy_eV": 17479.34,
            "chi_h_re_im": [1e-6, 0.0],
            "chi_minus_h_re_im": [1e-6, 0.0],
            "theta_bragg_rad": 0.2,
            "polarization": "sigma",
        },
        "grid": {"max_s0_m": 2.5e-3, "max_sh_m": 0.5e-3, "n_s0": 10, "n_sh": 5},
    }
    config_path = tmp_path / "run_partial.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    outputs = module.run_config(config_path)
    with np.load(outputs["riemann_npz"]) as data:
        valid_cells = data["valid_cells_mask"]
        valid_nodes = data["valid_nodes_mask"]
        assert valid_cells.any() and (~valid_cells).any()
        assert valid_nodes.any() and (~valid_nodes).any()
        # Once the integration stencil leaves the FEM volume along s0, later
        # rows cannot be considered valid merely because an endpoint was probed.
        first_invalid_cell_row = np.flatnonzero(~valid_cells.all(axis=1))[0]
        assert not valid_nodes[first_invalid_cell_row + 1 :, 1:].any()


def test_cli_blocks_point_source_profile_when_bragg_geometry_is_inconsistent(tmp_path):
    script = ROOT / "tools" / "run_takagi_taupin.py"
    spec = importlib.util.spec_from_file_location("run_takagi_taupin_block_profile_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    vtk_path = tmp_path / "zero_u.vtk"
    _write_zero_displacement_vtk(vtk_path)
    config = {
        "schema": "roc_mcs.takagi_taupin.v1",
        "input_vtk": str(vtk_path),
        "output_dir": str(tmp_path / "out_block_profile"),
        "geometry": {
            "body_to_crystal": np.eye(3).tolist(),
            "direction_s0_crystal": [1, 0, 0],
            "direction_sh_crystal": [0, 1, 0],
            "H_angular_per_m_crystal": [0, 0, 2e10],
            "source_origin_body_m": [0.2e-3, 0.2e-3, 0.2e-3],
        },
        "physics": {
            "energy_eV": 17479.34,
            "chi_h_re_im": [1e-7, 0.0],
            "chi_minus_h_re_im": [1e-7, 0.0],
            "theta_bragg_rad": 0.2,
            "polarization": "sigma",
        },
        "grid": {"max_s0_m": 0.5e-3, "max_sh_m": 0.5e-3, "n_s0": 8, "n_sh": 8},
        "point_source_exit_profile": {
            "enabled": True,
            "thickness_m": 0.2e-3,
            "inward_surface_normal_body": [0, 0, 1],
            "profile_axis_body": [1, 0, 0],
            "n_points": 32,
        },
    }
    config_path = tmp_path / "run_block_profile.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    outputs = module.run_config(config_path)
    summary = json.loads(Path(outputs["summary"]).read_text(encoding="utf-8"))
    assessment = summary["scientific_assessment"]
    assert assessment["point_source_exit_profile_requested"] is True
    assert assessment["point_source_exit_profile_skipped"] is True
    assert assessment["quantitative_experimental_interpretation_allowed"] is False
    assert "exit_profile_npz" not in outputs
    assert not (tmp_path / "out_block_profile" / "point_source_exit_profile.npz").exists()
