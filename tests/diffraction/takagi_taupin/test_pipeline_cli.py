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


def test_cli_imports_authoritative_fem_orientation_and_kinematics_bragg_geometry(tmp_path):
    script = ROOT / "tools" / "run_takagi_taupin.py"
    spec = importlib.util.spec_from_file_location("run_takagi_taupin_instrument_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    from roc_mcs.diffraction_geometry.instrument_diffraction import (
        instrument_sample_frame_from_mapping,
    )

    vtk_path = tmp_path / "zero_u.vtk"
    _write_zero_displacement_vtk(vtk_path)

    instrument_path = ROOT / "config" / "instrument_kinematics_nominal.json"
    instrument_mapping = json.loads(instrument_path.read_text(encoding="utf-8"))
    expected_frame = instrument_sample_frame_from_mapping(instrument_mapping)
    metadata_path = tmp_path / "model_metadata.json"
    metadata_path.write_text(
        json.dumps({"body_to_crystal": expected_frame.body_to_crystal.tolist()}),
        encoding="utf-8",
    )

    config = {
        "schema": "roc_mcs.takagi_taupin.v1",
        "input_vtk": str(vtk_path),
        "output_dir": str(tmp_path / "out_instrument"),
        "geometry": {"source_origin_body_m": [0.7e-3, 1.0e-3, 1.0e-3]},
        "physics": {
            "energy_eV": 17479.34,
            "chi_h_re_im": [1e-6, 0.0],
            "chi_minus_h_re_im": [1e-6, 0.0],
            "polarization": "sigma",
        },
        "grid": {
            "max_s0_m": 0.2e-3,
            "max_sh_m": 0.2e-3,
            "n_s0": 8,
            "n_sh": 8,
        },
        "geometry_source": {
            "type": "instrument_kinematics",
            "instrument_kinematics_config": str(instrument_path),
            "fem_metadata": str(metadata_path),
            "orientation_tolerance": 2e-8,
            "energy_match_relative_tolerance": 1e-5,
        },
    }
    config_path = tmp_path / "run_instrument.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    outputs = module.run_config(config_path)
    assert Path(outputs["riemann_npz"]).is_file()
    assert Path(outputs["instrument_geometry"]).is_file()

    saved_geometry = json.loads(Path(outputs["instrument_geometry"]).read_text(encoding="utf-8"))
    np.testing.assert_allclose(
        saved_geometry["body_to_crystal"], expected_frame.body_to_crystal, atol=2e-8
    )
    U = np.asarray(saved_geometry["body_to_crystal"])
    np.testing.assert_allclose(
        saved_geometry["body_to_lab"],
        np.asarray(saved_geometry["crystal_to_lab"]) @ U,
        atol=2e-9,
        rtol=0.0,
    )
    s0c = np.asarray(saved_geometry["direction_s0_crystal"])
    shc = np.asarray(saved_geometry["direction_sh_crystal"])
    Hc = np.asarray(saved_geometry["H_angular_per_m_crystal"])
    np.testing.assert_allclose(saved_geometry["direction_s0_body"], U.T @ s0c, atol=1e-12)
    np.testing.assert_allclose(saved_geometry["direction_sh_body"], U.T @ shc, atol=1e-12)
    np.testing.assert_allclose(saved_geometry["H_angular_per_m_body"], U.T @ Hc, atol=1e-5)
    assert saved_geometry["hkl"] == [0, 0, -3]
    assert saved_geometry["theta_bragg_deg"] == pytest.approx(11.3534953798, abs=1e-8)

    numerical = json.loads(Path(outputs["numerical_diagnostics"]).read_text(encoding="utf-8"))
    assert numerical["bragg_geometry"]["status"] == "PASS"
    with np.load(outputs["riemann_npz"]) as data:
        assert data["riemann"].shape == (9, 9)
        saved_metadata = json.loads(str(data["metadata_json"].item()))
        np.testing.assert_allclose(saved_metadata["beam_s0_body"], U.T @ s0c, atol=1e-12)
        np.testing.assert_allclose(saved_metadata["beam_sh_body"], U.T @ shc, atol=1e-12)
        np.testing.assert_allclose(saved_metadata["H_angular_per_m_body"], U.T @ Hc, atol=1e-5)


def test_cli_refuses_instrument_geometry_when_fem_metadata_orientation_differs(tmp_path):
    script = ROOT / "tools" / "run_takagi_taupin.py"
    spec = importlib.util.spec_from_file_location("run_takagi_taupin_instrument_mismatch_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    vtk_path = tmp_path / "zero_u.vtk"
    _write_zero_displacement_vtk(vtk_path)
    instrument_path = ROOT / "config" / "instrument_kinematics_nominal.json"
    metadata_path = tmp_path / "model_metadata.json"
    metadata_path.write_text(json.dumps({"body_to_crystal": np.eye(3).tolist()}), encoding="utf-8")
    config = {
        "schema": "roc_mcs.takagi_taupin.v1",
        "input_vtk": str(vtk_path),
        "output_dir": str(tmp_path / "out_mismatch"),
        "geometry": {"source_origin_body_m": [0.7e-3, 1.0e-3, 1.0e-3]},
        "physics": {
            "energy_eV": 17479.34,
            "chi_h_re_im": [1e-6, 0.0],
            "chi_minus_h_re_im": [1e-6, 0.0],
        },
        "grid": {"max_s0_m": 0.1e-3, "max_sh_m": 0.1e-3, "n_s0": 4, "n_sh": 4},
        "geometry_source": {
            "type": "instrument_kinematics",
            "instrument_kinematics_config": str(instrument_path),
            "fem_metadata": str(metadata_path),
        },
    }
    config_path = tmp_path / "run_mismatch.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="orientations do not match"):
        module.run_config(config_path)


def test_instrument_geometry_rejects_stale_manual_energy(tmp_path):
    script = ROOT / "tools" / "run_takagi_taupin.py"
    spec = importlib.util.spec_from_file_location("run_takagi_taupin_energy_mismatch_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    from roc_mcs.diffraction_geometry.instrument_diffraction import (
        instrument_sample_frame_from_mapping,
    )

    instrument_path = ROOT / "config" / "instrument_kinematics_nominal.json"
    mapping = json.loads(instrument_path.read_text(encoding="utf-8"))
    orientation = instrument_sample_frame_from_mapping(mapping).body_to_crystal
    metadata_path = tmp_path / "model_metadata.json"
    metadata_path.write_text(json.dumps({"body_to_crystal": orientation.tolist()}), encoding="utf-8")
    cfg = {
        "geometry": {"source_origin_body_m": [0.0, 0.0, 0.0]},
        "physics": {"energy_eV": 18000.0},
        "geometry_source": {
            "type": "instrument_kinematics",
            "instrument_kinematics_config": str(instrument_path),
            "fem_metadata": str(metadata_path),
        },
    }
    with pytest.raises(ValueError, match="energy_eV disagrees"):
        module._resolve_instrument_geometry(cfg, tmp_path, tmp_path / "mesh.vtk")


def test_instrument_geometry_rejects_mixed_manual_and_derived_vectors(tmp_path):
    script = ROOT / "tools" / "run_takagi_taupin.py"
    spec = importlib.util.spec_from_file_location("run_takagi_taupin_mixed_vectors_test", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)

    from roc_mcs.diffraction_geometry.instrument_diffraction import (
        instrument_sample_frame_from_mapping,
    )

    instrument_path = ROOT / "config" / "instrument_kinematics_nominal.json"
    mapping = json.loads(instrument_path.read_text(encoding="utf-8"))
    orientation = instrument_sample_frame_from_mapping(mapping).body_to_crystal
    metadata_path = tmp_path / "model_metadata.json"
    metadata_path.write_text(json.dumps({"body_to_crystal": orientation.tolist()}), encoding="utf-8")
    cfg = {
        "geometry": {
            "source_origin_body_m": [0.0, 0.0, 0.0],
            "direction_s0_crystal": [1.0, 0.0, 0.0],
        },
        "physics": {"energy_eV": 17479.34},
        "geometry_source": {
            "type": "instrument_kinematics",
            "instrument_kinematics_config": str(instrument_path),
            "fem_metadata": str(metadata_path),
        },
    }
    with pytest.raises(ValueError, match="Do not combine.*manual geometry vectors"):
        module._resolve_instrument_geometry(cfg, tmp_path, tmp_path / "mesh.vtk")
