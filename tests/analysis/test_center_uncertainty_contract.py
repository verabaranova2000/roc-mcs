from __future__ import annotations

import numpy as np
import pandas as pd

from roc_mcs.analysis import operations
from roc_mcs.fitting.registry import MODEL_SPECS
from roc_mcs.fitting.result_normalization import build_fitted_peak_catalog


def _available_backends():
    return {
        "lmfit": True, "jax": True,
        "jax_models": {name: True for name in MODEL_SPECS},
    }


def test_fit_validation_keeps_jax_switch_and_forces_lmfit_covariance(monkeypatch):
    monkeypatch.setattr(operations, "fit_backend_availability", _available_backends)
    common = {"model": "pvoigt", "center_window": 40.0}
    assert operations._validate_fit({**common, "backend": "jax", "compute_center_uncertainty": False})[
        "compute_center_uncertainty"
    ] is False
    assert operations._validate_fit({**common, "backend": "jax", "compute_center_uncertainty": True})[
        "compute_center_uncertainty"
    ] is True
    assert operations._validate_fit({**common, "backend": "lmfit", "compute_center_uncertainty": False})[
        "compute_center_uncertainty"
    ] is True


def test_fitted_catalog_preserves_canonical_center_se_and_provenance():
    spec = MODEL_SPECS["pvoigt"]
    peak = pd.DataFrame([{
        "peak_id": 17, "x": 1, "y": 0, "theta": 12.0, "theta_index": 4,
        "prominence": 8.0, "height": 10.0,
    }])
    row = {"peak_id": 17, **{name: 1.0 for name in spec.param_names}}
    row.update({f"{name}_error": np.nan for name in spec.param_names})
    row.update({
        "theta0_error": 0.025, "theta_se_arcsec": 0.025,
        "theta_se_status": "available",
        "theta_se_method": "jax_final_normal_matrix_scaled_least_squares",
        "theta_se_dof": 31.0, "theta_se_condition": 125.0,
    })
    fitted = build_fitted_peak_catalog(peak, pd.DataFrame([row]), 3, spec)
    assert len(fitted) == 1
    assert fitted.loc[0, "peak_id"] == 17
    assert fitted.loc[0, "theta_se_arcsec"] == fitted.loc[0, "theta0_error"] == 0.025
    assert fitted.loc[0, "theta_se_status"] == "available"
    assert fitted.loc[0, "theta_se_method"] == "jax_final_normal_matrix_scaled_least_squares"
    assert fitted.loc[0, "theta_se_dof"] == 31.0


def test_legacy_theta0_stderr_is_carried_but_not_mislabeled_as_new_schema():
    spec = MODEL_SPECS["pvoigt"]
    peak = pd.DataFrame([{
        "peak_id": 18, "x": 0, "y": 0, "theta": 9.0, "theta_index": 3,
        "prominence": 4.0, "height": 6.0,
    }])
    row = {"peak_id": 18, **{name: 1.0 for name in spec.param_names}}
    row.update({f"{name}_error": np.nan for name in spec.param_names})
    row["theta0_error"] = 0.04
    fitted = build_fitted_peak_catalog(peak, pd.DataFrame([row]), 2, spec)
    assert fitted.loc[0, "theta_se_arcsec"] == 0.04
    assert fitted.loc[0, "theta_se_status"] == "legacy_theta0_error"
    assert fitted.loc[0, "theta_se_method"] == "legacy_theta0_error"


def test_fit_artifact_owns_center_uncertainty_metadata_not_spike_artifact(monkeypatch):
    from types import ModuleType, SimpleNamespace

    from roc_mcs.analysis.artifacts import ArtifactBundle

    spec = MODEL_SPECS["pvoigt"]
    theta = np.linspace(-2.0, 2.0, 9)
    detected = pd.DataFrame([{
        "peak_id": 21, "x": 0, "y": 0, "theta": 0.0, "theta_index": 4,
        "prominence": 5.0, "height": 8.0, "pixel_id": 0, "component_id": 0,
        "n_components": 1,
    }])
    fitted = detected.copy()
    fitted["theta0"] = 0.01
    fitted["theta0_error"] = 0.02
    fitted["theta_se_arcsec"] = 0.02
    fitted["theta_se_status"] = "available"
    fitted["theta_se_method"] = "jax_final_normal_matrix_scaled_least_squares"
    fitted["theta_se_dof"] = 4.0
    fitted["theta_se_condition"] = 20.0
    pixel_fit = pd.DataFrame([{
        "x": 0, "y": 0, "n_detected": 1, "n_fitted": 1,
        "fit_status": "success", "model": "pvoigt",
    }])
    fake_result = SimpleNamespace(
        theta=theta, theta_valid=np.ones(theta.shape, dtype=bool),
        image_shape=(1, 1), fit_cube=np.zeros((1, 1, len(theta))),
        residual_cube=np.zeros((1, 1, len(theta))), valid_mask=None,
        peak_catalog=detected, fitted_peak_catalog=fitted, pixel_fit_catalog=pixel_fit,
        fit_config={"compute_center_uncertainty": True}, run_id="synthetic-run",
        model_id="pvoigt", model_version="test", backend="jax",
        component_param_names=tuple(spec.param_names), pixel_param_names=(),
    )
    fake_pipeline = ModuleType("roc_mcs.fitting.pipeline")
    captured = {}

    def fake_fit_scan(*args, **kwargs):
        captured.update(kwargs)
        return fake_result

    fake_pipeline.fit_scan = fake_fit_scan
    monkeypatch.setitem(__import__("sys").modules, "roc_mcs.fitting.pipeline", fake_pipeline)

    scan = ArtifactBundle(
        arrays={"data_yxt": np.zeros((1, 1, len(theta))), "theta": theta},
        metadata={"grid_id": "grid-1"},
    )
    peaks = ArtifactBundle(
        tables={"peak_catalog": detected}, metadata={"grid_id": "grid-1"},
    )
    parameters = {
        "model": "pvoigt", "backend": "jax", "use_spike_mask": False,
        "allow_center_shift": True, "center_window": 40.0,
        "add_background": True, "batch_size": 16, "solver_max_iter": 200,
        "compute_center_uncertainty": True,
    }
    outcome = operations._run_fit({"scan": scan, "peaks": peaks}, parameters)
    metadata = outcome.bundle.metadata["center_uncertainty"]
    assert captured["compute_center_uncertainty"] is True
    assert metadata["schema"] == "theta_se_arcsec_v1"
    assert metadata["enabled"] is True
    assert metadata["unit"] == "arcsec"
    assert metadata["backend"] == "jax"
    assert metadata["methods"] == ["jax_final_normal_matrix_scaled_least_squares"]
    assert metadata["n_centers"] == 1 and metadata["n_available"] == 1
    assert metadata["status_counts"] == {"available": 1}


def test_spike_operation_does_not_reference_fit_center_uncertainty():
    from pathlib import Path

    source = (Path(__file__).resolve().parents[2] / "src/roc_mcs/analysis/operations.py").read_text(encoding="utf-8")
    spike = source[source.index("def _run_spikes("):source.index("def _validate_peaks(")]
    fit = source[source.index("def _run_fit("):source.index("def _validate_branches(")]
    assert '"center_uncertainty": center_uncertainty_metadata' not in spike
    assert '"center_uncertainty": center_uncertainty_metadata' in fit


def test_fit_and_branch_artifact_roundtrip_preserves_center_se_and_schema(tmp_path):
    from roc_mcs.analysis.artifacts import ArtifactBundle, ArtifactStore

    detected = pd.DataFrame([
        {"peak_id": 31, "x": 0, "y": 0, "theta": 1.0, "theta_index": 1,
         "prominence": 5.0, "height": 10.0, "pixel_id": 0, "component_id": 0,
         "n_components": 1},
        {"peak_id": 32, "x": 1, "y": 0, "theta": 1.2, "theta_index": 2,
         "prominence": 5.0, "height": 10.0, "pixel_id": 1, "component_id": 0,
         "n_components": 1},
    ])
    fitted = detected.drop(columns=["theta"]).copy()
    fitted["theta_detected"] = detected["theta"]
    fitted["theta0"] = [1.01, 1.21]
    fitted["theta_se_arcsec"] = [0.01, 0.02]
    fitted["theta_se_status"] = "available"
    fitted["theta_se_method"] = "jax_final_normal_matrix_scaled_least_squares"
    fitted["theta_se_dof"] = [20.0, 20.0]
    fitted["theta_se_condition"] = [30.0, 35.0]
    fitted["model"] = "pvoigt"
    fitted["fit_success"] = True
    metadata = {
        "grid_id": "grid-1", "backend": "jax", "theta_unit": "arcsec",
        "center_uncertainty": {
            "schema": "theta_se_arcsec_v1", "enabled": True,
            "unit": "arcsec", "backend": "jax",
            "policy": "user_selectable",
            "methods": ["jax_final_normal_matrix_scaled_least_squares"],
            "n_centers": 2, "n_available": 2,
            "status_counts": {"available": 2},
        },
    }
    store = ArtifactStore(tmp_path)
    fit_id = store.write(ArtifactBundle(
        tables={"peak_catalog": detected, "fitted_peak_catalog": fitted},
        metadata=metadata,
    ))
    loaded_fit = store.read(fit_id)
    assert loaded_fit.metadata["center_uncertainty"] == metadata["center_uncertainty"]
    assert loaded_fit.tables["fitted_peak_catalog"]["theta_se_arcsec"].tolist() == [0.01, 0.02]
    assert loaded_fit.tables["fitted_peak_catalog"]["theta_se_status"].tolist() == ["available", "available"]

    branch_result = operations._run_branches(
        {"positions": loaded_fit},
        {"theta_gate": 10.0, "min_branch_events": 1,
         "algorithm": "4-connected one-to-one minimum-|Δθ|"},
    )
    branch_id = store.write(branch_result.bundle)
    loaded_branch = store.read(branch_id)
    branch_catalog = loaded_branch.tables["branch_catalog"]
    assert branch_catalog["peak_id"].tolist() == [31, 32]
    assert branch_catalog["theta_se_arcsec"].tolist() == [0.01, 0.02]
    assert branch_catalog["theta_se_status"].tolist() == ["available", "available"]
    assert loaded_branch.metadata["center_uncertainty"] == metadata["center_uncertainty"]
    from roc_mcs.analysis.branch_display import (
        fitted_branch_parameter_columns, fitted_branch_uncertainty_columns,
    )
    assert set(fitted_branch_uncertainty_columns()).issubset(branch_catalog.columns)
    assert not (set(fitted_branch_uncertainty_columns()) & set(fitted_branch_parameter_columns()))


def test_native_resource_monitor_imports_are_kept_without_fallback_module():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    jax_source = (root / "src/roc_mcs/fitting/backends/jax_backend.py").read_text(encoding="utf-8")
    pipeline_source = (root / "src/roc_mcs/fitting/pipeline.py").read_text(encoding="utf-8")
    assert "from roc_mcs.gui.resource_monitor.activity import tracked_activity" in jax_source
    assert "from roc_mcs.gui.resource_monitor.activity import tracked_activity" in pipeline_source
    assert not (root / "src/roc_mcs/telemetry.py").exists()
