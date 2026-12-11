from __future__ import annotations

import numpy as np
import pandas as pd

from roc_mcs.analysis.artifacts import ArtifactBundle, ArtifactStore
from roc_mcs.analysis.engine import WorkflowExecutor
from roc_mcs.analysis.operations import _run_branches, default_registry
from roc_mcs.analysis.preview_context import load_node_preview_context, _branch_catalog_preview_columns
from roc_mcs.analysis.workflow_history import NodeStatus, ReviewStatus, WorkflowHistory
from roc_mcs.analysis.workflow_preview import build_workflow_preview_state
from roc_mcs.analysis.branch_display import (
    available_branch_parameters,
    fitted_branch_parameter_columns,
    fitted_branch_uncertainty_columns,
    summarize_branch_catalog,
)


def test_center_uncertainty_is_persisted_but_not_sent_to_branch_renderer(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts")
    history = WorkflowHistory()
    theta = np.linspace(9.0, 13.0, 9)
    scan_data = np.ones((2, 2, theta.size), dtype=np.float32)
    scan_bundle = ArtifactBundle(
        arrays={
            "data_yxt": scan_data,
            "theta": theta,
            "x_coords": np.array([100.0, 101.0]),
            "y_coords": np.array([200.0, 201.0]),
            "valid_mask_yxt": np.ones(scan_data.shape, dtype=bool),
            "analysis_valid_mask_yx": np.ones((2, 2), dtype=bool),
        },
        metadata={"grid_id": "uncertainty-preview-grid", "scan_key": "scan-test"},
    )
    scan_ref = store.write(scan_bundle)
    scan_node = history.add_node(
        "preprocess.pool", "Scan input", output_refs={"scan": scan_ref},
        status=NodeStatus.SUCCEEDED, review_status=ReviewStatus.ACCEPTED,
    )

    peak_catalog = pd.DataFrame([
        {"peak_id": 11, "x": 0, "y": 0, "theta": 10.0, "theta_index": 2, "component_id": 0, "height": 8.0, "prominence": 5.0},
        {"peak_id": 12, "x": 1, "y": 0, "theta": 10.1, "theta_index": 2, "component_id": 0, "height": 9.0, "prominence": 5.5},
        {"peak_id": 13, "x": 0, "y": 1, "theta": 12.0, "theta_index": 6, "component_id": 0, "height": 7.0, "prominence": 4.5},
        {"peak_id": 14, "x": 1, "y": 1, "theta": 12.1, "theta_index": 6, "component_id": 0, "height": 8.5, "prominence": 5.2},
    ])
    peaks_ref = store.write(ArtifactBundle(
        arrays={"peak_count_map": np.ones((2, 2), dtype=np.int32)},
        tables={"peak_catalog": peak_catalog},
        metadata={"grid_id": "uncertainty-preview-grid", "n_peaks": 4},
    ))
    peaks_node = history.add_node(
        "peaks.detect", "Peak detection", parent_ids=[scan_node.id],
        input_refs={"scan": {"node_id": scan_node.id, "output": "scan"}},
        output_refs={"peaks": peaks_ref}, status=NodeStatus.SUCCEEDED,
        review_status=ReviewStatus.ACCEPTED,
    )

    fitted = peak_catalog.copy()
    fitted["theta_detected"] = fitted.pop("theta")
    fitted["theta0"] = [10.01, 10.11, 12.01, 12.11]
    fitted["theta_se_arcsec"] = [0.01, 0.02, 0.015, 0.025]
    fitted["theta_se_status"] = "available"
    fitted["theta_se_method"] = "jax_final_normal_matrix_scaled_least_squares"
    fitted["theta_se_dof"] = 20.0
    fitted["theta_se_condition"] = 30.0
    fitted["model"] = "pvoigt"
    fitted["fit_success"] = True
    fitted["S"] = 100.0
    fitted["H"] = 0.3
    fitted["eta"] = 0.4
    fit_metadata = {
        "grid_id": "uncertainty-preview-grid",
        "backend": "jax",
        "theta_unit": "arcsec",
        "model_id": "pvoigt",
        "center_uncertainty": {
            "schema": "theta_se_arcsec_v1", "enabled": True,
            "unit": "arcsec", "backend": "jax",
            "methods": ["jax_final_normal_matrix_scaled_least_squares"],
            "n_centers": 4, "n_available": 4,
            "status_counts": {"available": 4},
        },
    }
    fit_bundle = ArtifactBundle(
        arrays={
            "theta": theta,
            "fit_cube": np.zeros(scan_data.shape, dtype=np.float32),
            "residual_cube": np.zeros(scan_data.shape, dtype=np.float32),
            "valid_mask": np.ones(scan_data.shape, dtype=bool),
            "n_detected_map": np.ones((2, 2), dtype=np.int32),
            "n_fitted_map": np.ones((2, 2), dtype=np.int32),
        },
        tables={
            "peak_catalog": peak_catalog,
            "fitted_peak_catalog": fitted,
            "pixel_fit_catalog": pd.DataFrame([
                {"x": 0, "y": 0, "n_detected": 1, "n_fitted": 1, "rmse": 0.1},
                {"x": 1, "y": 0, "n_detected": 1, "n_fitted": 1, "rmse": 0.1},
                {"x": 0, "y": 1, "n_detected": 1, "n_fitted": 1, "rmse": 0.1},
                {"x": 1, "y": 1, "n_detected": 1, "n_fitted": 1, "rmse": 0.1},
            ]),
        },
        metadata=fit_metadata,
    )
    fit_ref = store.write(fit_bundle)
    fit_node = history.add_node(
        "fit.scan", "Fit", parent_ids=[scan_node.id, peaks_node.id],
        input_refs={
            "scan": {"node_id": scan_node.id, "output": "scan"},
            "peaks": {"node_id": peaks_node.id, "output": "peaks"},
        },
        output_refs={"fit": fit_ref}, status=NodeStatus.SUCCEEDED,
        review_status=ReviewStatus.ACCEPTED,
    )

    position_columns = (*fitted_branch_parameter_columns(), *fitted_branch_uncertainty_columns())
    branch_input = store.read_subset(
        fit_ref,
        table_names=("peak_catalog", "fitted_peak_catalog"),
        column_names_by_table={
            "peak_catalog": ("peak_id", "x", "y", "theta", "theta_index", "component_id"),
            "fitted_peak_catalog": position_columns,
        },
        missing_ok=True, missing_columns_ok=True,
    )
    branch_result = _run_branches(
        {"positions": branch_input},
        {"theta_gate": 0.5, "min_branch_events": 1,
         "algorithm": "4-connected one-to-one minimum-|Δθ|"},
    )
    branch_ref = store.write(branch_result.bundle)
    branches_node = history.add_node(
        "peaks.branches", "Branches", parent_ids=[fit_node.id],
        input_refs={"positions": {"node_id": fit_node.id, "output": "fit"}},
        output_refs={"branches": branch_ref}, status=NodeStatus.SUCCEEDED,
        review_status=ReviewStatus.ACCEPTED,
    )

    # The saved scientific artifact retains the full uncertainty payload.
    saved_branch = store.read(branch_ref)
    saved_catalog = saved_branch.tables["branch_catalog"]
    assert saved_catalog["theta_se_arcsec"].tolist() == [0.01, 0.02, 0.015, 0.025]
    assert saved_catalog["theta_se_status"].tolist() == ["available"] * 4
    assert saved_branch.metadata["center_uncertainty"] == fit_metadata["center_uncertainty"]

    # The renderer receives only its stable numeric/model schema.
    context = load_node_preview_context(
        branches_node, history, WorkflowExecutor(history, store, default_registry())
    )
    preview_catalog = context["branches"].tables["branch_catalog"]
    assert not (set(fitted_branch_uncertainty_columns()) & set(preview_catalog.columns))
    assert {"branch_id", "theta0", "S", "H", "eta", "x", "y"}.issubset(preview_catalog.columns)
    assert "theta_se_arcsec" not in set(_branch_catalog_preview_columns())

    state = build_workflow_preview_state(branches_node, context)
    assert state.branch_catalog is not None
    assert len(state.peak_points) == 4
    assert summarize_branch_catalog(preview_catalog)
    parameters = available_branch_parameters(preview_catalog)
    assert parameters
    assert all(item["key"] not in fitted_branch_uncertainty_columns() for item in parameters)
