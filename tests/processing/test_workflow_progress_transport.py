from __future__ import annotations

import numpy as np

from roc_mcs.analysis.artifacts import ArtifactBundle, ArtifactStore
from roc_mcs.analysis.engine import WorkflowExecutor
from roc_mcs.analysis.operations import default_registry
from roc_mcs.analysis.workflow_history import NodeStatus, ReviewStatus, WorkflowHistory


def test_peak_search_phase_reaches_workflow_progress_callback(tmp_path):
    theta = np.linspace(10.0, 14.0, 41)
    y, x = np.mgrid[0:5, 0:6]
    data = np.full((5, 6, theta.size), 3.0, dtype=np.float32)
    profile = 60.0 * np.exp(-0.5 * ((theta - 12.0) / 0.18) ** 2)
    data[1:4, 1:5, :] += profile[None, None, :]
    scan = ArtifactBundle(
        arrays={
            "data_yxt": data,
            "theta": theta,
            "x_coords": np.arange(data.shape[1], dtype=np.float64),
            "y_coords": np.arange(data.shape[0], dtype=np.float64),
            "valid_mask_yxt": np.ones(data.shape, dtype=bool),
            "analysis_valid_mask_yx": np.ones(data.shape[:2], dtype=bool),
        },
        metadata={"grid_id": "progress-test-grid", "scan_key": "progress-test"},
    )
    store = ArtifactStore(tmp_path / "artifacts")
    scan_ref = store.write(scan)
    history = WorkflowHistory()
    scan_node = history.add_node(
        "preprocess.pool", "Scan input", output_refs={"scan": scan_ref},
        status=NodeStatus.SUCCEEDED, review_status=ReviewStatus.ACCEPTED,
    )
    parameters = {
        "window_size": 3,
        "smooth_window": 7,
        "smooth_polyorder": 2,
        "min_distance": 3,
        "prominence_mode": "sigma",
        "prominence_value": 2.0,
        "min_relative_prominence": 0.07,
        "use_interpolated_data": False,
    }
    peak_node = history.add_node(
        "peaks.detect", "Peak detection", parent_ids=[scan_node.id],
        input_refs={"scan": {"node_id": scan_node.id, "output": "scan"}},
        parameters=parameters, status=NodeStatus.PENDING,
        review_status=ReviewStatus.ACCEPTED,
    )
    history.transition(peak_node.id, NodeStatus.RUNNING)

    events = []
    outcome = WorkflowExecutor(history, store, default_registry()).execute_node(
        peak_node.id, progress_callback=lambda label, current, total: events.append(
            (str(label), current, total)
        ),
    )

    labels = [event[0] for event in events]
    assert labels[0] == "Подготовка входных данных"
    assert "Подготовка завершена" in labels
    assert "Детектор пиков" in labels
    assert "Оценка фона и шума" in labels
    assert "Поиск пиков по строкам детектора" in labels
    search_events = [
        event for event in events if event[0] == "Поиск пиков по строкам детектора"
    ]
    assert search_events[0][1:] == (0, data.shape[0])
    assert search_events[-1][1:] == (data.shape[0], data.shape[0])
    assert labels[-1] == "Результат сохранён"
    restored = store.read(outcome.artifact_id)
    assert "peak_catalog" in restored.tables
