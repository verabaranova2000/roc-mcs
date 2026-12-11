"""Contracts for truthful, low-overhead workflow progress reporting."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WORKBENCH = ROOT / "src/roc_mcs/gui/processing_workbench/workbench_widget.py"
ENGINE = ROOT / "src/roc_mcs/analysis/engine.py"
OPERATIONS = ROOT / "src/roc_mcs/analysis/operations.py"
PEAKS = ROOT / "src/roc_mcs/peaks/catalog.py"
SPIKES = ROOT / "src/roc_mcs/processing/spikes.py"
FIT_PIPELINE = ROOT / "src/roc_mcs/fitting/pipeline.py"
JAX = ROOT / "src/roc_mcs/fitting/backends/jax_backend.py"
LMFIT = ROOT / "src/roc_mcs/fitting/backends/lmfit_backend.py"


def test_worker_progress_is_forwarded_to_gui_and_throttled():
    source = WORKBENCH.read_text(encoding="utf-8")
    assert "progress = pyqtSignal(str, str, int, int)" in source
    assert "self._on_run_progress, Qt.ConnectionType.QueuedConnection" in source
    assert "executor.execute_node(" in source
    assert "progress_callback=report_progress" in source
    assert "time.monotonic()" in source
    assert "(now - last_emit_at) >= 0.08" in source
    assert "def _on_run_progress(" in source
    assert "self.progress.setRange(0, 100)" in source
    assert "self.progress.setValue(percent)" in source
    assert "f\"{text} · {percent}%" in source


def test_indeterminate_mode_is_used_only_when_no_total_is_known():
    source = WORKBENCH.read_text(encoding="utf-8")
    method = source[source.index("    def _on_run_progress("):source.index("    def _on_run_succeeded(")]
    assert "if int(total) > 0:" in method
    assert "self.progress.setRange(0, 100)" in method
    assert "else:" in method
    assert "self.progress.setRange(0, 0)" in method
    assert "self.progress.setRange(0, 0)" in method
    assert "if self.progress.value() != percent" not in method
    assert "if self.status_label.text() != status" not in method
    assert 'QProgressBar#workflowProgressBar::chunk' in source
    assert "class _WorkflowProgressBar(QProgressBar):" in source
    progress_start = source.index("class _WorkflowProgressBar(QProgressBar):")
    progress_end = source.index("\n\nclass _PopupDragTitle", progress_start)
    progress_class = source[progress_start:progress_end]
    assert "def paintEvent(self, event)" in progress_class
    assert "painter.drawRoundedRect" in progress_class
    assert "QPainter" in source
    assert "self.progress = _WorkflowProgressBar()" in source


def test_executor_and_registry_report_phase_names_without_inventing_totals():
    engine = ENGINE.read_text(encoding="utf-8")
    operations = OPERATIONS.read_text(encoding="utf-8")
    assert 'report("Подготовка входных данных", None, None)' in engine
    assert 'report("Сохранение результата", None, None)' in engine
    assert "progress_callback=report if progress_callback is not None else None" in engine
    assert "progress_callback(spec.label, None, None)" in operations
    assert "spec.reports_progress" in operations
    assert "result.output_ports != spec.output_ports" in operations


def test_peak_detection_reports_completed_detector_rows():
    source = PEAKS.read_text(encoding="utf-8")
    assert 'report_progress("Поиск пиков по строкам детектора", 0, ny)' in source
    assert 'report_progress("Поиск пиков по строкам детектора", y + 1, ny)' in source
    assert "except Exception:" in source
    assert "UI progress must not change peak-detection results" in source


def test_spike_detection_reports_validation_blocks_and_completed_iterations_safely():
    operations = OPERATIONS.read_text(encoding="utf-8")
    spikes = SPIKES.read_text(encoding="utf-8")
    assert 'report_progress("Проверка данных детектора", block_index, validation_blocks)' in operations
    assert "progress_callback=report_progress" in operations
    assert 'report_progress("Уточнение spike-маски · итерации", iteration + 1, max_iter)' in spikes
    assert "UI telemetry must never interrupt" in operations
    assert "UI telemetry and must never affect" in spikes


def test_both_fit_backends_report_completed_pixels_and_jax_keeps_one_stable_phase():
    pipeline = FIT_PIPELINE.read_text(encoding="utf-8")
    jax = JAX.read_text(encoding="utf-8")
    lmfit = LMFIT.read_text(encoding="utf-8")
    assert "progress_callback=report_progress" in pipeline
    assert "total_pixels = sum(len(group.pixel_id) for group in prepared.groups.values())" in jax
    assert 'progress_label = "JAX · подгонка пикселей"' in jax
    assert 'report(progress_label, 0)' in jax
    assert 'report(progress_label, processed_pixels)' in jax
    assert 'report("JAX · оценка ошибок центров θ₀"' not in jax
    assert '"JAX · подгонка + оценка ошибок θ₀"' not in jax
    assert 'report("JAX · подгонка пикселей"' not in jax
    assert "processed_pixels += int(n_actual)" in jax
    assert "_make_jax_center_uncertainty_estimator" in jax
    assert "defer_center_uncertainty=bool(compute_center_uncertainty)" in jax
    assert "total_pixels = sum(len(group.pixel_id) for group in prepared_fit.groups.values())" in lmfit
    assert '"LMFit · подгонка пикселей"' in lmfit
    assert "processed_pixels,\n                                total_pixels" in lmfit


def test_determinate_progress_is_opt_in_for_operations_with_known_work_units():
    source = OPERATIONS.read_text(encoding="utf-8")
    for operation_id in ('"preprocess.spikes"', '"peaks.detect"', '"fit.scan"'):
        start = source.index(f"operation_id={operation_id}")
        section = source[start:source.index("    ))", start)]
        assert "reports_progress=True" in section
    # Other operations keep their default indeterminate progress contract.
    assert "reports_progress: bool = False" in source
