from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
GUI = ROOT / "src/roc_mcs/gui"
WORKBENCH = GUI / "processing_workbench/workbench_widget.py"
FIT_DATA = GUI / "processing_workbench/fit_preview_data.py"
FIT_PREVIEW = GUI / "processing_workbench/fit_center_window_preview.py"
EXPLORER = GUI / "roi_explorer/explorer_window.py"
PREPARATION = ROOT / "src/roc_mcs/fitting/preparation.py"


def _method(path: Path, class_name: str, method_name: str) -> str:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(
        node for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method_name
    )
    return ast.get_source_segment(source, method)


def test_stage_dialogs_have_one_quiet_info_button_one_icon_run_action_and_no_cancel_button():
    source = WORKBENCH.read_text(encoding="utf-8")
    opener = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_open_stage_configuration")

    assert 'info_button.setFocusPolicy(Qt.FocusPolicy.TabFocus)' in opener
    assert 'info_button.setAutoRaise(False)' in opener
    assert 'info_button.setFixedSize(20, 20)' in opener
    stage_style = (ROOT / "src/roc_mcs/gui/processing_workbench/stage_popup_style.py").read_text(encoding="utf-8")
    assert 'QFrame#processingStagePopup QToolButton#processingStageInfoButton:hover' in stage_style
    assert 'QFrame#processingStagePopup QToolButton#processingStageInfoButton:pressed' in stage_style
    assert 'QFrame#processingStagePopup QToolButton#processingStageInfoButton:focus' in stage_style
    assert 'background: transparent;' in stage_style and 'border-color: transparent;' in stage_style and 'outline: 0;' in stage_style
    assert 'ICON_DIR / "info_circle_icon.svg"' in opener

    assert 'run_button = QToolButton(popup)' in opener
    assert 'run_button.setObjectName("processingStageRunButton")' in opener
    assert 'ICON_DIR / "run_icon.svg"' in opener
    assert 'self._apply_graph_header_button_metrics(run_button)' in opener
    assert 'run_button.setToolTip(f"Создать и запустить: {spec.label}")' in opener
    assert 'run_button.setAccessibleName(f"Создать и запустить этап: {spec.label}")' in opener
    assert 'QPushButton("Отмена"' not in opener
    assert '_stage_cancel_button' not in source
    assert 'Создать и запустить")' not in source
    assert 'Отмена' not in opener


def test_spatial_pooling_controls_are_left_packed_without_layout_stretch():
    source = WORKBENCH.read_text(encoding="utf-8")
    pool_form = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_build_pool_form")
    opener = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_open_stage_configuration")

    assert 'control.setFixedSize(44, 19)' in pool_form
    assert 'preview.setFixedSize(88, 66)' in pool_form
    assert 'content.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)' in pool_form
    assert 'row.addLayout(fields, 0)' in pool_form
    assert 'row.addWidget(preview, 0, Qt.AlignmentFlag.AlignVCenter)' in pool_form
    assert 'layout.setAlignment(content, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)' in pool_form
    assert 'available_width = max(200, int(available.width()) - 16)' in opener
    assert 'popup_width = min(max(230, content_width + 28), available_width)' in opener
    assert 'compact_pool_form = is_pooling_stage' in opener


def test_fit_preview_explains_the_exact_theta0_half_width_and_supports_real_pixel_selection():
    source = WORKBENCH.read_text(encoding="utf-8")
    fit_form = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_build_fit_form")
    picker = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_request_fit_pixel_pick")
    close = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_open_stage_configuration")
    data = FIT_DATA.read_text(encoding="utf-8")
    widget = FIT_PREVIEW.read_text(encoding="utf-8")
    preparation = PREPARATION.read_text(encoding="utf-8")

    assert 'preview = FitCenterWindowPreview()' in fit_form
    assert 'center.setSuffix(" arcsec")' in fit_form
    assert 'θ_detected − center_window, θ_detected + center_window' in fit_form
    assert 'pick_button.setIcon(svg_icon(ICON_DIR / "roi_point.svg"' in fit_form
    assert 'self._request_fit_pixel_pick(checked)' in fit_form
    assert 'self._reload_fit_pixel_preview_for_mask()' in fit_form
    assert 'self.pixel_pick_mode_requested.emit(bool(enabled), parent_id, False)' in picker
    assert 'preview.clear_real_input()' in picker
    assert 'elif operation_id == "fit.scan":' in close
    assert 'self.pixel_pick_mode_requested.emit(False, parent_id, False)' in close

    # The preview interval is intentionally tied to the production expression,
    # rather than to an independently invented interpretation of the setting.
    assert 'lo0=max(float(theta[0]),seed.theta_detected-center_window)' in preparation
    assert 'hi0=min(float(theta[-1]),seed.theta_detected+center_window)' in preparation
    assert 'return low, high' in data
    assert 'allow_center_shift=self._allow_center_shift' in widget
    assert 'return center, center' in data
    assert 'self._allow_center_shift' in widget
    assert 'valid {n_valid}/{n_total}' in widget


def test_fit_real_preview_reads_the_same_scan_peak_catalog_and_optional_spike_mask_as_fit():
    source = WORKBENCH.read_text(encoding="utf-8")
    task_start = source.index("class _FitPixelInputTask")
    task_end = source.index("\n\ndef _read_branch_position_catalog", task_start)
    task = source[task_start:task_end]
    data = FIT_DATA.read_text(encoding="utf-8")
    operation = (ROOT / "src/roc_mcs/analysis/operations.py").read_text(encoding="utf-8")
    fit_run = operation[operation.index("def _run_fit("):operation.index("\ndef _run_branch", operation.index("def _run_fit("))]

    assert 'history.find_ancestor_output(self.parent_id, "scan")' in task
    assert 'history.find_ancestor_output(self.parent_id, "peaks")' in task
    assert 'table_names=("peak_catalog",)' in task
    assert 'column_names_by_table={"peak_catalog": ("x", "y", "theta")}' in task
    assert 'peak_grid != scan_grid' in task
    assert 'history.find_ancestor_output(self.parent_id, "spikes")' in task
    assert 'use_spike_mask=self.use_spike_mask' in task
    assert 'measured[iy, ix, :]' in data
    assert 'valid &= spike_valid[iy, ix]' in data
    assert 'valid_mask &= analysis_valid[..., None]' in fit_run
    assert 'valid_mask = spike_valid.copy() if valid_mask is None else (valid_mask & spike_valid)' in fit_run
    assert 'np.asarray(scan.arrays["data_yxt"], dtype=float)' in fit_run


def test_fit_picker_is_guarded_while_parent_preview_or_artifact_read_is_pending():
    source = WORKBENCH.read_text(encoding="utf-8")
    ensure = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_ensure_fit_parent_preview")
    delete = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_on_graph_delete_requested")
    complete = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_complete_pending_fit_map_preview")
    ready = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_on_fit_pixel_input_ready")

    assert 'pick_button.setEnabled(False)' in ensure
    assert 'self._pending_fit_map_parent_id = parent_id' in ensure
    assert 'context_node.id == pending_id' in complete
    assert 'self._start_preview_for_node(' in complete
    assert 'self._active_fit_input_task is not None' in delete
    assert 'self._branch_parent_id in removal_ids' in delete
    assert 'self._pending_fit_pixel_coordinates is not None' in ready
    assert 'discard_result' in ready


def test_raw_map_without_scalar_or_mask_keeps_detector_geometry_and_axes():
    refresh = _method(EXPLORER, "RockingCurveExplorerWindow", "refresh_map")
    assert 'if self.selected_map is None and not self._theta_slice_mode:' in refresh
    assert 'scan_view = self.repo.load_scan(self.selected_scan)' in refresh
    assert 'scan_view.shape_yx' in refresh
    assert 'self.map_widget.draw_mask_only_background(' in refresh
    assert 'self._draw_pinned_rois()' in refresh


def test_center_uncertainty_checkbox_is_backend_truthful_and_persisted():
    fit_form = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_build_fit_form")
    controls = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_update_fit_backend_controls")
    params = _method(WORKBENCH, "ProcessingWorkbenchWidget", "_form_parameters")

    assert 'center_uncertainty = QCheckBox("Оценивать ошибки центров θ₀")' in fit_form
    assert 'center_uncertainty.setChecked(True)' in fit_form
    assert 'compute_center_uncertainty=center_uncertainty' in fit_form
    assert 'self._fit_uncertainty_jax_preference = bool(checked)' in _method(
        WORKBENCH, "ProcessingWorkbenchWidget", "_remember_jax_uncertainty_preference"
    )
    assert 'checkbox.setEnabled(True)' in controls
    assert 'checkbox.setChecked(bool(self._fit_uncertainty_jax_preference))' in controls
    assert 'LMFit: оценка ошибок включена' in controls
    assert 'checkbox.setChecked(True)' in controls
    assert 'checkbox.setEnabled(False)' in controls
    assert 'calc_covar=True, scale_covar=True' in controls
    assert 'compute_center_uncertainty' in params
    assert 'True if form["backend"].currentData() == "lmfit"' in params


def test_jax_progress_is_one_monotonic_end_to_end_phase():
    jax_path = ROOT / "src/roc_mcs/fitting/backends/jax_backend.py"
    jax = jax_path.read_text(encoding="utf-8")
    fit_jax = jax[jax.index("def fit_jax("):jax.index("# --------- Нормализация результатов JAX")]
    assert '"JAX · подгонка пикселей"' in fit_jax
    assert 'подгонка + оценка ошибок' not in fit_jax
    assert 'report(progress_label, 0)' in fit_jax
    assert 'report(progress_label, processed_pixels)' in fit_jax
    assert fit_jax.index('se_out = uncertainty_estimators[K](') < fit_jax.index('report(progress_label, processed_pixels)')
    assert 'se_out["theta_se_arcsec"].block_until_ready()' in fit_jax
    assert 'compute_center_uncertainty=False' in fit_jax


def test_node_details_are_explicit_contextual_and_copyable_without_hover_popup():
    graph = (ROOT / "src/roc_mcs/gui/processing_workbench/graph_canvas.py").read_text(encoding="utf-8")
    popup = graph[graph.index("class _NodeDetailsPopup"):graph.index("class _WorkflowNodeItem")]
    item = graph[graph.index("class _WorkflowNodeItem"):graph.index("class ProcessingGraphView")]
    view = graph[graph.index("class ProcessingGraphView"):]
    assert 'self.setToolTip("")' in graph
    assert 'self.id_edit.setReadOnly(True)' in popup
    assert 'TextSelectableByMouse' in popup
    assert 'self.copy_button.clicked.connect(self._copy_id)' in popup
    assert 'QApplication.clipboard().setText(self.id_edit.text())' in popup
    assert 'self.copy_button.setAccessibleName("Скопировать полный ID узла")' in popup
    assert 'QToolButton' in popup and 'QStyle.StandardPixmap.SP_TitleBarCloseButton' in popup
    assert 'def _details_rect(self)' in item
    assert 'self.details_requested.emit(self.node, self.input_descriptions)' in item
    assert 'event.button() == Qt.MouseButton.RightButton' in item
    hover = item[item.index('    def hoverEnterEvent'):item.index('    def mousePressEvent')]
    assert 'details_requested.emit' not in hover
    assert 'self._details_popup.raise_()' in view
    assert 'def _adaptive_popup_rect(' in view
    assert 'event.type() == QEvent.Type.MouseButtonPress' in view
    assert 'event.key() == Qt.Key.Key_Escape' in view
    assert '_details_hide_timer' not in view



def test_node_details_popup_is_compact_avoids_other_nodes_and_traps_inner_wheel():
    graph = (ROOT / "src/roc_mcs/gui/processing_workbench/graph_canvas.py").read_text(encoding="utf-8")
    text_edit = graph[graph.index("class _NodeDetailsTextEdit"):graph.index("class _NodeDetailsPopup")]
    popup = graph[graph.index("class _NodeDetailsPopup"):graph.index("class _WorkflowNodeItem")]
    view = graph[graph.index("class ProcessingGraphView"):]
    placement = view[view.index("    def _show_node_details"):view.index("    def _hide_node_details")]

    # Внутренняя область сначала выполняет собственную прокрутку, но всегда
    # принимает событие, в том числе у верхней/нижней границы текста.
    assert "super().wheelEvent(event)" in text_edit
    assert text_edit.index("super().wheelEvent(event)") < text_edit.index("event.accept()")
    assert "event.ignore()" not in text_edit
    assert "def wheelEvent(self, event)" in popup
    assert "event.accept()" in popup

    # Размер карточки адаптируется к viewport и ограничен, чтобы не заслонять DAG.
    assert "max(260, int(viewport_rect.width() * 0.76))" in placement
    assert "max(190, int(viewport_rect.height() * 0.72))" in placement
    assert "obstacle_rects = []" in placement
    assert "if other_rect.intersects(viewport_rect):" in placement
    assert "tuple(obstacle_rects)" in placement

    # Выбор позиции учитывает выбранный узел и все остальные видимые узлы.
    assert "selected_overlap * 8 + total_overlap" in view
    assert "covered_nodes" in view
    assert "return min(candidates, key=score)" in view
