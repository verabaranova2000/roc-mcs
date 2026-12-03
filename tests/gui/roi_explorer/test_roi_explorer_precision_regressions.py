"""Regression contracts for the precision fixes in ROI Explorer / Workbench.

The Qt front end is intentionally not imported here: these checks remain
runnable in headless CI and test the actual Matplotlib renderer plus the
source-level ownership/state contracts around the Qt adapters.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import Affine2D


_ROOT = Path(__file__).parents[3]
_MAP = _ROOT / "src/roc_mcs/gui/roi_explorer/map_plot_widget.py"
_EXPLORER = _ROOT / "src/roc_mcs/gui/roi_explorer/explorer_window.py"
_WORKBENCH = _ROOT / "src/roc_mcs/gui/processing_workbench/workbench_widget.py"
_PANEL = _ROOT / "src/roc_mcs/gui/processing_workbench/roi_workflow_panel.py"
_ENGINE = _ROOT / "src/roc_mcs/analysis/engine.py"
_VTK_SCENE = _ROOT / "src/roc_mcs/gui/roi_explorer/vtk_backend/vtk_scene.py"
_VTK_EMBEDDED = _ROOT / "src/roc_mcs/gui/roi_explorer/vtk_backend/embedded_widget.py"


def _method(path: Path, class_name: str, method_name: str) -> tuple[str, ast.FunctionDef]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    ]
    assert len(classes) == 1, f"Expected one {class_name} in {path}"
    methods = [
        node for node in classes[0].body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == method_name
    ]
    assert len(methods) == 1, f"Expected one {class_name}.{method_name} in {path}"
    return source, methods[0]


def test_pinned_roi_point_line_and_rectangle_are_rendered_above_mask():
    source, method = _method(_MAP, "MapPlotWidget", "draw_rois")
    module = ast.parse(source)
    layer_constants = [
        node for node in module.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id in {"MASK_OVERLAY_ZORDER", "PINNED_ROI_ZORDER"}
            for target in node.targets
        )
    ]
    namespace = {
        "Line2D": Line2D,
        "Rectangle": Rectangle,
        "Affine2D": Affine2D,
        "np": np,
    }
    constants_module = ast.Module(body=layer_constants, type_ignores=[])
    ast.fix_missing_locations(constants_module)
    exec(compile(constants_module, str(_MAP), "exec"), namespace)
    isolated = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(isolated)
    exec(compile(isolated, str(_MAP), "exec"), namespace)

    figure = Figure(figsize=(3, 3))
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_subplot(111)
    mask = axes.imshow(np.ones((5, 5)), zorder=5.0, alpha=0.45)

    renderer = SimpleNamespace(
        ax=axes,
        canvas=canvas,
        _x_coords=np.arange(5, dtype=float),
        _y_coords=np.arange(5, dtype=float),
        _hollow_picker=lambda _artist, _event: (False, {}),
    )

    rois = [
        {"id": "point", "type": "point", "is_selected": False, "color": "red", "cx": 1.0, "cy": 2.0},
        {"id": "line", "type": "line", "is_selected": False, "color": "green", "corners": np.asarray([[0, 0], [3, 4]], dtype=float)},
        {"id": "rect", "type": "rect", "is_selected": True, "color": "blue", "cx": 2.0, "cy": 2.0, "width": 2.0, "height": 1.0, "angle": 12.0},
    ]
    rendered = namespace["draw_rois"](renderer, rois)

    assert set(rendered) == {"point", "line", "rect"}
    for roi_id, artist in rendered.items():
        assert artist.axes is axes, roi_id
        assert artist.get_zorder() > mask.get_zorder(), roi_id
    assert namespace["PINNED_ROI_ZORDER"] > namespace["MASK_OVERLAY_ZORDER"]
    assert "zorder=MASK_OVERLAY_ZORDER" in source


def test_empty_map_teardown_preserves_fixed_colorbar_slot_and_artist_ownership():
    map_source, empty_method = _method(_MAP, "MapPlotWidget", "show_empty_state")
    empty_segment = ast.get_source_segment(map_source, empty_method)
    for invariant in (
        "self._current_selector = None",
        "self._pixel_pick_paused_selector = None",
        "self._set_colorbar_visible(False)",
        "self.map_image = None",
        "self._mask_overlay_image = None",
        "self._cursor_intensity_map = None",
        "self._x_coords = None",
        "self._y_coords = None",
        "self._clear_axes_preserving_layout()",
    ):
        assert invariant in empty_segment
    assert "self.cbar = None" not in empty_segment
    assert "self.cax = None" not in empty_segment
    assert "self._divider = None" not in empty_segment
    assert "self.cbar.remove()" not in map_source

    _, hide_method = _method(_MAP, "MapPlotWidget", "_apply_colorbar_visibility")
    hide_segment = ast.get_source_segment(map_source, hide_method)
    assert "self.cax.set_visible(True)" in hide_segment
    assert "artist.set_alpha(alpha)" in hide_segment

    _, clear_method = _method(_MAP, "MapPlotWidget", "_clear_axes_preserving_layout")
    clear_segment = ast.get_source_segment(map_source, clear_method)
    assert "divider.set_position(divider_position)" in clear_segment

    explorer_source, refresh_method = _method(_EXPLORER, "RockingCurveExplorerWindow", "refresh_map")
    refresh_segment = ast.get_source_segment(explorer_source, refresh_method)
    assert 'self.map_widget.show_empty_state("Выберите карту в поле Map")' in refresh_segment
    assert "self.map_widget.ax.clear()" not in refresh_segment

    _, draw_method = _method(_MAP, "MapPlotWidget", "draw_map")
    draw_segment = ast.get_source_segment(map_source, draw_method)
    assert "first_draw = self.map_image is None" in draw_segment
    assert "self.map_image = self.ax.imshow" in draw_segment
    assert "self.map_image.set_data(img)" in draw_segment


def test_none_map_selection_has_a_single_explicit_sentinel_and_no_stale_image_reuse():
    source = _EXPLORER.read_text(encoding="utf-8")
    assert 'self.selected_map = None if value in (None, "__none__") else str(value)' in source
    _, refresh_method = _method(_EXPLORER, "RockingCurveExplorerWindow", "refresh_map")
    segment = ast.get_source_segment(source, refresh_method)
    assert "self.selected_map is None" in segment
    assert "show_empty_state" in segment
    assert "self.repo.load_scan(self.selected_scan)" in segment
    assert "scan_view.shape_yx" in segment
    # Analysis Preview intentionally retains an invisible detector base so a
    # selected mask/other overlay remains available without a scalar map.
    assert "draw_mask_only_background" in segment


def test_workbench_removes_container_growth_banner_but_preserves_scan_identity_validation():
    panel_source, set_source = _method(_PANEL, "ProcessingStepsPanel", "set_source")
    panel_segment = ast.get_source_segment(panel_source, set_source)
    assert "recorded_path != path" in panel_segment
    assert "recorded_scan_key != str(scan_key)" in panel_segment
    assert "source_size_bytes" not in panel_segment
    assert "source_mtime_ns" not in panel_segment
    assert "Контейнер HDF5 пополнился или изменился" not in panel_source

    engine_source = _ENGINE.read_text(encoding="utf-8")
    for selected_scan_guard in (
        "scan_key",
        "theta_hash",
        "source_shape",
        "dtype",
    ):
        assert selected_scan_guard in engine_source


def test_bad_pixel_methodology_is_preserved_behind_shared_compact_info_control():
    source, form_method = _method(_WORKBENCH, "ProcessingWorkbenchWidget", "_build_detector_bad_pixel_form")
    form_segment = ast.get_source_segment(source, form_method)
    for scientific_clause in (
        "valid=False",
        "не заменяются нулями",
        "pooling",
        "spike-background",
        "Fit",
        "первым в каждой ветви workflow",
        "Пустой список",
    ):
        assert scientific_clause in form_segment
    assert "information_text=information_text" in form_segment
    assert "explanation = QLabel" not in form_segment

    popup_source = source[source.index("def _open_stage_configuration"):]
    assert "is_hkl_stage or is_bad_pixel_stage" in popup_source
    assert 'setObjectName("processingStageInfoButton")' in popup_source
    assert "setFixedSize(20, 20)" in popup_source
    assert "QSize(13, 13)" in popup_source
    assert 'ICON_DIR / "info_circle_icon.svg"' in popup_source
    assert "form_info.get(\"information_text\", \"\")" in popup_source
    assert '"preprocess.detector_bad_pixels"' in popup_source


def test_theta_marker_is_a_scene_level_child_of_main_theta_slice():
    source, marker_method = _method(_VTK_SCENE, "VTKVolumeScene", "set_theta_slice_marker_visible")
    marker_segment = ast.get_source_segment(source, marker_method)
    assert "visible and self._theta_slice_enabled and self.payload is not None" in marker_segment

    _, enabled_method = _method(_VTK_SCENE, "VTKVolumeScene", "set_theta_slice_enabled")
    enabled_segment = ast.get_source_segment(source, enabled_method)
    assert "self._theta_slice_marker_enabled = False" in enabled_segment
    assert "self.set_theta_slice_marker_visible(False, render=False)" in enabled_segment
    assert "self._theta_slice_marker_actor.SetVisibility(0)" in enabled_segment

    embedded_source = _VTK_EMBEDDED.read_text(encoding="utf-8")
    _, toggle_method = _method(_VTK_EMBEDDED, "EmbeddedVTKVolumeWidget", "_toggle_theta")
    toggle_segment = ast.get_source_segment(embedded_source, toggle_method)
    assert "self._set_theta_marker_controls_enabled(active)" in toggle_segment
    _, marker_controls = _method(_VTK_EMBEDDED, "EmbeddedVTKVolumeWidget", "_set_theta_marker_controls_enabled")
    controls_segment = ast.get_source_segment(embedded_source, marker_controls)
    assert "self.theta_marker_row.setEnabled(available)" in controls_segment
    assert "self.theta_marker_checkbox.setChecked(False)" in controls_segment


def test_colorbar_slot_geometry_is_stable_when_scale_contents_are_suppressed():
    from types import MethodType

    from matplotlib.colors import Normalize
    from mpl_toolkits.axes_grid1 import axes_size, make_axes_locatable

    source = _MAP.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_MAP))
    widget_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "MapPlotWidget"
    )
    wanted = {"_apply_colorbar_visibility", "_clear_axes_preserving_layout", "_ensure_colorbar"}
    methods = {
        node.name: node for node in widget_class.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    }
    assert set(methods) == wanted
    namespace = {}
    for name in wanted:
        isolated = ast.Module(body=[methods[name]], type_ignores=[])
        ast.fix_missing_locations(isolated)
        exec(compile(isolated, str(_MAP), "exec"), namespace)

    figure = Figure(figsize=(5, 5), tight_layout=False)
    canvas = FigureCanvasAgg(figure)
    figure.subplots_adjust(left=0.12, right=0.76, bottom=0.11, top=0.985)
    axes = figure.add_subplot(1, 1, 1)
    axes.set_anchor("N")
    axes.set_aspect("equal", adjustable="box")
    image = axes.imshow(np.arange(10000).reshape(100, 100), origin="lower", norm=Normalize(0, 10000))

    divider = make_axes_locatable(axes)
    divider.set_anchor("N")
    bar_width = axes_size.Add(axes_size.Fraction(0.014, axes_size.AxesX(axes)), axes_size.Fixed(0.025))
    bar_pad = axes_size.Add(axes_size.Fraction(0.018, axes_size.AxesX(axes)), axes_size.Fixed(0.070))
    cax = divider.append_axes("right", size=bar_width, pad=bar_pad)
    colorbar = figure.colorbar(image, cax=cax)
    cax.tick_params(colors="#333333", labelsize=8, direction="in", length=2.5, width=0.6, pad=2)
    canvas.draw()

    renderer = SimpleNamespace(ax=axes, _divider=divider, cax=cax, cbar=colorbar, map_image=image, figure=figure)
    for name in wanted:
        setattr(renderer, name, MethodType(namespace[name], renderer))

    initial_axes_box = np.asarray(axes.get_position().bounds)
    initial_colorbar_box = np.asarray(cax.get_position().bounds)

    # Mask-only path: preserve the empty detector grid and suppress only scale
    # artists. The cax itself must remain visible to the axes divider.
    renderer._apply_colorbar_visibility(False)
    image.set_visible(False)
    canvas.draw()
    assert cax.get_visible()
    assert np.allclose(axes.get_position().bounds, initial_axes_box, atol=1e-10)
    assert np.allclose(cax.get_position().bounds, initial_colorbar_box, atol=1e-10)

    # No-Map/no-Mask path clears the image; the helper pins the divider to the
    # previous host rectangle so it cannot reclaim the colourbar column.
    renderer._clear_axes_preserving_layout()
    axes.set_axis_off()
    canvas.draw()
    assert np.allclose(axes.get_position().bounds, initial_axes_box, atol=1e-10)
    assert np.allclose(cax.get_position().bounds, initial_colorbar_box, atol=1e-10)

    # Returning to a scalar map rebinds the persistent colorbar callback and
    # restores its visual content without changing the saved detector box.
    renderer._clear_axes_preserving_layout()
    axes.set_aspect("equal", adjustable="box")
    new_image = axes.imshow(np.flipud(np.arange(10000).reshape(100, 100)), origin="lower", norm=Normalize(0, 1))
    renderer.map_image = new_image
    renderer._ensure_colorbar()
    renderer._apply_colorbar_visibility(True)
    canvas.draw()
    assert np.allclose(axes.get_position().bounds, initial_axes_box, atol=1e-10)
    assert np.allclose(cax.get_position().bounds, initial_colorbar_box, atol=1e-10)

    new_image.set_clim(0, 5000)
    canvas.draw()
    assert colorbar.mappable is new_image
