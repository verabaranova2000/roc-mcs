"""Headless regression checks for overlay stacking around Matplotlib's draw_event."""
from __future__ import annotations

import ast
from pathlib import Path


_REPO_ROOT = Path(__file__).parents[3]
_LEGEND_SOURCE = _REPO_ROOT / "src/roc_mcs/gui/components/floating_legend.py"
_MAP_SOURCE = _REPO_ROOT / "src/roc_mcs/gui/roi_explorer/map_plot_widget.py"


def _method(source: str, class_name: str, method_name: str) -> ast.FunctionDef:
    tree = ast.parse(source)
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name]
    assert len(classes) == 1
    methods = [node for node in classes[0].body if isinstance(node, ast.FunctionDef) and node.name == method_name]
    assert len(methods) == 1
    return methods[0]


def _call_names(node: ast.AST) -> list[str]:
    return [
        call.func.attr
        for call in ast.walk(node)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
    ]


def test_grabbing_or_dragging_a_legend_brings_it_above_sibling_controls():
    source = _LEGEND_SOURCE.read_text(encoding="utf-8")
    press = _method(source, "_DragHeader", "mousePressEvent")
    move_by = _method(source, "FloatingLegendPanel", "_move_by")
    assert "_raise_to_front" in _call_names(press)
    assert "_raise_to_front" in _call_names(move_by)


def test_map_draw_event_restores_controls_below_visible_legends():
    source = _MAP_SOURCE.read_text(encoding="utf-8")
    position = _method(source, "MapPlotWidget", "_position_contrast_controls")
    ordering = _method(source, "MapPlotWidget", "_raise_canvas_overlays")
    assert "_raise_canvas_overlays" in _call_names(position)
    calls = _call_names(ordering)
    assert calls.count("raise_") >= 2
    body = ast.get_source_segment(source, ordering)
    assert body.index("self.range_slider") < body.index("self._legend_stack_order")
    assert "panel.isHidden()" in body
