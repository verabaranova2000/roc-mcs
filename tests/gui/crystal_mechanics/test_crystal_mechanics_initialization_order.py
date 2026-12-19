"""Regression tests for Crystal Mechanics GUI initialization order.

These tests intentionally use AST only, so they run even on machines where
PyQt6/VTK are not installed. The failure was a real object-lifecycle bug:
workspace controls were connected while ``self.workspace`` was not created.
"""
from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WINDOW_SOURCE = PROJECT_ROOT / "src" / "roc_mcs" / "gui" / "crystal_mechanics" / "window.py"


def _class_methods(tree: ast.Module, class_name: str = "CrystalMechanicsWindow"):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.name: item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    raise AssertionError(f"Class {class_name!r} not found")


def _attribute_chain(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def test_workspace_signal_binding_happens_after_ui_creation():
    tree = ast.parse(WINDOW_SOURCE.read_text(encoding="utf-8"))
    methods = _class_methods(tree)
    init_calls = [
        node.func.attr
        for node in ast.walk(methods["__init__"])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name) and node.func.value.id == "self"
    ]
    assert "_build_ui" in init_calls
    assert "_connect_workspace_signals" in init_calls
    assert init_calls.index("_build_ui") < init_calls.index("_connect_workspace_signals")


def test_results_section_does_not_access_workspace_before_it_exists():
    tree = ast.parse(WINDOW_SOURCE.read_text(encoding="utf-8"))
    methods = _class_methods(tree)
    references = [
        _attribute_chain(node)
        for node in ast.walk(methods["_build_results_section"])
        if isinstance(node, ast.Attribute)
    ]
    assert "self.workspace" not in references


def test_workspace_controls_are_connected_in_dedicated_post_build_method():
    tree = ast.parse(WINDOW_SOURCE.read_text(encoding="utf-8"))
    methods = _class_methods(tree)
    method = methods["_connect_workspace_signals"]
    references = [
        _attribute_chain(node)
        for node in ast.walk(method)
        if isinstance(node, ast.Attribute)
    ]
    assert "self.workspace.set_edges" in references
    assert "self.workspace.set_slice_position" in references
    assert "self.edges_check.toggled.connect" in references
