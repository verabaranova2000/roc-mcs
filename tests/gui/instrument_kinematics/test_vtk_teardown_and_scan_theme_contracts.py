from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics"


def _module(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _find_class(tree: ast.AST, name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name!r} not found")


def _find_method(node: ast.ClassDef, name: str) -> ast.FunctionDef:
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == name:
            return item
    raise AssertionError(f"method {name!r} not found in {node.name}")


def _call_names(node: ast.AST) -> list[str]:
    names = []
    for item in ast.walk(node):
        if not isinstance(item, ast.Call):
            continue
        function = item.func
        if isinstance(function, ast.Attribute):
            names.append(function.attr)
        elif isinstance(function, ast.Name):
            names.append(function.id)
    return names


def test_qvtk_close_event_never_calls_base_finalize_after_workspace_teardown():
    tree = _module(SRC / "workspace.py")
    vtk_class = _find_class(tree, "_TrackedQVTK")
    close = _find_method(vtk_class, "closeEvent")
    calls = [node for node in ast.walk(close) if isinstance(node, ast.Call)]
    assert not any(
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "closeEvent"
        and isinstance(call.func.value, ast.Call)
        and isinstance(call.func.value.func, ast.Name)
        and call.func.value.func.id == "super"
        for call in calls
    )
    assert "accept" in _call_names(close)


def test_qvtk_finalization_is_idempotent_stops_timer_and_finalizes_once():
    tree = _module(SRC / "workspace.py")
    vtk_class = _find_class(tree, "_TrackedQVTK")
    prepare = _find_method(vtk_class, "prepare_for_shutdown")
    finalize = _find_method(vtk_class, "finalize_vtk_resources")
    assert "stop" in _call_names(prepare)
    assert "setUpdatesEnabled" in _call_names(prepare)
    assert "Disable" in _call_names(finalize)
    assert "TerminateApp" in _call_names(finalize)
    assert _call_names(finalize).count("Finalize") == 1
    assert any(
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute) and target.attr == "_roc_resources_finalized"
                for target in node.targets)
        for node in ast.walk(finalize)
    )


def test_workspace_shutdown_orders_tools_timer_scene_then_native_window():
    tree = _module(SRC / "workspace.py")
    workspace = _find_class(tree, "InstrumentWorkspaceWidget")
    method = _find_method(workspace, "shutdown_vtk")
    source = (SRC / "workspace.py").read_text(encoding="utf-8")
    block = ast.get_source_segment(source, method)
    assert block is not None
    assert block.index("prepare_for_shutdown") < block.index("scene.finalize")
    assert block.index("scene.finalize") < block.index("finalize_vtk_resources")


def test_main_window_stops_vtk_before_accepting_close():
    tree = _module(SRC / "window.py")
    main = _find_class(tree, "InstrumentKinematicsWindow")
    method = _find_method(main, "closeEvent")
    source = (SRC / "window.py").read_text(encoding="utf-8")
    block = ast.get_source_segment(source, method)
    assert block is not None
    assert block.index("workspace.shutdown_vtk()") < block.index("super().closeEvent(event)")


def test_scan_cards_and_filmstrip_do_not_install_stylesheets_on_card_subtree():
    tree = _module(SRC / "scan_widgets.py")
    card = _find_class(tree, "_ScanCard")
    card_calls = _call_names(card)
    assert "setStyleSheet" not in card_calls
    paint = _find_method(card, "paintEvent")
    assert "drawRoundedRect" in _call_names(paint)
    filmstrip = _find_class(tree, "ScanFilmstripWidget")
    theme = _find_method(filmstrip, "apply_theme")
    assert "setStyleSheet" not in _call_names(theme)
    assert "setPalette" in _call_names(theme)


def test_scan_card_and_labels_use_positive_point_sized_fonts():
    tree = _module(SRC / "scan_widgets.py")
    card = _find_class(tree, "_ScanCard")
    init = _find_method(card, "__init__")
    names = _call_names(init)
    assert "point_sized_font" in names
    assert names.count("setPointSizeF") >= 2
    helper = _module(ROOT / "src" / "roc_mcs" / "gui" / "components" / "qt_window_utils.py")
    helper_source = (ROOT / "src" / "roc_mcs" / "gui" / "components" / "qt_window_utils.py").read_text(
        encoding="utf-8"
    )
    assert "font.setPointSizeF(max(6.0, target))" in helper_source


def test_beam_appearance_editor_is_non_modal_and_survives_camera_changes():
    tree = _module(SRC / "beam_appearance.py")
    dialog = _find_class(tree, "BeamAppearanceDialog")
    init = _find_method(dialog, "__init__")
    names = _call_names(init)
    assert "setModal" in names
    assert "setAttribute" in names
    source = (SRC / "beam_appearance.py").read_text(encoding="utf-8")
    assert "WA_DeleteOnClose, False" in source
    tools = _module(SRC / "tools_widget.py")
    tools_class = _find_class(tools, "InstrumentPlotToolsWidget")
    open_dialog = _find_method(tools_class, "open_beam_appearance_dialog")
    assert "raise_" in _call_names(open_dialog)
    assert "activateWindow" in _call_names(open_dialog)


def test_3d_additional_objects_menu_uses_roi_scene_icon_and_one_capture_connection():
    source = (SRC / "tools_widget.py").read_text(encoding="utf-8")
    assert '"vtk_scene_objects_1.svg"' in source
    assert '"Отображение и оформление лучей…"' in source
    assert source.count("self.capture_scan_button.clicked.connect(self.scan_capture_requested.emit)") == 1


def test_vtk_resource_guard_is_set_before_the_native_finalize_call():
    tree = _module(SRC / "workspace.py")
    vtk_class = _find_class(tree, "_TrackedQVTK")
    finalize = _find_method(vtk_class, "finalize_vtk_resources")
    source = (SRC / "workspace.py").read_text(encoding="utf-8")
    block = ast.get_source_segment(source, finalize)
    assert block is not None
    assert block.index("self._roc_resources_finalized = True") < block.index("render_window.Finalize()")


def test_scans_and_live_3d_shadow_consume_the_same_scene_occluder_mesh():
    # The public capture function is module-level in the current implementation.
    scan_source = (SRC / "scan_session.py").read_text(encoding="utf-8")
    assert "scene_data = build_instrument_scene_data(geometry, theme=\"dark\")" in scan_source
    assert "for material in OCCLUDER_MATERIAL_NAMES" in scan_source
    assert "scene_data.solids.get(material, ())" in scan_source

    vtk_source = (SRC / "vtk_scene.py").read_text(encoding="utf-8")
    assert "for material in OCCLUDER_MATERIAL_NAMES" in vtk_source
    assert "solids.get(material, ())" in vtk_source
    assert "occluder_polygons=occluder_polygons" in vtk_source

    occlusion_source = (ROOT / "src" / "roc_mcs" / "diffraction_geometry" / "instrument_occlusion.py").read_text(
        encoding="utf-8"
    )
    assert "def _projected_occluder_facets(" in occlusion_source
    assert "_projected_occluder_facets(" in occlusion_source
