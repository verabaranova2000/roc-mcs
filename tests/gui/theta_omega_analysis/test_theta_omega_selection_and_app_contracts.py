from __future__ import annotations

import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _nested_class(tree: ast.AST, name: str) -> ast.ClassDef:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"class {name} not found")


def _method(class_node: ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"method {name} not found")


def test_reciprocal_selection_is_dispatched_only_from_double_click_not_single_press():
    path = PROJECT_ROOT / "src/roc_mcs/gui/instrument_kinematics/workspace.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tracked = _nested_class(tree, "_TrackedQVTK")
    press = _method(tracked, "mousePressEvent")
    double = _method(tracked, "mouseDoubleClickEvent")
    press_source = ast.unparse(press)
    double_source = ast.unparse(double)
    assert "_roc_reciprocal_click_callback" not in press_source
    assert "super().mousePressEvent(event)" in double_source
    # Verify a real AST call, not merely a phrase in the explanatory docstring.
    base_dispatch_calls = [
        node for node in ast.walk(double)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "mousePressEvent"
        and isinstance(node.func.value, ast.Call)
        and isinstance(node.func.value.func, ast.Name)
        and node.func.value.func.id == "super"
    ]
    assert base_dispatch_calls, "double-click must be forwarded through QVTK mousePressEvent"
    assert "_roc_reciprocal_click_callback" in double_source
    assert "Qt.MouseButton.LeftButton" in double_source


def test_theta_omega_standalone_launcher_and_workbench_are_present_and_independent():
    assert (PROJECT_ROOT / "launch_theta_omega_analysis.bat").is_file()
    assert (PROJECT_ROOT / "tools/launch_theta_omega_analysis.py").is_file()
    assert (PROJECT_ROOT / "src/roc_mcs/gui/theta_omega_analysis/window.py").is_file()
    launcher = (PROJECT_ROOT / "launch_theta_omega_analysis.bat").read_text(encoding="utf-8")
    assert "tools\\launch_theta_omega_analysis.py" in launcher
    # The analysis workbench is standalone: no references are added to the existing
    # instrument-kinematics main-window wiring or toolbar registration.
    source = (PROJECT_ROOT / "src/roc_mcs/gui/theta_omega_analysis/window.py").read_text(encoding="utf-8")
    assert "QMdiArea" in source
    assert "calculate_theta_omega" in source
    assert "InstrumentKinematicsWindow" not in source


def test_theta_omega_documentation_mentions_model_limits_and_literature():
    path = PROJECT_ROOT / "docs/theta_omega_kinematic_conversion.md"
    assert path.is_file()
    text = path.read_text(encoding="utf-8")
    for token in (
        "Bragg–Brentano", "Busing", "xrayutilities", "Kα₁", "Kα₂",
        "детектор", "не является", "08_Ответ_geom.md", "16_Ответ_geom.md",
    ):
        assert token.lower() in text.lower()



def test_theta_omega_workbench_has_separate_compact_geometry_profile_and_summary_tabs():
    path = PROJECT_ROOT / "src/roc_mcs/gui/theta_omega_analysis/window.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    window = _nested_class(tree, "ThetaOmegaAnalysisWindow")
    build = ast.unparse(_method(window, "_build_ui"))
    assert "QTabWidget" in source
    assert "Геометрия" in build
    assert "Профиль КДО" in build
    assert "Сводка" in build
    assert "QScrollArea" in build
    assert "CollapsibleSection" in build
    assert "profile_metrics_label" in build
    assert "Задать сценарий идеальной симметрии" in build
    assert "Добавка к εn" in build
    assert "Добавка к εb" in build


def test_profile_analysis_is_geometry_mapped_and_does_not_modify_instrument_state():
    path = PROJECT_ROOT / "src/roc_mcs/gui/theta_omega_analysis/window.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    window = _nested_class(tree, "ThetaOmegaAnalysisWindow")
    method = ast.unparse(_method(window, "_recalculate_profile"))
    assert "calculate_profile_distortion" in method
    assert "make_profile_distortion_figure" in method
    assert "normal_out_of_plane_delta_deg" in method
    assert "beam_out_of_plane_delta_deg" in method
    assert "omega_axis_tilt_x_deg" in method
    assert "omega_axis_tilt_y_deg" in method
    assert "encoder_scale_error_ppm" in method
    assert "InstrumentKinematicsWindow" not in path.read_text(encoding="utf-8")


def test_profile_csv_export_uses_real_newlines_and_contains_reproducibility_metadata():
    path = PROJECT_ROOT / "src/roc_mcs/gui/theta_omega_analysis/window.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    window = _nested_class(tree, "ThetaOmegaAnalysisWindow")
    method = _method(window, "_export_profile_csv")
    string_constants = [
        node.value for node in ast.walk(method)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert "# SYNTHETIC MODEL; NOT EXPERIMENTAL DATA\n" in string_constants
    assert "encoder_scale_factor=" in path.read_text(encoding="utf-8")
    assert "ideal_theta_offset_arcsec" in path.read_text(encoding="utf-8")


def test_kalpha_doublet_separation_has_its_own_sensitivity_tab_and_mdi_action():
    path = PROJECT_ROOT / "src/roc_mcs/gui/theta_omega_analysis/window.py"
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    window = _nested_class(tree, "ThetaOmegaAnalysisWindow")
    build = ast.unparse(_method(window, "_build_ui"))
    assert "Kα-разделение" in build
    assert "separation_parameter_combo" in build
    assert "separation_min_spin" in build
    assert "separation_max_spin" in build
    assert "Рассчитать разделение" in build
    assert "CSV…" in build
    menu = ast.unparse(_method(window, "_build_menu"))
    assert "separation" in menu
    assert "Разделение Kα₁–Kα₂" in menu


def test_kalpha_separation_sweep_uses_two_independent_bragg_roots_and_exports_reproducibility_fields():
    path = PROJECT_ROOT / "src/roc_mcs/gui/theta_omega_analysis/window.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    window = _nested_class(tree, "ThetaOmegaAnalysisWindow")
    recalculate = ast.unparse(_method(window, "_recalculate_spectral_separation"))
    export = ast.unparse(_method(window, "_export_spectral_separation_csv"))
    assert "calculate_spectral_separation_sweep" in recalculate
    assert "make_spectral_separation_figure" in recalculate
    assert "first_root_in_scan" in recalculate
    assert "second_root_in_scan" in recalculate
    for token in (
        "omega_Kalpha1_readout_deg", "omega_Kalpha2_readout_deg",
        "separation_abs_arcsec", "change_from_nominal_arcsec",
        "nominal_separation_arcsec", "monochromator_trace_used",
    ):
        assert token in export
