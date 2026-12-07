from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src" / "roc_mcs" / "gui"


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _class(path: Path, name: str) -> ast.ClassDef:
    return next(node for node in _tree(path).body if isinstance(node, ast.ClassDef) and node.name == name)


def _method(path: Path, class_name: str, method_name: str) -> ast.FunctionDef:
    cls = _class(path, class_name)
    return next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)


def test_simulator_uses_shared_roi_explorer_mdi_and_three_independent_views():
    path = SRC / "rocking_simulator" / "window.py"
    source = path.read_text(encoding="utf-8")
    assert "from roc_mcs.gui.roi_explorer.plot_workspace_widget import" in source
    assert 'PlotMdiArea(panel, settings_scope="rocking_simulator")' in source
    for key in ('"map", "DETECTOR MAP', '"curve", "ROCKING CURVE', '"volume", "CRYSTAL GEOMETRY'):
        assert key in source
    for mode in ('"focus"', '"row"', '"column"', '"map3d-top"'):
        assert mode in source
    assert 'self.arrange_btn.setText("Выровнять")' in source
    assert "layout_choice_changed.connect(self._sync_layout_preview_selection)" in source
    mdi = (SRC / "roi_explorer" / "plot_workspace_widget.py").read_text(encoding="utf-8")
    assert "layout_choice_changed = pyqtSignal(str)" in mdi


def test_simulator_3d_pose_is_taken_from_exact_simulation_frame():
    path = SRC / "rocking_simulator" / "window.py"
    sync_pose = ast.unparse(_method(path, "RockingSimulatorWindow", "_sync_geometry_pose"))
    assert "self._result.orientations_crystal_to_lab[self._current_frame]" in sync_pose
    assert "sample_basis_crystal" in sync_pose
    assert "solve_motor_angles" not in sync_pose
    assert "calculate_geometry" not in sync_pose


def test_geometry_planner_exposes_embedded_widget_mode_without_replacing_scene():
    path = SRC / "crystal_geometry" / "window.py"
    constructor = ast.unparse(_method(path, "CrystalGeometryPlannerWindow", "__init__"))
    embedded = ast.unparse(_method(path, "CrystalGeometryPlannerWindow", "_configure_embedded_view"))
    transfer = ast.unparse(_method(path, "CrystalGeometryPlannerWindow", "take_embedded_widget"))
    constructor_node = _method(path, "CrystalGeometryPlannerWindow", "__init__")
    embedded_arg = next(arg for arg in constructor_node.args.kwonlyargs if arg.arg == "embedded")
    embedded_default = constructor_node.args.kw_defaults[constructor_node.args.kwonlyargs.index(embedded_arg)]
    assert isinstance(embedded_default, ast.Constant) and embedded_default.value is False
    assert "Qt.WindowType.Widget if self._embedded" in constructor
    assert "self._configure_embedded_view()" in constructor
    assert "self._controls_scroll.hide()" in embedded
    assert "self.tools_widget" not in embedded  # camera and axes tools remain available
    assert "self.takeCentralWidget()" in transfer
    assert "self.hide()" in transfer
    assert "self._apply_theme(self._theme)" in transfer
    assert "self._qvtk = _TrackedQVTK(right)" in path.read_text(encoding="utf-8")


def test_simulator_embeds_only_the_planner_content_widget_not_its_qmainwindow():
    path = SRC / "rocking_simulator" / "window.py"
    ensure = ast.unparse(_method(path, "RockingSimulatorWindow", "_ensure_geometry_view"))
    assert "CrystalGeometryPlannerWindow(" in ensure
    assert "embedded=True" in ensure
    assert "planner.take_embedded_widget(" in ensure
    assert "self.crystal_panel_layout.addWidget(self._geometry_view_widget, 1)" in ensure
    assert "self._geometry_view.show()" not in ensure


def test_sample_surface_controls_explain_geometry_and_thickness_model_limit():
    path = SRC / "rocking_simulator" / "window.py"
    source = path.read_text(encoding="utf-8")
    assert 'form.addRow("Поверхность (hₛkₛlₛ):", self._triple_row(self.surface_spins))' in source
    assert 'form.addRow("Направление [uvw]:", self._triple_row(self.uvw_spins))' in source
    assert 'form.addRow("Ширина образца, u:", self.sample_width)' in source
    assert 'form.addRow("Высота образца, v:", self.sample_height)' in source
    assert "hₛu + kₛv + lₛw = 0" in source
    assert "Толщина не является параметром rocking-симуляции" in source


def test_workspace_settings_are_namespaced_and_survive_roi_display_saves():
    path = SRC / "roi_explorer" / "plot_display_settings.py"
    save_plot = ast.unparse(_tree(path).body[next(
        i for i, node in enumerate(_tree(path).body)
        if isinstance(node, ast.FunctionDef) and node.name == "save_plot_display_settings"
    )])
    assert "if name not in current" in save_plot
    assert "deepcopy(section)" in save_plot
    helpers = path.read_text(encoding="utf-8")
    assert "def load_workspace_layout_settings(scope: str = \"workspace\")" in helpers
    assert "def save_workspace_layout_settings(scope: str, values: dict)" in helpers
