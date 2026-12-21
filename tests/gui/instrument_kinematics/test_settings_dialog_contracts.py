from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WINDOW = ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "window.py"
DIALOG = ROOT / "src" / "roc_mcs" / "gui" / "components" / "settings_dialog.py"
ICON_DIR = ROOT / "src" / "roc_mcs" / "gui" / "resources" / "icons"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _assign(tree: ast.AST, name: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return node.value
    raise AssertionError(f"Не найдена переменная {name}")


def test_fixed_instrument_groups_are_in_reusable_settings_dialog_not_sidebar():
    source = _source(WINDOW)
    assert "from roc_mcs.gui.components.settings_dialog import SettingField, SettingPage, SettingsDialog" in source
    for key in ("kinematics", "incident_beam", "receiving_ring", "table", "omega_stage"):
        assert f'"{key}"' in source
    assert "if section_key in SETTINGS_DIALOG_GROUP_KEYS:" in source
    assert 'ICON_DIR / "setting_icon.svg"' in source
    assert source.index("header.addWidget(self.theme_button)") < source.index("header.addWidget(self._settings_button)")


def test_ring_radius_is_grouped_with_receiving_ring_not_axis_setup():
    tree = ast.parse(_source(WINDOW))
    groups = ast.literal_eval(_assign(tree, "PARAMETER_GROUPS"))
    by_title = {title: {field[0] for field in fields} for title, _expanded, fields in groups}

    assert "ring_radius_mm" in by_title["Приёмное кольцо"]
    assert "ring_radius_mm" not in by_title["Установка и положение осей"]


def test_navigation_titles_and_all_category_icons_are_calm_and_available():
    source = _source(WINDOW)
    tree = ast.parse(source)
    icons = ast.literal_eval(_assign(tree, "_SETTINGS_PAGE_ICONS"))
    expected = {
        "kinematics", "incident_beam", "receiving_ring", "table", "omega_stage",
        "xray_tube", "detector_hardware",
    }

    assert set(icons) == expected
    assert all((ICON_DIR / filename).is_file() for filename in icons.values())
    assert '"tube_takeoff_angle_deg"' in source
    assert '"detector_scale_gap_mm"' in source
    assert '"detector_scale_height_mm"' in source
    assert '"detector_matrix_recess_mm"' in source
    groups = ast.literal_eval(_assign(tree, "PARAMETER_GROUPS"))
    titles = [item[0] for item in groups]
    assert not any(title.isupper() for title in titles)
    assert all(title == title.strip() for title in titles)


def test_apply_keeps_dialog_open_close_keeps_last_apply_and_cancel_rolls_back():
    source = _source(DIALOG)
    tree = ast.parse(source)
    methods = {
        node.name: ast.get_source_segment(source, node) or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }

    assert "self._on_apply(self.values())" in methods["apply_preview"]
    assert "self._on_cancel()" in methods["cancel_and_close"]
    assert "super().reject()" in methods["cancel_and_close"]
    assert "self._on_cancel()" not in methods["reject"]
    assert "super().reject()" in methods["reject"]
    assert 'self.apply_button.clicked.connect(self.apply_preview)' in source
    assert 'self.cancel_button.clicked.connect(self.cancel_and_close)' in source
    assert "apply_close_button" not in source
    assert "apply_and_close" not in source
    assert "Применить и закрыть" not in source


def test_settings_window_uses_compact_single_stack_layout():
    source = _source(DIALOG)
    assert "self.resize(640, 440)" in source
    assert "self.setMinimumSize(560, 360)" in source
    assert "nav_host.setFixedWidth(158)" in source
    assert source.count("body_layout.addWidget(self.stack, 1)") == 1
    assert "form.setVerticalSpacing(1)" in source
    assert "row_layout.setContentsMargins(2, 1, 2, 1)" in source
    assert "font-size:10px" in source
    assert "QListWidget#settingsPageNavigation::item {{ min-height:22px;" in source
