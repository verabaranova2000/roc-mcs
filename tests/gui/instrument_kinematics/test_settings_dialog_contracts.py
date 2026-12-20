from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WINDOW = ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "window.py"
DIALOG = ROOT / "src" / "roc_mcs" / "gui" / "components" / "settings_dialog.py"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_fixed_instrument_groups_are_in_reusable_settings_dialog_not_sidebar():
    source = _source(WINDOW)
    assert "from roc_mcs.gui.components.settings_dialog import SettingField, SettingPage, SettingsDialog" in source
    for key in ("kinematics", "incident_beam", "receiving_ring", "table", "omega_stage"):
        assert f'"{key}"' in source
    assert "if section_key in SETTINGS_DIALOG_GROUP_KEYS:" in source
    assert 'ICON_DIR / "setting_icon.svg"' in source
    assert source.index("header.addWidget(self.theme_button)") < source.index("header.addWidget(self._settings_button)")


def test_preview_apply_and_cancel_are_separate_transactional_actions():
    source = _source(DIALOG)
    tree = ast.parse(source)
    methods = {
        node.name: ast.get_source_segment(source, node) or ""
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }
    assert "self._on_apply(self.values())" in methods["apply_preview"]
    assert "self.apply_preview()" in methods["apply_and_close"]
    assert "super().accept()" in methods["apply_and_close"]
    assert "self._on_cancel()" in methods["reject"]
    assert "super().reject()" in methods["reject"]
    assert 'self.apply_button.clicked.connect(self.apply_preview)' in source
    assert 'self.apply_close_button.clicked.connect(self.apply_and_close)' in source
