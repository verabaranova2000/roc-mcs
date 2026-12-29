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
        "xray_tube", "collimator", "monochromator_model", "detector_hardware",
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


def test_ring_preview_is_live_and_uses_shared_derived_geometry():
    window_source = _source(WINDOW)
    dialog_source = _source(DIALOG)
    dialog_tree = ast.parse(dialog_source)
    preview_path = (WINDOW.parents[0] / "ring_profile_preview.py")
    preview_source = _source(preview_path)

    refresh_method = next(
        node for node in ast.walk(dialog_tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_refresh_page_previews"
    )
    refresh_source = ast.get_source_segment(dialog_source, refresh_method) or ""

    assert "RingProfilePreview" in window_source
    assert "RingProfilePreview if key == \"receiving_ring\"" in window_source
    assert "self._refresh_page_previews(changed_key=field_key)" in dialog_source
    assert "dependencies = getattr(preview, \"parameter_dependencies\", None)" in refresh_source
    refresh_ast = ast.parse(refresh_source)
    fallback = next(
        node for node in ast.walk(refresh_ast)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "dependencies"
        and len(node.test.comparators) == 1
        and isinstance(node.test.comparators[0], ast.Constant)
        and node.test.comparators[0].value is None
    )
    assert any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
        and node.func.attr == "values"
        for node in ast.walk(ast.Module(body=fallback.body, type_ignores=[]))
    )
    assert not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "self"
        and node.func.attr == "values"
        for node in ast.walk(ast.Module(body=fallback.orelse, type_ignores=[]))
    )
    assert "derived_getter = getattr(preview, \"derived_values\", None)" in refresh_source
    assert "parameter_dependencies = frozenset" in preview_source
    assert "ring_profile_derived_values(" in preview_source
    assert "def set_parameters(self, values" in preview_source
    assert "def paintEvent(self, event)" in preview_source
    assert "+X′/ψ — из плоскости" in preview_source
    assert "центр отверстия" in preview_source
    assert "self._arrow(" in preview_source
    assert 'f"R={outer:.0f}"' in preview_source
    assert 'f"{lower:.0f}"' in preview_source
    assert 'f"{upper_rim:.0f}"' in preview_source


def test_psi_axis_height_is_a_primary_editable_lab_datum():
    """hψ must pass through Settings Apply; only dependent datums are skipped."""
    window_source = _source(WINDOW)
    tree = ast.parse(window_source)
    apply_method = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_apply_instrument_settings_preview"
    )
    derived_assignment = next(
        node for node in ast.walk(apply_method)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "derived_keys"
            for target in node.targets
        )
    )
    derived_keys = ast.literal_eval(derived_assignment.value)

    assert "psi_axis_height_mm" not in derived_keys

    groups = ast.literal_eval(_assign(tree, "PARAMETER_GROUPS"))
    all_settings = {field[0] for _title, _expanded, fields in groups for field in fields}
    assert "psi_axis_height_mm" in all_settings

    # The field is an operator-entered primary datum, not a read-only preview.
    read_only_set = next(
        node.comparators[0] for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "field_key"
        and len(node.comparators) == 1
        and isinstance(node.comparators[0], ast.Set)
    )
    read_only_keys = ast.literal_eval(read_only_set)
    assert "psi_axis_height_mm" not in read_only_keys
