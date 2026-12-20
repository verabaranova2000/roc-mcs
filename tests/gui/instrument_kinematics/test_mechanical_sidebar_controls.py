from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
WINDOW = ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "window.py"


def _source() -> str:
    return WINDOW.read_text(encoding="utf-8")


def test_sidebar_exposes_editable_washer_dimensions_in_table_and_support_group():
    source = _source()
    tree = ast.parse(source)
    parameter_groups = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "PARAMETER_GROUPS"
                for target in node.targets)
    )
    group_source = ast.get_source_segment(source, parameter_groups) or ""
    table_start = group_source.index('"СТОЛИК И КРЕПЛЕНИЕ"')
    next_group = group_source.find('"ОБРАЗЕЦ"', table_start)
    table_group = group_source[table_start:next_group]

    for key in (
        "support_plate_length_mm",
        "support_plate_width_mm",
        "support_plate_thickness_mm",
        "support_platform_top_below_psi_axis_mm",
        "washer_lower_outer_diameter_mm",
        "washer_bore_diameter_mm",
        "washer_lower_thickness_mm",
        "washer_upper_outer_diameter_mm",
        "washer_upper_thickness_mm",
    ):
        assert key in table_group
    assert "ring_gusset_thickness_mm" not in table_group
    assert 'spin.setObjectName(f"instrumentParameter_{key}")' in source


def test_press_column_checkbox_is_bound_to_geometry_and_synchronized():
    source = _source()
    assert 'if section_key == "table":' in source
    assert '"instrumentParameter_show_press_columns"' in source
    assert '"Показывать четыре стойки пневмопресса"' in source
    assert '"show_press_columns", bool(checked)' in source
    assert 'self._press_columns_checkbox.setChecked(bool(geometry.show_press_columns))' in source
    assert '"show_press_columns"' in source


def test_parameter_change_path_remains_transactional_for_boolean_switch():
    source = _source()
    tree = ast.parse(source)
    method = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_parameter_change"
    )
    method_source = ast.get_source_segment(source, method) or ""
    assert "candidate = InstrumentGeometry(**asdict(self.geometry_model))" in method_source
    assert "setattr(candidate, key, value)" in method_source
    assert "candidate.validate()" in method_source
    assert "self._sync_parameter_controls(self.geometry_model)" in method_source
