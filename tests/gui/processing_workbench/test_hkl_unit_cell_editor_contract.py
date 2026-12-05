from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
GUI = ROOT / "src" / "roc_mcs" / "gui" / "processing_workbench"
WORKBENCH = GUI / "workbench_widget.py"


def test_hkl_editor_exposes_compact_two_row_cell_metric_for_xraylib_and_reset():
    source = WORKBENCH.read_text(encoding="utf-8")
    start = source.index("    def _build_hkl_identification_form(self) -> None:")
    end = source.index("    def _request_branch_stats", start)
    form = source[start:end]

    for key in ('"a"', '"b"', '"c"', '"alpha"', '"beta"', '"gamma"'):
        assert key in form
    assert 'make_cell_row(("a", "b", "c")' in form
    assert 'make_cell_row(("alpha", "beta", "gamma")' in form
    assert 'cell_reset_button.setText("↺")' in form
    assert "cell_reset_button.clicked.connect(restore_library_cell)" in form
    assert 'editable_keys = {"a", "b", "c", "alpha", "beta", "gamma"}' in form
    assert 'editable_keys = {"a"}' in form
    assert 'control.setEnabled(key in editable_keys)' in form
    assert 'cell_reset_button.setEnabled(bool(changed))' in form
    assert 'unit_cell_parameters_A={key: cell_controls[key] for key in ("a", "b", "c")}' in form
    assert 'unit_cell_angles_deg={key: cell_controls[key] for key in ("alpha", "beta", "gamma")}' in form


def test_hkl_form_explains_fixed_fractional_basis_and_reset_semantics():
    source = WORKBENCH.read_text(encoding="utf-8")
    assert "Дробные координаты атомов" in source
    assert "внутренняя релаксация атомного базиса не выполняется" in source
    assert "↺ возвращает исходные значения" in source
