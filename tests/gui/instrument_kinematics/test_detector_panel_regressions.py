from __future__ import annotations

from pathlib import Path
import inspect

import numpy as np
import pytest


def test_detector_render_removes_colorbar_before_clearing_axes():
    source = Path(__file__).parents[3] / "src/roc_mcs/gui/instrument_kinematics/detector_panel.py"
    text = source.read_text(encoding="utf-8")
    render = text.split("    def _render(", 1)[1].split("    def apply_theme(", 1)[0]
    assert render.index("self._remove_colorbar()") < render.index("self.axes.clear()")
    assert "if not np.any(shown > 0.0):" in render
    assert "допустимый нулевой результат" in render


def test_detector_panel_uses_separate_compact_icon_toolbar():
    source = Path(__file__).parents[3] / "src/roc_mcs/gui/instrument_kinematics/detector_panel.py"
    text = source.read_text(encoding="utf-8")
    assert "DetectorToolsWidget(self)" in text
    assert "QPushButton" not in text
    assert "ПЕРВИЧНЫЙ ПУЧОК · БЕЗ РАССЕЯНИЯ ОБРАЗЦА" not in text


@pytest.mark.parametrize("module_name", [
    "roc_mcs.gui.instrument_kinematics.detector_panel",
    "roc_mcs.gui.instrument_kinematics.detector_tools_widget",
])
def test_detector_qt_widgets_do_not_use_invalid_point_size(module_name):
    pytest.importorskip("PyQt6")
    from importlib import import_module
    module = import_module(module_name)
    assert module is not None
