from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests" / "diffraction_geometry"))

from test_spectral_separation import _analysis
from roc_mcs.diffraction_geometry.spectral_separation import calculate_spectral_separation_sweep
from roc_mcs.gui.theta_omega_analysis.plotting import make_spectral_separation_figure


def test_spectral_separation_figure_has_absolute_and_relative_spacing_axes():
    result = calculate_spectral_separation_sweep(
        _analysis(), parameter_key="monochromator_roll",
        minimum=-1.0, maximum=1.0, sample_count=31,
    )
    figure = make_spectral_separation_figure(result)
    assert len(figure.axes) == 3
    assert "Смещение корня" in figure.axes[0].get_ylabel()
    assert "|Δω" in figure.axes[1].get_ylabel()
    assert "номиналу" in figure.axes[2].get_ylabel()
    assert all(axis.lines for axis in figure.axes)
    figure.clear()
