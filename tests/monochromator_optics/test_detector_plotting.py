from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np

from roc_mcs.monochromator_optics.detector import (
    DetectorGeometry, decompose_direct_beam, load_pixet_ascii,
)
from roc_mcs.monochromator_optics.detector_plotting import make_detector_figure


ROOT = Path(__file__).resolve().parents[2]
EVENT = ROOT / "data" / "monochromator_optics" / "direct_beam_440" / "пучок1_Event.txt"
TRACE = SimpleNamespace(
    reflection_point_kalpha1=np.zeros(3),
    reflection_point_kalpha2=np.zeros(3),
    exit_direction_kalpha1=np.array((1.0, 0.0, 0.0)),
    exit_direction_kalpha2=np.array((0.999997107, 0.00240557025, 0.0)),
)


def test_detector_figure_has_measured_components_profile_and_residual():
    measurement = load_pixet_ascii(EVENT)
    geometry = DetectorGeometry(distance_from_crystal_mm=450.0, detector_roll_deg=2.897327)
    decomposition = decompose_direct_beam(measurement, trace=TRACE, geometry=geometry)
    figure = make_detector_figure(decomposition)
    assert len(figure.axes) == 4
    assert "измерение" in figure.axes[0].get_title().lower()
    assert "реконструкция" in figure.axes[1].get_title().lower()
    assert "профиль" in figure.axes[2].get_title().lower()
    assert "остаток" in figure.axes[3].get_title().lower()
    figure.clear()


def test_detector_geometry_rejects_nonintegral_column_sign():
    import pytest
    with pytest.raises(ValueError, match="целым значением"):
        DetectorGeometry(column_sign=1.5)
