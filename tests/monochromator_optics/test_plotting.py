from __future__ import annotations

import math

import pytest

from roc_mcs.diffraction_geometry import silicon_monochromator
from roc_mcs.monochromator_optics.model import MonochromatorOpticsConfig, calculate_optics
from roc_mcs.monochromator_optics.plotting import export_optics_png, make_panel_figure


def _fake_xraylib_bragg_data(hkl, wavelengths, lattice_parameter, cell_source):
    del lattice_parameter, cell_source
    import math
    import numpy as np
    a = 5.431020511
    d = a / math.sqrt(sum(x * x for x in hkl))
    t1, t2 = (math.asin(float(w) / (2 * d)) for w in wavelengths)
    return d, t1, t2, *(12.398419843320026 / float(w) for w in wavelengths), a


@pytest.fixture(autouse=True)
def _stub(monkeypatch):
    monkeypatch.setattr(silicon_monochromator, "_xraylib_bragg_data", _fake_xraylib_bragg_data)


def test_all_three_orthographic_panels_build():
    result = calculate_optics(MonochromatorOpticsConfig())
    for key in ("a", "b", "c"):
        figure = make_panel_figure(result, key)
        assert len(figure.axes) == 1
        figure.clear()



def test_source_patch_is_present_in_true_scale_orthographic_views():
    result = calculate_optics(MonochromatorOpticsConfig())
    for key in ("a", "c"):
        figure = make_panel_figure(result, key)
        labels = [patch.get_label() for patch in figure.axes[0].patches]
        assert "Физическое пятно на аноде" in labels
        assert figure.texts and "Пунктир" in figure.texts[0].get_text()
        assert figure.axes[0].get_legend() is not None
        figure.clear()


def test_source_diagnostic_has_separately_labelled_anode_schematic():
    result = calculate_optics(MonochromatorOpticsConfig(
        phase_space_power=9, phase_space_replicates=4,
    ))
    figure = make_panel_figure(result, "e")
    source_axis = figure.axes[0]
    assert source_axis.child_axes
    assert "схематично" in source_axis.child_axes[0].get_title().lower()
    figure.clear()

def test_unknown_panel_is_rejected():
    result = calculate_optics(MonochromatorOpticsConfig())
    with pytest.raises(ValueError, match="Неизвестная проекция"):
        make_panel_figure(result, "d")


def test_png_export_creates_nonempty_file(tmp_path):
    result = calculate_optics(MonochromatorOpticsConfig())
    target = tmp_path / "monochromator_views.png"
    export_optics_png(result, str(target))
    assert target.is_file()
    assert target.stat().st_size > 10_000


def test_b_view_does_not_draw_tube_bore_before_tube_starts():
    result = calculate_optics(MonochromatorOpticsConfig(slit_position_x_mm=30.0))
    figure = make_panel_figure(result, "b")
    labels = [patch.get_label() for patch in figure.axes[0].patches]
    assert "Проход коллиматора Ø18" not in labels
    figure.clear()


def test_b_view_uses_capsule_port_before_round_tube():
    from matplotlib.patches import FancyBboxPatch

    result = calculate_optics(MonochromatorOpticsConfig())
    figure = make_panel_figure(result, "b")
    patches = figure.axes[0].patches
    assert any(isinstance(patch, FancyBboxPatch) for patch in patches)
    labels = [patch.get_label() for patch in patches]
    assert "Капсульное окно 10×27 по чертежу" in labels
    assert "Проход коллиматора Ø18" not in labels
    figure.clear()


def test_top_view_matches_cylindrical_housing_envelope():
    from matplotlib.patches import Circle

    result = calculate_optics(MonochromatorOpticsConfig())
    figure = make_panel_figure(result, "c")
    circles = [patch for patch in figure.axes[0].patches if isinstance(patch, Circle)]
    assert any(math.isclose(circle.radius, 51.5) for circle in circles)
    figure.clear()


def test_b_view_uses_independent_tube_start_datum():
    result = calculate_optics(MonochromatorOpticsConfig(
        slit_position_x_mm=60.0,
        collimator_start_x_mm=70.0,
    ))
    figure = make_panel_figure(result, "b")
    labels = [patch.get_label() for patch in figure.axes[0].patches]
    assert "Проход коллиматора Ø18" not in labels
    figure.clear()


def test_finite_focus_diagnostics_panel_has_source_darwin_and_slit_axes():
    result = calculate_optics(MonochromatorOpticsConfig(
        phase_space_power=9, phase_space_replicates=4,
    ))
    figure = make_panel_figure(result, "e")
    assert len(figure.axes) == 3
    assert "источника" in figure.axes[0].get_title().lower()
    assert "darwin" in figure.axes[1].get_title().lower()
    assert "щели" in figure.axes[2].get_title().lower()
    figure.clear()
