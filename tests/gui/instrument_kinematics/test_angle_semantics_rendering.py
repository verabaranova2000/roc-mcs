"""Regression tests for the visual distinction between beta_psi and psi."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from roc_mcs.gui.instrument_kinematics.plotting import make_panel_figure


def test_plan_panel_exposes_current_axis_bearing_annotation():
    fig = make_panel_figure(InstrumentGeometry(psi_bearing_deg=27.0), "c")
    texts = [text.get_text() for ax in fig.axes for text in ax.texts]
    assert any("theta" in item or "LAB" in item for item in texts)
    fig.clear()


def test_3d_panel_exposes_psi_sample_locus_and_separates_motor_angle():
    fig = make_panel_figure(InstrumentGeometry(psi_deg=31.0), "d")
    ax = fig.axes[0]
    labels = [line.get_label() for line in ax.lines]
    assert any("траектория центра образца" in label for label in labels)
    text = " ".join(item.get_text() for item in ax.texts)
    assert "установка" in text and "мотор" in text
    fig.clear()


def test_end_view_shows_psi_motor_locus_and_reference_markers():
    fig = make_panel_figure(InstrumentGeometry(psi_bearing_deg=0.0, psi_deg=28.0), "b")
    ax = fig.axes[0]
    labels = [line.get_label() for line in ax.lines]
    assert any("траектория центра образца" in label for label in labels)
    # The reference and current sample-seat markers are explicitly drawn.
    assert sum(1 for line in ax.lines if line.get_marker() == "o") >= 2
    fig.clear()


def test_gui_controls_explicitly_label_installation_bearing_vs_motor_angle():
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[3]
    source = (project_root / "src/roc_mcs/gui/instrument_kinematics/window.py").read_text(encoding="utf-8")
    assert "βψ · азимут оси (установка)" in source
    assert "ψ · угол вращения вокруг оси" in source
    assert "КАЛИБРОВОЧНЫЙ ПАРАМЕТР, НЕ МОТОР" in source
    assert "МОТОРНЫЙ УГОЛ" in source
    assert "installationAzimuth" in source and "psiMotor" in source


def test_beta_only_and_psi_only_render_distinct_plan_and_3d_states():
    beta = make_panel_figure(InstrumentGeometry(psi_bearing_deg=32.0), "d")
    psi = make_panel_figure(InstrumentGeometry(psi_deg=32.0), "d")
    # Their rendered line coordinates differ, even at the same numeric degree value.
    beta_line_data = [tuple(line.get_data_3d()) for line in beta.axes[0].lines]
    psi_line_data = [tuple(line.get_data_3d()) for line in psi.axes[0].lines]
    assert repr(beta_line_data) != repr(psi_line_data)
    beta.clear()
    psi.clear()


def test_transverse_stage_axis_is_exposed_in_matplotlib_3d_and_plan_views():
    geometry = InstrumentGeometry(
        psi_bearing_deg=28.0, psi_deg=37.0, omega_deg=-24.0,
        carrier_transverse_offset_mm=6.5,
    )
    for panel in ("c", "d"):
        fig = make_panel_figure(geometry, panel)
        if panel == "d":
            ax = fig.axes[0]
            labels = [line.get_label() for line in ax.lines]
            assert any("поперечного хода" in label for label in labels)
            assert any("s_perp" in label or "s_\\perp" in label for label in labels)
        else:
            footer = " ".join(text.get_text() for text in fig.texts)
            assert "s⊥=+6.50 мм" in footer
            assert any("s" in text.get_text() for text in fig.axes[0].texts)
        fig.clear()
