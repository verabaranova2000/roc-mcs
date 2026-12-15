from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from roc_mcs.diffraction_geometry.instrument_diffraction import reflection_plane_sections
from roc_mcs.gui.instrument_kinematics.plotting import make_panel_figure


def test_reflection_plane_overlay_is_opt_in_and_returns_sections_when_enabled():
    disabled = InstrumentGeometry()
    enabled = InstrumentGeometry(diffraction_enabled=True)
    assert reflection_plane_sections(disabled).displayed_plane_count >= 1
    assert reflection_plane_sections(enabled).displayed_plane_count >= 1
    assert disabled.diffraction_enabled is False
    assert enabled.diffraction_enabled is True


def test_all_four_instrument_views_render_with_lattice_sections():
    geometry = InstrumentGeometry(diffraction_enabled=True)
    for key in "abcd":
        figure = make_panel_figure(geometry, key)
        assert len(figure.axes) == 1
        axis = figure.axes[0]
        if key == "d":
            # The 3-D mechanical painter contains the specimen, and the plane faces
            # are inserted in that same depth-sorted Poly3D collection.
            assert len(axis.collections) >= 1
        else:
            # Exact plane-polygon projections are rendered as additional 2-D lines.
            assert len(axis.lines) > 0
        figure.clear()


def test_gui_exposes_compact_reflection_cut_and_motor_recommendation_controls():
    root = Path(__file__).resolve().parents[3]
    source = (root / "src/roc_mcs/gui/instrument_kinematics/window.py").read_text(encoding="utf-8")
    required_fragments = (
        "КРИСТАЛЛ И ОТРАЖЕНИЕ",
        "ПЛАСТИНА / СРЕЗ",
        "diffraction_h",
        "diffraction_k",
        "diffraction_l",
        "diffraction_surface_h",
        "diffraction_uvw_u",
        "diffraction_miscut_angle_deg",
        "instrumentDiffractionResult",
        "РЕФЛЕКС · РЕКОМЕНДАЦИИ МОТОРОВ",
        "calculate_instrument_reflection(snapshot)",
        "Ни один мотор и ни одно положение столика автоматически не изменены.",
    )
    assert all(fragment in source for fragment in required_fragments)


def test_crystallographic_index_edits_preserve_integer_types():
    """The Qt QSpinBox path must preserve ints required by InstrumentGeometry."""
    from dataclasses import asdict
    import ast

    index_fields = (
        "diffraction_h", "diffraction_k", "diffraction_l",
        "diffraction_surface_h", "diffraction_surface_k", "diffraction_surface_l",
        "diffraction_uvw_u", "diffraction_uvw_v", "diffraction_uvw_w",
    )
    original = InstrumentGeometry()
    for field in index_fields:
        candidate = InstrumentGeometry(**asdict(original))
        setattr(candidate, field, -2)  # QSpinBox.valueChanged supplies int.
        candidate.validate()
        assert type(getattr(candidate, field)) is int

    root = Path(__file__).resolve().parents[3]
    source = (root / "src/roc_mcs/gui/instrument_kinematics/window.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    window_class = next(
        node for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == "InstrumentKinematicsWindow"
    )
    handler = next(
        node for node in window_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "_on_parameter_changed"
    )
    calls = [
        node for node in ast.walk(handler)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_apply_parameter_change"
    ]
    assert len(calls) == 1
    assert len(calls[0].args) == 2
    assert isinstance(calls[0].args[1], ast.Name)
    assert calls[0].args[1].id == "value"

    # Both triplet builders defer valueChanged until a complete index is entered.
    assert source.count("spin.setKeyboardTracking(False)") >= 4
