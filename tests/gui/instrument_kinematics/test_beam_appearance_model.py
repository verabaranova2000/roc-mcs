from __future__ import annotations

import pytest

from roc_mcs.gui.instrument_kinematics.beam_appearance_model import (
    DEFAULT_BEAM_APPEARANCE,
    normalize_beam_appearance,
)


def test_default_beam_style_is_complete_and_copy_is_independent():
    style = normalize_beam_appearance(None)
    assert style == DEFAULT_BEAM_APPEARANCE
    style["incident_color"] = "#000000"
    assert DEFAULT_BEAM_APPEARANCE["incident_color"] == "#E7B74A"


@pytest.mark.parametrize("colour", ("red", "#FFF", "#GG0000", ""))
def test_beam_style_rejects_non_hex_or_non_rgb_colours(colour):
    with pytest.raises(ValueError):
        normalize_beam_appearance({"incident_color": colour})


@pytest.mark.parametrize("opacity", (-0.01, 1.01, float("nan"), float("inf"), "not-a-number"))
def test_beam_style_rejects_invalid_opacity(opacity):
    with pytest.raises(ValueError):
        normalize_beam_appearance({"outgoing_opacity": opacity})


@pytest.mark.parametrize("mode", ("", "auto", "visible", None))
def test_beam_style_rejects_unknown_shadow_mode(mode):
    with pytest.raises(ValueError):
        normalize_beam_appearance({"shadow_mode": mode})


def test_beam_style_normalizes_case_and_checks_each_opacity():
    style = normalize_beam_appearance({
        "incident_color": "#a1b2c3",
        "incident_opacity": 0.0,
        "shadow_mode": "SAME",
        "shadow_opacity": 1.0,
    })
    assert style["incident_color"] == "#A1B2C3"
    assert style["incident_opacity"] == 0.0
    assert style["shadow_mode"] == "same"
    assert style["shadow_opacity"] == 1.0


def test_beam_style_trims_and_normalizes_hex_colour():
    assert normalize_beam_appearance({"incident_color": " #ffffff "})["incident_color"] == "#FFFFFF"



def test_wavelength_defaults_are_independent_and_visible():
    style = normalize_beam_appearance(None)
    assert style["kalpha1_visible"] is True
    assert style["kalpha2_visible"] is True
    assert style["kalpha1_color"] != style["kalpha2_color"]
    assert style["kalpha1_opacity"] == DEFAULT_BEAM_APPEARANCE["kalpha1_opacity"]
    assert style["kalpha2_opacity"] == DEFAULT_BEAM_APPEARANCE["kalpha2_opacity"]


def test_legacy_incident_style_migrates_to_kalpha1_only():
    style = normalize_beam_appearance({
        "incident_color": "#123456",
        "incident_opacity": 0.37,
    })
    assert style["kalpha1_color"] == "#123456"
    assert style["kalpha1_opacity"] == pytest.approx(0.37)
    assert style["kalpha2_color"] == DEFAULT_BEAM_APPEARANCE["kalpha2_color"]
    assert style["incident_color"] == style["kalpha1_color"]


def test_kalpha_settings_validate_visibility_and_remain_independent():
    style = normalize_beam_appearance({
        "kalpha1_visible": False,
        "kalpha1_color": "#112233",
        "kalpha1_opacity": 0.21,
        "kalpha2_visible": True,
        "kalpha2_color": "#AABBCC",
        "kalpha2_opacity": 0.82,
    })
    assert style["kalpha1_visible"] is False
    assert style["kalpha2_visible"] is True
    assert style["kalpha1_color"] == "#112233"
    assert style["kalpha2_color"] == "#AABBCC"
    assert style["kalpha1_opacity"] == pytest.approx(0.21)
    assert style["kalpha2_opacity"] == pytest.approx(0.82)


@pytest.mark.parametrize("value", ("false", 0, 1, None))
def test_wavelength_visibility_rejects_non_boolean_values(value):
    with pytest.raises(ValueError):
        normalize_beam_appearance({"kalpha1_visible": value})
