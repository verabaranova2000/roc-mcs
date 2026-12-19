from __future__ import annotations

import math

import pytest

from roc_mcs.diffraction_geometry.xray_tube_source import (
    INSTALLED_XRAY_TUBE, effective_focal_spot_dimensions_mm,
)


def test_installed_tube_profile_matches_oxford_mo_long_fine_focus():
    profile = INSTALLED_XRAY_TUBE
    assert profile.manufacturer == "Oxford Diffraction"
    assert profile.model_code == "OD 2275/20"
    assert profile.anode_material == "Mo"
    assert profile.focus_class == "Long Fine Focus"
    assert profile.physical_focus_short_mm == pytest.approx(0.4)
    assert profile.physical_focus_long_mm == pytest.approx(12.0)
    assert profile.installed_projection == "line"


@pytest.mark.parametrize("phi_deg", [3.0, 4.0, 5.0, 6.0, 7.0])
def test_line_focus_projection_short_dimension_is_sine_projected(phi_deg):
    short, long = effective_focal_spot_dimensions_mm(phi_deg)
    assert short == pytest.approx(0.4 * math.sin(math.radians(phi_deg)), rel=1e-13)
    assert long == pytest.approx(12.0)


def test_three_degree_projection_is_not_the_anode_focal_spot():
    short, long = effective_focal_spot_dimensions_mm(3.0)
    assert short == pytest.approx(0.0209343825, abs=1e-10)
    assert long == pytest.approx(12.0)
    assert short != pytest.approx(INSTALLED_XRAY_TUBE.physical_focus_short_mm)


def test_spot_focus_is_the_orthogonal_projection_but_not_the_installed_mode():
    short, long = effective_focal_spot_dimensions_mm(6.0, projection="spot")
    assert short == pytest.approx(0.4)
    assert long == pytest.approx(12.0 * math.sin(math.radians(6.0)))
    assert INSTALLED_XRAY_TUBE.installed_projection == "line"


@pytest.mark.parametrize("phi_deg", [0.0, -1.0, 90.0, 100.0, float("nan"), float("inf")])
def test_invalid_takeoff_angles_are_rejected(phi_deg):
    with pytest.raises(ValueError, match="Take-off angle"):
        effective_focal_spot_dimensions_mm(phi_deg)
