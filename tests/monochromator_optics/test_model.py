from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry import silicon_monochromator
from roc_mcs.monochromator_optics.model import (
    MonochromatorOpticsConfig,
    _intersect_x_plane,
    _tube_clearance,
    calculate_optics,
    config_from_mapping,
    config_from_installation_mappings,
    config_to_mapping,
)


LATTICE_A = 5.431020511
HC_KEV_ANGSTROM = 12.398419843320026


def _fake_xraylib_bragg_data(hkl, wavelengths, lattice_parameter, cell_source):
    del lattice_parameter, cell_source
    d_spacing = LATTICE_A / math.sqrt(sum(index * index for index in hkl))
    theta1, theta2 = (math.asin(float(wavelength) / (2.0 * d_spacing))
                      for wavelength in wavelengths)
    energy1, energy2 = (HC_KEV_ANGSTROM / float(wavelength) for wavelength in wavelengths)
    return d_spacing, theta1, theta2, energy1, energy2, LATTICE_A


@pytest.fixture(autouse=True)
def _stub_xraylib(monkeypatch):
    # Exercise the actual production vector/intersection algorithm without
    # requiring xraylib's native extension in the unit-test environment.
    monkeypatch.setattr(silicon_monochromator, "_xraylib_bragg_data", _fake_xraylib_bragg_data)


def test_nominal_config_is_valid_and_round_trips():
    config = MonochromatorOpticsConfig()
    restored = config_from_mapping(config_to_mapping(config))
    assert restored == config
    assert restored.hkl == "440"
    assert restored.collimator_start_x_mm == pytest.approx(96.0)
    assert restored.collimator_length_mm == pytest.approx(255.0)
    assert restored.slit_position_x_mm == pytest.approx(95.0)
    assert restored.slit_opening_y_mm == pytest.approx(10.0)
    assert restored.slit_opening_z_mm == pytest.approx(27.0)
    assert restored.asymmetry_deg == pytest.approx(-20.713270835304993)


def test_config_rejects_invalid_silicon_reflection():
    with pytest.raises(ValueError, match="погасаний|погашаний"):
        MonochromatorOpticsConfig(hkl="420")


def test_config_rejects_invalid_dimensions_and_unknown_keys():
    with pytest.raises(ValueError, match="положительным"):
        MonochromatorOpticsConfig(collimator_length_mm=0.0)
    with pytest.raises(ValueError, match="положительным"):
        MonochromatorOpticsConfig(slit_position_x_mm=0.0)
    with pytest.raises(ValueError, match="высота должна быть не меньше ширины"):
        MonochromatorOpticsConfig(slit_opening_y_mm=20.0, slit_opening_z_mm=10.0)
    with pytest.raises(ValueError, match="Неизвестные параметры"):
        config_from_mapping({"hkl": "440", "typo_parameter": 1})



def test_fixed_installation_geometry_is_authoritative_for_source_takeoff_and_mount():
    optics = config_to_mapping(MonochromatorOpticsConfig(
        takeoff_angle_deg=3.0,
        source_focus_azimuth_deg=0.0,
    ))
    installation = {
        "tube_takeoff_angle_deg": 3.0,  # legacy pitch must not become alpha
        "source_anode_takeoff_angle_deg": 4.5,
        "source_focus_beta_deg": 35.0,
        "monochromator_focus_azimuth_deg": 12.0,
    }
    config = config_from_installation_mappings(optics, installation)
    assert config.takeoff_angle_deg == pytest.approx(4.5)
    assert config.source_focus_view == "custom"
    assert config.source_view_azimuth_deg == pytest.approx(35.0)
    assert config.source_focus_azimuth_deg == pytest.approx(12.0)


def test_source_geometry_merge_uses_documented_reference_priors_not_legacy_three_degrees():
    optics = config_to_mapping(MonochromatorOpticsConfig(
        takeoff_angle_deg=3.0,
        source_focus_azimuth_deg=17.0,
    ))
    config = config_from_installation_mappings(
        optics, {"tube_takeoff_angle_deg": 3.0}
    )
    assert config.takeoff_angle_deg == pytest.approx(6.0)
    assert config.source_focus_view == "line"
    assert config.source_view_azimuth_deg == pytest.approx(90.0)
    assert config.source_focus_azimuth_deg == pytest.approx(17.0)


def test_beta_is_a_180_degree_unoriented_axis_and_is_canonicalized_on_load():
    optics = config_to_mapping(MonochromatorOpticsConfig())
    config = config_from_installation_mappings(
        optics,
        {
            "source_anode_takeoff_angle_deg": 6.0,
            "source_focus_beta_deg": 180.0,
            "monochromator_focus_azimuth_deg": 135.0,
        },
    )
    assert config.source_focus_view == "point"
    assert config.source_view_azimuth_deg == pytest.approx(0.0)
    assert config.source_focus_azimuth_deg == pytest.approx(135.0)


def test_default_central_rays_preserve_reference_direction_and_dispersion_plane():
    result = calculate_optics(MonochromatorOpticsConfig())
    trace = result.bragg_trace
    assert np.allclose(trace.reflection_point_kalpha1, (0.0, 0.0, 0.0), atol=1e-10)
    assert np.allclose(trace.exit_direction_kalpha1, (1.0, 0.0, 0.0), atol=1e-10)
    assert trace.exit_direction_kalpha2[1] > 0.0
    assert abs(float(trace.exit_direction_kalpha2[2])) < 1e-10
    assert result.sample_plane_separation_mm[1] > 0.0
    assert abs(result.sample_plane_separation_mm[2]) < 1e-8
    assert result.angular_separation_arcsec < 0.0


def test_aperture_filters_central_line_but_wide_aperture_transmits_both():
    narrow = calculate_optics(MonochromatorOpticsConfig(
        slit_opening_y_mm=0.1,
        slit_opening_z_mm=0.1,
    ))
    k1_narrow, k2_narrow = narrow.rays
    assert k1_narrow.passes_slit
    assert not k2_narrow.passes_slit
    assert k2_narrow.passes_collimator

    wide = calculate_optics(MonochromatorOpticsConfig(
        slit_opening_y_mm=20.0,
        slit_opening_z_mm=20.0,
    ))
    assert all(ray.passes_slit and ray.passes_collimator for ray in wide.rays)


def test_optical_offset_is_checked_against_fixed_mechanical_aperture():
    centered = calculate_optics(MonochromatorOpticsConfig())
    offset = calculate_optics(MonochromatorOpticsConfig(crystal_offset_y_mm=10.0))
    assert centered.rays[0].passes_collimator
    assert not offset.rays[0].passes_collimator
    assert offset.rays[0].slit_y_offset_mm == pytest.approx(10.0)


def test_roll_zero_places_spectral_split_in_xz_plane():
    result = calculate_optics(MonochromatorOpticsConfig(roll_deg=0.0))
    separation = result.sample_plane_separation_mm
    assert abs(float(separation[1])) < 1e-8
    assert separation[2] < 0.0


def test_intersections_reject_parallel_or_backward_planes():
    with pytest.raises(ValueError, match="параллелен"):
        _intersect_x_plane(np.zeros(3), np.array((0.0, 1.0, 0.0)), 4.0)
    with pytest.raises(ValueError, match="позади"):
        _intersect_x_plane(np.zeros(3), np.array((1.0, 0.0, 0.0)), -4.0)
    point = _intersect_x_plane(np.zeros(3), np.array((1.0, 0.2, 0.0)), 5.0)
    assert point == pytest.approx((5.0, 1.0, 0.0))


def test_cylindrical_clearance_checks_full_bore_segment():
    config = MonochromatorOpticsConfig()
    clearance = _tube_clearance(np.zeros(3), np.array((1.0, 0.0, 0.0)), config)
    assert clearance == pytest.approx(9.0)
    tilted = _tube_clearance(np.zeros(3), np.array((1.0, 0.05, 0.0)), config)
    assert tilted < 0.0
    moved_start = MonochromatorOpticsConfig(collimator_start_x_mm=70.0, slit_position_x_mm=60.0)
    assert _tube_clearance(np.zeros(3), np.array((1.0, 0.05, 0.0)), moved_start) != pytest.approx(tilted)


def test_source_projection_is_finite_and_consistent():
    result = calculate_optics(MonochromatorOpticsConfig(takeoff_angle_deg=3.0))
    assert result.focal_spot_short_mm == pytest.approx(0.4 * math.sin(math.radians(3.0)))
    assert result.focal_spot_long_mm == pytest.approx(12.0)
    assert "OD 2275/20" in result.source_description


def test_optical_x_offset_inside_tube_uses_only_forward_bore_segment():
    result = calculate_optics(MonochromatorOpticsConfig(
        crystal_offset_x_mm=60.0,
        slit_position_x_mm=90.0,
    ))
    assert all(ray.passes_collimator for ray in result.rays)


def test_optical_x_offset_cannot_move_reflection_past_slit_or_tube_outlet():
    with pytest.raises(ValueError, match="позади"):
        calculate_optics(MonochromatorOpticsConfig(crystal_offset_x_mm=100.0))
    with pytest.raises(ValueError, match="выходным торцом"):
        _tube_clearance(
            np.array((360.0, 0.0, 0.0)), np.array((1.0, 0.0, 0.0)),
            MonochromatorOpticsConfig(),
        )


def test_detector_column_sign_must_be_integral():
    import pytest
    with pytest.raises(ValueError, match="целым значением"):
        MonochromatorOpticsConfig(detector_column_sign=1.5)
