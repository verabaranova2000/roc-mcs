from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    incident_beam_point,
)
from roc_mcs.diffraction_geometry.silicon_monochromator import (
    MO_K_ALPHA1_ANGSTROM,
    MO_K_ALPHA2_ANGSTROM,
    SI_LATTICE_PARAMETER_ANGSTROM,
    SILICON_ALLOWED_REFLECTIONS,
    bragg_angle_rad,
    format_silicon_hkl,
    parse_silicon_hkl,
    silicon_d_spacing_angstrom,
    trace_silicon_bragg_monochromator,
)


def _trace(**kwargs):
    return trace_silicon_bragg_monochromator(beam_point=(0.0, 0.0, 0.0), **kwargs)


def test_every_reflection_exposed_in_the_gui_is_accessible_for_both_project_wavelengths():
    for hkl in SILICON_ALLOWED_REFLECTIONS:
        trace = _trace(hkl=hkl)
        assert 0.0 < trace.theta_kalpha1_deg < 90.0
        assert 0.0 < trace.theta_kalpha2_deg < 90.0
        assert trace.exit_separation_arcsec < 0.0
        assert abs(trace.surface_offset_kalpha2_mm) < 0.90 * 36.0


def test_si400_spacing_and_mo_kalpha_bragg_angles_match_reference_values():
    d400 = silicon_d_spacing_angstrom("400")
    assert SI_LATTICE_PARAMETER_ANGSTROM == pytest.approx(5.431020511)
    assert d400 == pytest.approx(1.35775512775, abs=1e-11)
    theta1 = math.degrees(bragg_angle_rad(MO_K_ALPHA1_ANGSTROM, d400))
    theta2 = math.degrees(bragg_angle_rad(MO_K_ALPHA2_ANGSTROM, d400))
    assert theta1 == pytest.approx(15.1418301318, abs=1e-9)
    assert theta2 == pytest.approx(15.2353814360, abs=1e-9)
    assert (theta2 - theta1) * 3600.0 == pytest.approx(336.784695, abs=1e-5)


def test_both_incident_and_exit_rays_obey_the_vector_bragg_condition():
    trace = _trace(hkl="400")
    h, k, l = trace.hkl
    plane_d = np.array((-math.sin(math.radians(trace.plane_angle_deg)), 0.0,
                        math.cos(math.radians(trace.plane_angle_deg))))
    for wavelength, incident, outgoing in (
        (MO_K_ALPHA1_ANGSTROM, trace.incident_direction_kalpha1, trace.exit_direction_kalpha1),
        (MO_K_ALPHA2_ANGSTROM, trace.incident_direction_kalpha2, trace.exit_direction_kalpha2),
    ):
        assert np.linalg.norm(incident) == pytest.approx(1.0)
        assert np.linalg.norm(outgoing) == pytest.approx(1.0)
        expected = wavelength / (2.0 * trace.d_spacing_angstrom)
        assert abs(float(incident @ plane_d)) == pytest.approx(expected, abs=1e-12)
        assert abs(float(outgoing @ plane_d)) == pytest.approx(expected, abs=1e-12)


def test_kalpha1_exit_is_exactly_the_existing_fixed_lab_plus_x_beam():
    beam = np.array((0.0, 0.0, 17.25))
    trace = trace_silicon_bragg_monochromator(beam_point=beam, hkl="400")
    assert np.allclose(trace.exit_direction_kalpha1, (1.0, 0.0, 0.0), atol=1e-14)
    assert np.allclose(trace.exit_endpoint_kalpha1, beam, atol=1e-12)
    assert np.allclose(trace.reflection_point_kalpha1,
                       ( -250.0, 0.0, 17.25), atol=1e-12)


def test_two_spectral_rays_share_a_focal_point_and_hit_the_same_cut_surface():
    trace = _trace(hkl="400", asymmetry_deg=0.0)
    ray1 = trace.reflection_point_kalpha1 - trace.source_point
    ray2 = trace.reflection_point_kalpha2 - trace.source_point
    assert np.allclose(ray1 / np.linalg.norm(ray1), trace.incident_direction_kalpha1, atol=1e-12)
    assert np.allclose(ray2 / np.linalg.norm(ray2), trace.incident_direction_kalpha2, atol=1e-12)
    assert np.allclose(np.cross(trace.reflection_point_kalpha2-trace.reflection_point_kalpha1,
                                trace.surface_tangent), 0.0, atol=2e-8)
    assert np.linalg.norm(trace.reflection_point_kalpha2-trace.reflection_point_kalpha1) > 0.0
    assert trace.surface_offset_kalpha2_mm == pytest.approx(-1.5533394734, abs=1e-8)


def test_asymmetry_rotates_the_cut_surface_not_the_reflecting_planes_or_bragg_rays():
    symmetric = _trace(hkl="400", asymmetry_deg=0.0)
    asymmetric = _trace(hkl="400", asymmetry_deg=1.0)
    assert symmetric.surface_angle_deg == pytest.approx(symmetric.plane_angle_deg)
    assert asymmetric.surface_angle_deg == pytest.approx(asymmetric.plane_angle_deg + 1.0)
    assert np.allclose(asymmetric.plane_tangent, symmetric.plane_tangent, atol=1e-14)
    assert np.allclose(asymmetric.exit_direction_kalpha1, symmetric.exit_direction_kalpha1, atol=1e-14)
    assert np.allclose(asymmetric.exit_direction_kalpha2, symmetric.exit_direction_kalpha2, atol=1e-14)
    assert asymmetric.surface_offset_kalpha2_mm != pytest.approx(symmetric.surface_offset_kalpha2_mm)
    assert symmetric.asymmetry_factor_magnitude == pytest.approx(1.0)
    assert symmetric.asymmetry_factor_kalpha2_magnitude == pytest.approx(1.0)
    assert asymmetric.asymmetry_factor_magnitude == pytest.approx(
        math.sin(math.radians(symmetric.theta_kalpha1_deg - 1.0)) /
        math.sin(math.radians(symmetric.theta_kalpha1_deg + 1.0))
    )
    assert asymmetric.asymmetry_factor_kalpha2_magnitude == pytest.approx(
        math.sin(math.radians(symmetric.theta_kalpha2_deg - 1.0)) /
        math.sin(math.radians(symmetric.theta_kalpha2_deg + 1.0))
    )


def test_crystal_vertices_follow_surface_length_lab_width_and_surface_normal_thickness():
    trace = _trace(hkl="400", crystal_length_mm=42.0, crystal_width_mm=23.0,
                   crystal_thickness_mm=4.0)
    vertices = trace.crystal_vertices
    assert np.linalg.norm(vertices[1] - vertices[0]) == pytest.approx(42.0)
    assert np.linalg.norm(vertices[3] - vertices[0]) == pytest.approx(23.0)
    assert np.linalg.norm(vertices[4] - vertices[0]) == pytest.approx(4.0)
    assert np.allclose((vertices[1] - vertices[0]) / 42.0, trace.surface_tangent)
    assert np.allclose((vertices[3] - vertices[0]) / 23.0, (0.0, 1.0, 0.0))


def test_kalpha2_exit_is_dispersion_shifted_and_direction_sign_is_explicit():
    trace = _trace(hkl="400")
    assert trace.exit_separation_arcsec == pytest.approx(-336.78469518, abs=1e-6)
    assert trace.exit_endpoint_kalpha2[2] < trace.exit_endpoint_kalpha1[2]
    assert trace.exit_endpoint_kalpha2[0] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("bad_hkl", ["420", "550", "321", "000", "abc", "4000", "4 0"])
def test_invalid_or_forbidden_silicon_reflections_are_rejected(bad_hkl):
    with pytest.raises(ValueError):
        parse_silicon_hkl(bad_hkl)




def test_parser_accepts_allowed_diamond_cubic_reflections_beyond_the_quick_ui_list():
    assert parse_silicon_hkl("555") == (5, 5, 5)
    assert parse_silicon_hkl("12 0 0") == (12, 0, 0)
    assert parse_silicon_hkl((4, 4, 4)) == (4, 4, 4)
    assert format_silicon_hkl((4, 0, 0)) == "400"
    assert format_silicon_hkl((12, 0, 0)) == "12 0 0"
    # These are structure-factor allowed; the full trace separately checks
    # whether a given wavelength can reach the selected Bragg reflection.


def test_noninteger_reflection_indices_are_not_silently_truncated():
    with pytest.raises(ValueError, match="целыми индексами"):
        silicon_d_spacing_angstrom((4.8, 0, 0))


def test_reflection_inaccessible_at_project_wavelengths_is_rejected():
    with pytest.raises(ValueError, match="Отражение недоступно"):
        bragg_angle_rad(0.709316547, 0.2)


def test_invalid_asymmetry_and_crystal_dimensions_are_rejected():
    with pytest.raises(ValueError, match="Для выбранного Si"):
        _trace(hkl="400", asymmetry_deg=16.0)
    with pytest.raises(ValueError, match="положительными"):
        _trace(hkl="400", crystal_length_mm=0.0)
    with pytest.raises(ValueError, match="длину пластины"):
        _trace(hkl="400", crystal_length_mm=1.0)


def test_disabled_monochromator_keeps_legacy_beam_and_does_not_require_valid_bragg_pose():
    geometry = InstrumentGeometry(
        monochromator_enabled=False,
        monochromator_asymmetry_deg=40.0,
    )
    geometry.validate()
    assert np.allclose(incident_beam_point(geometry), (0.0, 0.0, 0.0))


def test_enabling_monochromator_validates_full_ray_geometry():
    geometry = InstrumentGeometry(monochromator_enabled=True)
    geometry.validate()
    invalid = InstrumentGeometry(monochromator_enabled=True, monochromator_asymmetry_deg=20.0)
    with pytest.raises(ValueError, match="Для выбранного Si"):
        invalid.validate()


def test_legacy_nonzero_pose_json_loads_with_monochromator_disabled_by_default():
    import json
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    legacy_config = project_root / "config" / "instrument_kinematics_nonzero_pose.json"
    data = json.loads(legacy_config.read_text(encoding="utf-8"))
    data.pop("monochromator_enabled", None)
    geometry = InstrumentGeometry(**data)
    geometry.validate()
    assert geometry.monochromator_enabled is False
    assert geometry.monochromator_hkl == "400"
