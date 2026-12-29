from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest

from roc_mcs.diffraction_geometry import silicon_monochromator as mono_module


class _XraylibStub(types.ModuleType):
    """Deterministic test double for the documented xraylib diffraction API."""

    KEV2ANGST = 12.39841930
    KA1_LINE = 101
    KA2_LINE = 102

    def __init__(self):
        super().__init__("xraylib")
        self.calls = []

    def Crystal_GetCrystal(self, name):
        self.calls.append(("Crystal_GetCrystal", name))
        if name != "Si":
            raise ValueError(name)
        # xraylib's bundled Si record (historical 298.15 K source). The domain
        # layer defaults to the newer NIST metric by overriding this copied record.
        a = 5.43070
        return {"name": "Si", "a": a, "b": a, "c": a,
                "alpha": 90.0, "beta": 90.0, "gamma": 90.0,
                "volume": a ** 3}

    def Crystal_dSpacing(self, crystal, h, k, l):
        self.calls.append(("Crystal_dSpacing", h, k, l))
        return float(crystal["a"]) / math.sqrt(h*h + k*k + l*l)

    def Bragg_angle(self, crystal, energy_kev, h, k, l):
        self.calls.append(("Bragg_angle", float(energy_kev), h, k, l))
        d = self.Crystal_dSpacing(crystal, h, k, l)
        wavelength = self.KEV2ANGST / float(energy_kev)
        ratio = wavelength / (2.0 * d)
        if ratio >= 1.0:
            raise ValueError("reflection inaccessible")
        return math.asin(ratio)

    def LineEnergy(self, atomic_number, line):
        self.calls.append(("LineEnergy", atomic_number, line))
        if atomic_number != 42:
            raise ValueError(atomic_number)
        return {self.KA1_LINE: 17.4793, self.KA2_LINE: 17.3744}[line]


@pytest.fixture(autouse=True)
def _install_xraylib_stub(monkeypatch):
    stub = _XraylibStub()
    monkeypatch.setitem(sys.modules, "xraylib", stub)
    mono_module._load_xraylib.cache_clear()
    mono_module._silicon_record.cache_clear()
    yield stub
    mono_module._load_xraylib.cache_clear()
    mono_module._silicon_record.cache_clear()

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    incident_beam_point,
)
from roc_mcs.diffraction_geometry.silicon_monochromator import (
    MO_K_ALPHA1_ANGSTROM,
    MO_K_ALPHA2_ANGSTROM,
    SI_LATTICE_PARAMETER_ANGSTROM,
    SILICON_ALLOWED_REFLECTIONS,
    asymmetry_angle_from_factor,
    asymmetry_factor_from_angle,
    bragg_angle_rad,
    format_silicon_hkl,
    parse_silicon_hkl,
    silicon_bragg_angles_deg,
    silicon_d_spacing_angstrom,
    trace_silicon_bragg_monochromator,
)


def _trace(**kwargs):
    beam_point = kwargs.pop("beam_point", (0.0, 0.0, 0.0))
    return trace_silicon_bragg_monochromator(beam_point=beam_point, **kwargs)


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
    assert theta1 == pytest.approx(15.14187719273665, abs=1e-10)
    assert theta2 == pytest.approx(15.235676807486094, abs=1e-10)
    assert (theta2 - theta1) * 3600.0 == pytest.approx(337.67861309799514, abs=1e-7)


def test_oxford_xcalibur_manual_is_the_default_wavelength_source():
    from roc_mcs.diffraction_geometry.silicon_monochromator import (
        MO_K_ALPHA1_ANGSTROM, MO_K_ALPHA1_UNCERTAINTY_ANGSTROM,
        MO_K_ALPHA2_ANGSTROM, MO_K_ALPHA2_UNCERTAINTY_ANGSTROM,
        MO_K_BETA1_ANGSTROM, MO_K_BETA1_UNCERTAINTY_ANGSTROM,
        molybdenum_kalpha_wavelengths_angstrom,
    )

    assert molybdenum_kalpha_wavelengths_angstrom() == pytest.approx((0.7093187, 0.713609))
    assert molybdenum_kalpha_wavelengths_angstrom("project_calibrated") == pytest.approx(
        (0.7093187, 0.713609)
    )
    assert MO_K_ALPHA1_UNCERTAINTY_ANGSTROM == pytest.approx(0.0000004)
    assert MO_K_ALPHA2_UNCERTAINTY_ANGSTROM == pytest.approx(0.000006)
    assert MO_K_BETA1_ANGSTROM == pytest.approx(0.632305)
    assert MO_K_BETA1_UNCERTAINTY_ANGSTROM == pytest.approx(0.000009)
    assert MO_K_ALPHA1_ANGSTROM == pytest.approx(0.7093187)
    assert MO_K_ALPHA2_ANGSTROM == pytest.approx(0.713609)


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
    assert trace.surface_offset_kalpha2_mm == pytest.approx(-1.5574329747, abs=1e-8)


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
    assert trace.exit_separation_arcsec == pytest.approx(-337.67861310, abs=1e-6)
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
        bragg_angle_rad(MO_K_ALPHA1_ANGSTROM, 0.2)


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
    assert np.allclose(incident_beam_point(geometry), (0.0, 0.0, 145.0))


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
    data["monochromator_enabled"] = False
    from roc_mcs.diffraction_geometry.instrument_kinematics import geometry_from_mapping
    geometry, _notices = geometry_from_mapping(data)
    geometry.validate()
    assert geometry.monochromator_enabled is False
    assert geometry.monochromator_hkl == "400"


def test_monochromator_uses_xraylib_crystal_dspacing_and_bragg_angle(_install_xraylib_stub):
    trace = _trace(hkl="400")
    call_names = [call[0] for call in _install_xraylib_stub.calls]
    assert "Crystal_GetCrystal" in call_names
    assert call_names.count("Crystal_dSpacing") >= 1
    assert call_names.count("Bragg_angle") == 2
    assert trace.d_spacing_angstrom == pytest.approx(1.35775512775, abs=1e-11)




def test_nist_cell_metric_is_preserved_but_calculated_by_xraylib(_install_xraylib_stub):
    trace = _trace(hkl="400", cell_source="nist_codata_2018")
    assert trace.cell_source == "nist_codata_2018"
    assert trace.lattice_parameter_angstrom == pytest.approx(5.431020511)
    assert trace.d_spacing_angstrom == pytest.approx(1.35775512775, abs=1e-11)
    calls = [call for call in _install_xraylib_stub.calls if call[0] == "Crystal_dSpacing"]
    assert calls  # d is calculated by xraylib on the NIST-metric copy of its Si record.


def test_xraylib_database_cell_metric_is_an_explicit_alternative(_install_xraylib_stub):
    trace = _trace(hkl="400", cell_source="xraylib_database")
    assert trace.cell_source == "xraylib_database"
    assert trace.lattice_parameter_angstrom == pytest.approx(5.43070)
    assert trace.d_spacing_angstrom == pytest.approx(1.357675, abs=1e-12)
    assert trace.d_spacing_angstrom != pytest.approx(5.431020511 / 4, abs=1e-8)


def test_xraylib_spectral_source_uses_molybdenum_line_energies(_install_xraylib_stub):
    from roc_mcs.diffraction_geometry.silicon_monochromator import molybdenum_kalpha_wavelengths_angstrom

    wavelength1, wavelength2 = molybdenum_kalpha_wavelengths_angstrom("xraylib")
    assert wavelength1 == pytest.approx(12.39841930 / 17.4793)
    assert wavelength2 == pytest.approx(12.39841930 / 17.3744)
    trace = _trace(hkl="400", wavelength_source="xraylib")
    assert trace.spectral_source == "xraylib"
    assert trace.energy_kalpha1_kev == pytest.approx(17.4793)
    assert trace.energy_kalpha2_kev == pytest.approx(17.3744)


def test_positive_90_degree_roll_moves_kalpha2_dispersion_into_horizontal_y(_install_xraylib_stub):
    unrolled = _trace(hkl="400", roll_deg=0.0)
    rolled = _trace(hkl="400", roll_deg=90.0)
    assert np.allclose(rolled.exit_direction_kalpha1, (1.0, 0.0, 0.0), atol=1e-13)
    assert np.allclose(rolled.exit_endpoint_kalpha1, unrolled.exit_endpoint_kalpha1, atol=1e-12)
    assert abs(unrolled.sample_plane_separation_mm[1]) < 1e-12
    assert unrolled.sample_plane_separation_mm[2] < 0.0
    assert rolled.sample_plane_separation_mm[1] > 0.0
    assert abs(rolled.sample_plane_separation_mm[2]) < 1e-10
    assert rolled.exit_separation_arcsec == pytest.approx(unrolled.exit_separation_arcsec, abs=1e-8)


def test_roll_rotates_the_source_and_all_mono_vectors_about_the_kalpha1_axis(_install_xraylib_stub):
    base = _trace(hkl="400", beam_point=(0.0, 0.0, 12.0), roll_deg=0.0)
    rolled = _trace(hkl="400", beam_point=(0.0, 0.0, 12.0), roll_deg=37.0)
    angle = math.radians(37.0)
    rotation = np.array(((1.0, 0.0, 0.0),
                         (0.0, math.cos(angle), -math.sin(angle)),
                         (0.0, math.sin(angle), math.cos(angle))))
    pivot = base.reflection_point_kalpha1
    expected_source = pivot + rotation @ (base.source_point - pivot)
    expected_p2 = pivot + rotation @ (base.reflection_point_kalpha2 - pivot)
    assert np.allclose(rolled.source_point, expected_source, atol=1e-11)
    assert np.allclose(rolled.reflection_point_kalpha2, expected_p2, atol=1e-11)
    assert np.allclose(rolled.exit_direction_kalpha2,
                       rotation @ base.exit_direction_kalpha2, atol=1e-12)
    assert np.linalg.norm(rolled.reflection_point_kalpha1 - rolled.source_point) == pytest.approx(
        np.linalg.norm(base.reflection_point_kalpha1 - base.source_point), abs=1e-11
    )
    assert np.allclose(rolled.incident_direction_kalpha1,
                       rotation @ base.incident_direction_kalpha1, atol=1e-12)
    assert np.allclose(rolled.crystal_vertices,
                       np.asarray([pivot + rotation @ (v-pivot) for v in base.crystal_vertices]),
                       atol=1e-11)


def test_roll_preserves_vector_bragg_and_specular_reflection_conditions(_install_xraylib_stub):
    trace = _trace(hkl="400", roll_deg=68.0)
    theta = math.radians(trace.theta_kalpha1_deg)
    n_plane = -math.sin(theta) * np.array((1.0, 0.0, 0.0)) + math.cos(theta) * trace.dispersion_direction
    for wavelength, incident, outgoing in (
        (trace.wavelength_kalpha1_angstrom, trace.incident_direction_kalpha1, trace.exit_direction_kalpha1),
        (trace.wavelength_kalpha2_angstrom, trace.incident_direction_kalpha2, trace.exit_direction_kalpha2),
    ):
        assert np.linalg.norm(incident) == pytest.approx(1.0)
        assert np.linalg.norm(outgoing) == pytest.approx(1.0)
        assert abs(float(incident @ n_plane)) == pytest.approx(
            wavelength / (2.0 * trace.d_spacing_angstrom), abs=2e-11
        )
        reflected = incident - 2.0 * float(incident @ n_plane) * n_plane
        assert np.allclose(reflected, outgoing, atol=2e-11)


def test_roll_minus_90_moves_kalpha2_to_negative_y(_install_xraylib_stub):
    trace = _trace(hkl="400", roll_deg=-90.0)
    assert trace.sample_plane_separation_mm[1] < 0.0
    assert abs(trace.sample_plane_separation_mm[2]) < 1e-10


def test_old_and_new_monochromator_settings_are_validated_only_when_enabled(_install_xraylib_stub):
    old = InstrumentGeometry(monochromator_enabled=False)
    old.validate()
    assert old.monochromator_roll_deg == 0.0
    assert old.monochromator_line_source == "oxford_xcalibur"
    legacy_source = InstrumentGeometry(
        monochromator_enabled=False, monochromator_line_source="project_calibrated"
    )
    assert legacy_source.monochromator_line_source == "oxford_xcalibur"
    enabled = InstrumentGeometry(monochromator_enabled=True, monochromator_roll_deg=90.0)
    enabled.validate()
    with pytest.raises(ValueError, match="monochromator_line_source"):
        InstrumentGeometry(monochromator_enabled=False, monochromator_line_source="unknown").validate()
    with pytest.raises(ValueError, match="monochromator_cell_source"):
        InstrumentGeometry(monochromator_enabled=False, monochromator_cell_source="unknown").validate()



def test_monochromator_disabled_does_not_require_xraylib(monkeypatch):
    """Legacy OFF mode must not import or require the optional xraylib backend."""
    monkeypatch.setitem(sys.modules, "xraylib", None)
    mono_module._load_xraylib.cache_clear()
    mono_module._silicon_record.cache_clear()

    geometry = InstrumentGeometry(monochromator_enabled=False)
    geometry.validate()  # validates the instrument without touching xraylib

    with pytest.raises(RuntimeError, match="xraylib"):
        _trace(hkl="400")



def test_selecting_nist_metric_does_not_mutate_cached_xraylib_crystal_record():
    record = mono_module._silicon_record()
    database_a = float(record["a"])
    assert database_a == pytest.approx(5.43070)

    assert silicon_d_spacing_angstrom("400", cell_source="nist_codata_2018") == pytest.approx(
        5.431020511 / 4.0, abs=1e-11
    )
    assert float(record["a"]) == pytest.approx(database_a)
    assert silicon_d_spacing_angstrom("400", cell_source="xraylib_database") == pytest.approx(
        database_a / 4.0, abs=1e-11
    )


def test_rectangular_beam_envelope_preserves_finite_section_for_symmetric_cut():
    from roc_mcs.diffraction_geometry.beam_envelope import build_beam_envelope

    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_roll_deg=90.0,
        detector_enabled=True,
    )
    geometry.validate()
    trace = trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(geometry),
        hkl=geometry.monochromator_hkl,
        asymmetry_deg=geometry.monochromator_asymmetry_deg,
        roll_deg=geometry.monochromator_roll_deg,
        wavelength_source=geometry.monochromator_line_source,
        cell_source=geometry.monochromator_cell_source,
        source_to_crystal_mm=geometry.monochromator_source_distance_mm,
        crystal_to_sample_mm=geometry.monochromator_to_sample_mm,
        crystal_length_mm=geometry.monochromator_crystal_length_mm,
        crystal_thickness_mm=geometry.monochromator_crystal_thickness_mm,
        crystal_width_mm=geometry.monochromator_crystal_width_mm,
    )
    envelope = build_beam_envelope(geometry, trace)
    assert envelope.branches[0].output_width_mm == pytest.approx(geometry.beam_input_width_mm)
    assert envelope.branches[0].output_height_mm == pytest.approx(geometry.beam_input_height_mm)
    assert envelope.branches[0].sample_plane_polygon.shape[0] == 4
    assert envelope.branches[0].detector_polygon.shape[0] == 4
    # Interior phase-space samples are required to find specimen illumination
    # when the finite specimen lies inside the beam and all corner rays miss it.
    assert envelope.branches[0].specimen_entry_polygon.shape[0] >= 3
    assert envelope.detector_delta_u_px is not None
    assert envelope.vertical_edge_deviation_deg == pytest.approx(0.0, abs=1.0e-9)


def test_asymmetric_bragg_cut_expands_or_compresses_meridional_beam_width():
    from roc_mcs.diffraction_geometry.beam_envelope import build_beam_envelope

    geometry = InstrumentGeometry(monochromator_enabled=True, monochromator_asymmetry_deg=1.0)
    geometry.validate()
    trace = trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(geometry),
        asymmetry_deg=geometry.monochromator_asymmetry_deg,
    )
    envelope = build_beam_envelope(geometry, trace)
    assert envelope.branches[0].output_width_mm == pytest.approx(
        geometry.beam_input_width_mm / trace.asymmetry_factor_magnitude
    )
    assert envelope.branches[0].output_width_mm > geometry.beam_input_width_mm


def test_profile_azimuth_controls_long_edge_deviation_from_detector_vertical():
    from roc_mcs.diffraction_geometry.beam_envelope import build_beam_envelope

    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_roll_deg=90.0,
        beam_profile_azimuth_deg=12.0,
        detector_enabled=True,
    )
    geometry.validate()
    trace = trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(geometry),
        roll_deg=geometry.monochromator_roll_deg,
    )
    envelope = build_beam_envelope(geometry, trace)
    assert envelope.vertical_edge_deviation_deg == pytest.approx(12.0, abs=1.0e-8)



def test_observed_detector_offset_is_reference_only_and_does_not_steer_rays():
    from dataclasses import replace
    from roc_mcs.diffraction_geometry.beam_envelope import build_beam_envelope

    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_roll_deg=90.0,
        detector_enabled=True,
        beam_observed_detector_dx_px=17.0,
    )
    geometry.validate()
    trace = trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(geometry),
        roll_deg=geometry.monochromator_roll_deg,
    )
    reference = build_beam_envelope(geometry, trace)
    changed_reference = build_beam_envelope(
        replace(geometry, beam_observed_detector_dx_px=43.0), trace
    )
    assert changed_reference.detector_delta_u_px == pytest.approx(reference.detector_delta_u_px)
    for first, second in zip(reference.branches, changed_reference.branches):
        np.testing.assert_allclose(first.detector_polygon, second.detector_polygon)


def test_finite_beam_envelope_renders_without_artist_errors_in_all_panels():
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from roc_mcs.gui.instrument_kinematics.plotting import make_figure, make_panel_figure

    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_roll_deg=90.0,
        detector_enabled=True,
        beam_profile_azimuth_deg=7.5,
        beam_meridional_half_divergence_mrad=0.1,
        beam_sagittal_half_divergence_mrad=0.05,
    )
    for key in ("a", "b", "c", "d"):
        figure = make_panel_figure(geometry, key)
        figure.canvas.draw()
        plt.close(figure)
    overview = make_figure(geometry)
    overview.canvas.draw()
    plt.close(overview)


def test_si440_asymmetry_angle_is_evaluated_against_oxford_xcalibur_kalpha1():
    trace = _trace(
        hkl="440",
        asymmetry_deg=20.7132,
        source_to_crystal_mm=80.0,
        crystal_to_sample_mm=250.0,
    )
    assert trace.d_spacing_angstrom == pytest.approx(0.9600778580228, abs=1e-10)
    assert trace.theta_kalpha1_deg == pytest.approx(21.6790416597, abs=1e-8)
    assert trace.asymmetry_factor_magnitude == pytest.approx(0.0250018673, abs=2e-10)
    assert 1.0 / trace.asymmetry_factor_magnitude == pytest.approx(40.0, abs=0.01)
    # Kα2 is at a different Bragg angle, so its b and magnification are not
    # identical to Kα1 even though both lines share the same crystal cut.
    assert trace.asymmetry_factor_kalpha2_magnitude != pytest.approx(
        trace.asymmetry_factor_magnitude, rel=1e-3
    )


def test_sample_plane_reference_back_solves_the_pre_si_section_for_si440():
    from roc_mcs.diffraction_geometry.beam_envelope import build_beam_envelope

    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_hkl="440",
        monochromator_asymmetry_deg=20.7132,
        monochromator_source_distance_mm=80.0,
        monochromator_to_sample_mm=250.0,
        beam_profile_reference="sample_plane",
        beam_input_width_mm=8.25,
        beam_input_height_mm=14.08,
        beam_profile_azimuth_deg=0.0,
        beam_meridional_half_divergence_mrad=0.0,
        beam_sagittal_half_divergence_mrad=0.0,
    )
    geometry.validate()
    trace = trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(geometry),
        hkl=geometry.monochromator_hkl,
        asymmetry_deg=geometry.monochromator_asymmetry_deg,
        roll_deg=geometry.monochromator_roll_deg,
        source_to_crystal_mm=geometry.monochromator_source_distance_mm,
        crystal_to_sample_mm=geometry.monochromator_to_sample_mm,
        crystal_length_mm=geometry.monochromator_crystal_length_mm,
        crystal_thickness_mm=geometry.monochromator_crystal_thickness_mm,
        crystal_width_mm=geometry.monochromator_crystal_width_mm,
    )
    envelope = build_beam_envelope(geometry, trace)
    first = envelope.branches[0]
    assert first.output_width_mm == pytest.approx(8.25, abs=1e-10)
    assert first.output_height_mm == pytest.approx(14.08, abs=1e-10)
    assert first.equivalent_input_width_mm == pytest.approx(
        8.25 * trace.asymmetry_factor_magnitude, abs=1e-8
    )
    assert first.equivalent_input_height_mm == pytest.approx(14.08, abs=1e-10)
    assert first.equivalent_input_width_mm < 0.21
    second = envelope.branches[1]
    # Kα1 defines the measured sample-plane width. Both spectral branches share
    # the same incoming profile; Kα2 must keep its own wavelength-dependent b₂
    # rather than being artificially forced to the Kα1 width.
    assert second.equivalent_input_width_mm == pytest.approx(first.equivalent_input_width_mm)
    assert second.output_width_mm == pytest.approx(
        8.25 * trace.asymmetry_factor_magnitude / trace.asymmetry_factor_kalpha2_magnitude,
        abs=1e-7,
    )


def test_sample_plane_reference_accounts_for_output_divergence_over_si_sample_distance():
    from roc_mcs.diffraction_geometry.beam_envelope import build_beam_envelope

    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_hkl="440",
        monochromator_asymmetry_deg=20.7132,
        monochromator_source_distance_mm=80.0,
        monochromator_to_sample_mm=250.0,
        beam_profile_reference="sample_plane",
        beam_divergence_reference="after_si",
        beam_input_width_mm=8.25,
        beam_input_height_mm=14.08,
        beam_meridional_half_divergence_mrad=0.10,
        beam_sagittal_half_divergence_mrad=0.05,
    )
    geometry.validate()
    trace = trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(geometry),
        hkl=geometry.monochromator_hkl,
        asymmetry_deg=geometry.monochromator_asymmetry_deg,
        source_to_crystal_mm=geometry.monochromator_source_distance_mm,
        crystal_to_sample_mm=geometry.monochromator_to_sample_mm,
        crystal_length_mm=geometry.monochromator_crystal_length_mm,
        crystal_thickness_mm=geometry.monochromator_crystal_thickness_mm,
        crystal_width_mm=geometry.monochromator_crystal_width_mm,
    )
    first = build_beam_envelope(geometry, trace).branches[0]
    m = first.meridional_axis
    s = first.sagittal_axis
    projected_u = first.sample_plane_points @ m
    projected_v = first.sample_plane_points @ s
    assert float(projected_u.max() - projected_u.min()) == pytest.approx(8.25, abs=1e-7)
    assert float(projected_v.max() - projected_v.min()) == pytest.approx(14.08, abs=1e-7)
    assert first.half_divergence_meridional_mrad == pytest.approx(0.10)
    assert first.half_divergence_sagittal_mrad == pytest.approx(0.05)


def test_after_si_divergence_reference_does_not_apply_the_asymmetry_factor_again():
    from roc_mcs.diffraction_geometry.beam_envelope import build_beam_envelope

    base = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_hkl="440",
        monochromator_asymmetry_deg=20.7132,
        beam_divergence_reference="after_si",
        beam_meridional_half_divergence_mrad=0.25,
        beam_sagittal_half_divergence_mrad=0.10,
    )
    trace = trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(base), hkl="440", asymmetry_deg=20.7132
    )
    branch = build_beam_envelope(base, trace).branches[0]
    assert branch.half_divergence_meridional_mrad == pytest.approx(0.25)
    assert branch.half_divergence_sagittal_mrad == pytest.approx(0.10)


def test_tube_focus_geometric_cone_uses_takeoff_projection_and_orientation_swaps_axes():
    from dataclasses import replace
    from roc_mcs.diffraction_geometry.beam_envelope import (
        tube_focus_geometric_half_divergences_mrad,
    )

    geometry = InstrumentGeometry(
        monochromator_source_distance_mm=80.0,
        tube_takeoff_angle_deg=3.0,  # legacy project pitch, deliberately ignored
        source_anode_takeoff_angle_deg=6.0,
        source_focus_beta_deg=90.0,
        monochromator_focus_azimuth_deg=0.0,
    )
    meridional, sagittal = tube_focus_geometric_half_divergences_mrad(geometry)
    expected_short = 0.4 * math.sin(math.radians(6.0))
    assert meridional == pytest.approx(math.atan2(expected_short / 2.0, 80.0) * 1000.0)
    assert sagittal == pytest.approx(math.atan2(6.0, 80.0) * 1000.0)

    # Changing the physical alpha changes the short projected edge, while the
    # old 3-degree project-pitch field is not read by this source model.
    eight_degree = tube_focus_geometric_half_divergences_mrad(
        replace(geometry, source_anode_takeoff_angle_deg=8.0)
    )
    assert eight_degree[0] > meridional
    assert eight_degree[1] == pytest.approx(sagittal, abs=1e-12)
    legacy_changed = tube_focus_geometric_half_divergences_mrad(
        replace(geometry, tube_takeoff_angle_deg=4.0)
    )
    assert legacy_changed == pytest.approx((meridional, sagittal))

    # Point-focus β=0 moves the short physical edge to the sagittal axis and
    # projects the long edge by sin(alpha) onto the meridional axis.
    point = tube_focus_geometric_half_divergences_mrad(
        replace(geometry, source_focus_beta_deg=0.0)
    )
    expected_point_m = 12.0 * math.sin(math.radians(6.0))
    assert point[0] == pytest.approx(math.atan2(expected_point_m / 2.0, 80.0) * 1000.0)
    assert point[1] == pytest.approx(math.atan2(0.2, 80.0) * 1000.0)

    # The mounting azimuth rotates the projected parallelogram by 90 degrees.
    swapped = tube_focus_geometric_half_divergences_mrad(
        replace(geometry, monochromator_focus_azimuth_deg=90.0)
    )
    assert swapped[0] == pytest.approx(sagittal, abs=1e-8)
    assert swapped[1] == pytest.approx(meridional, abs=1e-8)


def test_sample_plane_reference_preserves_requested_support_after_profile_azimuth_rotation():
    from roc_mcs.diffraction_geometry.beam_envelope import build_beam_envelope

    angle_deg = 17.0
    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_hkl="440",
        monochromator_asymmetry_deg=20.7132,
        monochromator_source_distance_mm=80.0,
        monochromator_to_sample_mm=250.0,
        beam_profile_reference="sample_plane",
        beam_divergence_reference="after_si",
        beam_input_width_mm=15.0,
        beam_input_height_mm=5.0,
        beam_profile_azimuth_deg=angle_deg,
        beam_meridional_half_divergence_mrad=0.08,
        beam_sagittal_half_divergence_mrad=0.04,
    )
    trace = trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(geometry), hkl="440", asymmetry_deg=20.7132,
        source_to_crystal_mm=80.0, crystal_to_sample_mm=250.0,
    )
    first = build_beam_envelope(geometry, trace).branches[0]
    angle = math.radians(angle_deg)
    eu = math.cos(angle) * first.meridional_axis + math.sin(angle) * first.sagittal_axis
    ev = -math.sin(angle) * first.meridional_axis + math.cos(angle) * first.sagittal_axis
    u = first.sample_plane_points @ eu
    v = first.sample_plane_points @ ev
    assert float(u.max() - u.min()) == pytest.approx(15.0, abs=1e-7)
    assert float(v.max() - v.min()) == pytest.approx(5.0, abs=1e-7)


def test_sample_plane_phase_space_sampler_uses_the_same_common_incident_profile_for_both_lines():
    from roc_mcs.diffraction_geometry.beam_envelope import sample_beam_phase_space_rays

    geometry = InstrumentGeometry(
        monochromator_enabled=True,
        monochromator_hkl="440",
        monochromator_asymmetry_deg=20.7132,
        monochromator_source_distance_mm=80.0,
        monochromator_to_sample_mm=250.0,
        beam_profile_reference="sample_plane",
        beam_input_width_mm=8.25,
        beam_input_height_mm=6.0,
    )
    trace = trace_silicon_bragg_monochromator(
        beam_point=incident_beam_point(geometry), hkl="440", asymmetry_deg=20.7132,
        source_to_crystal_mm=80.0, crystal_to_sample_mm=250.0,
    )
    first, second = sample_beam_phase_space_rays(geometry, trace, spatial_order=3, angular_order=2)
    assert first.half_width_mm == pytest.approx(second.half_width_mm)
    assert first.half_height_mm == pytest.approx(second.half_height_mm)
    assert first.origins.shape == second.origins.shape


def test_configured_si440_geometry_predicts_full_kalpha_split_including_reflection_origin_shift():
    # These are the nominal values from instrument_kinematics_nominal_11_30.json.
    # The source-to-crystal distance and asymmetric cut cause the two lines to
    # reflect at different points; a common-origin angle-only projection is
    # not the configured instrument geometry.
    trace = _trace(
        beam_point=(0.0, 0.0, 5.0),
        hkl="440",
        asymmetry_deg=20.713270835304993,
        roll_deg=90.0,
        source_to_crystal_mm=80.0,
        crystal_to_sample_mm=250.0,
        crystal_length_mm=36.0,
        crystal_thickness_mm=3.0,
        crystal_width_mm=21.0,
    )
    assert trace.theta_kalpha1_deg == pytest.approx(21.6790416597, abs=1e-8)
    assert trace.theta_kalpha2_deg == pytest.approx(21.8168708152, abs=1e-8)
    assert trace.exit_separation_arcsec == pytest.approx(-496.1849600, abs=1e-6)
    assert trace.asymmetry_factor_magnitude == pytest.approx(0.0250000000, abs=1e-10)
    assert trace.asymmetry_factor_kalpha2_magnitude == pytest.approx(0.0284924406, abs=1e-10)
    assert trace.surface_offset_kalpha2_mm == pytest.approx(-9.9918483522, abs=1e-8)
    assert trace.sample_plane_separation_mm == pytest.approx((0.0, 7.35568325, 0.0), abs=1e-7)


def test_asymmetry_alpha_and_b1_conversion_is_exactly_reversible_for_si440():
    theta1, theta2 = silicon_bragg_angles_deg("440")
    assert theta1 == pytest.approx(21.6790416597, abs=1e-8)
    assert theta2 == pytest.approx(21.8168708152, abs=1e-8)
    b1 = asymmetry_factor_from_angle(theta1, 20.7130)
    assert b1 == pytest.approx(0.0250071397, abs=2e-10)
    recovered = asymmetry_angle_from_factor(theta1, b1)
    assert recovered == pytest.approx(20.7130, abs=1e-11)
    assert asymmetry_angle_from_factor(theta1, 1.0) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("theta,alpha", [(15.14, 0.0), (21.68, 20.71), (37.5, -12.4), (63.0, 40.0)])
def test_asymmetry_conversion_round_trip_for_positive_and_negative_alpha(theta, alpha):
    b = asymmetry_factor_from_angle(theta, alpha)
    assert asymmetry_angle_from_factor(theta, b) == pytest.approx(alpha, abs=1e-11)


def test_asymmetry_conversion_rejects_nonphysical_inputs():
    with pytest.raises(ValueError):
        asymmetry_factor_from_angle(20.0, 20.0)
    with pytest.raises(ValueError):
        asymmetry_angle_from_factor(20.0, 0.0)
