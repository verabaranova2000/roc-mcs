from types import SimpleNamespace
import sys

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.attenuation import (
    beam_attenuation_factors,
    calculate_material_attenuation,
    centered_box_half_chord_mm,
)


class _FakeXraylib:
    _weights = {9: 19.0, 14: 28.0, 20: 40.0}
    _cross_sections = {9: 2.0, 14: 1.0, 20: 4.0}

    @classmethod
    def AtomicWeight(cls, z):
        return cls._weights[int(z)]

    @classmethod
    def CS_Total(cls, z, energy_keV):
        assert energy_keV > 0.0
        return cls._cross_sections[int(z)]

    @staticmethod
    def AtomicNumberToSymbol(z):
        return {9: "F", 14: "Si", 20: "Ca"}[int(z)]


def test_half_chord_for_axis_aligned_box_and_diagonal_direction():
    assert centered_box_half_chord_mm((1, 0, 0), np.eye(3), (2, 4, 6)) == pytest.approx(1.0)
    direction = np.array((1.0, 1.0, 0.0)) / np.sqrt(2.0)
    assert centered_box_half_chord_mm(direction, np.eye(3), (2, 4, 6)) == pytest.approx(np.sqrt(2.0))


def test_half_chord_respects_rotated_basis():
    angle = np.deg2rad(37.0)
    basis = np.array(((np.cos(angle), -np.sin(angle), 0.0),
                      (np.sin(angle), np.cos(angle), 0.0),
                      (0.0, 0.0, 1.0)))
    direction = basis[:, 0]
    assert centered_box_half_chord_mm(direction, basis, (2, 4, 6)) == pytest.approx(1.0)


def test_beam_factors_follow_beer_lambert_and_use_separate_in_and_out_paths():
    result = beam_attenuation_factors(0.2, (1, 0, 0), (0, 1, 0), np.eye(3), (2, 4, 6))
    assert result["incident_path_mm"] == pytest.approx(1.0)
    assert result["exit_path_mm"] == pytest.approx(2.0)
    assert result["incident_transmission"] == pytest.approx(np.exp(-0.2))
    assert result["exit_transmission"] == pytest.approx(np.exp(-0.4))
    assert result["combined_absorption_factor"] == pytest.approx(np.exp(-0.6))


def test_caf2_density_and_attenuation_use_full_fluorite_cell(monkeypatch):
    monkeypatch.setitem(sys.modules, "xraylib", _FakeXraylib)
    model = SimpleNamespace(model_id="caf2_fluorite")
    result = calculate_material_attenuation(model, 5.0**3, 0.7093)
    assert result.available
    assert result.formula_cell == "Ca4F8"
    expected_mass = 4 * 40.0 + 8 * 19.0
    expected_density = expected_mass / (6.02214076e23 * 125.0e-24)
    expected_mu_rho = (4 * 40.0 / expected_mass) * 4.0 + (8 * 19.0 / expected_mass) * 2.0
    assert result.density_g_cm3 == pytest.approx(expected_density)
    assert result.mass_attenuation_cm2_g == pytest.approx(expected_mu_rho)
    assert result.linear_attenuation_mm_inv == pytest.approx(expected_density * expected_mu_rho / 10.0)


def test_xraylib_model_density_uses_occupancy_and_unit_cell_volume(monkeypatch):
    monkeypatch.setitem(sys.modules, "xraylib", _FakeXraylib)
    model = SimpleNamespace(
        model_id="xraylib:Si",
        crystal_data={
            "n_atom": 2,
            "atom": [
                {"Zatom": 14, "fraction": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
                {"Zatom": 14, "fraction": 0.5, "x": 0.25, "y": 0.25, "z": 0.25},
            ],
        },
    )
    result = calculate_material_attenuation(model, 100.0, 0.5)
    assert result.available
    expected_density = (1.5 * 28.0) / (6.02214076e23 * 100.0e-24)
    assert result.density_g_cm3 == pytest.approx(expected_density)
    assert result.formula_cell == "Si1.5"


def test_attenuation_is_explicitly_unavailable_without_xraylib(monkeypatch):
    monkeypatch.delitem(sys.modules, "xraylib", raising=False)
    monkeypatch.setitem(sys.modules, "xraylib", None)
    result = calculate_material_attenuation(SimpleNamespace(model_id="caf2_fluorite"), 160.0, 0.7)
    assert not result.available
    assert "XrayLib" in result.reason


def test_invalid_beam_geometry_is_rejected():
    with pytest.raises(ValueError, match="не может быть нулевым"):
        centered_box_half_chord_mm((0, 0, 0), np.eye(3), (1, 1, 1))
    with pytest.raises(ValueError, match="положительными"):
        centered_box_half_chord_mm((1, 0, 0), np.eye(3), (1, 0, 1))
