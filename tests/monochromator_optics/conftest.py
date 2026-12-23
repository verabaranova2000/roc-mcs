from __future__ import annotations

import math

import pytest

from roc_mcs.diffraction_geometry import silicon_monochromator
from roc_mcs.monochromator_optics import finite_beam


def _fake_xraylib_bragg_data(hkl, wavelengths, lattice_parameter, cell_source):
    del lattice_parameter, cell_source
    lattice_a = 5.431020511
    d_spacing = lattice_a / math.sqrt(sum(index * index for index in hkl))
    theta1, theta2 = (math.asin(float(wavelength) / (2.0 * d_spacing)) for wavelength in wavelengths)
    hc = 12.398419843320026
    return d_spacing, theta1, theta2, hc / float(wavelengths[0]), hc / float(wavelengths[1]), lattice_a


@pytest.fixture(autouse=True)
def stub_optional_xraylib(monkeypatch):
    # Exercise project vector geometry without requiring the optional native
    # XrayLib extension in the unit-test sandbox. The Darwin module receives a
    # silicon-like, nonzero Friedel pair; dedicated tests verify its equations.
    monkeypatch.setattr(silicon_monochromator, "_xraylib_bragg_data", _fake_xraylib_bragg_data)
    monkeypatch.setattr(
        finite_beam,
        "_structure_factor_pair",
        lambda hkl, energy, lattice: (complex(78.0, 0.25), complex(78.0, -0.25), lattice ** 3),
    )
