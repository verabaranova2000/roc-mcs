from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from roc_mcs.diffraction.takagi_taupin import derive_tt_geometry_from_instrument_kinematics
from roc_mcs.diffraction.takagi_taupin.diagnostics import assess_bragg_geometry
from roc_mcs.diffraction_geometry.instrument_diffraction import (
    instrument_sample_frame_from_mapping,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INSTRUMENT_CONFIG = PROJECT_ROOT / "config" / "instrument_kinematics_nominal.json"

# FEM metadata orientation documented by the previous FEM/TT integration
# analysis.  Keeping this independent fixture protects against silently
# changing the mounting convention in both the implementation and test.
FEM_BODY_TO_CRYSTAL = np.array(
    [
        [0.5, -0.2625803, 0.8252585],
        [0.8660254, 0.1516008, -0.4764632],
        [0.0, 0.9529264, 0.3032016],
    ],
    dtype=np.float64,
)


def _instrument_mapping() -> dict:
    return json.loads(INSTRUMENT_CONFIG.read_text(encoding="utf-8"))


def _full_precision_fem_orientation() -> np.ndarray:
    # The matrix saved by FEM metadata is full precision.  The rounded matrix
    # above is retained as an independent regression reference only.
    matrix = instrument_sample_frame_from_mapping(_instrument_mapping()).body_to_crystal
    np.testing.assert_allclose(matrix, FEM_BODY_TO_CRYSTAL, atol=1e-7, rtol=0.0)
    return matrix


def test_nominal_instrument_geometry_matches_fem_orientation_and_bragg_closure():
    full_precision_orientation = _full_precision_fem_orientation()
    imported = derive_tt_geometry_from_instrument_kinematics(
        _instrument_mapping(), full_precision_orientation, orientation_tolerance=2.0e-8
    )

    np.testing.assert_allclose(imported.body_to_crystal, full_precision_orientation, atol=2e-8, rtol=0.0)
    assert imported.orientation_max_abs_difference < 1e-7
    assert imported.hkl == (0, 0, -3)
    assert imported.wavelength_A == pytest.approx(0.7093187, abs=1e-10)
    assert imported.d_spacing_A == pytest.approx(1.8015666666666672, rel=1e-10)
    assert math.degrees(imported.theta_bragg_rad) == pytest.approx(11.3534953798, abs=1e-8)
    assert imported.energy_eV == pytest.approx(17479.33593647, abs=2e-6)

    # The direction vectors are unit vectors; the reciprocal vector has
    # magnitude 2*pi/d after conversion from Angstrom^-1 to m^-1.
    assert np.linalg.norm(imported.direction_s0_crystal) == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.norm(imported.direction_sh_crystal) == pytest.approx(1.0, abs=1e-12)
    expected_H = 2.0 * math.pi / (imported.d_spacing_A * 1.0e-10)
    assert np.linalg.norm(imported.H_angular_per_m_crystal) == pytest.approx(expected_H, rel=1e-10)

    U = imported.body_to_crystal
    s0_body = U.T @ imported.direction_s0_crystal
    sh_body = U.T @ imported.direction_sh_crystal
    H_body = U.T @ imported.H_angular_per_m_crystal
    assessment = assess_bragg_geometry(
        energy_eV=imported.energy_eV,
        direction_s0=s0_body,
        direction_sh=sh_body,
        H_angular_per_m=H_body,
        theta_bragg_rad=imported.theta_bragg_rad,
    )
    assert assessment.status == "PASS"
    assert assessment.theta_difference_rad < 1e-10
    assert assessment.H_norm_ratio == pytest.approx(1.0, rel=1e-8)
    assert assessment.abs_direction_cosine > 0.999999


def test_instrument_fem_orientation_mismatch_is_a_hard_error():
    wrong_orientation = np.eye(3)
    with pytest.raises(ValueError, match="orientations do not match"):
        derive_tt_geometry_from_instrument_kinematics(
            _instrument_mapping(), wrong_orientation
        )


def test_disabled_instrument_reflection_is_rejected():
    mapping = _instrument_mapping()
    mapping["diffraction_enabled"] = False
    with pytest.raises(ValueError, match="reflection is disabled"):
        derive_tt_geometry_from_instrument_kinematics(mapping, _full_precision_fem_orientation())


def test_invalid_orientation_tolerance_is_rejected():
    with pytest.raises(ValueError, match="orientation_tolerance"):
        derive_tt_geometry_from_instrument_kinematics(
            _instrument_mapping(), _full_precision_fem_orientation(), orientation_tolerance=0.0
        )
