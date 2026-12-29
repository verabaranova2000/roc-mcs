from dataclasses import asdict

import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    geometry_from_mapping,
)


def test_nominal_collimator_chain_matches_measured_clearance_and_axis_distance():
    geometry = InstrumentGeometry(monochromator_enabled=False)
    geometry.validate()

    assert geometry.collimator_start_x_mm == pytest.approx(96.0)
    assert geometry.collimator_length_mm == pytest.approx(255.0)
    assert geometry.omega_stage_radius_mm == pytest.approx(130.0)
    assert geometry.collimator_exit_to_omega_clearance_mm == pytest.approx(80.0)
    assert geometry.collimator_exit_to_omega_axis_mm == pytest.approx(210.0)
    assert geometry.monochromator_to_sample_mm == pytest.approx(561.0)


def test_editing_outlet_to_omega_axis_rebuilds_clearance_and_sample_distance():
    geometry = InstrumentGeometry(monochromator_enabled=False)
    geometry.collimator_exit_to_omega_axis_mm = 225.0
    geometry.sync_mechanical_datums()
    geometry.validate()

    assert geometry.collimator_exit_to_omega_clearance_mm == pytest.approx(95.0)
    assert geometry.monochromator_to_sample_mm == pytest.approx(576.0)


def test_legacy_config_migrates_to_the_new_mechanical_chain():
    legacy = asdict(InstrumentGeometry(monochromator_enabled=False))
    for key in (
        "collimator_start_x_mm",
        "collimator_length_mm",
        "collimator_bore_diameter_mm",
        "collimator_outer_diameter_mm",
        "collimator_slit_position_x_mm",
        "collimator_slit_opening_y_mm",
        "collimator_slit_opening_z_mm",
        "collimator_slit_center_y_mm",
        "collimator_slit_center_z_mm",
        "collimator_exit_to_omega_axis_mm",
        "collimator_exit_to_omega_clearance_mm",
    ):
        legacy.pop(key, None)
    legacy["monochromator_to_sample_mm"] = 250.0

    migrated, notices = geometry_from_mapping(legacy)
    migrated.validate()

    assert migrated.collimator_exit_to_omega_axis_mm == pytest.approx(210.0)
    assert migrated.collimator_exit_to_omega_clearance_mm == pytest.approx(80.0)
    assert migrated.monochromator_to_sample_mm == pytest.approx(561.0)
    assert any("80 мм" in notice for notice in notices)


def test_derived_clearance_is_recomputed_from_canonical_axis_and_radius():
    geometry = InstrumentGeometry(monochromator_enabled=False)
    geometry.collimator_exit_to_omega_clearance_mm = 79.0
    geometry.validate()
    assert geometry.collimator_exit_to_omega_clearance_mm == pytest.approx(80.0)
