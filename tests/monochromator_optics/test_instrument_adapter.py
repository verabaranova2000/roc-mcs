import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    incident_beam_point,
)
from roc_mcs.monochromator_optics.instrument_adapter import (
    optics_config_from_instrument,
    optics_frame_from_instrument,
)


def test_optics_adapter_uses_main_geometry_as_single_source_of_truth():
    geometry = InstrumentGeometry(monochromator_enabled=False)
    geometry.monochromator_asymmetry_deg = 20.713270835304993
    geometry.monochromator_roll_deg = 87.5
    geometry.monochromator_source_distance_mm = 82.0
    geometry.collimator_exit_to_omega_axis_mm = 218.0
    geometry.monochromator_source_long_profile_kind = "gaussian"
    geometry.monochromator_source_long_profile_fwhm_mm = 3.2
    geometry.monochromator_source_angular_law = "cosine_power"
    geometry.monochromator_source_angular_power = 1.7
    geometry.monochromator_phase_space_seed = 123456

    config = optics_config_from_instrument(geometry)

    assert config.asymmetry_deg == pytest.approx(20.713270835304993)
    assert config.roll_deg == pytest.approx(87.5)
    assert config.source_to_crystal_mm == pytest.approx(82.0)
    assert config.crystal_to_reference_mm == pytest.approx(569.0)
    assert config.collimator_start_x_mm == pytest.approx(96.0)
    assert config.collimator_length_mm == pytest.approx(255.0)
    assert config.source_long_profile_kind == "gaussian"
    assert config.source_long_profile_fwhm_mm == pytest.approx(3.2)
    assert config.source_angular_law == "cosine_power"
    assert config.source_angular_power == pytest.approx(1.7)
    assert config.phase_space_seed == 123456


def test_adapter_can_disable_qmc_sampling_without_mutating_main_config():
    geometry = InstrumentGeometry(monochromator_enabled=False)
    assert geometry.monochromator_finite_beam_enabled is True

    config = optics_config_from_instrument(geometry, finite_beam_enabled=False)

    assert config.finite_beam_enabled is False
    assert geometry.monochromator_finite_beam_enabled is True


def test_optics_local_origin_maps_to_main_instrument_optical_datum():
    geometry = InstrumentGeometry(monochromator_enabled=False)
    frame = optics_frame_from_instrument(geometry)
    expected = incident_beam_point(geometry) - np.array((561.0, 0.0, 0.0))

    np.testing.assert_allclose(frame.to_lab(np.zeros(3)), expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(frame.to_local(expected), np.zeros(3), rtol=0.0, atol=1e-12)


def test_adapter_rejects_non_instrument_geometry():
    with pytest.raises(TypeError, match="InstrumentGeometry"):
        optics_config_from_instrument(object())
