from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from roc_mcs.gui.instrument_kinematics.scan_session import (
    ScanSession, capture_modelled_detector_snapshot,
)


def _result():
    k1 = np.zeros((256, 256), dtype=np.float64)
    k2 = np.zeros_like(k1)
    k1[100:102, 120:123] = 0.5
    k2[102:104, 120:123] = 0.25
    return SimpleNamespace(
        total=k1 + 0.5*k2,
        kalpha1=k1,
        kalpha2=k2,
        standard_error=np.full_like(k1, 1e-4),
        kalpha2_relative_weight=0.5,
        phase_space_power=10,
        replicate_count=2,
        phase_space_seed=20261229,
        compute_backend="numba",
        quality="preview",
        ray_count_kalpha1=2048,
        ray_count_kalpha2=2048,
        deposited_weight_kalpha1=0.5,
        deposited_weight_kalpha2=0.4,
        relative_transmission_kalpha1=0.5,
        relative_transmission_kalpha2=0.4,
        relative_sensor_capture_kalpha1=0.2,
        relative_sensor_capture_kalpha2=0.1,
        notes=("relative fluence only",),
    )


def test_modelled_scan_snapshot_keeps_float64_signals_and_series_metadata(tmp_path):
    geometry = InstrumentGeometry(detector_enabled=True, detector_kalpha2_relative_weight=0.5)
    geometry.validate()
    snapshot = capture_modelled_detector_snapshot(
        geometry, _result(), sequence=1, label="roll -1°",
        scan_series={
            "series_id": "test-series", "parameter": "monochromator_roll_deg",
            "value": -1.0, "unit": "°", "point_index": 0, "point_count": 3,
        },
    )
    assert snapshot.signal_total.dtype == np.float64
    assert snapshot.metadata["signal_kind"] == "modelled_primary_beam_fluence_relative"
    assert snapshot.metadata["scan_series"]["value"] == -1.0
    assert snapshot.configuration["detector_kalpha2_relative_weight"] == 0.5
    assert snapshot.metadata["relative_sensor_capture_kalpha1"] == 0.2
    session = ScanSession((snapshot,))
    target = tmp_path / "modelled_scans.zip"
    session.export_bundle(target)
    restored_session = ScanSession()
    restored = restored_session.import_bundle(target)
    assert len(restored) == 1
    np.testing.assert_array_equal(restored[0].signal_total, snapshot.signal_total)
    np.testing.assert_array_equal(restored[0].signal_standard_error, snapshot.signal_standard_error)
    assert restored[0].metadata["signal_kind"] == "modelled_primary_beam_fluence_relative"


def test_legacy_geometric_snapshot_remains_without_signal_arrays():
    geometry = InstrumentGeometry(detector_enabled=True)
    geometry.validate()
    # Constructing through the existing capture path would require the VTK scene;
    # this direct snapshot checks the backwards-compatible categorical contract.
    from roc_mcs.gui.instrument_kinematics.scan_session import (
        DetectorScanSnapshot, as_geometry_dict, LAB_COORDINATE_SYSTEM_ID,
    )
    from roc_mcs.diffraction_geometry.detector_assembly import detector_assembly_geometry
    from roc_mcs.diffraction_geometry.instrument_kinematics import state
    detector = detector_assembly_geometry(geometry)
    centre = detector.active_center
    tangent = detector.tangent
    matrix = geometry.detector_matrix_size_mm
    metadata = {
        "coordinate_system_id": LAB_COORDINATE_SYSTEM_ID,
        "detector_center_lab_mm": centre.tolist(),
        "detector_tangent_lab": tangent.tolist(),
        "detector_normal_lab": detector.radial.tolist(),
        "detector_vertical_lab": [0, 0, 1],
        "matrix_size_mm": matrix,
        "pixel_count": 256,
        "pixel_pitch_mm": matrix/256,
        "sample_center_lab_mm": np.asarray(state(geometry).sample_center).tolist(),
        "signal_kind": "geometrical_footprint_not_measured_intensity",
    }
    snapshot = DetectorScanSnapshot(
        scan_id="legacy-test", sequence=1, label="legacy", captured_at="2026-01-01T00:00:00+00:00",
        image=np.zeros((256, 256), dtype=np.uint8), configuration=as_geometry_dict(geometry), metadata=metadata,
    )
    assert snapshot.signal_total is None


def test_detector_spectral_line_weight_is_backward_compatible_and_validated():
    legacy = InstrumentGeometry()
    assert legacy.detector_kalpha2_relative_weight == 1.0
    explicit = InstrumentGeometry(detector_kalpha2_relative_weight=0.35)
    explicit.validate()
    assert explicit.detector_kalpha2_relative_weight == 0.35
    invalid = InstrumentGeometry(detector_kalpha2_relative_weight=-0.1)
    import pytest
    with pytest.raises(ValueError, match="detector_kalpha2_relative_weight"):
        invalid.validate()


def test_modelled_scan_rejects_spectrum_weight_mismatched_to_geometry():
    import pytest
    from roc_mcs.gui.instrument_kinematics.scan_session import ScanCaptureError

    geometry = InstrumentGeometry(detector_enabled=True, detector_kalpha2_relative_weight=1.0)
    with pytest.raises(ScanCaptureError, match="не совпадает"):
        capture_modelled_detector_snapshot(geometry, _result(), sequence=1)
