from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from roc_mcs.monochromator_optics.detector import (
    DetectorGeometry,
    analyze_detector_image,
    decompose_direct_beam,
    line_separation_on_detector,
    load_pixet_ascii,
    project_finite_beam_to_detector,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVENT_PATH = PROJECT_ROOT / "data" / "monochromator_optics" / "direct_beam_440" / "пучок1_Event.txt"
ITOT_PATH = PROJECT_ROOT / "data" / "monochromator_optics" / "direct_beam_440" / "пучок1_iToT.txt"


def _reference_trace():
    # Central outgoing directions from the Si(440), roll=90° ROC-MCS trace.
    return SimpleNamespace(
        reflection_point_kalpha1=np.array((0.0, 0.0, 0.0)),
        reflection_point_kalpha2=np.array((0.0, 0.0, 0.0)),
        exit_direction_kalpha1=np.array((1.0, 0.0, 0.0)),
        exit_direction_kalpha2=np.array((0.999997107, 0.00240557025, 0.0)),
    )


def test_pixet_event_and_itot_load_with_metadata():
    event = load_pixet_ascii(EVENT_PATH)
    itot = load_pixet_ascii(ITOT_PATH)
    assert event.counts.shape == (256, 256)
    assert itot.counts.shape == (256, 256)
    assert event.frame_name == "Event"
    assert itot.frame_name == "iToT"
    assert event.mpx_type == 4
    assert event.acquisition_time_s == pytest.approx(80.455760)
    assert event.threshold_kev == pytest.approx(9.120538)
    assert event.counts.sum() == pytest.approx(1_917_317.0)


def test_geometry_separation_matches_450mm_reference():
    geometry = DetectorGeometry(distance_from_crystal_mm=450.0, detector_roll_deg=2.897327)
    dcol, drow, distance = line_separation_on_detector(_reference_trace(), geometry)
    assert dcol == pytest.approx(19.68, abs=0.1)
    assert drow == pytest.approx(0.995, abs=0.02)
    assert distance == pytest.approx(1.0825, abs=0.005)



def test_detector_separation_includes_distinct_bragg_reflection_points():
    trace = _reference_trace()
    trace = SimpleNamespace(
        reflection_point_kalpha1=np.array((0.0, 0.0, 0.0)),
        reflection_point_kalpha2=np.array((0.0, 0.20, 0.0)),
        exit_direction_kalpha1=trace.exit_direction_kalpha1,
        exit_direction_kalpha2=trace.exit_direction_kalpha2,
    )
    geometry = DetectorGeometry(distance_from_crystal_mm=450.0, detector_roll_deg=0.0)
    dcol, _, distance = line_separation_on_detector(trace, geometry)
    expected_mm = 0.20 + 450.0 * (0.00240557025 / 0.999997107)
    assert dcol == pytest.approx(expected_mm / 0.055)
    assert distance == pytest.approx(expected_mm)

def test_23px_estimate_implies_about_526mm_path():
    trace = _reference_trace()
    unit = DetectorGeometry(distance_from_crystal_mm=1.0, detector_roll_deg=0.0)
    dcol_1mm, _, _ = line_separation_on_detector(trace, unit)
    required = 23.0 / abs(dcol_1mm)
    assert required == pytest.approx(526.0, abs=2.0)


def test_detector_data_analysis_recovers_roll_width_and_clipping():
    measurement = load_pixet_ascii(EVENT_PATH)
    analysis = analyze_detector_image(measurement)
    assert analysis.centroid_column_px == pytest.approx(112.26, abs=0.15)
    assert analysis.centroid_row_px == pytest.approx(117.70, abs=0.15)
    assert analysis.detector_roll_deg == pytest.approx(2.90, abs=0.12)
    assert analysis.horizontal_fwhm_px == pytest.approx(34.85, abs=1.5)
    assert analysis.vertical_90_width_px > 215.0
    assert analysis.vertical_edge_fraction > 0.08


def test_constrained_decomposition_is_finite_normalized_and_reproducible():
    measurement = load_pixet_ascii(EVENT_PATH)
    geometry = DetectorGeometry(distance_from_crystal_mm=450.0, detector_roll_deg=2.897327)
    decomposition = decompose_direct_beam(measurement, trace=_reference_trace(), geometry=geometry)
    fit = decomposition.fit
    assert fit.fit_success
    assert fit.line_separation_column_px == pytest.approx(19.66, abs=0.1)
    assert fit.kalpha1_fwhm_px == pytest.approx(19.96, abs=1.0)
    assert 0.8 < fit.kalpha2_to_kalpha1_area_ratio < 1.5
    assert 0.0 < fit.overlap_fraction_of_weaker_line < 1.0
    assert fit.profile_r2 > 0.98
    assert np.all(np.isfinite(decomposition.kalpha1_map))
    assert np.all(np.isfinite(decomposition.kalpha2_map))
    assert decomposition.kalpha1_map.sum() + decomposition.kalpha2_map.sum() == pytest.approx(
        decomposition.analysis.total_counts, rel=1e-10,
    )


def test_column_sign_changes_assignment_without_changing_magnitude():
    trace = _reference_trace()
    plus = line_separation_on_detector(
        trace, DetectorGeometry(detector_roll_deg=0.0, column_sign=1),
    )[0]
    minus = line_separation_on_detector(
        trace, DetectorGeometry(detector_roll_deg=0.0, column_sign=-1),
    )[0]
    assert plus == pytest.approx(-minus)


def test_unconfirmed_slit_cannot_be_applied_to_detector_projection():
    with pytest.raises(ValueError, match="не подтверждены"):
        DetectorGeometry(apply_slit=True, slit_is_confirmed=False)


def test_ray_projection_masks_collimator_and_bins_known_rays():
    class Bundle:
        def __init__(self, shift=0.0):
            self.name = "Kα₁"
            self.crystal_points = np.array(((0.0, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.2, 0.0)))
            self.exit_directions = np.tile(np.array((1.0, 0.0, 0.0)), (3, 1))
            self.hit_crystal = np.array((True, True, True))
            self.passes_collimator = np.array((True, False, True))
            self.passes_slit = np.array((False, True, True))
            self.weights = np.array((0.5, 0.25, 0.25))
            self.reflectivity = np.ones(3)

    finite = SimpleNamespace(bundles=(Bundle(), Bundle()))
    geometry = DetectorGeometry(
        distance_from_crystal_mm=20.0, pixel_pitch_mm=0.055,
        pixels_x=64, pixels_y=64, detector_roll_deg=0.0,
    )
    k1, k2, status = project_finite_beam_to_detector(
        finite, geometry=geometry, center_column_px=32.0,
        center_row_px=32.0, kalpha2_to_kalpha1_ratio=0.5,
    )
    assert k1.sum() == pytest.approx(0.75)
    assert k2.sum() == pytest.approx(0.375)
    assert np.count_nonzero(k1) == 2
    assert "not detector-response calibrated" in status


def test_geometry_config_validation():
    with pytest.raises(ValueError):
        DetectorGeometry(pixel_pitch_mm=0.0)
    with pytest.raises(ValueError):
        DetectorGeometry(column_sign=0)


def test_measured_direct_beam_selects_negative_asymmetry_branch():
    from roc_mcs.diffraction_geometry.silicon_monochromator import trace_silicon_bragg_monochromator

    def trace_for(alpha):
        return trace_silicon_bragg_monochromator(
            beam_point=(250.0, 0.0, 0.0), hkl="440", asymmetry_deg=alpha,
            roll_deg=90.0, source_to_crystal_mm=80.0, crystal_to_sample_mm=250.0,
            crystal_length_mm=36.0, crystal_thickness_mm=3.0, crystal_width_mm=20.0,
            wavelength_source="oxford_xcalibur", cell_source="nist_codata_2018",
        )

    geometry = DetectorGeometry(distance_from_crystal_mm=450.0, detector_roll_deg=2.897327)
    positive_trace = trace_for(+20.713270835304993)
    negative_trace = trace_for(-20.713270835304993)
    positive = line_separation_on_detector(positive_trace, geometry)[0]
    negative = line_separation_on_detector(negative_trace, geometry)[0]
    assert positive > 140.0
    assert negative == pytest.approx(19.76, abs=0.15)

    measurement = load_pixet_ascii(EVENT_PATH)
    reconstruction = decompose_direct_beam(measurement, trace=negative_trace, geometry=geometry)
    assert reconstruction.fit.fit_success
    assert reconstruction.fit.profile_r2 > 0.98
    assert reconstruction.fit.kalpha1_fwhm_px == pytest.approx(19.97, abs=1.0)
