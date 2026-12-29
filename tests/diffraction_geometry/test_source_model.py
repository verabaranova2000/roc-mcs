from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.source_model import (
    Profile1D, SourceConfig, angular_weight, projected_spot,
)


def orthonormal_frame(config: SourceConfig):
    # Central beam is +X; the meridional and sagittal directions span Y/Z.
    return config.build_frame_aligned(
        np.array((1.0, 0.0, 0.0)),
        np.array((0.0, 1.0, 0.0)),
        np.array((0.0, 0.0, 1.0)),
        center_world_mm=np.zeros(3),
    )


@pytest.mark.parametrize(
    "view,expected_short,expected_long",
    [
        ("line", lambda a: 0.4 * math.sin(math.radians(a)), lambda a: 12.0),
        ("point", lambda a: 0.4, lambda a: 12.0 * math.sin(math.radians(a))),
    ],
)
def test_source_projection_matches_line_and_point_focus_geometry(view, expected_short, expected_long):
    alpha = 6.0
    config = SourceConfig(takeoff_angle_deg=alpha, focus_view=view)
    frame = orthonormal_frame(config)
    spot = projected_spot(config, frame)
    assert spot.short_edge_length_mm == pytest.approx(expected_short(alpha), rel=1e-12)
    assert spot.long_edge_length_mm == pytest.approx(expected_long(alpha), rel=1e-12)
    assert float(frame.target_normal @ frame.beam_axis) == pytest.approx(
        math.sin(math.radians(alpha)), abs=1e-12,
    )
    basis = np.stack((frame.e_long, frame.e_short, frame.target_normal))
    assert basis @ basis.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(basis) == pytest.approx(1.0, abs=1e-12)


def test_source_config_defaults_match_j_lab_reference_profile():
    config = SourceConfig()
    assert config.takeoff_angle_deg == pytest.approx(6.0)
    assert config.focus_view == "point"
    assert config.effective_view_azimuth_deg == pytest.approx(0.0)


def test_finite_support_profile_quantile_and_pdf_are_normalized():
    profile = Profile1D("gaussian", fwhm_mm=0.22)
    q = np.linspace(0.0, 1.0, 2001)
    samples = profile.quantile(q, support_mm=0.4)
    assert np.max(np.abs(samples)) <= 0.2
    x = np.linspace(-0.2, 0.2, 20001)
    density = profile.pdf(x, support_mm=0.4)
    assert np.trapezoid(density, x) == pytest.approx(1.0, abs=2e-6)
    assert profile.intensity(0.11) == pytest.approx(0.5)


def test_super_gaussian_support_is_bounded_and_fwhm_is_exact():
    profile = Profile1D("super_gaussian", fwhm_mm=0.3, exponent=6.0)
    assert profile.intensity(0.15) == pytest.approx(0.5)
    q = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    samples = profile.quantile(q, support_mm=0.4)
    assert np.max(np.abs(samples)) <= 0.2
    assert samples[0] == pytest.approx(-0.2)
    assert samples[-1] == pytest.approx(0.2)


def test_angular_radiance_is_outward_hemisphere_and_self_absorption_reduces_it():
    isotropic = SourceConfig(takeoff_angle_deg=6.0, focus_view="line")
    frame = orthonormal_frame(isotropic)
    dirs = np.array(((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0)))
    base = angular_weight(isotropic, frame, dirs)
    assert base.tolist() == [1.0, 0.0]

    absorbed = SourceConfig(
        takeoff_angle_deg=6.0, focus_view="line",
        angular_law="cosine_power", angular_power=2.0,
        self_absorption_tau=0.3,
    )
    weighted = angular_weight(absorbed, frame, dirs)
    cosine = math.sin(math.radians(6.0))
    assert weighted[0] == pytest.approx(cosine**2 * cosine / (cosine + 0.3))
    assert weighted[1] == 0.0


def test_invalid_nonuniform_profile_requires_measured_fwhm():
    with pytest.raises(ValueError, match="FWHM"):
        Profile1D("gaussian")


def test_custom_view_projection_obeys_general_vector_projection_formula():
    alpha_deg = 11.0
    beta_deg = 37.0
    config = SourceConfig(
        takeoff_angle_deg=alpha_deg, focus_view="custom", view_azimuth_deg=beta_deg,
    )
    frame = orthonormal_frame(config)
    spot = projected_spot(config, frame)
    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)
    expected_long = 12.0 * math.sqrt(1.0 - math.cos(alpha) ** 2 * math.cos(beta) ** 2)
    expected_short = 0.4 * math.sqrt(1.0 - math.cos(alpha) ** 2 * math.sin(beta) ** 2)
    assert spot.long_edge_length_mm == pytest.approx(expected_long, rel=1e-12)
    assert spot.short_edge_length_mm == pytest.approx(expected_short, rel=1e-12)


def test_mount_azimuth_rotates_patch_about_beam_without_changing_central_ray():
    config = SourceConfig(takeoff_angle_deg=3.0, focus_view="line")
    args = (
        np.array((1.0, 0.0, 0.0)),
        np.array((0.0, 1.0, 0.0)),
        np.array((0.0, 0.0, 1.0)),
    )
    first = config.build_frame_aligned(*args, center_world_mm=np.zeros(3), focus_azimuth_deg=0.0)
    rotated = config.build_frame_aligned(*args, center_world_mm=np.zeros(3), focus_azimuth_deg=90.0)
    assert rotated.beam_axis == pytest.approx(first.beam_axis, abs=1e-12)
    assert rotated.target_normal @ rotated.beam_axis == pytest.approx(
        first.target_normal @ first.beam_axis, abs=1e-12,
    )
    assert projected_spot(config, rotated).long_edge_length_mm == pytest.approx(
        projected_spot(config, first).long_edge_length_mm, rel=1e-12,
    )
    assert projected_spot(config, rotated).short_edge_length_mm == pytest.approx(
        projected_spot(config, first).short_edge_length_mm, rel=1e-12,
    )


def test_custom_beta_supports_full_unoriented_axis_range_and_periodicity():
    from roc_mcs.diffraction_geometry.source_model import SourceConfig, projected_spot

    # 120 degrees is a valid orientation in the same fixed beam frame.  It
    # must not be clamped to 90 degrees or silently mirrored into the first
    # quadrant by the installation adapter.
    args = (
        np.array((1.0, 0.0, 0.0)),
        np.array((0.0, 1.0, 0.0)),
        np.array((0.0, 0.0, 1.0)),
    )
    config_120 = SourceConfig(focus_view="custom", view_azimuth_deg=120.0)
    config_60 = SourceConfig(focus_view="custom", view_azimuth_deg=60.0)
    frame_120 = config_120.build_frame_aligned(*args, center_world_mm=np.zeros(3))
    frame_60 = config_60.build_frame_aligned(*args, center_world_mm=np.zeros(3))
    spot_120 = projected_spot(config_120, frame_120)
    spot_60 = projected_spot(config_60, frame_60)
    assert spot_120.long_edge_length_mm > 0.0
    assert spot_120.short_edge_length_mm > 0.0
    assert not np.allclose(spot_120.long_edge_vector_uv_mm,
                           spot_60.long_edge_vector_uv_mm, atol=1e-8)
    assert frame_120.beam_axis == pytest.approx(frame_60.beam_axis, abs=1e-12)


def test_source_frame_rejects_nonorthogonal_anode_axes():
    from roc_mcs.diffraction_geometry.source_model import SourceFrame

    with pytest.raises(ValueError, match="ортогональны"):
        SourceFrame(
            center_mm=np.zeros(3),
            e_long=np.array([1.0, 0.0, 0.0]),
            e_short=np.array([1.0, 0.0, 0.0]),
            target_normal=np.array([0.0, 0.0, 1.0]),
            beam_axis=np.array([0.0, 1.0, 0.0]),
            screen_u=np.array([1.0, 0.0, 0.0]),
            screen_v=np.array([0.0, 0.0, 1.0]),
        )
