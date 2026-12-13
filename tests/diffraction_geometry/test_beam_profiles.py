from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.beam_profiles import (
    profile_intensity,
    profile_quantile,
    profile_quadrature,
    separable_profile_intensity,
)


@pytest.mark.parametrize("profile, exponent", [
    ("gaussian", 4.0),
    ("super_gaussian", 2.0),
    ("super_gaussian", 4.0),
    ("super_gaussian", 8.0),
])
def test_smooth_profile_fwhm_is_exactly_the_requested_width(profile, exponent):
    width = 3.7
    values = profile_intensity(np.array([-width / 2, 0.0, width / 2]), width, profile, exponent)
    np.testing.assert_allclose(values, [0.5, 1.0, 0.5], rtol=0.0, atol=2e-14)


def test_super_gaussian_order_two_is_identical_to_gaussian():
    x = np.linspace(-8.0, 8.0, 501)
    gaussian = profile_intensity(x, 2.5, "gaussian")
    super_gaussian = profile_intensity(x, 2.5, "super_gaussian", 2.0)
    np.testing.assert_allclose(super_gaussian, gaussian, rtol=0.0, atol=2e-15)
    q = np.linspace(1e-5, 1.0 - 1e-5, 501)
    np.testing.assert_allclose(
        profile_quantile(q, 2.5, "super_gaussian", 2.0),
        profile_quantile(q, 2.5, "gaussian"),
        rtol=2e-12,
        atol=2e-12,
    )


@pytest.mark.parametrize("profile, exponent", [
    ("gaussian", 4.0),
    ("super_gaussian", 4.0),
    ("super_gaussian", 8.0),
    ("uniform", 4.0),
])
def test_profile_quadrature_is_normalized_symmetric_and_has_expected_variance(profile, exponent):
    width = 5.2
    nodes, weights = profile_quadrature(61, width, profile, exponent)
    assert weights.sum() == pytest.approx(1.0, abs=2e-14)
    assert np.dot(nodes, weights) == pytest.approx(0.0, abs=2e-13)
    if profile == "uniform":
        variance = width**2 / 12.0
    else:
        p = 2.0 if profile == "gaussian" else exponent
        variance = (
            (width / 2.0) ** 2
            * math.gamma(3.0 / p)
            / (math.gamma(1.0 / p) * math.log(2.0) ** (2.0 / p))
        )
    # The generalized-normal quantile is integrated in probability space;
    # its smooth but non-polynomial second moment converges spectrally slower
    # than the Gaussian/Hermite and top-hat/Legendre cases.
    assert np.dot(nodes * nodes, weights) == pytest.approx(variance, rel=2e-4, abs=2e-6)


def test_profile_quantile_is_deterministic_symmetric_and_fwhm_consistent():
    q = np.linspace(1e-6, 1.0 - 1e-6, 2001)
    for profile, exponent in (("gaussian", 2.0), ("super_gaussian", 4.0), ("uniform", 4.0)):
        x = profile_quantile(q, 4.0, profile, exponent)
        np.testing.assert_allclose(x, -x[::-1], rtol=0.0, atol=2e-11)
        assert np.isfinite(x).all()
        if profile != "uniform":
            assert profile_intensity(2.0, 4.0, profile, exponent) == pytest.approx(0.5, abs=2e-14)
        else:
            assert np.max(np.abs(x)) < 2.0


def test_invalid_profile_and_super_gaussian_order_are_rejected():
    with pytest.raises(ValueError, match="допустимы"):
        profile_quadrature(9, 2.0, "box", 4.0)
    with pytest.raises(ValueError, match="диапазоне"):
        profile_quantile(np.array([0.25, 0.75]), 2.0, "super_gaussian", 1.5)


def test_separable_gaussian_horizontal_and_top_hat_vertical_produces_gaussian_stripe():
    h = np.array([-1.0, 0.0, 1.0])
    v = np.array([-4.0, 0.0, 4.0])
    image = separable_profile_intensity(
        h[None, :], v[:, None],
        2.0, 10.0, "gaussian", "uniform",
    )
    assert image[0] == pytest.approx(image[1])
    assert image[2] == pytest.approx(image[1])
    assert image[1, 1] == pytest.approx(1.0)
    assert image[1, 0] == pytest.approx(0.5)


def test_separable_gaussian_gaussian_is_a_true_elliptical_2d_gaussian():
    image = separable_profile_intensity(
        np.array([[0.0, 1.0], [0.0, 1.0]]),
        np.array([[0.0, 0.0], [2.0, 2.0]]),
        2.0, 4.0, "gaussian", "gaussian",
    )
    assert image[0, 0] == pytest.approx(1.0)
    assert image[0, 1] == pytest.approx(2.0 ** -1.0)
    assert image[1, 0] == pytest.approx(2.0 ** -1.0)
    assert image[1, 1] == pytest.approx(0.25)
