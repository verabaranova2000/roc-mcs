import math

import numpy as np
import pytest

from roc_mcs.monochromator_optics.finite_beam import asymmetric_bragg_exit_directions


@pytest.mark.parametrize("asymmetry_deg", (5.0, -5.0, 0.0))
def test_exit_angular_derivative_matches_asymmetry_factor(asymmetry_deg):
    theta = math.radians(12.0)
    alpha = math.radians(asymmetry_deg)
    incident0 = np.array((math.cos(2.0 * theta), 0.0, math.sin(2.0 * theta)))
    exit0 = np.array((1.0, 0.0, 0.0))
    surface_normal = np.array((-math.sin(theta + alpha), 0.0, math.cos(theta + alpha)))
    epsilon = 1.0e-6
    perturbed = np.array((
        math.cos(epsilon) * incident0[0] - math.sin(epsilon) * incident0[2],
        0.0,
        math.sin(epsilon) * incident0[0] + math.cos(epsilon) * incident0[2],
    ))

    mapped, propagating = asymmetric_bragg_exit_directions(
        np.vstack((incident0, perturbed)),
        incident0,
        exit0,
        surface_normal,
        wavelength_angstrom=0.7093187,
    )

    assert propagating.tolist() == [True, True]
    np.testing.assert_allclose(mapped[0], exit0, rtol=0.0, atol=2.0e-12)
    output_delta = math.atan2(mapped[1, 2], mapped[1, 0])
    expected_b = math.sin(theta - alpha) / math.sin(theta + alpha)
    assert output_delta / epsilon == pytest.approx(-expected_b, rel=2.0e-5, abs=2.0e-7)


def test_mapping_rejects_non_propagating_output_without_nan():
    theta = math.radians(12.0)
    alpha = math.radians(5.0)
    incident0 = np.array((math.cos(2.0 * theta), 0.0, math.sin(2.0 * theta)))
    exit0 = np.array((1.0, 0.0, 0.0))
    normal = np.array((-math.sin(theta + alpha), 0.0, math.cos(theta + alpha)))
    incident = np.array(((math.cos(math.radians(-158.0)), 0.0, math.sin(math.radians(-158.0))),))

    mapped, propagating = asymmetric_bragg_exit_directions(
        incident, incident0, exit0, normal, 0.7093187,
    )
    assert propagating.tolist() == [False]
    np.testing.assert_allclose(mapped[0], exit0, rtol=0.0, atol=0.0)
    assert np.isfinite(mapped).all()
