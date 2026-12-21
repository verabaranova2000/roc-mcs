import numpy as np
import pytest
from scipy.constants import c, e, h

from roc_mcs.diffraction.takagi_taupin.physics import TTPhysics, point_source_prefactor
from roc_mcs.diffraction.takagi_taupin.result import (
    point_source_exit_amplitude, incoherent_source_intensity,
)


class FakeVector:
    def components(self): return np.array([1.0, 2.0, 3.0])


class FakeSetup:
    def psiH(self, energy): return np.array([1e-5 + 2e-6j])
    def psiH_bar(self, energy): return np.array([3e-5 - 4e-6j])
    def angleBragg(self, energy): return 0.2
    def vectorH(self): return FakeVector()


def test_physics_coefficients_and_crystalpy_public_adapter():
    p = TTPhysics.from_crystalpy_setup(FakeSetup(), 17479.34, polarization="pi")
    lam = h*c/(e*17479.34)
    np.testing.assert_allclose(p.wavelength_m, lam)
    np.testing.assert_allclose(p.coupling_G_per_m2,
        np.pi**2*(1/lam)**2*np.cos(0.4)**2*(1e-5+2e-6j)*(3e-5-4e-6j))
    np.testing.assert_allclose(point_source_prefactor(p),
        -1j*np.pi/lam*np.cos(0.4)*(1e-5+2e-6j)/np.sin(0.4))


def test_point_source_phase_uses_angular_reciprocal_vector_once():
    v = np.array([0.5+0.2j, 0.8-0.1j])
    uP = np.array([[1e-9, 0, 0], [2e-9, 0, 0]])
    uQ = np.array([0.25e-9, 0, 0])
    H = np.array([2e10, 0, 0])
    F = 3.0 - 1j
    got = point_source_exit_amplitude(v, uP, uQ, H, F)
    expected = F*np.exp(-1j*H[0]*(uP[:,0]-uQ[0]))*v
    np.testing.assert_allclose(got, expected)


def test_incoherent_sources_add_intensities_not_amplitudes():
    a = np.array([[1+1j, 2+0j], [1-1j, 0+2j]])
    weights = np.array([0.5, 2.0])
    got = incoherent_source_intensity(a, weights)
    expected = 0.5*np.abs(a[0])**2 + 2.0*np.abs(a[1])**2
    np.testing.assert_allclose(got, expected)
    assert not np.allclose(got, np.abs(np.sum(a, axis=0))**2)


def test_point_source_amplitude_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="displacement arrays"):
        point_source_exit_amplitude(np.ones(3), np.zeros((2,3)), np.zeros(3), np.ones(3), 1.0)
