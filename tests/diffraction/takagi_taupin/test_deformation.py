import numpy as np

from roc_mcs.diffraction.takagi_taupin.deformation import (
    build_w_psi_cells, w_psi_from_gradients,
)
from roc_mcs.diffraction.takagi_taupin.grid import CharacteristicGrid


def test_constant_affine_gradient_cancels_against_entrance_reference():
    J = np.array([[0.01, 0.02, 0.03], [-0.01, 0.04, 0.02], [0.0, -0.02, 0.01]])
    current = np.broadcast_to(J, (3, 4, 3, 3)).copy()
    entrance = current.copy()
    H = np.array([4.0e10, -2.0e10, 1.0e10])
    s0 = np.array([0.6, 0.0, 0.8])
    got = w_psi_from_gradients(current, entrance, H, s0)
    np.testing.assert_allclose(got, 0.0, atol=1e-14)


def test_angular_reciprocal_vector_convention_has_no_extra_two_pi():
    H = np.array([2.0e10, 3.0e10, 4.0e10])
    h_cycles = H / (2.0*np.pi)
    J1 = np.array([[0.01, 0.02, 0.0], [0.0, 0.03, 0.01], [0.0, 0.0, -0.02]])
    J0 = np.zeros((3, 3))
    s0 = np.array([1.0, 0.0, 0.0])
    got_angular = w_psi_from_gradients(J1, J0, H, s0)
    expected_cycles = -2j*np.pi * (h_cycles @ J1 @ s0)
    np.testing.assert_allclose(got_angular, expected_cycles, rtol=1e-14, atol=1e-14)


def test_build_w_samples_current_cells_and_sh_zero_reference():
    grid = CharacteristicGrid(2, 3, 0.1, 0.2)
    origin = np.array([0.0, 0.0, 0.0])
    s0 = np.array([1.0, 0.0, 0.0])
    sh = np.array([0.0, 1.0, 0.0])
    H = np.array([0.0, 0.0, 2.0e10])
    # grad(u)_{zz}=a*y, so derivative differs linearly with sh.
    def sampler(points):
        J = np.zeros((len(points), 3, 3))
        J[:, 2, 0] = 0.5 * points[:, 1]
        return J
    got = build_w_psi_cells(
        grid, origin_m=origin, direction_s0=s0, direction_sh=sh,
        H_angular_per_m=H, sample_gradient=sampler,
    )
    expected = -1j * H[2] * 0.5 * grid.sh_centers[None, :]
    np.testing.assert_allclose(got, np.broadcast_to(expected, grid.shape_cells), rtol=1e-14, atol=1e-14)


def test_invalid_fem_cells_are_masked_and_never_extrapolated():
    grid = CharacteristicGrid(2, 2, 0.1, 0.1)
    H = np.array([0.0, 0.0, 2.0e10])
    s0 = np.array([1.0, 0.0, 0.0])
    sh = np.array([0.0, 1.0, 0.0])

    def sampler(points):
        gradients = np.zeros((len(points), 3, 3), dtype=float)
        gradients[:, 2, 0] = points[:, 1]
        valid = np.ones(len(points), dtype=bool)
        valid[1] = False
        gradients[~valid] = np.nan
        return gradients, valid

    W, mask = build_w_psi_cells(
        grid, origin_m=np.zeros(3), direction_s0=s0, direction_sh=sh,
        H_angular_per_m=H, sample_gradient=sampler, return_mask=True,
    )
    assert mask.shape == grid.shape_cells
    assert not mask[0, 1]
    assert W[0, 1] == 0.0j
    assert np.isfinite(W).all()
