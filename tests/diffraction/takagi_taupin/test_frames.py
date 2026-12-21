import numpy as np
import pytest

from roc_mcs.diffraction.takagi_taupin.frames import (
    TTBeamGeometry, crystal_vectors_to_body,
)


def test_crystal_vectors_rotate_to_body_with_documented_body_to_crystal_convention():
    angle = 0.37
    U = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                  [np.sin(angle),  np.cos(angle), 0.0],
                  [0.0, 0.0, 1.0]])
    s0_c = np.array([1.0, 0.0, 0.0])
    sh_c = np.array([0.0, 1.0, 0.0])
    H_c = np.array([0.0, 0.0, 2.0e10])
    geometry = crystal_vectors_to_body(s0_c, sh_c, H_c, U)
    np.testing.assert_allclose(geometry.direction_s0, U.T @ s0_c)
    np.testing.assert_allclose(geometry.direction_sh, U.T @ sh_c)
    np.testing.assert_allclose(geometry.H_angular_per_m, U.T @ H_c)
    assert geometry.frame == "body"


def test_beam_geometry_rejects_nonunit_and_collinear_directions():
    with pytest.raises(ValueError, match="unit length"):
        TTBeamGeometry([2, 0, 0], [0, 1, 0], [0, 0, 1])
    with pytest.raises(ValueError, match="collinear"):
        TTBeamGeometry([1, 0, 0], [-1, 0, 0], [0, 0, 1])


def test_beam_geometry_rejects_improper_body_rotation():
    with pytest.raises(ValueError, match="proper rotation"):
        crystal_vectors_to_body([1,0,0], [0,1,0], [0,0,1], np.diag([1,1,-1]))


def test_from_crystalpy_uses_public_vectorH_and_transforms_directions():
    class V:
        def __init__(self, value):
            self.value = np.asarray(value, dtype=float)
        def components(self):
            return self.value

    class Setup:
        def vectorH(self):
            return V([0.0, 0.0, 2.0e10])

    class Photon:
        def __init__(self, direction):
            self.direction = direction
        def unitDirectionVector(self):
            return V(self.direction)

    angle = 0.2
    U = np.array([[np.cos(angle), -np.sin(angle), 0.0],
                  [np.sin(angle),  np.cos(angle), 0.0],
                  [0.0, 0.0, 1.0]])
    got = TTBeamGeometry.from_crystalpy(
        Setup(), Photon([1,0,0]), Photon([0,1,0]), body_to_crystal=U
    )
    np.testing.assert_allclose(got.direction_s0, U.T @ np.array([1.,0,0]))
    np.testing.assert_allclose(got.H_angular_per_m, U.T @ np.array([0.,0,2e10]))
