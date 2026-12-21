"""Explicit coordinate-frame handling for the Carvalho--Epelboin solver."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _vector(value, name: str, *, unit: bool) -> np.ndarray:
    out = np.asarray(value, dtype=np.float64)
    if out.shape != (3,) or not np.isfinite(out).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    norm = float(np.linalg.norm(out))
    if norm <= 1e-14:
        raise ValueError(f"{name} must be nonzero")
    if unit and not np.isclose(norm, 1.0, atol=1e-9, rtol=1e-8):
        raise ValueError(f"{name} must be unit length; norm={norm:.12g}")
    return out.copy()


def _rotation(body_to_crystal) -> np.ndarray:
    matrix = np.asarray(body_to_crystal, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("body_to_crystal must be a finite 3x3 matrix")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-10, rtol=0.0):
        raise ValueError("body_to_crystal must be orthogonal")
    if not np.isclose(np.linalg.det(matrix), 1.0, atol=1e-10, rtol=0.0):
        raise ValueError("body_to_crystal must be a proper rotation (det=+1)")
    return matrix.copy()


@dataclass(frozen=True, slots=True)
class TTBeamGeometry:
    """Two-beam geometry expressed in one Cartesian frame.

    ``s0`` and ``sh`` are unit propagation directions. ``H_angular_per_m``
    is CrystalPy's angular reciprocal vector (rad/m, magnitude 2*pi/d).
    All three vectors and FEM query coordinates must use the same frame.
    """

    direction_s0: np.ndarray
    direction_sh: np.ndarray
    H_angular_per_m: np.ndarray
    frame: str = "body"

    def __post_init__(self) -> None:
        s0 = _vector(self.direction_s0, "direction_s0", unit=True)
        sh = _vector(self.direction_sh, "direction_sh", unit=True)
        H = _vector(self.H_angular_per_m, "H_angular_per_m", unit=False)
        if np.linalg.norm(np.cross(s0, sh)) <= 1e-8:
            raise ValueError("incident and diffracted directions must not be collinear")
        if not isinstance(self.frame, str) or not self.frame.strip():
            raise ValueError("frame must be a non-empty label")
        for value in (s0, sh, H):
            value.setflags(write=False)
        object.__setattr__(self, "direction_s0", s0)
        object.__setattr__(self, "direction_sh", sh)
        object.__setattr__(self, "H_angular_per_m", H)

    @classmethod
    def from_crystalpy(
        cls,
        setup,
        photon_in,
        photon_out,
        *,
        body_to_crystal=None,
    ) -> "TTBeamGeometry":
        """Read public CrystalPy vectors and optionally rotate them to FEM Body.

        ``body_to_crystal`` maps Body components into crystal-Cartesian
        components. Hence a crystal vector is transformed to Body by U.T.
        """
        from .physics import crystalpy_angular_reciprocal_vector

        def direction(photon, name: str) -> np.ndarray:
            method = getattr(photon, "unitDirectionVector", None)
            if not callable(method):
                raise TypeError(f"{name} must expose unitDirectionVector()")
            vector = method()
            components = vector.components() if callable(getattr(vector, "components", None)) else vector
            return _vector(components, name, unit=True)

        s0_c = direction(photon_in, "photon_in")
        sh_c = direction(photon_out, "photon_out")
        H_c = crystalpy_angular_reciprocal_vector(setup)
        if body_to_crystal is None:
            return cls(s0_c, sh_c, H_c, frame="crystal")
        U = _rotation(body_to_crystal)
        # U maps Body -> Crystal, so vectors transform Crystal -> Body by U.T.
        return cls(U.T @ s0_c, U.T @ sh_c, U.T @ H_c, frame="body")


def crystal_vectors_to_body(
    direction_s0_crystal,
    direction_sh_crystal,
    H_angular_crystal,
    body_to_crystal,
) -> TTBeamGeometry:
    """Rotate beam geometry from crystal Cartesian into FEM Body coordinates."""
    U = _rotation(body_to_crystal)
    return TTBeamGeometry(
        U.T @ _vector(direction_s0_crystal, "direction_s0_crystal", unit=True),
        U.T @ _vector(direction_sh_crystal, "direction_sh_crystal", unit=True),
        U.T @ _vector(H_angular_crystal, "H_angular_crystal", unit=False),
        frame="body",
    )
