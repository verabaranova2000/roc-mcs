"""Bridge Instrument Kinematics and the FEM Body frame for Takagi--Taupin.

The bridge deliberately delegates sample mounting/orientation to the existing
Instrument Kinematics API.  It does not reconstruct the Body→Crystal matrix
from GUI angles or duplicate the plate-to-specimen mounting convention.

Frame convention (column vectors)
----------------------------------
* ``U_body_to_crystal`` maps FEM Body components to crystal-Cartesian.
* ``C_crystal_to_lab`` maps crystal-Cartesian components to instrument LAB.
* Instrument Kinematics supplies LAB incident/exit rays and the crystal
  reciprocal vector for its selected (hkl), wavelength and detector azimuth.
* TT receives all vectors in FEM Body coordinates using ``U.T``.

The FEM metadata matrix is authoritative for the TT/FEM coupling.  The
Instrument Kinematics matrix is independently rebuilt and must match it within
the configured tolerance.  A mismatch is an error, never a fallback to an
identity or a silently selected alternative orientation.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np
from scipy.constants import c, e, h as PLANCK_CONSTANT

from roc_mcs.diffraction_geometry.instrument_diffraction import (
    instrument_sample_frame_from_mapping,
)
from roc_mcs.diffraction_geometry.kinematics import calculate_geometry
from roc_mcs.mechanics.linear_elasticity import validate_rotation_matrix


@dataclass(frozen=True, slots=True, eq=False)
class InstrumentTTGeometry:
    """Immutable TT-ready reflection geometry in Crystal and FEM Body frames."""

    body_to_crystal: np.ndarray
    direction_s0_crystal: np.ndarray
    direction_sh_crystal: np.ndarray
    H_angular_per_m_crystal: np.ndarray
    theta_bragg_rad: float
    energy_eV: float
    wavelength_A: float
    d_spacing_A: float
    hkl: tuple[int, int, int]
    detector_azimuth_deg: float
    diffraction_mode: str
    orientation_max_abs_difference: float
    crystal_to_lab: np.ndarray
    body_to_lab: np.ndarray

    def __post_init__(self) -> None:
        for name in (
            "body_to_crystal", "crystal_to_lab", "body_to_lab",
        ):
            matrix = validate_rotation_matrix(getattr(self, name), name)
            object.__setattr__(self, name, matrix)
        for name in (
            "direction_s0_crystal", "direction_sh_crystal",
            "H_angular_per_m_crystal",
        ):
            vector = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"{name} must be a finite 3-vector")
            if name != "H_angular_per_m_crystal":
                norm = float(np.linalg.norm(vector))
                if norm <= 1e-14:
                    raise ValueError(f"{name} must be nonzero")
                vector /= norm
            elif float(np.linalg.norm(vector)) <= 1e-14:
                raise ValueError(f"{name} must be nonzero")
            vector.setflags(write=False)
            object.__setattr__(self, name, vector)

        scalar_values = (
            self.theta_bragg_rad, self.energy_eV, self.wavelength_A,
            self.d_spacing_A, self.detector_azimuth_deg,
            self.orientation_max_abs_difference,
        )
        if not all(math.isfinite(float(value)) for value in scalar_values):
            raise ValueError("TT instrument geometry contains a non-finite scalar")
        if not 0.0 < self.theta_bragg_rad < math.pi / 2.0:
            raise ValueError("theta_bragg_rad must lie strictly between 0 and pi/2")
        if self.energy_eV <= 0.0 or self.wavelength_A <= 0.0 or self.d_spacing_A <= 0.0:
            raise ValueError("energy, wavelength and d-spacing must be positive")
        if len(self.hkl) != 3 or self.hkl == (0, 0, 0):
            raise ValueError("hkl must contain three integers and must not be (0, 0, 0)")

        # Guard the frame chain and unit system at the immutable boundary.
        expected_body_to_lab = self.crystal_to_lab @ self.body_to_crystal
        if not np.allclose(self.body_to_lab, expected_body_to_lab, atol=2e-9, rtol=0.0):
            raise ValueError("body_to_lab must equal crystal_to_lab @ body_to_crystal")
        expected_energy = PLANCK_CONSTANT * c / (e * self.wavelength_A * 1.0e-10)
        if not math.isclose(self.energy_eV, expected_energy, rel_tol=2e-12, abs_tol=0.0):
            raise ValueError("energy_eV is inconsistent with wavelength_A")
        expected_H_norm = 2.0 * math.pi / (self.d_spacing_A * 1.0e-10)
        if not math.isclose(
            float(np.linalg.norm(self.H_angular_per_m_crystal)),
            expected_H_norm, rel_tol=2e-8, abs_tol=0.0,
        ):
            raise ValueError("H magnitude is inconsistent with 2*pi/d in rad/m")
        bragg_argument = self.wavelength_A / (2.0 * self.d_spacing_A)
        if not 0.0 < bragg_argument <= 1.0:
            raise ValueError("wavelength_A and d_spacing_A do not define a physical Bragg angle")
        expected_theta = math.asin(bragg_argument)
        if not math.isclose(self.theta_bragg_rad, expected_theta, rel_tol=0.0, abs_tol=2e-8):
            raise ValueError("theta_bragg_rad is inconsistent with wavelength_A and d_spacing_A")


def derive_tt_geometry_from_instrument_kinematics(
    instrument_mapping: Mapping[str, Any],
    fem_body_to_crystal: Any,
    *,
    orientation_tolerance: float = 2.0e-8,
) -> InstrumentTTGeometry:
    """Derive rays, reciprocal vector and Bragg angle from Instrument Kinematics.

    Parameters
    ----------
    instrument_mapping:
        JSON mapping from an Instrument Kinematics configuration.  The
        existing ``instrument_sample_frame_from_mapping`` API handles optical
        subsystem isolation and validates the sample mounting convention.
    fem_body_to_crystal:
        The exact matrix saved at the top level of FEM ``model_metadata.json``.
    orientation_tolerance:
        Maximum allowed element-wise absolute difference between the
        independently reconstructed Instrument Kinematics matrix and FEM's
        saved matrix.  Defaults to 2e-8, comfortably above floating-point
        round-off but far below any meaningful orientation change.

    Raises
    ------
    ValueError
        If the selected reflection is disabled/invalid, the FEM matrix is
        absent/invalid, or the two independent orientation sources disagree.
    """
    if not isinstance(instrument_mapping, Mapping):
        raise TypeError("instrument_mapping must be a JSON-like mapping")
    tolerance = float(orientation_tolerance)
    if not math.isfinite(tolerance) or tolerance <= 0.0 or tolerance > 1.0e-3:
        raise ValueError("orientation_tolerance must be finite and in (0, 1e-3]")

    U_fem = validate_rotation_matrix(fem_body_to_crystal, "FEM metadata body_to_crystal")
    # This public Instrument Kinematics bridge owns the mounting permutation,
    # cut orientation and motor-pose frame composition.  It also disables
    # independent optical subassemblies on a private copy of the mapping.
    frame = instrument_sample_frame_from_mapping(dict(instrument_mapping))
    geometry = frame.geometry
    if not bool(geometry.diffraction_enabled):
        raise ValueError(
            "Instrument Kinematics reflection is disabled. Set diffraction_enabled=true "
            "and define the intended hkl/wavelength/azimuth in its configuration."
        )

    U_instrument = validate_rotation_matrix(
        frame.body_to_crystal, "Instrument Kinematics body_to_crystal"
    )
    orientation_delta = float(np.max(np.abs(U_instrument - U_fem)))
    if orientation_delta > tolerance:
        raise ValueError(
            "Instrument Kinematics and FEM orientations do not match: "
            f"max|U_instrument-U_FEM|={orientation_delta:.6g} > "
            f"{tolerance:.6g}. Use the Instrument Kinematics configuration "
            "that was used to generate this FEM result, or regenerate FEM metadata."
        )

    hkl = (
        int(geometry.diffraction_h),
        int(geometry.diffraction_k),
        int(geometry.diffraction_l),
    )
    wavelength_A = float(geometry.diffraction_wavelength_A)
    reflection = calculate_geometry(
        frame.cell,
        hkl,
        wavelength_A,
        detector_azimuth_deg=float(geometry.diffraction_azimuth_deg),
        two_theta_deg=None,
    )
    if not reflection.ewald_satisfied:
        raise ValueError(
            "Instrument Kinematics reflection does not satisfy the Ewald condition: "
            f"relative |Q|-|H| error={reflection.relative_magnitude_error:.6g}."
        )

    # Instrument Kinematics constructs propagation directions in LAB.  Rotate
    # them back to crystal Cartesian before the FEM Body transform is applied.
    C_lab_from_crystal = np.asarray(frame.crystal_to_lab, dtype=np.float64)
    s0_crystal = C_lab_from_crystal.T @ np.asarray(reflection.incident_lab, dtype=np.float64)
    sh_crystal = C_lab_from_crystal.T @ np.asarray(reflection.exit_lab, dtype=np.float64)

    # CellGeometry.reciprocal_vector() is 2*pi/d in Å^-1.  TT uses angular
    # inverse metres, therefore 1 Å^-1 = 1e10 m^-1.
    H_crystal = np.asarray(reflection.g_crystal_Ainv, dtype=np.float64) * 1.0e10
    wavelength_m = wavelength_A * 1.0e-10
    energy_eV = PLANCK_CONSTANT * c / (e * wavelength_m)

    return InstrumentTTGeometry(
        body_to_crystal=U_fem,
        direction_s0_crystal=s0_crystal,
        direction_sh_crystal=sh_crystal,
        H_angular_per_m_crystal=H_crystal,
        theta_bragg_rad=math.radians(float(reflection.theta_bragg_deg)),
        energy_eV=float(energy_eV),
        wavelength_A=wavelength_A,
        d_spacing_A=float(reflection.d_A),
        hkl=hkl,
        detector_azimuth_deg=float(geometry.diffraction_azimuth_deg),
        diffraction_mode=str(geometry.diffraction_geometry_mode),
        orientation_max_abs_difference=orientation_delta,
        crystal_to_lab=C_lab_from_crystal,
        body_to_lab=np.asarray(frame.body_to_lab, dtype=np.float64),
    )


__all__ = [
    "InstrumentTTGeometry",
    "derive_tt_geometry_from_instrument_kinematics",
]
