"""Physical constants and susceptibility-derived TT coefficients."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from scipy.constants import c, e, h as PLANCK_CONSTANT


@dataclass(frozen=True, slots=True)
class TTPhysics:
    energy_eV: float
    chi_h: complex
    chi_minus_h: complex
    theta_bragg_rad: float
    polarization: str = "sigma"

    def __post_init__(self) -> None:
        if not math.isfinite(self.energy_eV) or self.energy_eV <= 0:
            raise ValueError("energy_eV must be finite and positive")
        if not (math.isfinite(complex(self.chi_h).real) and math.isfinite(complex(self.chi_h).imag)):
            raise ValueError("chi_h must be finite")
        if not (math.isfinite(complex(self.chi_minus_h).real) and math.isfinite(complex(self.chi_minus_h).imag)):
            raise ValueError("chi_minus_h must be finite")
        if not math.isfinite(self.theta_bragg_rad) or not 0.0 < self.theta_bragg_rad < math.pi / 2.0:
            raise ValueError("theta_bragg_rad must lie strictly between 0 and pi/2")
        if self.polarization not in {"sigma", "pi"}:
            raise ValueError("polarization must be 'sigma' or 'pi'")

    @property
    def wavelength_m(self) -> float:
        return PLANCK_CONSTANT * c / (e * self.energy_eV)

    @property
    def K_cycles_per_m(self) -> float:
        """K=1/lambda, matching Carvalho--Epelboin (not 2*pi/lambda)."""
        return 1.0 / self.wavelength_m

    @property
    def polarization_factor(self) -> float:
        return 1.0 if self.polarization == "sigma" else math.cos(2.0 * self.theta_bragg_rad)

    @property
    def coupling_G_per_m2(self) -> complex:
        K = self.K_cycles_per_m
        C = self.polarization_factor
        return (math.pi**2) * (K**2) * (C**2) * self.chi_h * self.chi_minus_h

    @classmethod
    def from_crystalpy_setup(
        cls,
        setup,
        energy_eV: float,
        *,
        polarization: str = "sigma",
    ) -> "TTPhysics":
        """Read only public CrystalPy setup methods; CrystalPy is optional.

        The returned susceptibilities are kept distinct: chi(-h) is not
        silently replaced by conjugate(chi(h)).
        """
        def scalar_first(value, name: str) -> complex:
            arr = np.asarray(value)
            if arr.size == 0:
                raise ValueError(f"CrystalPy {name} returned an empty value")
            return complex(arr.reshape(-1)[0])

        required = ("psiH", "psiH_bar", "angleBragg")
        missing = [name for name in required if not callable(getattr(setup, name, None))]
        if missing:
            raise TypeError(f"CrystalPy setup lacks public methods: {', '.join(missing)}")
        return cls(
            energy_eV=float(energy_eV),
            chi_h=scalar_first(setup.psiH(energy_eV), "psiH"),
            chi_minus_h=scalar_first(setup.psiH_bar(energy_eV), "psiH_bar"),
            theta_bragg_rad=float(setup.angleBragg(energy_eV)),
            polarization=polarization,
        )


def crystalpy_angular_reciprocal_vector(setup) -> np.ndarray:
    """Return CrystalPy's public H vector (|H|=2*pi/d) in its setup frame."""
    method = getattr(setup, "vectorH", None)
    if not callable(method):
        raise TypeError("CrystalPy setup must expose public vectorH()")
    vector = method()
    components = vector.components() if callable(getattr(vector, "components", None)) else vector
    H = np.asarray(components, dtype=np.float64)
    if H.shape != (3,) or not np.isfinite(H).all() or np.linalg.norm(H) == 0.0:
        raise ValueError("CrystalPy vectorH() must return a finite nonzero 3-vector")
    return H


def point_source_prefactor(physics: TTPhysics) -> complex:
    """Prefactor F in Carvalho--Epelboin's point-source Green field.

    The quantity has units m^-1; source normalization/line-source measure is
    supplied by the source model, not hidden inside this function.
    """
    denominator = math.sin(2.0 * physics.theta_bragg_rad)
    if abs(denominator) < 1e-14:
        raise ValueError("sin(2 theta_B) is too small for the point-source prefactor")
    return (
        -1j * math.pi * physics.K_cycles_per_m
        * physics.polarization_factor * physics.chi_h / denominator
    )
