"""Standalone finite-source optical model for the ROC-MCS monochromator.

The package is independent from the existing instrument GUI and reuses the
established Si Bragg central-ray solver and installed tube-source profile.
"""

from .finite_beam import (
    FiniteBeamResult,
    WavelengthRayBundle,
    darwin_halfwidth_rad,
    darwin_reflectivity,
)
from .model import (
    MonochromatorOpticsConfig,
    MonochromatorOpticsResult,
    OpticalRay,
    calculate_optics,
    config_from_mapping,
    config_to_mapping,
)

__all__ = [
    "FiniteBeamResult",
    "WavelengthRayBundle",
    "darwin_halfwidth_rad",
    "darwin_reflectivity",
    "MonochromatorOpticsConfig",
    "MonochromatorOpticsResult",
    "OpticalRay",
    "calculate_optics",
    "config_from_mapping",
    "config_to_mapping",
]
