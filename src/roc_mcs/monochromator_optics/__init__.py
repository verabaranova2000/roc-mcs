"""Standalone geometric-optics model for the ROC-MCS monochromator assembly.

The package is intentionally independent from the existing instrument GUI.
It reuses the established Si Bragg central-ray solver and tube-source model.
"""

from .model import (
    MonochromatorOpticsConfig,
    MonochromatorOpticsResult,
    OpticalRay,
    calculate_optics,
    config_from_mapping,
    config_to_mapping,
)

__all__ = [
    "MonochromatorOpticsConfig",
    "MonochromatorOpticsResult",
    "OpticalRay",
    "calculate_optics",
    "config_from_mapping",
    "config_to_mapping",
]
