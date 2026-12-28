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
from .detector import (
    DetectorGeometry,
    DetectorMeasurement,
    DetectorImageAnalysis,
    DetectorDecomposition,
    TwoLineFit,
    analyze_detector_image,
    decompose_direct_beam,
    line_separation_on_detector,
    load_pixet_ascii,
    project_finite_beam_to_detector,
)
from .parametric_assembly import (
    AssemblyComponent, Dimension, DimensionChain, Joint, ParametricAssembly,
    build_parametric_assembly,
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
    "DetectorGeometry",
    "DetectorMeasurement",
    "DetectorImageAnalysis",
    "DetectorDecomposition",
    "TwoLineFit",
    "analyze_detector_image",
    "decompose_direct_beam",
    "line_separation_on_detector",
    "load_pixet_ascii",
    "project_finite_beam_to_detector",
    "AssemblyComponent", "Dimension", "DimensionChain", "Joint", "ParametricAssembly",
    "build_parametric_assembly",
]
