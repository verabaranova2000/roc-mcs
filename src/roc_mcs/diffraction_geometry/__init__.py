"""Точная кинематическая геометрия рентгеновской дифракции."""
from .kinematics import (
    CellGeometry, GeometryResult, MotorAxis, MotorSolution, SampleOrientation, SurfacePathResult,
    assess_surface_path, apply_motor_angles, build_cell_geometry,
    build_sample_orientation, build_sample_surface_frame, build_surface_orientation, calculate_geometry, rotation_matrix,
    solve_motor_angles,
)
from .ideal_beam_simulator import (
    BeamParameters, DetectorParameters, GoniometerParameters, SampleParameters,
    SimulationDiagnostics, SimulationParameters, SimulationResult,
    estimate_rotation_sensitivity, simulate_ideal_crystal_detector,
)
from .beam_profiles import (
    profile_intensity, profile_quantile, profile_quadrature,
    separable_profile_intensity,
)

__all__ = [
    "CellGeometry", "GeometryResult", "MotorAxis", "MotorSolution", "SampleOrientation",
    "SurfacePathResult", "assess_surface_path", "apply_motor_angles",
    "build_cell_geometry", "build_sample_orientation", "build_sample_surface_frame", "build_surface_orientation", "calculate_geometry",
    "rotation_matrix", "solve_motor_angles", "BeamParameters",
    "DetectorParameters", "GoniometerParameters", "SampleParameters",
    "SimulationDiagnostics", "SimulationParameters", "SimulationResult",
    "estimate_rotation_sensitivity", "simulate_ideal_crystal_detector",
    "profile_intensity", "profile_quantile", "profile_quadrature",
    "separable_profile_intensity",
]
