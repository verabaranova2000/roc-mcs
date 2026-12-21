"""Takagi--Taupin topography kernel and FEM-field coupling.

The initial production slice contains the validated Carvalho--Epelboin
Riemann-function solver, SI-safe deformation coupling and FEM VTK sampling.
Physical source integration/detector imaging is represented by explicit
separate APIs and is not conflated with |v(P,Q)|^2.
"""
from .deformation import build_w_psi_cells, w_psi_from_gradients
from .diagnostics import assess_bragg_geometry, assess_riemann_resolution
from .grid import CharacteristicGrid
from .exit_surface import PointSourceExitProfile, extract_laue_point_source_exit_profile
from .frames import TTBeamGeometry, crystal_vectors_to_body
from .instrument_geometry import (
    InstrumentTTGeometry, derive_tt_geometry_from_instrument_kinematics,
)
from .kernel import numba_available, solve_riemann_kernel
from .physics import TTPhysics, crystalpy_angular_reciprocal_vector, point_source_prefactor
from .result import RiemannResult, incoherent_source_intensity, point_source_exit_amplitude
from .solver import RiemannSolver
from .vtk_adapter import VTKDisplacementFieldSampler
from .visualization import (
    save_point_source_exit_profile, save_riemann_diagnostic_map,
    save_riemann_reference_comparison,
)
from .validation import (
    constant_coefficient_riemann_exact, recurrence_cell_balance_residual,
    propagate_characteristic_validity,
)

__all__ = [
    "CharacteristicGrid", "RiemannSolver", "RiemannResult", "TTPhysics",
    "solve_riemann_kernel", "numba_available", "w_psi_from_gradients",
    "build_w_psi_cells", "point_source_prefactor",
    "crystalpy_angular_reciprocal_vector", "point_source_exit_amplitude",
    "incoherent_source_intensity", "VTKDisplacementFieldSampler",
    "PointSourceExitProfile", "extract_laue_point_source_exit_profile",
    "TTBeamGeometry", "crystal_vectors_to_body",
    "InstrumentTTGeometry", "derive_tt_geometry_from_instrument_kinematics",
    "save_riemann_diagnostic_map", "save_point_source_exit_profile",
    "constant_coefficient_riemann_exact", "recurrence_cell_balance_residual",
    "propagate_characteristic_validity", "assess_riemann_resolution",
    "assess_bragg_geometry", "save_riemann_reference_comparison",
]
