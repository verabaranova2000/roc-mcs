"""Reciprocal-lattice nodes and the fixed-LAB Ewald construction.

This module is deliberately renderer-independent.  It uses the installation's
single authoritative crystal→LAB transform and the same 2π·A⁻ᵀ convention as
``kinematics.CellGeometry``.  No atomic structure factors or intensities are
inferred: nodes are geometric reciprocal-lattice candidates only.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Iterable

import numpy as np

from .instrument_kinematics import InstrumentGeometry
from .instrument_diffraction import crystal_to_lab_matrix
from .kinematics import build_cell_geometry

_EPS = 1.0e-12
# This deliberately matches current_reflection_exit_direction's render-level
# kf-norm tolerance. It is not a physical Darwin width / measured acceptance.
SCENE_EWALD_RELATIVE_TOLERANCE = 2.0e-3
# Default HKL half-range: -5…+5 on each index (1,330 nodes for nominal α-quartz).
# Change this single constant to adjust the initial density; the settings dialog
# continues to allow per-user overrides.
DEFAULT_INDEX_LIMIT = 5
MAX_INDEX_LIMIT = 12
DEFAULT_MAX_NODES = 12_000


def _readonly_vector(value: Iterable[float], name: str) -> tuple[float, float, float]:
    arr = np.asarray(tuple(value), dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name}: ожидается конечный 3D-вектор")
    return tuple(float(v) for v in arr)


@dataclass(frozen=True, slots=True)
class ReciprocalLatticeNode:
    """One geometric reciprocal-lattice node, represented in LAB coordinates."""

    hkl: tuple[int, int, int]
    g_lab_Ainv: tuple[float, float, float]
    g_magnitude_Ainv: float
    d_spacing_A: float
    ewald_signed_distance_Ainv: float
    ewald_relative_residual: float
    is_on_ewald_with_scene_tolerance: bool
    is_configured_reflection: bool


@dataclass(frozen=True, slots=True)
class ReciprocalSpaceSnapshot:
    """Immutable input to a reciprocal-space renderer."""

    wavelength_A: float
    wave_number_Ainv: float
    incident_wavevector_lab_Ainv: tuple[float, float, float]
    ewald_center_Ainv: tuple[float, float, float]
    ewald_radius_Ainv: float
    crystal_to_lab: tuple[tuple[float, float, float], ...]
    selected_hkl: tuple[int, int, int]
    index_limit: int
    nodes: tuple[ReciprocalLatticeNode, ...]
    scene_ewald_relative_tolerance: float = SCENE_EWALD_RELATIVE_TOLERANCE

    @property
    def selected_node(self) -> ReciprocalLatticeNode | None:
        return next((node for node in self.nodes if node.is_configured_reflection), None)


def build_reciprocal_space_snapshot(
    geometry: InstrumentGeometry,
    *,
    index_limit: int = DEFAULT_INDEX_LIMIT,
    max_nodes: int = DEFAULT_MAX_NODES,
) -> ReciprocalSpaceSnapshot:
    """Build all non-zero HKL nodes within the elastic-scattering limit.

    The incident beam is fixed along the instrument's established LAB +X axis.
    Therefore the Ewald sphere is fixed at centre ``-ki`` and radius ``|ki|``;
    only reciprocal-lattice node coordinates change with sample ψ/ω.

    ``index_limit`` bounds each absolute Miller index, while ``|G| <= 2k``
    removes reflections that cannot satisfy elastic scattering at this λ for
    any orientation.  The selected configured reflection is retained if it is
    physically accessible even when it lies outside the requested index box.
    """
    limit = int(index_limit)
    cap = int(max_nodes)
    if isinstance(index_limit, bool) or limit != index_limit or not 1 <= limit <= MAX_INDEX_LIMIT:
        raise ValueError(f"index_limit должен быть целым числом от 1 до {MAX_INDEX_LIMIT}")
    if isinstance(max_nodes, bool) or cap != max_nodes or cap < 1:
        raise ValueError("max_nodes должен быть положительным целым числом")
    if not bool(geometry.diffraction_enabled):
        raise ValueError("Расчёт обратной решётки требует включённой модели дифракции")

    wavelength = float(geometry.diffraction_wavelength_A)
    if not math.isfinite(wavelength) or wavelength <= 0.0:
        raise ValueError("Длина волны должна быть конечной и положительной")
    wave_number = 2.0 * math.pi / wavelength
    incident = np.asarray((wave_number, 0.0, 0.0), dtype=np.float64)
    ewald_center = -incident
    ewald_radius = wave_number

    cell = build_cell_geometry(
        (geometry.diffraction_a_A, geometry.diffraction_b_A, geometry.diffraction_c_A),
        (geometry.diffraction_alpha_deg, geometry.diffraction_beta_deg, geometry.diffraction_gamma_deg),
    )
    crystal_to_lab = crystal_to_lab_matrix(geometry)
    selected_hkl = (
        int(geometry.diffraction_h),
        int(geometry.diffraction_k),
        int(geometry.diffraction_l),
    )
    if selected_hkl == (0, 0, 0):
        raise ValueError("Выбранный рефлекс (000) не определён")

    candidate_hkls = set(itertools.product(range(-limit, limit + 1), repeat=3))
    candidate_hkls.discard((0, 0, 0))
    candidate_hkls.add(selected_hkl)
    max_scattering_vector = 2.0 * wave_number
    nodes: list[ReciprocalLatticeNode] = []
    for hkl in sorted(candidate_hkls):
        g_crystal = cell.reciprocal_vector(hkl)
        g_magnitude = float(np.linalg.norm(g_crystal))
        # An elastic Ewald sphere of radius k can only intersect a reciprocal
        # shell with |G| <= 2k. This is a true physical bound, not a view crop.
        if g_magnitude > max_scattering_vector * (1.0 + 1.0e-12):
            continue
        g_lab = crystal_to_lab @ g_crystal
        signed_distance = float(np.linalg.norm(incident + g_lab) - wave_number)
        relative_residual = signed_distance / wave_number
        nodes.append(ReciprocalLatticeNode(
            hkl=tuple(int(v) for v in hkl),
            g_lab_Ainv=_readonly_vector(g_lab, "G_LAB"),
            g_magnitude_Ainv=g_magnitude,
            d_spacing_A=2.0 * math.pi / g_magnitude,
            ewald_signed_distance_Ainv=signed_distance,
            ewald_relative_residual=relative_residual,
            is_on_ewald_with_scene_tolerance=(
                abs(relative_residual) <= SCENE_EWALD_RELATIVE_TOLERANCE
            ),
            is_configured_reflection=(tuple(hkl) == selected_hkl),
        ))
        if len(nodes) > cap:
            raise ValueError(
                f"Для диапазона ±{limit} получилось более {cap} узлов; "
                "уменьшите диапазон индексов."
            )

    matrix_tuple = tuple(tuple(float(v) for v in row) for row in crystal_to_lab)
    return ReciprocalSpaceSnapshot(
        wavelength_A=wavelength,
        wave_number_Ainv=wave_number,
        incident_wavevector_lab_Ainv=_readonly_vector(incident, "ki"),
        ewald_center_Ainv=_readonly_vector(ewald_center, "центр сферы Эвальда"),
        ewald_radius_Ainv=ewald_radius,
        crystal_to_lab=matrix_tuple,
        selected_hkl=selected_hkl,
        index_limit=limit,
        nodes=tuple(nodes),
    )


__all__ = [
    "SCENE_EWALD_RELATIVE_TOLERANCE",
    "DEFAULT_INDEX_LIMIT",
    "MAX_INDEX_LIMIT",
    "DEFAULT_MAX_NODES",
    "ReciprocalLatticeNode",
    "ReciprocalSpaceSnapshot",
    "build_reciprocal_space_snapshot",
]
