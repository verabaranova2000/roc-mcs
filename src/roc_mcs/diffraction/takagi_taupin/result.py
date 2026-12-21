"""Typed results. A Riemann-function map is not mislabeled as detector intensity."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from .grid import CharacteristicGrid


@dataclass(frozen=True, slots=True)
class RiemannResult:
    grid: CharacteristicGrid
    values: np.ndarray
    W_cells: np.ndarray
    coupling_G_per_m2: complex
    metadata: dict[str, object]
    valid_cells_mask: np.ndarray | None = None
    valid_nodes_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.complex128)
        W = np.asarray(self.W_cells, dtype=np.complex128)
        if values.shape != self.grid.shape_nodes:
            raise ValueError(f"Riemann values must have shape {self.grid.shape_nodes}, got {values.shape}")
        if W.shape != self.grid.shape_cells:
            raise ValueError(f"W_cells must have shape {self.grid.shape_cells}, got {W.shape}")
        if not np.isfinite(values.real).all() or not np.isfinite(values.imag).all():
            raise ValueError("Riemann values contain NaN/Inf")
        if not np.isfinite(W.real).all() or not np.isfinite(W.imag).all():
            raise ValueError("W_cells contain NaN/Inf")
        cell_mask = (np.ones(self.grid.shape_cells, dtype=bool)
                     if self.valid_cells_mask is None else np.asarray(self.valid_cells_mask, dtype=bool))
        node_mask = (np.ones(self.grid.shape_nodes, dtype=bool)
                     if self.valid_nodes_mask is None else np.asarray(self.valid_nodes_mask, dtype=bool))
        if cell_mask.shape != self.grid.shape_cells:
            raise ValueError(f"valid_cells_mask must have shape {self.grid.shape_cells}")
        if node_mask.shape != self.grid.shape_nodes:
            raise ValueError(f"valid_nodes_mask must have shape {self.grid.shape_nodes}")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "W_cells", W)
        object.__setattr__(self, "valid_cells_mask", cell_mask.copy())
        object.__setattr__(self, "valid_nodes_mask", node_mask.copy())
        object.__setattr__(self, "metadata", dict(self.metadata))

    def save_npz(self, path: str | Path) -> Path:
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        meta = dict(self.metadata)
        meta.update({
            "result_kind": "carvalho_epelboin_riemann_function",
            "warning": "This is the Riemann kernel v(P,Q), not a detector intensity map.",
            "grid": self.grid.summary(),
            "coupling_G_per_m2": [complex(self.coupling_G_per_m2).real, complex(self.coupling_G_per_m2).imag],
        })
        np.savez_compressed(
            target,
            s0_nodes_m=self.grid.s0_nodes,
            sh_nodes_m=self.grid.sh_nodes,
            s0_cells_m=self.grid.s0_centers,
            sh_cells_m=self.grid.sh_centers,
            riemann=self.values,
            W_cells=self.W_cells,
            valid_cells_mask=self.valid_cells_mask,
            valid_nodes_mask=self.valid_nodes_mask,
            metadata_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
        )
        return target


def point_source_exit_amplitude(
    riemann_values: np.ndarray,
    displacement_exit_m: np.ndarray,
    displacement_source_m: np.ndarray,
    H_angular_per_m: np.ndarray,
    point_source_F: complex,
) -> np.ndarray:
    """Carvalho--Epelboin point-source field on the crystal exit surface.

    Implements Eq. (2): F exp[-i H·(u(P)-u(Q))] v(P,Q), with H=2*pi*h.
    Output is an amplitude per the normalization used for the point source;
    source intensity/line measure and detector propagation are separate.
    """
    v = np.asarray(riemann_values, dtype=np.complex128)
    uP = np.asarray(displacement_exit_m, dtype=np.float64)
    uQ = np.asarray(displacement_source_m, dtype=np.float64)
    H = np.asarray(H_angular_per_m, dtype=np.float64)
    if H.shape != (3,) or not np.isfinite(H).all():
        raise ValueError("H_angular_per_m must be a finite 3-vector")
    if uP.shape != v.shape + (3,) or uQ.shape not in {(3,), v.shape + (3,)}:
        raise ValueError("displacement arrays must be (N,3) for v.shape=(N,) or one source (3,)")
    if not np.isfinite(uP).all() or not np.isfinite(uQ).all():
        raise ValueError("displacements must be finite and expressed in metres")
    phase = np.einsum("i,...i->...", H, uP - uQ)
    return complex(point_source_F) * np.exp(-1j * phase) * v


def incoherent_source_intensity(
    source_amplitudes: np.ndarray,
    source_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Sum intensities, not amplitudes, for mutually incoherent point sources."""
    amplitudes = np.asarray(source_amplitudes, dtype=np.complex128)
    if amplitudes.ndim < 2:
        raise ValueError("source_amplitudes must have shape (n_sources, ...)")
    if not np.isfinite(amplitudes.real).all() or not np.isfinite(amplitudes.imag).all():
        raise ValueError("source_amplitudes contain NaN/Inf")
    if source_weights is None:
        weights = np.ones(amplitudes.shape[0], dtype=np.float64)
    else:
        weights = np.asarray(source_weights, dtype=np.float64)
    if weights.shape != (amplitudes.shape[0],) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("source_weights must be finite, nonnegative, one per source")
    return np.tensordot(weights, np.abs(amplitudes) ** 2, axes=(0, 0))
