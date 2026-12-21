"""Validated characteristic grid for the Carvalho--Epelboin Riemann solver.

All lengths are SI metres. ``n_s0`` and ``n_sh`` count cells; the returned
Riemann array is located at grid nodes and therefore has shape
``(n_s0 + 1, n_sh + 1)``. The deformation coefficient is cell-centred and
has shape ``(n_s0, n_sh)``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True, slots=True)
class CharacteristicGrid:
    n_s0: int
    n_sh: int
    p: float
    q: float

    def __post_init__(self) -> None:
        if isinstance(self.n_s0, bool) or int(self.n_s0) != self.n_s0 or self.n_s0 < 1:
            raise ValueError("n_s0 must be a positive integer number of cells")
        if isinstance(self.n_sh, bool) or int(self.n_sh) != self.n_sh or self.n_sh < 1:
            raise ValueError("n_sh must be a positive integer number of cells")
        if not math.isfinite(float(self.p)) or self.p <= 0.0:
            raise ValueError("p must be a finite positive length in metres")
        if not math.isfinite(float(self.q)) or self.q <= 0.0:
            raise ValueError("q must be a finite positive length in metres")

    @classmethod
    def from_extents(
        cls,
        max_s0: float,
        max_sh: float,
        n_s0: int,
        n_sh: int,
    ) -> "CharacteristicGrid":
        """Create a grid whose last nodes coincide exactly with both extents."""
        if not math.isfinite(max_s0) or max_s0 <= 0:
            raise ValueError("max_s0 must be finite and positive")
        if not math.isfinite(max_sh) or max_sh <= 0:
            raise ValueError("max_sh must be finite and positive")
        return cls(n_s0=n_s0, n_sh=n_sh, p=max_s0 / n_s0, q=max_sh / n_sh)

    @property
    def shape_nodes(self) -> tuple[int, int]:
        return self.n_s0 + 1, self.n_sh + 1

    @property
    def shape_cells(self) -> tuple[int, int]:
        return self.n_s0, self.n_sh

    @property
    def max_s0(self) -> float:
        return self.n_s0 * self.p

    @property
    def max_sh(self) -> float:
        return self.n_sh * self.q

    @property
    def s0_nodes(self) -> np.ndarray:
        return np.arange(self.n_s0 + 1, dtype=np.float64) * self.p

    @property
    def sh_nodes(self) -> np.ndarray:
        return np.arange(self.n_sh + 1, dtype=np.float64) * self.q

    @property
    def s0_centers(self) -> np.ndarray:
        return (np.arange(self.n_s0, dtype=np.float64) + 0.5) * self.p

    @property
    def sh_centers(self) -> np.ndarray:
        return (np.arange(self.n_sh, dtype=np.float64) + 0.5) * self.q

    def summary(self) -> dict[str, object]:
        return {
            "n_s0": self.n_s0,
            "n_sh": self.n_sh,
            "p_m": self.p,
            "q_m": self.q,
            "max_s0_m": self.max_s0,
            "max_sh_m": self.max_sh,
            "shape_nodes": self.shape_nodes,
            "shape_cells": self.shape_cells,
        }
