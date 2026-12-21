"""High-level wrapper around the pure Carvalho--Epelboin JIT kernel."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .grid import CharacteristicGrid
from .kernel import solve_riemann_kernel
from .result import RiemannResult


@dataclass(frozen=True, slots=True)
class RiemannSolver:
    grid: CharacteristicGrid
    coupling_G_per_m2: complex
    use_jit: bool = True

    def solve(
        self,
        W_cells: np.ndarray,
        *,
        metadata: dict[str, object] | None = None,
        valid_cells_mask: np.ndarray | None = None,
        valid_nodes_mask: np.ndarray | None = None,
    ) -> RiemannResult:
        values = solve_riemann_kernel(
            self.grid.n_s0,
            self.grid.n_sh,
            self.grid.p,
            self.grid.q,
            self.coupling_G_per_m2,
            W_cells,
            use_jit=self.use_jit,
        )
        return RiemannResult(
            grid=self.grid,
            values=values,
            W_cells=np.asarray(W_cells, dtype=np.complex128),
            coupling_G_per_m2=self.coupling_G_per_m2,
            metadata=metadata or {},
            valid_cells_mask=valid_cells_mask,
            valid_nodes_mask=valid_nodes_mask,
        )
