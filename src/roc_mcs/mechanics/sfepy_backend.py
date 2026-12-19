"""SfePy adapter for a 3-D anisotropic rectangular-block compression problem.

SfePy is imported lazily so the pure constitutive/orientation layer remains
usable and testable in environments where SfePy is not installed.
"""
from __future__ import annotations

from pathlib import Path
import math
import numpy as np

from .linear_elasticity import BlockCompressionConfig
from . import sfepy_runtime_anchor


def _coordinate_name(axis: int) -> str:
    return "xyz"[axis]


def _coordinate_query(point: np.ndarray, eps: float) -> str:
    terms = []
    for axis, value in enumerate(point):
        coord = _coordinate_name(axis)
        terms.append(f"({coord} > {value - eps:.14g}) & ({coord} < {value + eps:.14g})")
    return "vertices in " + " & ".join(terms)


def build_region_and_bc_definitions(config: BlockCompressionConfig) -> tuple[dict, dict]:
    """Build explicit SfePy region and EBC declarations for any loaded face."""
    axis = config.load_axis_index
    sign = config.load_face_sign
    support_sign = -sign
    dims = np.asarray(config.dimensions_mm, dtype=np.float64)
    half = 0.5 * dims
    eps = max(float(np.max(dims)) * 1e-9, 1e-10)
    coordinate = _coordinate_name(axis)
    load_value = sign * half[axis]
    support_value = support_sign * half[axis]
    load_expr = f"vertices in ({coordinate} {'>' if sign > 0 else '<'} {load_value - sign * eps:.14g})"
    support_expr = f"vertices in ({coordinate} {'>' if support_sign > 0 else '<'} {support_value - support_sign * eps:.14g})"

    free_axes = [index for index in range(3) if index != axis]
    anchor0 = np.zeros(3, dtype=np.float64)
    anchor0[axis] = support_value
    anchor0[free_axes[0]] = -half[free_axes[0]]
    anchor0[free_axes[1]] = -half[free_axes[1]]
    anchor1 = anchor0.copy()
    anchor1[free_axes[0]] = half[free_axes[0]]

    regions = {
        "Omega": "all",
        "LoadFace": (load_expr, "facet"),
        "SupportFace": (support_expr, "facet"),
        "Anchor0": (_coordinate_query(anchor0, eps), "vertex"),
        "Anchor1": (_coordinate_query(anchor1, eps), "vertex"),
    }
    if config.support_mode == "clamped":
        # Fully clamped support face: all three displacement components vanish.
        ebcs = {
            "clamped_support": (
                "SupportFace", {"u.0": 0.0, "u.1": 0.0, "u.2": 0.0},
            ),
        }
    else:
        # Frictionless platen idealization: only normal displacement is fixed
        # across the support face; three point constraints remove the remaining
        # rigid translation/rotation modes without locking lateral expansion.
        ebcs = {
            "support_normal_only": ("SupportFace", {f"u.{axis}": 0.0}),
            "remove_body_translation": (
                "Anchor0",
                {f"u.{free_axes[0]}": 0.0, f"u.{free_axes[1]}": 0.0},
            ),
            "remove_body_spin": ("Anchor1", {f"u.{free_axes[1]}": 0.0}),
        }
    return regions, ebcs


def _make_sfepy_function_module():
    """Return a real, importable module used only as SfePy's path anchor.

    SfePy's Problem.from_conf() derives a base directory from
    ``conf.funmod.__file__``. The module used for this purpose must be safe if
    SfePy loads that file outside its package context. In particular, it must
    not contain relative imports. Runtime callbacks are passed directly as
    callables in the ProblemConf data, so they do not need to live in this
    anchor module.
    """
    return sfepy_runtime_anchor


_LINEAR_SOLVERS = {
    "ls.scipy_superlu",
    "ls.auto_direct",
    "ls.scipy_umfpack",
    "ls.mumps",
}


def validate_linear_solver(name: str) -> str:
    """Validate the explicit SfePy direct-solver identifier."""
    value = str(name).strip()
    if value not in _LINEAR_SOLVERS:
        raise ValueError(
            f"Unsupported SfePy linear solver {value!r}; choose one of "
            f"{', '.join(sorted(_LINEAR_SOLVERS))}."
        )
    return value




def element_average_strain_energy_density(stress_qp, strain_qp, n_cells: int) -> np.ndarray:
    """Compute per-element mean strain-energy density from SfePy QP fields.

    SfePy stores stress and its energetically conjugate engineering-strain
    vector in [11, 22, 33, 12, 13, 23] order. Their six-vector dot product
    equals the tensor contraction sigma:epsilon (no extra shear factor).
    The structured block mesh is affine per hex and uses the order-2 tensor
    product Gauss rule, whose quadrature weights are equal; averaging the QP
    energy values therefore gives the exact volume average for these cells.
    """
    n_cells = int(n_cells)
    if n_cells <= 0:
        raise ValueError("n_cells must be positive")

    def reshape(values, name):
        array = np.asarray(values, dtype=np.float64)
        if array.size == 0 or array.size % (n_cells * 6):
            raise ValueError(
                f"{name} quadrature data must contain n_cells × n_qp × 6 values; "
                f"received shape {array.shape}."
            )
        result = array.reshape(n_cells, -1, 6)
        if result.shape[1] == 0 or not np.isfinite(result).all():
            raise ValueError(f"{name} quadrature data are empty or non-finite")
        return result

    stress = reshape(stress_qp, "stress")
    strain = reshape(strain_qp, "strain")
    if stress.shape != strain.shape:
        raise ValueError(
            f"Stress and strain quadrature shapes differ: {stress.shape} vs {strain.shape}."
        )
    energy_qp = 0.5 * np.einsum("eqi,eqi->eq", stress, strain)
    energy_average = np.mean(energy_qp, axis=1)
    if not np.isfinite(energy_average).all():
        raise ValueError("Non-finite element strain-energy density was computed")
    return energy_average


def solve_block_compression(
    config: BlockCompressionConfig,
    output_dir,
    *,
    verbose: bool = True,
    linear_solver: str = "ls.scipy_superlu",
) -> Path:
    """Assemble, solve and write a SfePy VTK result; return the newest VTK path."""
    try:
        from sfepy.base.conf import ProblemConf, get_standard_keywords
        from sfepy.discrete import Problem
        from sfepy.discrete.fem.meshio import UserMeshIO
        from sfepy.mesh.mesh_generators import gen_block_mesh
        from sfepy.base.base import Struct
    except ImportError as exc:
        raise RuntimeError(
            "SfePy backend is unavailable. Run this launcher with the Python environment "
            "where SfePy is installed (the same environment used for your previous FEM run)."
        ) from exc

    linear_solver = validate_linear_solver(linear_solver)
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    regions, ebcs = build_region_and_bc_definitions(config)
    dimensions = np.asarray(config.dimensions_mm, dtype=np.float64)
    shape = np.asarray(config.mesh_shape, dtype=np.int32)
    centre = np.zeros(3, dtype=np.float64)
    stiffness_body = np.asarray(config.stiffness_body_MPa, dtype=np.float64)
    pressure = float(config.pressure_MPa)

    def mesh_hook(mesh, mode):
        if mode == "read":
            return gen_block_mesh(
                dimensions, shape, centre,
                name="anisotropic_crystal_block", verbose=False,
            )

    def pressure_load(ts, coors, mode=None, **kwargs):
        if mode == "qp":
            return {"val": np.full((coors.shape[0], 1, 1), pressure, dtype=np.float64)}

    def post_process(out, problem, state, extend=False):
        strain = problem.evaluate(
            "ev_cauchy_strain.i.Omega(u)", mode="el_avg", verbose=False,
        )
        stress = problem.evaluate(
            "ev_cauchy_stress.i.Omega(quartz.D, u)",
            mode="el_avg", verbose=False, copy_materials=False,
        )
        # Compute strain energy at integration points before averaging. The
        # product of element-averaged stress and strain is not, in general,
        # the same as the volume-average of the local energy density.
        strain_qp = problem.evaluate(
            "ev_cauchy_strain.i.Omega(u)", mode="qp", verbose=False,
        )
        stress_qp = problem.evaluate(
            "ev_cauchy_stress.i.Omega(quartz.D, u)", mode="qp",
            verbose=False, copy_materials=False,
        )
        energy_density = element_average_strain_energy_density(
            stress_qp, strain_qp, problem.domain.mesh.n_el,
        )
        out["strain_energy_density"] = Struct(
            name="output_data", mode="cell",
            data=energy_density.reshape(-1, 1, 1, 1, 1), dofs=None,
        )
        out["cauchy_strain"] = Struct(
            name="output_data", mode="cell", data=strain, dofs=None,
        )
        out["cauchy_stress"] = Struct(
            name="output_data", mode="cell", data=stress, dofs=None,
        )
        return out

    # Keep SfePy's function-module path anchored to a dedicated standalone
    # module. Do not point __file__ at this backend: SfePy may load that path
    # as a standalone file, while this backend contains package-relative imports.
    function_module = _make_sfepy_function_module()

    conf_data = {
        "filename_mesh": UserMeshIO(mesh_hook),
        "regions": regions,
        "fields": {"displacement": ("real", 3, "Omega", 1)},
        "materials": {
            "quartz": ({"D": stiffness_body},),
            "load": (None, "pressure_load"),
        },
        "functions": {"pressure_load": (pressure_load,)},
        "variables": {
            "u": ("unknown field", "displacement", 0),
            "v": ("test field", "displacement", "u"),
        },
        "ebcs": ebcs,
        "integrals": {"i": 2},
        "equations": {
            "elasticity": (
                "dw_lin_elastic.i.Omega(quartz.D, v, u) "
                "= - dw_surface_ltr.i.LoadFace(load.val, v)"
            ),
        },
        "solvers": {
            "ls": (linear_solver, {}),
            "newton": ("nls.newton", {"i_max": 1, "eps_a": 1e-10, "eps_r": 1.0}),
        },
        "options": {
            "nls": "newton",
            "ls": "ls",
            "output_dir": str(output_path),
            "output_format": "vtk",
            # ProblemConf.get_function() accepts callables directly; this avoids
            # resolving callback names by re-importing the backend as a file.
            "post_process_hook": post_process,
        },
    }
    required, other = get_standard_keywords()
    conf = ProblemConf.from_dict(
        conf_data, function_module, required=required, other=other, verbose=False,
    )
    problem = Problem.from_conf(conf)
    problem.set_output_dir(str(output_path))
    problem.setup_default_output(conf=conf)
    problem.solve(verbose=verbose, save_results=True)

    vtk_files = sorted(
        output_path.rglob("*.vtk"), key=lambda path: path.stat().st_mtime,
    )
    if not vtk_files:
        raise RuntimeError(
            f"SfePy solve returned without a VTK file. Inspect SfePy output in {output_path}."
        )
    return vtk_files[-1]


__all__ = ["build_region_and_bc_definitions", "element_average_strain_energy_density", "solve_block_compression", "validate_linear_solver"]
