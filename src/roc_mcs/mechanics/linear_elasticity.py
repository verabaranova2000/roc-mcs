"""Coordinate-safe linear anisotropic elasticity utilities for crystal mechanics.

Conventions
-----------
* All vectors are column vectors.
* ``body_to_crystal`` maps specimen/body components to crystal-Cartesian
  components; its columns are the body axes expressed in crystal coordinates.
* The stiffness matrix uses SfePy's 3-D symmetric-tensor order
  ``[11, 22, 33, 12, 13, 23]``. Strain shear entries are engineering shears
  (``2 * epsilon_ij``); stress shear entries are physical ``sigma_ij``.
* Coordinates/displacements are in mm, stresses/stiffness in MPa (= N/mm²),
  and strain is dimensionless.

This module is independent of SfePy. It contains validated tensor and frame
operations that can be unit-tested without the FEM backend installed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Iterable, Sequence

import numpy as np

_FLOAT_EPS = 1.0e-12
_SFEPY_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_STANDARD_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def _finite_array(value, shape: tuple[int, ...], name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{name}: expected finite array with shape {shape}")
    return array


def _unit_vector(value: Iterable[float], name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name}: expected three finite components")
    norm = float(np.linalg.norm(vector))
    if norm <= _FLOAT_EPS:
        raise ValueError(f"{name}: zero vector is not allowed")
    return vector / norm


def validate_rotation_matrix(matrix, name: str = "rotation") -> np.ndarray:
    """Return a read-only proper rotation matrix (orthogonal, det +1)."""
    rotation = _finite_array(matrix, (3, 3), name).copy()
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-10, rtol=0.0):
        raise ValueError(f"{name}: matrix must be orthogonal")
    determinant = float(np.linalg.det(rotation))
    if not math.isclose(determinant, 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise ValueError(f"{name}: matrix must be a proper rotation (det=+1)")
    rotation.setflags(write=False)
    return rotation


def body_to_crystal_from_sample_orientation(orientation) -> np.ndarray:
    """Extract the existing diffraction-geometry sample→crystal transform.

    ``orientation`` is an existing ``SampleOrientation`` instance from
    ``roc_mcs.diffraction_geometry.kinematics``. Duck typing avoids importing
    the diffraction package at module import time.
    """
    matrix = getattr(orientation, "U_sample_to_crystal", None)
    if matrix is None:
        raise TypeError("orientation must expose U_sample_to_crystal")
    return validate_rotation_matrix(matrix, "SampleOrientation.U_sample_to_crystal")


def body_to_crystal_from_lab(
    crystal_to_lab,
    body_to_lab,
) -> np.ndarray:
    """Compose frames from the diffraction planner's crystal→LAB convention.

    ``crystal_to_lab`` maps crystal-Cartesian vector components to LAB.
    ``body_to_lab`` has body axes as columns expressed in LAB. Therefore
    ``body_to_crystal = crystal_to_lab.T @ body_to_lab``.
    """
    c2l = validate_rotation_matrix(crystal_to_lab, "crystal_to_lab")
    b2l = validate_rotation_matrix(body_to_lab, "body_to_lab")
    return validate_rotation_matrix(c2l.T @ b2l, "body_to_crystal")


def body_to_crystal_from_load_normal(
    outward_normal_crystal: Iterable[float],
    in_plane_reference_crystal: Iterable[float],
) -> np.ndarray:
    """Build a right-handed specimen frame with local +z along a press face.

    The supplied normal is the *outward normal of the loaded face*. Positive
    pressure then acts inward, i.e. along local -z for face ``z+``. The
    in-plane reference fixes the otherwise undetermined rotation about the
    load axis, which matters for a trigonal anisotropic crystal.
    """
    z_axis = _unit_vector(outward_normal_crystal, "outward_normal_crystal")
    reference = _unit_vector(in_plane_reference_crystal, "in_plane_reference_crystal")
    x_projected = reference - z_axis * float(np.dot(reference, z_axis))
    x_norm = float(np.linalg.norm(x_projected))
    if x_norm <= 1e-10:
        raise ValueError("in_plane_reference_crystal must not be parallel to load normal")
    x_axis = x_projected / x_norm
    y_axis = _unit_vector(np.cross(z_axis, x_axis), "derived body y axis")
    return validate_rotation_matrix(np.column_stack((x_axis, y_axis, z_axis)), "body_to_crystal")


def body_to_crystal_from_load_face_normal(
    outward_normal_crystal: Iterable[float],
    in_plane_reference_crystal: Iterable[float],
    load_face: str = "z+",
) -> np.ndarray:
    """Build a right-handed Body frame for any of the six loaded faces.

    ``outward_normal_crystal`` is the outward normal of the selected local
    face (e.g. ``x-``). The in-plane reference fixes the otherwise free roll
    about that normal. The returned matrix maps Body components to crystal
    Cartesian components.
    """
    axis, sign, _ = _face_info(load_face)
    normal = _unit_vector(outward_normal_crystal, "outward_normal_crystal")
    reference = _unit_vector(in_plane_reference_crystal, "in_plane_reference_crystal")
    projected = reference - normal * float(np.dot(reference, normal))
    norm = float(np.linalg.norm(projected))
    if norm <= 1e-10:
        raise ValueError("in_plane_reference_crystal must not be parallel to load normal")
    in_plane = projected / norm
    result = np.zeros((3, 3), dtype=np.float64)
    result[:, axis] = sign * normal
    if axis == 0:
        result[:, 1] = in_plane
        result[:, 2] = np.cross(result[:, 0], result[:, 1])
    elif axis == 1:
        result[:, 0] = in_plane
        result[:, 2] = np.cross(result[:, 0], result[:, 1])
    else:
        result[:, 0] = in_plane
        result[:, 1] = np.cross(result[:, 2], result[:, 0])
    return validate_rotation_matrix(result, "body_to_crystal")


def body_to_crystal_from_lab_load_face_normal(
    crystal_to_lab,
    outward_normal_lab: Iterable[float],
    in_plane_reference_lab: Iterable[float],
    load_face: str = "z+",
) -> np.ndarray:
    """Build Body→crystal using an outward face normal/reference in LAB."""
    c2l = validate_rotation_matrix(crystal_to_lab, "crystal_to_lab")
    body_to_lab = body_to_crystal_from_load_face_normal(
        outward_normal_lab, in_plane_reference_lab, load_face
    )
    return body_to_crystal_from_lab(c2l, body_to_lab)


def body_to_crystal_from_lab_load_normal(
    crystal_to_lab,
    outward_normal_lab: Iterable[float],
    in_plane_reference_lab: Iterable[float],
) -> np.ndarray:
    """Build ``body→crystal`` when the press normal/reference are known in LAB.

    The press-face outward normal and one in-plane reference direction are
    supplied in LAB. The latter is essential: for an anisotropic crystal a
    load normal alone does not determine the rotation about that normal.
    """
    c2l = validate_rotation_matrix(crystal_to_lab, "crystal_to_lab")
    body_to_lab = body_to_crystal_from_load_normal(
        outward_normal_lab, in_plane_reference_lab
    )
    return body_to_crystal_from_lab(c2l, body_to_lab)


def sfepy_voigt_to_tensor4(stiffness):
    """Convert SfePy 6×6 engineering-shear stiffness to ``C[i,j,k,l]``.

    SfePy uses [11,22,33,12,13,23] and doubles shear *strain* components;
    no additional factors are inserted into the stored 6×6 stiffness matrix.
    """
    matrix = _finite_array(stiffness, (6, 6), "stiffness")
    if not np.allclose(matrix, matrix.T, atol=1e-10, rtol=0.0):
        raise ValueError("stiffness must be symmetric")
    tensor = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for row, (i, j) in enumerate(_SFEPY_PAIRS):
        for column, (k, l) in enumerate(_SFEPY_PAIRS):
            value = matrix[row, column]
            for ii, jj in {(i, j), (j, i)}:
                for kk, ll in {(k, l), (l, k)}:
                    tensor[ii, jj, kk, ll] = value
    return tensor


def tensor4_to_sfepy_voigt(tensor):
    """Convert a Cartesian fourth-order tensor to SfePy's 6×6 convention."""
    c4 = _finite_array(tensor, (3, 3, 3, 3), "fourth-order stiffness")
    if not np.allclose(c4, c4.swapaxes(0, 1), atol=1e-9, rtol=0.0):
        raise ValueError("fourth-order stiffness violates minor symmetry in (i,j)")
    if not np.allclose(c4, c4.swapaxes(2, 3), atol=1e-9, rtol=0.0):
        raise ValueError("fourth-order stiffness violates minor symmetry in (k,l)")
    if not np.allclose(c4, c4.transpose(2, 3, 0, 1), atol=1e-9, rtol=0.0):
        raise ValueError("fourth-order stiffness violates major symmetry")
    matrix = np.empty((6, 6), dtype=np.float64)
    for row, (i, j) in enumerate(_SFEPY_PAIRS):
        for column, (k, l) in enumerate(_SFEPY_PAIRS):
            matrix[row, column] = c4[i, j, k, l]
    return matrix


def rotate_stiffness_to_body(stiffness_crystal, body_to_crystal) -> np.ndarray:
    """Rotate C_ijkl from crystal Cartesian to specimen/body coordinates.

    If ``U`` maps body components to crystal components, vectors map back via
    ``R = U.T``. All four indices of C are rotated with that same R.
    """
    U = validate_rotation_matrix(body_to_crystal, "body_to_crystal")
    c4_crystal = sfepy_voigt_to_tensor4(stiffness_crystal)
    R = U.T
    c4_body = np.einsum(
        "ai,bj,ck,dl,ijkl->abcd", R, R, R, R, c4_crystal, optimize=True
    )
    result = tensor4_to_sfepy_voigt(c4_body)
    validate_stiffness_matrix(result, "rotated stiffness")
    result.setflags(write=False)
    return result


def validate_stiffness_matrix(stiffness, name: str = "stiffness") -> np.ndarray:
    """Require symmetric positive-definite 6×6 elastic stiffness in MPa."""
    matrix = _finite_array(stiffness, (6, 6), name)
    if not np.allclose(matrix, matrix.T, atol=1e-9, rtol=0.0):
        raise ValueError(f"{name}: matrix must be symmetric")
    eigenvalues = np.linalg.eigvalsh(matrix)
    if not np.isfinite(eigenvalues).all() or float(eigenvalues[0]) <= 0.0:
        raise ValueError(f"{name}: matrix must be positive definite; min eigenvalue={eigenvalues[0]:.6g}")
    return matrix


def alpha_quartz_stiffness_aip2006_MPa() -> np.ndarray:
    """α-quartz stiffness dataset reported at 30 °C at constant electric field (C^E).

    Source: J. Appl. Phys. 100, 053511 (2006), DOI 10.1063/1.2335684.
    Values are GPa; C66=(C11-C12)/2. The standard trigonal matrix below is
    initially in [11,22,33,23,13,12], then reordered for SfePy.

    This pure-mechanical use of C^E represents the E=0 electrical condition;
    it is not an open-circuit electromechanical model. Check the source's exact
    right-handed Cartesian axes and shear-sign convention before quantitative
    use, especially the sign of C14. The metric-only quartz entry does not
    specify an elastic coordinate convention or piezoelectric polarity.
    """
    c11, c12, c13 = 86.76, 6.868, 11.85
    c14, c33, c44 = -18.02, 105.5, 58.14
    c66 = 0.5 * (c11 - c12)
    standard_gpa = np.array([
        [c11, c12, c13, c14, 0.0, 0.0],
        [c12, c11, c13, -c14, 0.0, 0.0],
        [c13, c13, c33, 0.0, 0.0, 0.0],
        [c14, -c14, 0.0, c44, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, c44, c14],
        [0.0, 0.0, 0.0, 0.0, c14, c66],
    ], dtype=np.float64)
    permutation = (0, 1, 2, 5, 4, 3)  # standard Voigt -> SfePy order
    result = 1000.0 * standard_gpa[np.ix_(permutation, permutation)]
    validate_stiffness_matrix(result, "alpha-quartz stiffness")
    result.setflags(write=False)
    return result


def alpha_quartz_stiffness_legacy_notebook_MPa() -> np.ndarray:
    """Compatibility stiffness values used by the earlier pressure notebook.

    These rounded values are kept available for reproducibility, not used as
    the default material dataset. They are in GPa before conversion to MPa.
    """
    c11, c12, c13 = 87.2, 7.2, 11.9
    c14, c33, c44, c66 = -17.8, 105.5, 58.7, 40.0
    standard_gpa = np.array([
        [c11, c12, c13, c14, 0.0, 0.0],
        [c12, c11, c13, -c14, 0.0, 0.0],
        [c13, c13, c33, 0.0, 0.0, 0.0],
        [c14, -c14, 0.0, c44, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, c44, c14],
        [0.0, 0.0, 0.0, 0.0, c14, c66],
    ], dtype=np.float64)
    permutation = (0, 1, 2, 5, 4, 3)
    result = 1000.0 * standard_gpa[np.ix_(permutation, permutation)]
    validate_stiffness_matrix(result, "legacy alpha-quartz stiffness")
    result.setflags(write=False)
    return result


def _face_info(face: str) -> tuple[int, int, str]:
    value = str(face).strip().lower()
    if len(value) != 2 or value[0] not in "xyz" or value[1] not in "+-":
        raise ValueError("face must be one of x+, x-, y+, y-, z+, z-")
    axis = "xyz".index(value[0])
    sign = 1 if value[1] == "+" else -1
    return axis, sign, value


@dataclass(frozen=True, slots=True, eq=False)
class BlockCompressionConfig:
    """Static linear-elastic block model with uniform normal pressure.

    The specimen is a rectangular parallelepiped in its local body frame.
    Uniform pressure acts on one complete planar face, normal to that face.
    The opposite face is frictionlessly supported in its normal direction;
    three point constraints only remove remaining rigid-body modes.
    """

    dimensions_mm: tuple[float, float, float] = (1.5, 9.0, 15.0)
    mesh_shape: tuple[int, int, int] = (7, 19, 31)
    pressure_MPa: float = 10.0
    load_face: str = "z+"
    support_mode: str = "frictionless"
    body_to_crystal: np.ndarray = field(default_factory=lambda: np.eye(3))
    stiffness_crystal_MPa: np.ndarray = field(default_factory=alpha_quartz_stiffness_aip2006_MPa)
    material_name: str = "alpha_quartz_AIP2006_30C"

    def __post_init__(self) -> None:
        dims = tuple(float(v) for v in self.dimensions_mm)
        if len(dims) != 3 or not all(math.isfinite(v) and v > 0.0 for v in dims):
            raise ValueError("dimensions_mm must contain three finite positive lengths")
        shape_raw = tuple(self.mesh_shape)
        if len(shape_raw) != 3 or any(
            isinstance(v, (bool, np.bool_)) or int(v) != v or int(v) < 2
            for v in shape_raw
        ):
            raise ValueError("mesh_shape must contain three integers >= 2 (node counts)")
        shape = tuple(int(v) for v in shape_raw)
        pressure = float(self.pressure_MPa)
        if not math.isfinite(pressure) or pressure <= 0.0:
            raise ValueError("pressure_MPa must be finite and > 0 (compressive magnitude)")
        _, _, face = _face_info(self.load_face)
        support_mode = str(self.support_mode).strip().lower()
        if support_mode not in {"frictionless", "clamped"}:
            raise ValueError("support_mode must be 'frictionless' or 'clamped'")
        U = validate_rotation_matrix(self.body_to_crystal, "body_to_crystal")
        D = validate_stiffness_matrix(self.stiffness_crystal_MPa, "stiffness_crystal_MPa").copy()
        D.setflags(write=False)
        object.__setattr__(self, "dimensions_mm", dims)
        object.__setattr__(self, "mesh_shape", shape)
        object.__setattr__(self, "pressure_MPa", pressure)
        object.__setattr__(self, "load_face", face)
        object.__setattr__(self, "support_mode", support_mode)
        object.__setattr__(self, "body_to_crystal", U)
        object.__setattr__(self, "stiffness_crystal_MPa", D)
        object.__setattr__(self, "material_name", str(self.material_name))

    @property
    def stiffness_body_MPa(self) -> np.ndarray:
        return rotate_stiffness_to_body(self.stiffness_crystal_MPa, self.body_to_crystal)

    @property
    def load_axis_index(self) -> int:
        return _face_info(self.load_face)[0]

    @property
    def load_face_sign(self) -> int:
        return _face_info(self.load_face)[1]

    @property
    def support_face(self) -> str:
        axis, sign, _ = _face_info(self.load_face)
        return "xyz"[axis] + ("-" if sign > 0 else "+")

    @property
    def loaded_area_mm2(self) -> float:
        axis = self.load_axis_index
        return float(np.prod([self.dimensions_mm[i] for i in range(3) if i != axis]))

    @property
    def resultant_force_body_N(self) -> np.ndarray:
        # MPa * mm² = N; inward traction is minus outward face normal.
        result = np.zeros(3, dtype=np.float64)
        result[self.load_axis_index] = -self.pressure_MPa * self.load_face_sign * self.loaded_area_mm2
        return result

    @property
    def resultant_force_crystal_N(self) -> np.ndarray:
        return self.body_to_crystal @ self.resultant_force_body_N

    def to_metadata(self) -> dict:
        return {
            "dimensions_mm": list(self.dimensions_mm),
            "mesh_shape_nodes": list(self.mesh_shape),
            "pressure_MPa": self.pressure_MPa,
            "load_face": self.load_face,
            "support_face": self.support_face,
            "support_mode": self.support_mode,
            "loaded_area_mm2": self.loaded_area_mm2,
            "resultant_force_body_N": self.resultant_force_body_N.tolist(),
            "resultant_force_crystal_N": self.resultant_force_crystal_N.tolist(),
            "body_to_crystal": self.body_to_crystal.tolist(),
            "stiffness_body_MPa": self.stiffness_body_MPa.tolist(),
            "material_name": self.material_name,
            "units": {"length": "mm", "stress": "MPa = N/mm²", "force": "N", "strain": "dimensionless"},
        }


def config_from_dict(data: dict) -> BlockCompressionConfig:
    """Build a validated model config from the documented JSON structure."""
    if not isinstance(data, dict):
        raise TypeError("configuration root must be a JSON object")
    geometry = data.get("geometry", {})
    loading = data.get("loading", {})
    orientation = data.get("orientation", {})
    material = data.get("material", {})
    material_id = material.get("model", "alpha_quartz_AIP2006_30C")
    if material_id == "alpha_quartz_AIP2006_30C":
        stiffness = alpha_quartz_stiffness_aip2006_MPa()
    elif material_id == "alpha_quartz_legacy_notebook":
        stiffness = alpha_quartz_stiffness_legacy_notebook_MPa()
    elif "stiffness_crystal_MPa" in material:
        stiffness = np.asarray(material["stiffness_crystal_MPa"], dtype=np.float64)
    else:
        raise ValueError(f"Unknown material model {material_id!r}; provide stiffness_crystal_MPa for a custom material")
    return BlockCompressionConfig(
        dimensions_mm=tuple(geometry.get("dimensions_mm", (1.5, 9.0, 15.0))),
        mesh_shape=tuple(geometry.get("mesh_shape", (7, 19, 31))),
        pressure_MPa=loading.get("pressure_MPa", 10.0),
        load_face=loading.get("face", "z+"),
        support_mode=data.get("boundary_conditions", {}).get("support_mode", "frictionless"),
        body_to_crystal=np.asarray(orientation.get("body_to_crystal", np.eye(3)), dtype=np.float64),
        stiffness_crystal_MPa=stiffness,
        material_name=str(material.get("name", material_id)),
    )


def load_config_json(path) -> BlockCompressionConfig:
    import json
    from pathlib import Path

    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read FEM configuration {source}: {exc}") from exc
    return config_from_dict(payload)


__all__ = [
    "BlockCompressionConfig", "alpha_quartz_stiffness_aip2006_MPa",
    "alpha_quartz_stiffness_legacy_notebook_MPa",
    "body_to_crystal_from_lab", "body_to_crystal_from_lab_load_normal",
    "body_to_crystal_from_lab_load_face_normal", "body_to_crystal_from_load_face_normal",
    "body_to_crystal_from_load_normal",
    "body_to_crystal_from_sample_orientation", "config_from_dict",
    "load_config_json", "rotate_stiffness_to_body", "sfepy_voigt_to_tensor4",
    "tensor4_to_sfepy_voigt", "validate_rotation_matrix", "validate_stiffness_matrix",
]
