import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.kinematics import (
    build_cell_geometry, build_sample_orientation, rotation_matrix,
)
from roc_mcs.mechanics.linear_elasticity import (
    BlockCompressionConfig,
    alpha_quartz_stiffness_aip2006_MPa,
    body_to_crystal_from_lab,
    body_to_crystal_from_lab_load_normal,
    body_to_crystal_from_load_normal,
    body_to_crystal_from_sample_orientation,
    config_from_dict,
    rotate_stiffness_to_body,
    sfepy_voigt_to_tensor4,
    tensor4_to_sfepy_voigt,
)
from roc_mcs.mechanics.sfepy_backend import (
    build_region_and_bc_definitions,
    _make_sfepy_function_module,
)


def _isotropic_sfepy_stiffness(lam=20.0, mu=30.0):
    matrix = np.zeros((6, 6), dtype=float)
    matrix[:3, :3] = lam
    matrix[0, 0] += 2.0 * mu
    matrix[1, 1] += 2.0 * mu
    matrix[2, 2] += 2.0 * mu
    matrix[3, 3] = mu
    matrix[4, 4] = mu
    matrix[5, 5] = mu
    return matrix


def test_quartz_matrix_is_symmetric_positive_definite_and_has_expected_units():
    matrix = alpha_quartz_stiffness_aip2006_MPa()
    assert matrix.shape == (6, 6)
    assert np.allclose(matrix, matrix.T)
    assert np.linalg.eigvalsh(matrix).min() > 0.0
    assert matrix.max() > 1.0e4  # GPa → MPa conversion is applied.
    assert not matrix.flags.writeable


def test_sfepy_voigt_tensor4_round_trip_preserves_matrix_exactly():
    matrix = alpha_quartz_stiffness_aip2006_MPa()
    tensor = sfepy_voigt_to_tensor4(matrix)
    recovered = tensor4_to_sfepy_voigt(tensor)
    assert np.allclose(recovered, matrix, atol=1e-10, rtol=0.0)
    assert np.allclose(tensor, tensor.swapaxes(0, 1))
    assert np.allclose(tensor, tensor.swapaxes(2, 3))
    assert np.allclose(tensor, tensor.transpose(2, 3, 0, 1))


def test_identity_orientation_does_not_change_stiffness():
    matrix = alpha_quartz_stiffness_aip2006_MPa()
    rotated = rotate_stiffness_to_body(matrix, np.eye(3))
    assert np.allclose(rotated, matrix, atol=1e-9, rtol=1e-12)


def test_isotropic_stiffness_is_invariant_under_arbitrary_rotation():
    matrix = _isotropic_sfepy_stiffness()
    U = rotation_matrix((1.0, 2.0, -0.5), 37.0) @ rotation_matrix((0.2, 1.0, 2.0), -19.0)
    rotated = rotate_stiffness_to_body(matrix, U)
    assert np.allclose(rotated, matrix, atol=1e-9, rtol=1e-12)


def test_anisotropic_energy_is_invariant_under_coordinate_change():
    Cc = sfepy_voigt_to_tensor4(alpha_quartz_stiffness_aip2006_MPa())
    U = rotation_matrix((1.0, 2.0, 3.0), 23.0)
    R = U.T  # crystal -> body
    Cb = sfepy_voigt_to_tensor4(rotate_stiffness_to_body(
        alpha_quartz_stiffness_aip2006_MPa(), U
    ))
    rng = np.random.default_rng(20261219)
    eps_c = rng.normal(size=(3, 3))
    eps_c = 0.5 * (eps_c + eps_c.T)
    eps_b = R @ eps_c @ R.T
    energy_c = np.einsum("ijkl,ij,kl", Cc, eps_c, eps_c)
    energy_b = np.einsum("ijkl,ij,kl", Cb, eps_b, eps_b)
    assert energy_b == pytest.approx(energy_c, rel=1e-12, abs=1e-10)


def test_existing_sample_orientation_is_reused_without_reimplementing_geometry():
    cell = build_cell_geometry((4.9137, 4.9137, 5.4047), (90.0, 90.0, 120.0))
    orientation = build_sample_orientation(
        cell, (0, 0, 1), (1, 0, 0),
        in_plane_rotation_deg=12.0, miscut_angle_deg=3.0,
        miscut_azimuth_deg=27.0,
    )
    U = body_to_crystal_from_sample_orientation(orientation)
    assert np.allclose(U, orientation.U_sample_to_crystal)
    assert np.allclose(U.T @ U, np.eye(3), atol=1e-10)
    assert np.linalg.det(U) == pytest.approx(1.0, abs=1e-10)


def test_body_to_crystal_composition_matches_existing_planner_matrix_convention():
    crystal_to_lab = rotation_matrix((0, 0, 1), 31.0)
    body_to_crystal_expected = rotation_matrix((1, 0, 0), -17.0)
    body_to_lab = crystal_to_lab @ body_to_crystal_expected
    actual = body_to_crystal_from_lab(crystal_to_lab, body_to_lab)
    assert np.allclose(actual, body_to_crystal_expected, atol=1e-12)


def test_load_normal_builder_requires_in_plane_reference_and_builds_right_handed_basis():
    U = body_to_crystal_from_load_normal((1, 2, 3), (0, 1, 0))
    assert U[:, 2] == pytest.approx(np.array((1, 2, 3)) / np.sqrt(14.0))
    assert U.T @ U == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(U) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError, match="parallel"):
        body_to_crystal_from_load_normal((0, 0, 1), (0, 0, 2))


@pytest.mark.parametrize("bad", [np.zeros((3, 3)), np.diag((1.0, 1.0, -1.0)), np.full((3, 3), np.nan)])
def test_invalid_orientation_matrices_are_rejected(bad):
    with pytest.raises(ValueError):
        BlockCompressionConfig(body_to_crystal=bad)


def test_config_and_global_force_use_millimetres_mpa_and_newtons_consistently():
    config = BlockCompressionConfig(
        dimensions_mm=(1.5, 9.0, 15.0), mesh_shape=(5, 13, 21),
        pressure_MPa=10.0, load_face="z+",
    )
    assert config.loaded_area_mm2 == pytest.approx(13.5)
    assert config.resultant_force_body_N == pytest.approx((0.0, 0.0, -135.0))
    assert config.support_face == "z-"
    assert config.resultant_force_crystal_N == pytest.approx((0.0, 0.0, -135.0))


def test_general_face_load_support_and_anchors_are_defined_correctly():
    config = BlockCompressionConfig(
        dimensions_mm=(2.0, 3.0, 4.0), mesh_shape=(3, 3, 3),
        pressure_MPa=2.0, load_face="x-",
    )
    regions, ebcs = build_region_and_bc_definitions(config)
    assert "LoadFace" in regions and "SupportFace" in regions
    assert "x <" in regions["LoadFace"][0]
    assert "x >" in regions["SupportFace"][0]
    assert ebcs["support_normal_only"][1] == {"u.0": 0.0}
    assert ebcs["remove_body_translation"][1] == {"u.1": 0.0, "u.2": 0.0}
    assert ebcs["remove_body_spin"][1] == {"u.2": 0.0}
    assert config.resultant_force_body_N == pytest.approx((24.0, 0.0, 0.0))


def test_config_from_dict_supports_custom_stiffness_without_mutating_sources():
    custom = _isotropic_sfepy_stiffness(10.0, 15.0)
    data = {
        "geometry": {"dimensions_mm": [2.0, 3.0, 4.0], "mesh_shape": [3, 4, 5]},
        "loading": {"face": "y+", "pressure_MPa": 4.0},
        "orientation": {"body_to_crystal": np.eye(3).tolist()},
        "material": {"model": "custom", "stiffness_crystal_MPa": custom.tolist()},
    }
    config = config_from_dict(data)
    assert config.dimensions_mm == (2.0, 3.0, 4.0)
    assert config.load_face == "y+"
    assert config.pressure_MPa == 4.0
    assert np.allclose(config.stiffness_crystal_MPa, custom)
    with pytest.raises(ValueError):
        config_from_dict({"material": {"model": "not-registered"}})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dimensions_mm": (1.0, 0.0, 1.0)},
        {"mesh_shape": (1, 4, 4)},
        {"pressure_MPa": 0.0},
        {"load_face": "diagonal"},
        {"stiffness_crystal_MPa": np.zeros((6, 6))},
    ],
)
def test_invalid_model_configs_fail_fast(kwargs):
    with pytest.raises(ValueError):
        BlockCompressionConfig(**kwargs)


def test_lab_pressure_normal_and_in_plane_reference_compose_to_crystal_frame():
    crystal_to_lab = rotation_matrix((0.3, -0.5, 1.0), 41.0)
    normal_lab = np.array((0.2, 0.4, 0.8), dtype=float)
    reference_lab = np.array((1.0, 0.0, 0.0), dtype=float)
    actual = body_to_crystal_from_lab_load_normal(
        crystal_to_lab, normal_lab, reference_lab
    )
    normal_crystal = crystal_to_lab.T @ (normal_lab / np.linalg.norm(normal_lab))
    assert actual[:, 2] == pytest.approx(normal_crystal, abs=1e-12)
    assert actual.T @ actual == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(actual) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "face,axis,sign,area,force",
    [
        ("x+", 0, 1, 12.0, (-24.0, 0.0, 0.0)),
        ("x-", 0, -1, 12.0, (24.0, 0.0, 0.0)),
        ("y+", 1, 1, 8.0, (0.0, -16.0, 0.0)),
        ("y-", 1, -1, 8.0, (0.0, 16.0, 0.0)),
        ("z+", 2, 1, 6.0, (0.0, 0.0, -12.0)),
        ("z-", 2, -1, 6.0, (0.0, 0.0, 12.0)),
    ],
)
def test_all_six_faces_have_correct_area_force_and_support(face, axis, sign, area, force):
    config = BlockCompressionConfig(
        dimensions_mm=(2.0, 3.0, 4.0), mesh_shape=(3, 3, 3),
        pressure_MPa=2.0, load_face=face,
    )
    assert config.load_axis_index == axis
    assert config.load_face_sign == sign
    assert config.loaded_area_mm2 == pytest.approx(area)
    assert config.resultant_force_body_N == pytest.approx(force)
    assert config.support_face == "xyz"[axis] + ("-" if sign > 0 else "+")



def test_sfepy_function_module_is_a_dedicated_standalone_anchor():
    from pathlib import Path
    import runpy

    from roc_mcs.mechanics import sfepy_runtime_anchor
    from roc_mcs.mechanics import sfepy_backend

    anchor = sfepy_backend._make_sfepy_function_module()
    assert anchor is sfepy_runtime_anchor
    assert Path(anchor.__file__).name == "sfepy_runtime_anchor.py"
    assert Path(anchor.__file__).parent == Path(sfepy_backend.__file__).parent

    # SfePy can treat conf.funmod.__file__ as a stand-alone Python file.
    # This file must therefore be executable without package context.
    namespace = runpy.run_path(anchor.__file__)
    assert namespace["__doc__"] is not None


def test_sfepy_backend_module_is_not_used_as_sfe_py_runtime_anchor():
    from pathlib import Path
    from roc_mcs.mechanics import sfepy_backend

    anchor = sfepy_backend._make_sfepy_function_module()
    assert Path(anchor.__file__).resolve() != Path(sfepy_backend.__file__).resolve()
