import math

import numpy as np
import pytest

from roc_mcs.theory.crystals import get_crystal_model
from roc_mcs.diffraction_geometry import (
    MotorAxis, apply_motor_angles, assess_surface_path, build_cell_geometry,
    build_sample_orientation, build_sample_surface_frame, build_surface_orientation, calculate_geometry,
    rotation_matrix, solve_motor_angles,
)


def test_general_cell_reciprocal_basis_is_dual_to_direct_basis():
    cell = build_cell_geometry((4.1, 5.2, 6.3), (78.0, 96.0, 108.0))
    assert np.allclose(cell.direct_basis_A.T @ cell.reciprocal_basis_Ainv, 2 * math.pi * np.eye(3), atol=1e-11)
    assert np.linalg.det(cell.direct_basis_A) > 0


def test_cubic_d_spacing_and_bragg_ewald_condition():
    a = 5.4635
    cell = build_cell_geometry((a, a, a), (90, 90, 90))
    assert cell.d_spacing_A((2, 2, 0)) == pytest.approx(a / math.sqrt(8), rel=1e-13)
    result = calculate_geometry(cell, (2, 2, 0), 0.7093)
    assert result.ewald_satisfied
    assert result.q_magnitude_Ainv == pytest.approx(result.g_magnitude_Ainv, rel=1e-12)
    assert result.two_theta_bragg_deg == pytest.approx(21.15910628556522, rel=1e-12)


def test_surface_orientation_maps_surface_normal_and_in_plane_direction():
    cell = build_cell_geometry((4.9, 4.9, 5.4), (90, 90, 120))
    orientation, basis = build_surface_orientation(cell, (0, 0, 1), (1, 0, 0), (-1, 0, 0), 25.0)
    assert np.allclose(orientation @ cell.plane_normal((0, 0, 1)), (-1, 0, 0), atol=1e-12)
    assert np.allclose(orientation @ basis[:, 0], (0, math.cos(math.radians(25)), -math.sin(math.radians(25))), atol=1e-12)
    assert np.linalg.det(orientation) == pytest.approx(1.0, abs=1e-12)


def test_non_in_plane_direction_is_rejected():
    cell = build_cell_geometry((5, 5, 7), (90, 90, 120))
    with pytest.raises(ValueError, match="лежать в плоскости"):
        build_surface_orientation(cell, (0, 0, 1), (1, 0, 1))


def test_motor_inverse_problem_recovers_a_reachable_orientation():
    cell = build_cell_geometry((5.4635, 5.4635, 5.4635), (90, 90, 90))
    hkl = (2, 2, 0)
    orientation0, _ = build_surface_orientation(cell, (0, 0, 1), (1, 0, 0), (-1, 0, 0), 0.0)
    motors = (MotorAxis("omega", (0, 0, 1), "lab", -180, 180, 0), MotorAxis("chi", (1, 0, 0), "lab", -90, 90, 0))
    target = apply_motor_angles(orientation0, motors, (17.0, 31.0)) @ cell.reciprocal_vector(hkl)
    solution = solve_motor_angles(orientation0, cell.reciprocal_vector(hkl), target, motors, 1e-5, np.eye(3))
    assert solution.orientation_reachable
    calculated = apply_motor_angles(orientation0, motors, solution.angles_deg, np.eye(3)) @ cell.reciprocal_vector(hkl)
    angle = math.degrees(math.atan2(np.linalg.norm(np.cross(calculated, target)), np.dot(calculated, target)))
    assert angle < 1e-5


def test_surface_path_checks_reflection_and_transmission_sides():
    incident = np.array((1.0, 0.0, 0.0))
    reflected = np.array((-0.8, 0.6, 0.0))
    transmitted = np.array((0.8, 0.6, 0.0))
    normal = np.array((-1.0, 0.0, 0.0))
    assert assess_surface_path(incident, reflected, normal, "reflection").compatible
    assert assess_surface_path(incident, transmitted, normal, "transmission").compatible
    assert not assess_surface_path(incident, transmitted, normal, "reflection").compatible
    automatic = assess_surface_path(incident, transmitted, normal, "auto")
    assert automatic.compatible and "проходная геометрия" in automatic.message


def test_invalid_surface_normal_is_rejected_for_incident_side():
    result = assess_surface_path((1, 0, 0), (0, 1, 0), (1, 0, 0), "transmission")
    assert not result.compatible
    assert "разверните нормаль" in result.message


def test_sample_motor_axes_are_expressed_in_mount_basis_not_crystal_cartesian_basis():
    cell = build_cell_geometry((5.0, 6.0, 7.0), (90, 90, 90))
    orientation, basis = build_surface_orientation(cell, (1, 0, 1), (0, 1, 0), (0, 0, 1), 0.0)
    motor = (MotorAxis("phi", (1, 0, 0), "sample", -180, 180, 0),)
    actual = apply_motor_angles(orientation, motor, (30.0,), basis)
    expected = orientation @ basis @ np.array([[1, 0, 0], [0, math.cos(math.radians(30)), -math.sin(math.radians(30))], [0, math.sin(math.radians(30)), math.cos(math.radians(30))]]) @ basis.T
    assert np.allclose(actual, expected, atol=1e-12)


def test_miscut_rotates_crystal_relative_to_holder_without_moving_holder():
    cell = build_cell_geometry((5.0, 6.0, 7.0), (90, 90, 90))
    ideal_R, ideal_C = build_surface_orientation(cell, (0, 0, 1), (1, 0, 0), (0, 0, 1), 0.0)
    miscut_R, miscut_C = build_surface_orientation(cell, (0, 0, 1), (1, 0, 0), (0, 0, 1), 0.0, 2.0, -1.0)
    assert np.allclose(ideal_R @ ideal_C, miscut_R @ miscut_C, atol=1e-12)
    assert not np.allclose(miscut_R @ cell.plane_normal((0, 0, 1)), (0, 0, 1), atol=1e-5)


def test_exact_backscattering_is_a_valid_ewald_geometry():
    cell = build_cell_geometry((2.0, 2.0, 2.0), (90, 90, 90))
    result = calculate_geometry(cell, (1, 0, 0), 4.0)
    assert result.two_theta_bragg_deg == pytest.approx(180.0)
    assert result.ewald_satisfied
    assert np.allclose(result.exit_lab, (-1.0, 0.0, 0.0), atol=1e-12)


def test_negative_or_nonfinite_solver_tolerance_is_rejected():
    with pytest.raises(ValueError, match="Допуск ориентации"):
        solve_motor_angles(np.eye(3), (1, 0, 0), (1, 0, 0), (), -1.0)


def test_builtin_caf2_model_is_consumed_without_a_duplicate_cell_definition():
    model = get_crystal_model("caf2_fluorite")
    lengths = model.unit_cell_parameters_A
    angles = model.unit_cell_angles_deg
    cell = build_cell_geometry(tuple(lengths[key] for key in ("a", "b", "c")), tuple(angles[key] for key in ("alpha", "beta", "gamma")))
    assert cell.d_spacing_A((2, 2, 0)) == pytest.approx(5.4635 / math.sqrt(8), rel=1e-13)


def test_stage_axis_follows_previous_goniometer_stage_rotation():
    motors_stage = (
        MotorAxis("omega", (0, 0, 1), "lab", -180, 180, 0),
        MotorAxis("chi", (1, 0, 0), "stage", -180, 180, 0),
    )
    motors_lab = (
        MotorAxis("omega", (0, 0, 1), "lab", -180, 180, 0),
        MotorAxis("chi", (1, 0, 0), "lab", -180, 180, 0),
    )
    stage_result = apply_motor_angles(np.eye(3), motors_stage, (90.0, 90.0))
    lab_result = apply_motor_angles(np.eye(3), motors_lab, (90.0, 90.0))
    expected = rotation_matrix((0, 0, 1), 90.0) @ rotation_matrix((1, 0, 0), 90.0)
    assert np.allclose(stage_result, expected, atol=1e-12)
    assert not np.allclose(stage_result, lab_result, atol=1e-6)


def test_sample_surface_frame_models_x_cut_twist_with_right_hand_sign():
    cell = build_cell_geometry((5.0, 5.0, 5.0), (90, 90, 90))
    angle = math.radians(21.0)
    normal, u_axis, v_axis = build_sample_surface_frame(
        cell, (1, 0, 0), (0, 1, 0), in_plane_rotation_deg=21.0
    )
    assert np.allclose(normal, (1, 0, 0), atol=1e-12)
    assert np.allclose(u_axis, (0, math.cos(angle), math.sin(angle)), atol=1e-12)
    assert np.allclose(v_axis, (0, -math.sin(angle), math.cos(angle)), atol=1e-12)
    frame = np.column_stack((u_axis, v_axis, normal))
    assert frame.T @ frame == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(frame) == pytest.approx(1.0, abs=1e-12)


def test_sample_surface_frame_miscut_tilts_normal_toward_defined_azimuth():
    cell = build_cell_geometry((5.0, 5.0, 5.0), (90, 90, 90))
    alpha = math.radians(3.0)
    n0, u0, v0 = build_sample_surface_frame(cell, (1, 0, 0), (0, 1, 0))
    normal, u_axis, v_axis = build_sample_surface_frame(
        cell, (1, 0, 0), (0, 1, 0),
        in_plane_rotation_deg=21.0, miscut_angle_deg=3.0, miscut_azimuth_deg=0.0,
    )
    u_twisted = np.array((0.0, math.cos(math.radians(21.0)), math.sin(math.radians(21.0))))
    expected_normal = math.cos(alpha) * n0 + math.sin(alpha) * u_twisted
    assert normal == pytest.approx(expected_normal, abs=1e-12)
    assert math.degrees(math.acos(np.clip(np.dot(n0, normal), -1.0, 1.0))) == pytest.approx(3.0)
    assert np.cross(normal, u_axis) == pytest.approx(v_axis, abs=1e-12)
    assert np.linalg.det(np.column_stack((u_axis, v_axis, normal))) == pytest.approx(1.0)


def test_sample_surface_frame_validates_miscut_angles_and_plane_indices():
    cell = build_cell_geometry((5.0, 5.0, 5.0), (90, 90, 90))
    with pytest.raises(ValueError, match="лежать в плоскости"):
        build_sample_surface_frame(cell, (1, 0, 0), (1, 0, 0))
    with pytest.raises(ValueError, match="miscut"):
        build_sample_surface_frame(cell, (1, 0, 0), (0, 1, 0), miscut_angle_deg=90.0)
    with pytest.raises(ValueError, match="конечными"):
        build_sample_surface_frame(cell, (1, 0, 0), (0, 1, 0), in_plane_rotation_deg=float("nan"))


def test_miscut_azimuth_is_irrelevant_when_miscut_magnitude_is_zero():
    cell = build_cell_geometry((4.9, 4.9, 5.4), (90, 90, 120))
    frame_a = build_sample_surface_frame(cell, (0, 0, 1), (1, 0, 0), 17.0, 0.0, -135.0)
    frame_b = build_sample_surface_frame(cell, (0, 0, 1), (1, 0, 0), 17.0, 0.0, 72.0)
    for vector_a, vector_b in zip(frame_a, frame_b):
        assert vector_a == pytest.approx(vector_b, abs=1e-12)


def test_sample_surface_frame_rejects_boolean_angles():
    cell = build_cell_geometry((5.0, 5.0, 5.0), (90, 90, 90))
    with pytest.raises(ValueError, match="не логическими"):
        build_sample_surface_frame(cell, (1, 0, 0), (0, 1, 0), in_plane_rotation_deg=True)


def test_sample_orientation_is_canonical_immutable_sample_to_crystal_transform():
    cell = build_cell_geometry((5.1, 5.4, 6.2), (78.0, 94.0, 112.0))
    orientation = build_sample_orientation(
        cell, (0, 0, 1), (1, 0, 0),
        in_plane_rotation_deg=21.0, miscut_angle_deg=2.3, miscut_azimuth_deg=37.0,
    )

    U_sc = orientation.U_sample_to_crystal
    U_cs = orientation.U_crystal_to_sample
    assert U_sc.shape == (3, 3)
    assert np.allclose(U_sc.T @ U_sc, np.eye(3), atol=1e-12)
    assert np.linalg.det(U_sc) == pytest.approx(1.0, abs=1e-12)
    assert U_cs == pytest.approx(U_sc.T, abs=1e-14)
    assert U_cs @ U_sc == pytest.approx(np.eye(3), abs=1e-12)
    assert U_sc @ U_cs == pytest.approx(np.eye(3), abs=1e-12)

    # The matrix columns are precisely the physical sample +u, +v and +n axes
    # expressed in crystal-Cartesian coordinates.
    assert U_sc[:, 0] == pytest.approx(orientation.u_axis_crystal, abs=1e-14)
    assert U_sc[:, 1] == pytest.approx(orientation.v_axis_crystal, abs=1e-14)
    assert U_sc[:, 2] == pytest.approx(orientation.surface_normal_crystal, abs=1e-14)
    assert np.cross(U_sc[:, 2], U_sc[:, 0]) == pytest.approx(U_sc[:, 1], abs=1e-12)

    sample_vector = np.array([0.31, -1.7, 2.4])
    crystal_vector = orientation.to_crystal(sample_vector)
    assert orientation.to_sample(crystal_vector) == pytest.approx(sample_vector, abs=1e-12)
    assert orientation.to_crystal(orientation.to_sample(crystal_vector)) == pytest.approx(
        crystal_vector, abs=1e-12
    )

    # The stored relative rotation must be the documented active composition.
    U0 = orientation.U_nominal_sample_to_crystal
    n0 = U0[:, 2]
    R_twist = rotation_matrix(n0, 21.0)
    psi = math.radians(37.0)
    d_psi = math.cos(psi) * (R_twist @ U0[:, 0]) + math.sin(psi) * (R_twist @ U0[:, 1])
    axis_miscut = np.cross(n0, d_psi)
    R_miscut = rotation_matrix(axis_miscut, 2.3)
    assert orientation.R_nominal_to_actual == pytest.approx(
        R_miscut @ R_twist, abs=1e-12
    )

    assert not U_sc.flags.writeable
    assert not orientation.nominal_surface_normal_crystal.flags.writeable
    with pytest.raises(ValueError):
        U_sc[0, 0] = 0.0


def test_sample_orientation_matrix_preserves_legacy_frame_builder_order():
    cell = build_cell_geometry((5.0, 5.0, 5.0), (90, 90, 90))
    orientation = build_sample_orientation(
        cell, (1, 0, 0), (0, 1, 0), 21.0, 1.5, 65.0,
    )
    normal, u_axis, v_axis = build_sample_surface_frame(
        cell, (1, 0, 0), (0, 1, 0), 21.0, 1.5, 65.0,
    )
    assert normal == pytest.approx(orientation.surface_normal_crystal, abs=1e-14)
    assert u_axis == pytest.approx(orientation.u_axis_crystal, abs=1e-14)
    assert v_axis == pytest.approx(orientation.v_axis_crystal, abs=1e-14)


def test_sample_orientation_rejects_improper_or_inconsistent_rotation_matrix():
    from roc_mcs.diffraction_geometry import SampleOrientation

    cell = build_cell_geometry((5.0, 5.0, 5.0), (90, 90, 90))
    orientation = build_sample_orientation(cell, (1, 0, 0), (0, 1, 0))
    kwargs = dict(
        surface_hkl_nominal=orientation.surface_hkl_nominal,
        in_plane_uvw_reference=orientation.in_plane_uvw_reference,
        in_plane_rotation_deg=orientation.in_plane_rotation_deg,
        miscut_angle_deg=orientation.miscut_angle_deg,
        miscut_azimuth_deg=orientation.miscut_azimuth_deg,
        U_nominal_sample_to_crystal=orientation.U_nominal_sample_to_crystal,
        R_nominal_to_actual=orientation.R_nominal_to_actual,
    )
    reflected = orientation.U_sample_to_crystal.copy()
    reflected[:, 1] *= -1.0
    with pytest.raises(ValueError, match=r"det=\+1"):
        SampleOrientation(**kwargs, U_sample_to_crystal=reflected)

    tilted = orientation.U_sample_to_crystal.copy()
    tilted[:, 0] = (1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="ортогональной"):
        SampleOrientation(**kwargs, U_sample_to_crystal=tilted)

    inconsistent = dict(kwargs)
    inconsistent["in_plane_rotation_deg"] = 10.0
    with pytest.raises(ValueError, match="не соответствует заданным"):
        SampleOrientation(
            **inconsistent,
            U_sample_to_crystal=orientation.U_sample_to_crystal,
        )
