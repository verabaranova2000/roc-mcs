import numpy as np

from roc_mcs.diffraction.takagi_taupin.exit_surface import extract_laue_point_source_exit_profile
from roc_mcs.diffraction.takagi_taupin.grid import CharacteristicGrid
from roc_mcs.diffraction.takagi_taupin.physics import TTPhysics, point_source_prefactor
from roc_mcs.diffraction.takagi_taupin.result import RiemannResult


class ZeroField:
    def sample_displacement(self, points_m):
        return np.zeros_like(points_m)


def test_laue_exit_profile_returns_point_source_field_not_detector_map():
    grid = CharacteristicGrid.from_extents(1.0, 1.25, 20, 25)
    W = np.zeros(grid.shape_cells, dtype=np.complex128)
    values = np.ones(grid.shape_nodes, dtype=np.complex128)
    result = RiemannResult(grid, values, W, 0.0j, {})
    physics = TTPhysics(17479.34, 1e-5+2e-6j, 1e-5-2e-6j, 0.2)
    H = np.array([0.0, 0.0, 2e10])
    profile = extract_laue_point_source_exit_profile(
        result,
        thickness_m=1.0,
        source_origin_m=np.zeros(3),
        direction_s0=np.array([0.0, 0.0, 1.0]),
        direction_sh=np.array([0.6, 0.0, 0.8]),
        inward_surface_normal=np.array([0.0, 0.0, 1.0]),
        H_angular_per_m=H,
        physics=physics,
        sample_field=ZeroField(),
        profile_axis=np.array([1.0, 0.0, 0.0]),
        n_points=31,
    )
    np.testing.assert_allclose(profile.s0_m * 1.0 + profile.sh_m * 0.8, 1.0)
    np.testing.assert_allclose(profile.riemann_v, 1.0)
    expected = abs(point_source_prefactor(physics))**2
    np.testing.assert_allclose(profile.relative_intensity, expected)
    assert "not propagated to detector" in profile.metadata["warning"].lower()


def test_laue_exit_rejects_bragg_direction():
    grid = CharacteristicGrid(10, 10, 0.2, 0.2)
    result = RiemannResult(grid, np.ones(grid.shape_nodes), np.zeros(grid.shape_cells), 0j, {})
    physics = TTPhysics(17479.34, 1e-5, 1e-5, 0.2)
    try:
        extract_laue_point_source_exit_profile(
            result, thickness_m=0.1, source_origin_m=np.zeros(3),
            direction_s0=np.array([0,0,1]), direction_sh=np.array([0,0,-1]),
            inward_surface_normal=np.array([0,0,1]), H_angular_per_m=np.array([0,0,1e10]),
            physics=physics, sample_field=ZeroField(), profile_axis=np.array([1,0,0]),
        )
    except ValueError as exc:
        assert "Laue-only" in str(exc)
    else:
        raise AssertionError("Bragg geometry must not be silently accepted by the Laue solver")


def test_exit_profile_rejects_points_outside_valid_fem_characteristic_domain():
    grid = CharacteristicGrid.from_extents(1.0, 1.25, 20, 25)
    W = np.zeros(grid.shape_cells, dtype=np.complex128)
    node_mask = np.ones(grid.shape_nodes, dtype=bool)
    node_mask[10:, 10:] = False
    result = RiemannResult(grid, np.ones(grid.shape_nodes), W, 0.0j, {}, valid_nodes_mask=node_mask)
    physics = TTPhysics(17479.34, 1e-5+2e-6j, 1e-5-2e-6j, 0.2)
    try:
        extract_laue_point_source_exit_profile(
            result,
            thickness_m=1.0,
            source_origin_m=np.zeros(3),
            direction_s0=np.array([0.0, 0.0, 1.0]),
            direction_sh=np.array([0.6, 0.0, 0.8]),
            inward_surface_normal=np.array([0.0, 0.0, 1.0]),
            H_angular_per_m=np.array([0.0, 0.0, 2e10]),
            physics=physics,
            sample_field=ZeroField(),
            profile_axis=np.array([1.0, 0.0, 0.0]),
            n_points=31,
        )
    except ValueError as exc:
        assert "outside the FEM domain" in str(exc)
    else:
        raise AssertionError("exit profile must not use invalid characteristic-domain nodes")


def test_exit_profile_interpolation_requires_all_bilinear_stencil_nodes_valid():
    from roc_mcs.diffraction.takagi_taupin.exit_surface import (
        _linear_interpolation_stencil_is_valid,
    )

    axis0 = np.linspace(0.0, 1.0, 3)
    axis1 = np.linspace(0.0, 1.0, 3)
    mask = np.ones((3, 3), dtype=bool)
    # Query (0.25, 0.25) is nearest to the valid lower-left node, but its
    # bilinear interpolation stencil also includes (0.5, 0.5).
    mask[1, 1] = False
    valid = _linear_interpolation_stencil_is_valid(
        (axis0, axis1), np.array([[0.25, 0.25]]), mask
    )
    assert valid.shape == (1,)
    assert not valid[0]


def test_exit_profile_interpolation_accepts_exact_grid_boundary_nodes():
    from roc_mcs.diffraction.takagi_taupin.exit_surface import (
        _linear_interpolation_stencil_is_valid,
    )

    axis0 = np.linspace(0.0, 1.0, 3)
    axis1 = np.linspace(0.0, 1.0, 3)
    mask = np.ones((3, 3), dtype=bool)
    valid = _linear_interpolation_stencil_is_valid(
        (axis0, axis1), np.array([[0.0, 0.0], [1.0, 1.0]]), mask
    )
    np.testing.assert_array_equal(valid, [True, True])
