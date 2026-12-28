from __future__ import annotations

import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry import silicon_monochromator
from roc_mcs.monochromator_optics.mechanical_geometry import (
    MechanicalReconstruction,
    build_mechanical_assembly,
    cylindrical_cup_mesh,
    sector_screen_mesh,
)
from roc_mcs.monochromator_optics.model import MonochromatorOpticsConfig, calculate_optics


def _fake_xraylib_bragg_data(hkl, wavelengths, lattice_parameter, cell_source):
    del lattice_parameter, cell_source
    lattice_a = 5.431020511
    d_spacing = lattice_a / math.sqrt(sum(index * index for index in hkl))
    theta1, theta2 = (math.asin(float(wavelength) / (2.0 * d_spacing))
                      for wavelength in wavelengths)
    hc = 12.398419843320026
    return d_spacing, theta1, theta2, *(hc / float(w) for w in wavelengths), lattice_a


@pytest.fixture(autouse=True)
def _stub_xraylib(monkeypatch):
    monkeypatch.setattr(silicon_monochromator, "_xraylib_bragg_data", _fake_xraylib_bragg_data)


def _parts_by_name(parts):
    return {part.name: part for part in parts}


def test_cup_is_hollow_open_and_has_a_real_side_port():
    cup = cylindrical_cup_mesh(
        51.5, 47.0, -35.75, 35.75, 4.0,
        side_port_radius=12.0, side_port_angle_deg=0.0,
        side_port_center_z=0.0,
    )
    assert cup.vertices[:, 0].max() == pytest.approx(51.5)
    assert cup.vertices[:, 2].min() == pytest.approx(-35.75)
    assert cup.vertices[:, 2].max() == pytest.approx(35.75)
    # The open mouth has no top-centre vertex/face; only the annular rim exists.
    top = cup.vertices[np.isclose(cup.vertices[:, 2], 35.75)]
    assert np.min(np.hypot(top[:, 0], top[:, 1])) == pytest.approx(47.0)
    # The cylindrical side-port patch is removed from the outer and inner skins.
    tri = cup.triangles
    centroids = cup.vertices[tri].mean(axis=1)
    radial = np.hypot(centroids[:, 0], centroids[:, 1])
    through_port_surface = (
        (radial > 46.5) & (radial < 52.0)
        & (centroids[:, 0] > 44.0)
        & (np.abs(centroids[:, 1]) < 3.0)
        & (np.abs(centroids[:, 2]) < 8.0)
    )
    assert not np.any(through_port_surface)
    # The inner wall begins at the top face of the bottom plate (z=-31.75 mm);
    # there must be no interior cylindrical skin below that datum.
    inner_wall_below_floor = (
        (radial > 46.5) & (radial < 47.5)
        & (centroids[:, 2] < -31.75)
        & (centroids[:, 2] > -35.75)
    )
    assert not np.any(inner_wall_below_floor)
    assert np.isfinite(cup.vertices).all()
    assert cup.triangles.min() >= 0
    assert cup.triangles.max() < len(cup.vertices)


def test_mechanical_assembly_matches_photo_led_topology():
    cfg = MonochromatorOpticsConfig(finite_beam_enabled=False)
    result = calculate_optics(cfg)
    parts = _parts_by_name(build_mechanical_assembly(cfg, result.bragg_trace.crystal_vertices))

    housing = parts["Корпус · открытая цилиндрическая камера"]
    assert np.ptp(housing.vertices[:, 0]) == pytest.approx(103.0)
    assert np.ptp(housing.vertices[:, 1]) == pytest.approx(103.0)
    assert np.ptp(housing.vertices[:, 2]) == pytest.approx(71.5)
    assert "толщины стенки/днища — оценочные" in housing.source_status

    segment = parts["Сегментная камера · продолжение корпуса"]
    radius = np.hypot(segment.vertices[:, 0], segment.vertices[:, 1])
    assert radius.max() == pytest.approx(95.0)
    assert segment.vertices[:, 2].min() > -35.75
    assert segment.vertices[:, 2].max() == pytest.approx(35.75)
    # Внутренний интерфейс открыт, но обе радиальные боковые стенки доходят до него.
    assert "интерфейс открыт" in segment.source_status
    inner_radius = 51.5 - 0.8
    near_inner = np.isclose(radius, inner_radius, atol=1e-8)
    assert np.count_nonzero(near_inner) >= 8
    side_angles = np.arctan2(segment.vertices[:, 1], segment.vertices[:, 0])
    radial_sides = (np.isclose(np.abs(side_angles), np.deg2rad(45.0), atol=0.04)
                    & (radius >= inner_radius-1e-6) & (radius <= 95.0+1e-6))
    assert np.count_nonzero(radial_sides) >= 8

    duct = parts["Коллиматор · круглая труба Ø24 / проход Ø18"]
    assert duct.vertices[:, 0].min() == pytest.approx(96.0)
    assert duct.vertices[:, 0].max() == pytest.approx(351.0)
    assert np.ptp(duct.vertices[:, 0]) == pytest.approx(255.0)
    radial = np.hypot(duct.vertices[:, 1], duct.vertices[:, 2])
    assert np.all(np.isclose(radial, 12.0) | np.isclose(radial, 9.0))
    assert np.ptp(duct.vertices[:, 1]) == pytest.approx(24.0, abs=1e-8)
    assert np.ptp(duct.vertices[:, 2]) == pytest.approx(24.0, abs=1e-8)
    assert "масштабная реконструкция" in duct.source_status
    adapter = parts["Переходный адаптер · габарит 27×63 / капсульное окно 10×27"]
    assert np.ptp(adapter.vertices[:, 1]) == pytest.approx(27.0)
    assert np.ptp(adapter.vertices[:, 2]) == pytest.approx(63.0)
    # The inner front loop is a capsule, not a 10×27 rectangle.
    capsule_front = adapter.vertices[256:512, :]
    assert np.max(np.abs(capsule_front[:, 1])) == pytest.approx(5.0, abs=1e-8)
    assert np.max(np.abs(capsule_front[:, 2])) == pytest.approx(13.5, abs=1e-8)

    holder = parts["Кристаллодержатель · боковая несущая плита"]
    assert "62×53" in holder.source_status
    assert "окно" not in holder.name
    assert not any("обод" in name or "рамка" in name for name in parts)

    base = parts["Основание · фланец Ø68*"]
    assert np.ptp(base.vertices[:, 0]) == pytest.approx(68.0)
    spindle = parts["Основание · установочный хвостовик"]
    assert np.ptp(spindle.vertices[:, 2]) == pytest.approx(89.0)
    for part in parts.values():
        assert np.isfinite(part.vertices).all(), part.name
        assert np.isfinite(part.triangles).all(), part.name
        assert part.triangles.min() >= 0
        assert part.triangles.max() < len(part.vertices)
        triangles = part.vertices[part.triangles]
        twice_areas = np.linalg.norm(
            np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
            axis=1,
        )
        assert np.all(twice_areas > 1.0e-10), part.name



def test_sector_capsule_cutout_uses_a_smooth_analytic_boundary():
    angular_segments = 540
    radial_segments = 12
    outer_radius = 95.0
    aperture_width = 10.0
    aperture_height = 27.0
    z_bottom = -31.75
    z_top = 35.75
    wall_thickness = 2.5
    segment = sector_screen_mesh(
        "Тестовая сегментная камера",
        50.7,
        outer_radius,
        45.0,
        z_bottom,
        z_top,
        wall_thickness,
        angular_segments=angular_segments,
        radial_segments=radial_segments,
        aperture_width_mm=aperture_width,
        aperture_height_mm=aperture_height,
    )

    # The first conforming boundary ring follows the analytic capsule exactly.
    # The preceding vertices belong to the two floor skins; each boundary
    # sample then contributes an outer-skin and inner-skin vertex.
    z_count = max(
        32,
        int(np.ceil((z_top - z_bottom + wall_thickness) / 1.0)) + 1,
    )
    boundary_count = 2 * angular_segments + 2 * z_count - 2
    floor_vertex_count = 2 * (radial_segments + 1) * (angular_segments + 1)
    outer_boundary = segment.vertices[
        floor_vertex_count:floor_vertex_count + 2 * boundary_count:2
    ]
    s = outer_radius * np.arctan2(outer_boundary[:, 1], outer_boundary[:, 0])
    z = outer_boundary[:, 2]

    straight_half = (aperture_height - aperture_width) / 2.0
    nearest_segment_z = np.clip(z, -straight_half, straight_half)
    distance_to_capsule_axis = np.hypot(s, z - nearest_segment_z)
    assert np.allclose(
        distance_to_capsule_axis,
        aperture_width / 2.0,
        rtol=0.0,
        atol=1e-8,
    )
    assert np.max(s) == pytest.approx(aperture_width / 2.0)
    assert np.min(s) == pytest.approx(-aperture_width / 2.0)
    assert np.max(z) == pytest.approx(aperture_height / 2.0)
    assert np.min(z) == pytest.approx(-aperture_height / 2.0)
    # Both semicircular caps must have dense boundary sampling, not 1 mm steps.
    assert np.count_nonzero(z > straight_half + 1e-8) >= 100
    assert np.count_nonzero(z < -straight_half - 1e-8) >= 100

    triangles = segment.vertices[segment.triangles]
    twice_areas = np.linalg.norm(
        np.cross(
            triangles[:, 1] - triangles[:, 0],
            triangles[:, 2] - triangles[:, 0],
        ),
        axis=1,
    )
    assert np.all(twice_areas > 1e-10)

    edges = np.concatenate((
        segment.triangles[:, [0, 1]],
        segment.triangles[:, [1, 2]],
        segment.triangles[:, [2, 0]],
    ), axis=0)
    edges = np.sort(edges, axis=1)
    _, edge_use_count = np.unique(edges, axis=0, return_counts=True)
    assert not np.any(edge_use_count > 2)


def test_reconstruction_rejects_nonphysical_sector_geometry():
    with pytest.raises(ValueError):
        MechanicalReconstruction(screen_wall_thickness_mm=200.0)


def test_configurable_offsets_move_holder_frame_with_crystal():
    base_cfg = MonochromatorOpticsConfig(finite_beam_enabled=False)
    offset_cfg = MonochromatorOpticsConfig(finite_beam_enabled=False, crystal_offset_y_mm=4.0)
    base_result = calculate_optics(base_cfg)
    offset_result = calculate_optics(offset_cfg)
    base_holder = _parts_by_name(build_mechanical_assembly(
        base_cfg, base_result.bragg_trace.crystal_vertices
    ))["Кристаллодержатель · боковая несущая плита"]
    optical_shift = np.array((0.0, 4.0, 0.0))
    offset_holder = _parts_by_name(build_mechanical_assembly(
        offset_cfg, offset_result.bragg_trace.crystal_vertices + optical_shift
    ))["Кристаллодержатель · боковая несущая плита"]
    assert offset_holder.vertices[:, 1].min() == pytest.approx(base_holder.vertices[:, 1].min()+4.0)
    assert offset_holder.vertices[:, 1].max() == pytest.approx(base_holder.vertices[:, 1].max()+4.0)


def test_collimator_profile_is_parameter_driven_and_validated():
    cfg = MonochromatorOpticsConfig(finite_beam_enabled=False)
    result = calculate_optics(cfg)
    spec = MechanicalReconstruction(collimator_outer_width_mm=30.0)
    adapter = _parts_by_name(build_mechanical_assembly(cfg, result.bragg_trace.crystal_vertices, spec))[
        "Переходный адаптер · габарит 27×63 / капсульное окно 10×27"]
    assert np.ptp(adapter.vertices[:, 1]) == pytest.approx(30.0)
    with pytest.raises(ValueError):
        MechanicalReconstruction(collimator_outer_width_mm=3.0)
