from __future__ import annotations

import numpy as np

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from roc_mcs.gui.instrument_kinematics.vtk_scene import (
    _vtk_mechanical_palette, build_instrument_scene_data,
)


def _finite_polygons(polygons):
    return all(np.all(np.isfinite(poly)) and poly.shape[1] == 3 and len(poly) >= 3
               for poly in polygons)


def test_omega_housing_is_a_solid_renderer_only_reconstruction():
    geometry = InstrumentGeometry()
    scene = build_instrument_scene_data(geometry, "light")

    assert len(scene.solids["omega_housing"]) >= 160
    assert len(scene.solids["omega_rotor"]) >= 160
    assert len(scene.solids["omega_flange"]) >= 500
    assert len(scene.solids["omega_scale_band"]) >= 300
    assert len(scene.lines["omega_scale_minor"]) == 2 * 36
    assert len(scene.lines["omega_scale_major"]) == 2 * 36
    assert sum(1 for _point, _text, material in scene.labels if material == "scale_text") == 24

    for key in ("omega_housing", "omega_rotor", "omega_flange", "omega_scale_band"):
        assert _finite_polygons(scene.solids[key])

    x0, x1, y0, y1, z0, z1 = scene.bounds
    radius = geometry.omega_stage_radius_mm
    axis = geometry.omega_eccentricity_x_mm, geometry.omega_eccentricity_y_mm
    assert x0 <= axis[0] - radius and x1 >= axis[0] + radius
    assert y0 <= axis[1] - radius and y1 >= axis[1] + radius
    # The displayed housing follows the photo-derived aspect ratio, while the
    # numerical model keeps its original schematic envelope unchanged.
    from roc_mcs.diffraction_geometry.instrument_kinematics import omega_stage_bounds
    model_low, model_high = omega_stage_bounds(geometry)
    assert np.isclose(model_high[2] - model_low[2], geometry.omega_stage_height_mm)
    rendered_low = min(poly[:, 2].min() for poly in scene.solids["omega_housing"])
    assert rendered_low < model_low[2] - 100.0
    assert z0 < rendered_low and z1 > model_high[2]


def test_omega_graduations_follow_existing_omega_angle_without_moving_housing():
    zero = build_instrument_scene_data(InstrumentGeometry(omega_deg=0.0), "light")
    rotated = build_instrument_scene_data(InstrumentGeometry(omega_deg=37.0), "light")

    assert np.allclose(zero.solids["omega_housing"][0], rotated.solids["omega_housing"][0])
    assert np.allclose(zero.solids["omega_rotor"][0], rotated.solids["omega_rotor"][0])
    assert not np.allclose(zero.lines["omega_scale_minor"][0], rotated.lines["omega_scale_minor"][0])
    assert np.allclose(zero.solids["omega_reference"][0],
                       rotated.solids["omega_reference"][0])

    zero_screws = [p for p, material, _r in zero.markers if material == "machine_fastener"]
    rotated_screws = [p for p, material, _r in rotated.markers if material == "machine_fastener"]
    assert len(zero_screws) == len(rotated_screws) == 4
    assert not np.allclose(zero_screws[0], rotated_screws[0])


def test_detector_drum_has_its_own_rotating_scale_and_fixed_zero_reference():
    geometry_zero = InstrumentGeometry(detector_enabled=True, detector_angle_deg=0.0)
    geometry_rotated = InstrumentGeometry(detector_enabled=True, detector_angle_deg=28.0)
    zero = build_instrument_scene_data(geometry_zero, "light")
    rotated = build_instrument_scene_data(geometry_rotated, "light")

    assert len(zero.solids["detector_scale"]) >= 180
    assert len(zero.solids["detector_scale_band"]) >= 500
    assert len(zero.solids["detector_zero"]) == 1
    assert len(zero.solids["detector_zero_pointer"]) == 1
    assert len(zero.solids["detector_marker"]) == 1
    assert len(zero.lines["detector_zero_pointer"]) == 5
    assert len(zero.lines["detector_scale_minor"]) == 36
    assert len(zero.lines["detector_scale_major"]) == 36
    assert _finite_polygons(zero.solids["detector_scale"])
    assert _finite_polygons(zero.solids["detector_scale_band"])

    # The scale markings and orange witness mark follow detector_angle_deg;
    # the stationary zero plate remains in the same LAB location.
    assert not np.allclose(zero.lines["detector_scale_minor"][0], rotated.lines["detector_scale_minor"][0])
    assert np.allclose(zero.solids["detector_zero"][0], rotated.solids["detector_zero"][0])
    assert np.allclose(zero.solids["detector_zero_pointer"][0],
                       rotated.solids["detector_zero_pointer"][0])
    assert not np.allclose(zero.solids["detector_marker"][0],
                           rotated.solids["detector_marker"][0])

    # At the zero detector angle, the orange witness and fixed index lie on
    # the same radial line; the display offset changes radius, not phase.
    pointer_tip = zero.solids["detector_zero_pointer"][0][2, :2]
    marker_center = zero.solids["detector_marker"][0][:, :2].mean(axis=0)
    axis_xy = np.asarray((
        geometry_zero.omega_eccentricity_x_mm,
        geometry_zero.omega_eccentricity_y_mm,
    ), dtype=float)
    pointer_direction = pointer_tip - axis_xy
    marker_direction = marker_center - axis_xy
    cosine = np.dot(pointer_direction, marker_direction) / (
        np.linalg.norm(pointer_direction) * np.linalg.norm(marker_direction)
    )
    assert cosine > 0.999
    assert geometry_zero.detector_angle_deg == 0.0
    assert geometry_rotated.detector_angle_deg == 28.0


def test_vtk_mechanical_palette_keeps_scale_drums_readable_in_both_themes():
    light = _vtk_mechanical_palette("light")
    dark = _vtk_mechanical_palette("dark")
    assert light["detector_scale"] == "#C9D1D4"
    assert dark["detector_scale"] == "#B7C3C9"
    assert light["omega_housing"] != light["omega_rotor"]
    assert light["detector_marker"].startswith("#")
    assert light["detector_zero_pointer"] != light["detector_zero"]
