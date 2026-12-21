from __future__ import annotations

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_occlusion import (
    build_instrument_occluder_polygons,
    split_parallel_beam_by_occluders,
    project_occluder_polygons_to_detector,
)
from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry


def _source_square() -> np.ndarray:
    # Cross-section normal to +X, centred at X=0, 2 × 2 mm.
    return np.asarray((
        (0.0, -1.0, -1.0),
        (0.0, +1.0, -1.0),
        (0.0, +1.0, +1.0),
        (0.0, -1.0, +1.0),
    ), dtype=float)


def _trace(blocker: np.ndarray, *, resolution: int = 14, matrix_size: float = 4.0):
    return split_parallel_beam_by_occluders(
        _source_square(), (1.0, 0.0, 0.0),
        detector_center_lab_mm=(10.0, 0.0, 0.0),
        detector_azimuth_deg=0.0,
        detector_matrix_size_mm=matrix_size,
        occluder_polygons_lab_mm=(blocker,),
        resolution=resolution,
    )


def test_full_width_obstacle_blocks_entire_beam_and_preserves_counterfactual_signal():
    blocker = np.asarray((
        (5.0, -2.0, -2.0), (5.0, +2.0, -2.0),
        (5.0, +2.0, +2.0), (5.0, -2.0, +2.0),
    ), dtype=float)
    result = _trace(blocker)

    assert result["projected_facet_count"] > 0
    assert result["occluded_fraction"] == pytest.approx(1.0, abs=1e-10)
    assert result["visible_faces"]  # green beam exists up to the blocker
    assert result["shadow_contact_faces"]  # visible red patch marks interception
    assert result["shadow_faces"]  # red continuation is not discarded
    assert not result["visible_detector"]
    assert result["shadow_detector"]  # impossible-but-unblocked trace on the sensor


def test_partial_obstacle_splits_green_and_shadowed_sensor_regions():
    blocker = np.asarray((
        (5.0, -2.0, 0.0), (5.0, +2.0, 0.0),
        (5.0, +2.0, +2.0), (5.0, -2.0, +2.0),
    ), dtype=float)
    result = _trace(blocker, resolution=18)

    assert 0.40 < result["occluded_fraction"] < 0.60
    assert result["visible_faces"] and result["shadow_faces"]
    assert result["shadow_contact_faces"]
    assert result["visible_detector"] and result["shadow_detector"]
    for patch in (*result["visible_detector"], *result["shadow_detector"]):
        local = np.column_stack((patch[:, 1], patch[:, 2]))
        assert np.max(np.abs(local)) <= 2.0 + 1e-9


def test_obstacle_outside_beam_or_behind_detector_does_not_create_shadow():
    outside = np.asarray((
        (5.0, -2.0, +3.0), (5.0, +2.0, +3.0),
        (5.0, +2.0, +4.0), (5.0, -2.0, +4.0),
    ), dtype=float)
    behind = np.asarray((
        (12.0, -2.0, -2.0), (12.0, +2.0, -2.0),
        (12.0, +2.0, +2.0), (12.0, -2.0, +2.0),
    ), dtype=float)

    for blocker in (outside, behind):
        result = _trace(blocker)
        assert result["occluded_fraction"] == pytest.approx(0.0)
        assert not result["shadow_contact_faces"]
        assert not result["shadow_faces"]
        assert result["visible_detector"]
        assert not result["shadow_detector"]


def test_detector_active_square_clips_both_green_and_shadow_footprints():
    blocker = np.asarray((
        (5.0, -2.0, 0.0), (5.0, +2.0, 0.0),
        (5.0, +2.0, +2.0), (5.0, -2.0, +2.0),
    ), dtype=float)
    result = _trace(blocker, resolution=16, matrix_size=1.0)

    assert result["visible_detector"] and result["shadow_detector"]
    for patch in (*result["visible_detector"], *result["shadow_detector"]):
        local = np.column_stack((patch[:, 1], patch[:, 2]))
        assert np.max(np.abs(local)) <= 0.5 + 1e-9


def test_mechanical_occluder_builder_returns_finite_current_pose_surfaces():
    geometry = InstrumentGeometry(
        monochromator_enabled=False,
        diffraction_enabled=False,
        beam_envelope_enabled=True,
    )
    polygons = build_instrument_occluder_polygons(geometry)

    assert polygons
    assert all(poly.ndim == 2 and poly.shape[1] == 3 and len(poly) >= 3 for poly in polygons)
    assert all(np.isfinite(poly).all() for poly in polygons)


def test_actual_receiving_ring_face_blocks_parallel_ray_bundle():
    """The current 3-D ring mesh, not only a synthetic plane, must cast a shadow."""
    geometry = InstrumentGeometry(
        monochromator_enabled=False,
        diffraction_enabled=False,
        beam_envelope_enabled=True,
    )
    occluders = build_instrument_occluder_polygons(geometry)
    # The builder emits the receiving-ring arch first. Its first facet is a
    # real finite face from the same dimensional model used by the VTK scene.
    ring_face = np.asarray(occluders[0], dtype=float)
    normal = np.cross(ring_face[1] - ring_face[0], ring_face[2] - ring_face[0])
    normal /= np.linalg.norm(normal)
    center = np.mean(ring_face, axis=0)

    reference = np.asarray((0.0, 0.0, 1.0))
    if abs(float(np.dot(reference, normal))) > 0.92:
        reference = np.asarray((0.0, 1.0, 0.0))
    transverse_u = np.cross(normal, reference)
    transverse_u /= np.linalg.norm(transverse_u)
    transverse_v = np.cross(normal, transverse_u)

    # A 1 × 1 mm cross-section, ten millimetres before the actual ring face.
    source_center = center - 10.0 * normal
    source = np.asarray((
        source_center - 0.5 * transverse_u - 0.5 * transverse_v,
        source_center + 0.5 * transverse_u - 0.5 * transverse_v,
        source_center + 0.5 * transverse_u + 0.5 * transverse_v,
        source_center - 0.5 * transverse_u + 0.5 * transverse_v,
    ))
    detector_center = source_center + 20.0 * normal
    detector_azimuth = float(np.degrees(np.arctan2(normal[1], normal[0])))

    result = split_parallel_beam_by_occluders(
        source, normal,
        detector_center_lab_mm=detector_center,
        detector_azimuth_deg=detector_azimuth,
        detector_matrix_size_mm=4.0,
        occluder_polygons_lab_mm=occluders,
        resolution=8,
    )

    assert result["occluded_fraction"] == pytest.approx(1.0, abs=1.0e-10)
    assert result["shadow_contact_faces"]
    assert result["shadow_faces"]
    assert result["shadow_detector"]
    assert not result["visible_detector"]



def test_projected_occluder_facets_are_clipped_to_source_detector_slab_and_projected_exactly():
    source = _source_square()
    blocker = np.asarray((
        (5.0, -1.0, -2.0), (5.0, 1.0, -2.0),
        (5.0, 1.0, 2.0), (5.0, -1.0, 2.0),
    ), dtype=float)
    projected = project_occluder_polygons_to_detector(
        source, (1.0, 0.0, 0.0), (blocker,),
        detector_center_lab_mm=(10.0, 0.0, 0.0),
        detector_radial_lab=(1.0, 0.0, 0.0),
    )
    assert len(projected) == 2
    assert all(np.allclose(poly[:, 0], 10.0, atol=1e-10) for poly in projected)

    def area(poly):
        u, v = poly[:, 1], poly[:, 2]
        return 0.5 * abs(float(
            np.dot(u, np.roll(v, -1)) - np.dot(v, np.roll(u, -1))
        ))

    # The source beam is only 2 × 2 mm. The larger 2 × 4 mm obstacle
    # silhouette is correctly clipped to the actual illuminated ray bundle.
    assert sum(area(poly) for poly in projected) == pytest.approx(4.0, abs=1e-10)
    # A surface behind the detector is clipped away and cannot cast a forward shadow.
    behind = blocker.copy()
    behind[:, 0] = 12.0
    assert not project_occluder_polygons_to_detector(
        source, (1.0, 0.0, 0.0), (behind,),
        detector_center_lab_mm=(10.0, 0.0, 0.0),
        detector_radial_lab=(1.0, 0.0, 0.0),
    )


def test_continuous_shadow_boundary_is_independent_of_legacy_resolution():
    """The geometric contour must not change when the old ray-grid knob changes."""
    blocker = np.asarray((
        (5.0, -2.0, 0.0), (5.0, 2.0, 0.0),
        (5.0, 2.0, 2.0), (5.0, -2.0, 2.0),
    ), dtype=float)
    results = [
        _trace(blocker, resolution=value)
        for value in (4, 8, 14, 32, 64)
    ]
    assert all(result["projection_model"] == "continuous_planar_facets" for result in results)
    assert [result["occluded_fraction"] for result in results] == pytest.approx(
        [0.5] * len(results), abs=1.0e-12,
    )
    # The same polygonal output is produced regardless of the retained
    # compatibility argument; there is no coarse/fine tessellation trade-off.
    reference = results[0]
    for result in results[1:]:
        assert len(result["visible_detector"]) == len(reference["visible_detector"])
        assert len(result["shadow_detector"]) == len(reference["shadow_detector"])
        for first, second in zip(result["visible_detector"], reference["visible_detector"], strict=True):
            assert np.allclose(first, second, atol=1.0e-12)
        for first, second in zip(result["shadow_detector"], reference["shadow_detector"], strict=True):
            assert np.allclose(first, second, atol=1.0e-12)


def test_oblique_source_face_is_the_actual_upstream_datum_for_shadow_projection():
    """Projection starts from the tilted physical source face, not a beam-normal cap."""
    direction = np.asarray((1.0, 0.0, 0.0), dtype=float)
    normal = np.asarray((1.0, 0.0, 0.35), dtype=float)
    normal /= np.linalg.norm(normal)
    u = np.asarray((0.0, 1.0, 0.0), dtype=float)
    v = np.cross(normal, u)
    v /= np.linalg.norm(v)
    center = np.asarray((0.0, 0.0, 0.0), dtype=float)
    source = np.asarray((
        center - u - v,
        center + u - v,
        center + u + v,
        center - u + v,
    ), dtype=float)
    # A finite vertical blocker covers exactly the positive-v half of the
    # source's projected ray cross-section after parallel projection.
    blocker = np.asarray((
        (5.0, -10.0, 0.0), (5.0, 10.0, 0.0),
        (5.0, 10.0, 10.0), (5.0, -10.0, 10.0),
    ), dtype=float)
    result = split_parallel_beam_by_occluders(
        source, direction,
        detector_center_lab_mm=(10.0, 0.0, 0.0),
        detector_azimuth_deg=0.0,
        detector_matrix_size_mm=20.0,
        occluder_polygons_lab_mm=(blocker,),
        resolution=14,
    )
    assert result["projection_model"] == "continuous_planar_facets"
    assert 0.0 < result["occluded_fraction"] < 1.0
    assert result["visible_detector"] and result["shadow_detector"]
    # Every shadow detector cap lies on the actual detector plane.
    for polygon in result["shadow_detector"]:
        assert np.allclose(polygon[:, 0], 10.0 - 0.025, atol=1.0e-9)
