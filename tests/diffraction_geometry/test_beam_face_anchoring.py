from __future__ import annotations

from types import SimpleNamespace
import math

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.diffracted_beam import _sample_exit_face_footprint
from roc_mcs.gui.instrument_kinematics.vtk_scene import _branch_beam_segment_facets


def _rotation_yz(alpha_deg: float, beta_deg: float) -> np.ndarray:
    a = math.radians(alpha_deg)
    b = math.radians(beta_deg)
    rz = np.asarray(((math.cos(a), -math.sin(a), 0.0),
                     (math.sin(a), math.cos(a), 0.0),
                     (0.0, 0.0, 1.0)))
    ry = np.asarray(((math.cos(b), 0.0, math.sin(b)),
                     (0.0, 1.0, 0.0),
                     (-math.sin(b), 0.0, math.cos(b))))
    return rz @ ry


def test_diffracted_source_polygon_lies_on_real_tilted_specimen_exit_face():
    center = np.asarray((4.0, -3.0, 145.0))
    rotation = _rotation_yz(31.0, -22.0)
    half = np.asarray((2.0, 3.0, 1.5))
    # A finite illuminated cuboid volume; its eight vertices include the
    # downstream +local-X face and all other sample corners.
    local = np.asarray([
        (x, y, z)
        for x in (-half[0], half[0])
        for y in (-half[1], half[1])
        for z in (-half[2], half[2])
    ])
    vertices = center[None, :] + local @ rotation.T
    local_direction = np.asarray((0.82, 0.48, 0.20), dtype=float)
    local_direction /= np.linalg.norm(local_direction)
    outgoing = rotation @ local_direction
    illuminated_centroid = center.copy()

    polygon, central_exit = _sample_exit_face_footprint(
        vertices, center, illuminated_centroid, rotation, half, outgoing,
    )

    assert polygon.shape == (4, 3)
    local_polygon = (polygon - center[None, :]) @ rotation
    assert local_polygon[:, 0] == pytest.approx(np.full(4, half[0]), abs=1.0e-9)
    assert np.max(np.abs(local_polygon[:, 1])) <= half[1] + 1.0e-9
    assert np.max(np.abs(local_polygon[:, 2])) <= half[2] + 1.0e-9

    local_central = (central_exit - center) @ rotation
    assert local_central[0] == pytest.approx(half[0], abs=1.0e-9)
    assert abs(local_central[1]) <= half[1] + 1.0e-9
    assert abs(local_central[2]) <= half[2] + 1.0e-9
    # The cap is physically flush with the selected tilted face, not normal
    # to the outgoing axis (which would have dot product exactly one).
    outward_normal = rotation[:, 0]
    assert float(np.dot(outward_normal, outgoing)) < 0.99


def test_incident_beam_keeps_full_section_to_virtual_sample_plane_not_sample_footprint():
    exit_corners = np.asarray((
        (-10.0, -2.0, -2.0), (-10.0, 2.0, -2.0),
        (-10.0, 2.0, 2.0), (-10.0, -2.0, 2.0),
    ))
    # The virtual specimen reference plane carries the complete 4 x 4 mm
    # incident section. The physical sample footprint is deliberately only
    # 1 x 1 mm and must not pinch the incoming beam envelope.
    virtual_sample = np.asarray((
        (0.0, -2.0, -2.0), (0.0, 2.0, -2.0),
        (0.0, 2.0, 2.0), (0.0, -2.0, 2.0),
    ))
    entry = np.asarray((
        (-1.0, -0.5, -0.5), (-1.0, 0.5, -0.5),
        (-1.0, 0.5, 0.5), (-1.0, -0.5, 0.5),
    ))
    exit_face = entry.copy()
    exit_face[:, 0] = 1.0
    detector = entry.copy()
    detector[:, 0] = 10.0
    branch = SimpleNamespace(
        reflection_point=np.asarray((-10.0, 0.0, 0.0)),
        exit_direction=np.asarray((1.0, 0.0, 0.0)),
        exit_corners=exit_corners,
        detector_polygon=detector,
        sample_plane_polygon=virtual_sample,
        specimen_face_patches=((0, entry, np.asarray((-1.0, 0.0, 0.0))),),
        specimen_exit_face_patches=((1, exit_face, np.asarray((1.0, 0.0, 0.0))),),
    )

    incident, interaction, transmitted = _branch_beam_segment_facets(branch)

    assert incident
    assert not interaction
    assert not transmitted
    all_facets = np.vstack(incident)
    assert np.all(np.isfinite(all_facets))
    # The incoming envelope ends at the full virtual plane, not at the small
    # physical footprint and not at the counterfactual detector projection.
    assert np.min(all_facets[:, 0]) == pytest.approx(-10.0)
    assert np.max(all_facets[:, 0]) == pytest.approx(0.0)
    for point in (*exit_corners, *virtual_sample):
        assert np.min(np.linalg.norm(all_facets - point[None, :], axis=1)) <= 1.0e-8
    assert np.max(np.abs(all_facets[:, 1:])) == pytest.approx(2.0)
    assert not np.any(np.isclose(all_facets[:, 0], 10.0))


def test_incident_beam_reaches_virtual_plane_and_stops_when_sample_is_missed():
    exit_corners = np.asarray((
        (-10.0, -1.0, -1.0), (-10.0, 1.0, -1.0),
        (-10.0, 1.0, 1.0), (-10.0, -1.0, 1.0),
    ))
    virtual_sample = exit_corners.copy()
    virtual_sample[:, 0] = 0.0
    detector = exit_corners.copy()
    detector[:, 0] = 10.0
    branch = SimpleNamespace(
        reflection_point=np.asarray((-10.0, 0.0, 0.0)),
        exit_direction=np.asarray((1.0, 0.0, 0.0)),
        exit_corners=exit_corners,
        detector_polygon=detector,
        sample_plane_polygon=virtual_sample,
        specimen_face_patches=(),
        specimen_exit_face_patches=(),
    )
    incident, interaction, transmitted = _branch_beam_segment_facets(branch)
    assert incident
    assert not interaction
    assert not transmitted
    all_facets = np.vstack(incident)
    assert np.min(all_facets[:, 0]) == pytest.approx(-10.0)
    assert np.max(all_facets[:, 0]) == pytest.approx(0.0)
    for point in virtual_sample:
        assert np.min(np.linalg.norm(all_facets - point[None, :], axis=1)) <= 1.0e-8
