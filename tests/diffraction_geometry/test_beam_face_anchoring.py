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


def test_beam_envelope_segments_touch_actual_sample_entry_and_exit_patches():
    exit_corners = np.asarray((
        (-10.0, -2.0, -2.0), (-10.0, 2.0, -2.0),
        (-10.0, 2.0, 2.0), (-10.0, -2.0, 2.0),
    ))
    entry = np.asarray((
        (0.0, -1.0, -1.0), (0.0, 1.0, -1.0),
        (0.0, 1.0, 1.0), (0.0, -1.0, 1.0),
    ))
    exit_face = entry.copy()
    exit_face[:, 0] = 2.0
    detector = entry.copy()
    detector[:, 0] = 10.0
    branch = SimpleNamespace(
        reflection_point=np.asarray((-10.0, 0.0, 0.0)),
        exit_direction=np.asarray((1.0, 0.0, 0.0)),
        exit_corners=exit_corners,
        detector_polygon=detector,
        # Deliberately irrelevant virtual X=0 section: the helper must not
        # use it as the physical cap when entry and exit patches exist.
        sample_plane_polygon=np.full((4, 3), 123.0),
        specimen_face_patches=((0, entry, np.asarray((-1.0, 0.0, 0.0))),),
        specimen_exit_face_patches=((1, exit_face, np.asarray((1.0, 0.0, 0.0))),),
    )

    incident, interaction, transmitted = _branch_beam_segment_facets(branch)

    assert incident and interaction and transmitted
    all_facets = np.vstack(incident + interaction + transmitted)
    assert np.all(np.isfinite(all_facets))
    assert np.max(all_facets[:, 0]) < 10.0 + 1.0e-8
    assert np.min(all_facets[:, 0]) > -10.0 - 1.0e-8
    # The entry/exit cap corners must coincide with the actual physical faces;
    # the 1e-4 mm offset is solely a renderer depth-bias, not a physical gap.
    for face, outward in ((entry, np.asarray((-1.0, 0.0, 0.0))),
                           (exit_face, np.asarray((1.0, 0.0, 0.0)))):
        biased_face = face + 1.0e-4 * outward[None, :]
        for point in biased_face:
            assert np.min(np.linalg.norm(all_facets - point[None, :], axis=1)) <= 1.0e-8
    # No vertex from the nominal virtual plane can leak into the rendered beam.
    assert not np.any(np.isclose(all_facets, 123.0))


def test_beam_segment_geometry_falls_back_to_free_space_when_sample_is_missed():
    exit_corners = np.asarray((
        (-10.0, -1.0, -1.0), (-10.0, 1.0, -1.0),
        (-10.0, 1.0, 1.0), (-10.0, -1.0, 1.0),
    ))
    detector = exit_corners.copy()
    detector[:, 0] = 10.0
    branch = SimpleNamespace(
        reflection_point=np.asarray((-10.0, 0.0, 0.0)),
        exit_direction=np.asarray((1.0, 0.0, 0.0)),
        exit_corners=exit_corners,
        detector_polygon=detector,
        specimen_face_patches=(),
        specimen_exit_face_patches=(),
    )
    incident, interaction, transmitted = _branch_beam_segment_facets(branch)
    assert not incident
    assert not interaction
    assert transmitted
