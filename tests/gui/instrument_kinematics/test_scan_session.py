from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from roc_mcs.diffraction_geometry.detector_assembly import detector_assembly_geometry
import roc_mcs.gui.instrument_kinematics.scan_session as scan_session_module
from roc_mcs.gui.instrument_kinematics.scan_palette import detector_mask_to_rgb
from roc_mcs.gui.instrument_kinematics.beam_appearance_model import normalize_beam_appearance
from roc_mcs.gui.instrument_kinematics.scan_session import (
    DetectorScanSnapshot,
    SCAN_BUNDLE_FORMAT,
    ScanSession,
    as_geometry_dict,
    capture_detector_snapshot,
    rasterise_detector_footprint,
    projected_occluder_shadow_mask,
    orient_detector_mask_for_beam_side_view,
)


def _polygon(u0, u1, z0, z1):
    # Detector plane: tangent is +Y, vertical is +Z, normal is +X.
    return np.asarray(((0.0, u0, z0), (0.0, u1, z0),
                       (0.0, u1, z1), (0.0, u0, z1)), dtype=float)


def test_detector_mask_rasterises_visible_and_shadow_regions_in_detector_axes():
    visible = _polygon(-2.0, 0.0, -2.0, 2.0)
    shadow = _polygon(0.0, 2.0, -2.0, 2.0)
    image = rasterise_detector_footprint(
        (visible,), (shadow,),
        detector_center_lab_mm=(0.0, 0.0, 0.0),
        detector_tangent_lab=(0.0, 1.0, 0.0),
        matrix_size_mm=8.0,
        pixel_count=16,
    )
    assert image.shape == (16, 16)
    assert image.dtype == np.uint8
    assert np.count_nonzero(image == 1) == 32
    assert np.count_nonzero(image == 2) == 32
    # Positive LAB Z is displayed in upper image rows.
    upper_rows = np.s_[:8, :]
    lower_rows = np.s_[8:, :]
    assert np.count_nonzero(image[upper_rows]) > 0
    assert np.count_nonzero(image[lower_rows]) > 0


def test_detector_mask_clips_to_active_matrix_and_shadow_has_precedence():
    outside = _polygon(-10.0, 10.0, -10.0, 10.0)
    overlap = _polygon(-1.0, 1.0, -1.0, 1.0)
    image = rasterise_detector_footprint(
        (outside,), (overlap,),
        detector_center_lab_mm=(0.0, 0.0, 0.0),
        detector_tangent_lab=(0.0, 1.0, 0.0),
        matrix_size_mm=8.0,
        pixel_count=16,
    )
    assert image.shape == (16, 16)
    assert np.count_nonzero(image == 1) > 0
    assert np.count_nonzero(image == 2) > 0
    assert np.all(np.isin(image, (0, 1, 2)))



def test_projected_occluder_silhouette_produces_a_straight_pixel_limited_boundary():
    detector_center = np.asarray((10.0, 0.0, 0.0))
    detector_tangent = np.asarray((0.0, 1.0, 0.0))
    detector_radial = np.asarray((1.0, 0.0, 0.0))
    source = np.asarray((
        (0.0, -2.0, -2.0), (0.0, 2.0, -2.0),
        (0.0, 2.0, 2.0), (0.0, -2.0, 2.0),
    ))
    active = np.asarray((
        (10.0, -2.0, -2.0), (10.0, 2.0, -2.0),
        (10.0, 2.0, 2.0), (10.0, -2.0, 2.0),
    ))
    blocker = np.asarray((
        (5.0, -1.0, -2.0), (5.0, 1.0, -2.0),
        (5.0, 1.0, 2.0), (5.0, -1.0, 2.0),
    ))
    beam_mask = rasterise_detector_footprint(
        (active,), (), detector_center_lab_mm=detector_center,
        detector_tangent_lab=detector_tangent, matrix_size_mm=8.0, pixel_count=40,
    ) > 0
    shadow_mask, projected_count = projected_occluder_shadow_mask(
        source, (1.0, 0.0, 0.0), (blocker,),
        detector_center_lab_mm=detector_center,
        detector_radial_lab=detector_radial,
        detector_tangent_lab=detector_tangent,
        matrix_size_mm=8.0, pixel_count=40,
    )
    shadow_mask &= beam_mask
    assert projected_count == 2
    # A planar blocker normal to the beam produces a perfectly straight,
    # constant-width detector shadow; no coarse triangular ray-cell noise.
    middle_rows = np.flatnonzero(beam_mask.any(axis=1))
    row_counts = np.count_nonzero(shadow_mask[middle_rows], axis=1)
    assert len(set(row_counts.tolist())) == 1
    assert row_counts[0] == 10
    assert np.count_nonzero(shadow_mask) == 200
    assert np.count_nonzero(beam_mask & ~shadow_mask) == 200


def test_beam_side_presentation_mirrors_columns_without_mutating_physical_mask():
    image = np.asarray(((1, 0, 2), (0, 2, 1)), dtype=np.uint8)
    original = image.copy()
    displayed = orient_detector_mask_for_beam_side_view(image)
    np.testing.assert_array_equal(displayed, np.fliplr(original))
    np.testing.assert_array_equal(image, original)


def _snapshot(sequence: int = 1, *, z: float = 145.0) -> DetectorScanSnapshot:
    geometry = InstrumentGeometry(
        detector_enabled=True, detector_distance_mm=200.0,
        detector_vertical_offset_mm=float(z) - 145.0,
    )
    image = np.zeros((256, 256), dtype=np.uint8)
    image[90:110, 110:130] = 1
    image[100:120, 130:145] = 2
    return DetectorScanSnapshot(
        scan_id=f"scan-{sequence}",
        sequence=sequence,
        label=f"Scan {sequence:03d}",
        captured_at="2026-12-20T12:00:00+00:00",
        image=image,
        configuration=as_geometry_dict(geometry),
        metadata={
            "detector_center_lab_mm": [200.0, 0.0, z],
            "detector_tangent_lab": [0.0, 1.0, 0.0],
            "matrix_size_mm": 14.08,
            "pixel_count": 256,
            "pixel_pitch_mm": 14.08 / 256,
            "detector_angle_deg": 0.0,
            "coordinate_system_id": "omega_scale_cylinder_top_surface_v1",
            "detector_vertical_lab": [0.0, 0.0, 1.0],
            "omega_deg": 0.0,
            "psi_deg": 0.0,
            "carrier_transverse_offset_mm": 0.0,
        },
    )


def test_snapshot_contains_full_validatable_geometry_and_physical_detector_metadata():
    snapshot = _snapshot(z=151.25)
    assert snapshot.detector_z_mm == pytest.approx(151.25)
    assert snapshot.pixel_pitch_mm == pytest.approx(0.055)
    assert snapshot.matrix_size_mm == pytest.approx(14.08)
    assert snapshot.visible_pixel_count == 400
    assert snapshot.shadow_pixel_count == 300
    assert snapshot.configuration["detector_enabled"] is True
    assert snapshot.metadata["detector_view_orientation"] == (
        "mirror_columns_viewed_from_incident_beam_side"
    )
    assert len(snapshot.configuration) >= 70


def test_capture_can_store_empty_geometric_mask_when_no_diffraction_overlay_is_active():
    geometry = InstrumentGeometry(detector_enabled=True, diffraction_enabled=False)
    snapshot = capture_detector_snapshot(geometry, sequence=1)
    assert snapshot.image.shape == (256, 256)
    assert snapshot.metadata["signal_kind"] == "geometrical_footprint_not_measured_intensity"
    assert snapshot.metadata["modelled_beam_available"] is False
    assert snapshot.visible_pixel_count == 0
    assert snapshot.shadow_pixel_count == 0


def test_scan_session_is_memory_only_until_explicit_collection_export(tmp_path: Path):
    session = ScanSession()
    added = session.add(_snapshot(1))
    assert session.count == 1
    assert session.dirty is True
    assert added.scan_id == "scan-1"

    target = tmp_path / "series.rscans"
    exported = session.export_bundle(target)
    assert exported == target.resolve()
    assert target.is_file()
    assert session.dirty is False

    restored = ScanSession()
    imported = restored.import_bundle(target)
    assert len(imported) == 1
    assert restored.count == 1
    assert restored.dirty is True
    assert restored.snapshots[0].configuration == session.snapshots[0].configuration
    np.testing.assert_array_equal(restored.snapshots[0].image, session.snapshots[0].image)


def test_import_bundle_is_atomic_when_a_later_entry_is_invalid(tmp_path: Path):
    source = tmp_path / "bad.rscans"
    with zipfile.ZipFile(source, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("images/bad.npy", b"not an npy")
        archive.writestr("manifest.json", json.dumps({
            "format": SCAN_BUNDLE_FORMAT,
            "version": 1,
            "coordinate_system_id": "omega_scale_cylinder_top_surface_v1",
            "scans": [{
                "scan_id": "bad", "sequence": 1, "label": "bad",
                "image_path": "images/bad.npy", "configuration": asdict(InstrumentGeometry()),
                "metadata": {"coordinate_system_id": "omega_scale_cylinder_top_surface_v1"},
            }],
        }))
    session = ScanSession((_snapshot(4),))
    before_ids = [item.scan_id for item in session.snapshots]
    with pytest.raises(Exception):
        session.import_bundle(source)
    assert [item.scan_id for item in session.snapshots] == before_ids


def test_duplicate_sequence_from_import_is_resequenced_without_losing_configuration():
    session = ScanSession((_snapshot(1),))
    imported = session.add(_snapshot(1))
    assert imported.sequence == 2
    assert imported.configuration["detector_enabled"] is True
    assert session.next_sequence == 3


def test_session_snapshots_are_always_returned_in_sequence_order():
    session = ScanSession((_snapshot(4), _snapshot(2), _snapshot(6), _snapshot(1), _snapshot(3)))
    assert [item.sequence for item in session.snapshots] == [1, 2, 3, 4, 6]


def test_detector_height_alignment_uses_absolute_active_matrix_centre_z():
    lower = _snapshot(1, z=145.0)
    upper = _snapshot(2, z=147.75)
    assert upper.detector_z_mm - lower.detector_z_mm == pytest.approx(2.75)
    assert upper.pixel_pitch_mm == lower.pixel_pitch_mm
    assert upper.matrix_size_mm == lower.matrix_size_mm
    assert lower.detector_z_min_mm == pytest.approx(137.96)
    assert lower.detector_z_max_mm == pytest.approx(152.04)
    assert upper.detector_z_min_mm == pytest.approx(140.71)
    assert upper.detector_z_max_mm == pytest.approx(154.79)


def test_snapshot_rejects_unsafe_identifier_and_unknown_lab_datum():
    good = _snapshot(1)
    with pytest.raises(ValueError, match="(?i)идентификатор"):
        DetectorScanSnapshot(
            scan_id="../escape", sequence=2, label="unsafe", captured_at=good.captured_at,
            image=good.image, configuration=good.configuration, metadata=good.metadata,
        )
    bad_configuration = dict(good.configuration)
    bad_configuration["lab_coordinate_system"] = "legacy_or_unknown"
    with pytest.raises(ValueError, match="систему координат"):
        DetectorScanSnapshot(
            scan_id="scan-safe", sequence=2, label="bad datum", captured_at=good.captured_at,
            image=good.image, configuration=bad_configuration, metadata=good.metadata,
        )


def test_snapshot_rejects_detector_position_that_conflicts_with_saved_geometry():
    good = _snapshot(1)
    bad_metadata = dict(good.metadata)
    bad_metadata["detector_center_lab_mm"] = [200.0, 0.0, good.detector_z_mm + 1.0]
    with pytest.raises(ValueError, match="не совпадает"):
        DetectorScanSnapshot(
            scan_id="scan-mismatch", sequence=2, label="mismatch",
            captured_at=good.captured_at, image=good.image,
            configuration=good.configuration, metadata=bad_metadata,
        )


def test_scan_rename_limit_is_enforced_by_the_session_model():
    session = ScanSession((_snapshot(1),))
    with pytest.raises(ValueError, match="120 символов"):
        session.rename("scan-1", "x" * 121)
    assert session.snapshots[0].label == "Scan 001"


def test_export_replaces_target_only_after_archive_is_complete(tmp_path: Path, monkeypatch):
    session = ScanSession((_snapshot(1),))
    target = tmp_path / "existing.rscans"
    target.write_bytes(b"previous-good-file")

    def fail_replace(_temporary, _target):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(scan_session_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated"):
        session.export_bundle(target)
    assert target.read_bytes() == b"previous-good-file"
    assert list(tmp_path.glob(".existing.rscans.*.tmp")) == []


def test_capture_uses_projected_scene_solids_for_exact_detector_shadow_mask(monkeypatch):
    geometry = InstrumentGeometry(detector_enabled=True, diffraction_enabled=True)
    detector = detector_assembly_geometry(geometry)
    center = np.asarray(detector.active_center, dtype=float)
    tangent = np.asarray(detector.tangent, dtype=float)
    radial = np.asarray(detector.radial, dtype=float)
    outgoing = radial.copy()
    source_center = center - 100.0 * outgoing

    def rectangle(origin, u0, u1, v0, v1):
        up = np.asarray((0.0, 0.0, 1.0))
        return np.asarray((
            origin + u0*tangent + v0*up,
            origin + u1*tangent + v0*up,
            origin + u1*tangent + v1*up,
            origin + u0*tangent + v1*up,
        ), dtype=float)

    source = rectangle(source_center, -2.0, 2.0, -2.0, 2.0)
    active = rectangle(center, -2.0, 2.0, -2.0, 2.0)
    blocker = rectangle(center - 50.0*outgoing, -1.0, 1.0, -2.0, 2.0)
    beam = SimpleNamespace(
        detector_active_intersection_lab_mm=active,
        outgoing_source_polygon_lab_mm=source,
        outgoing_direction_lab=outgoing,
        shadowed_ray_fraction=0.25,
        note="Контрольный тест: часть огибающей перекрыта.",
    )
    scene_data = SimpleNamespace(
        diffracted_beam=beam,
        solids={"ring_face": (blocker,)},
    )
    from roc_mcs.gui.instrument_kinematics import vtk_scene
    monkeypatch.setattr(vtk_scene, "build_instrument_scene_data",
                        lambda _geometry, theme="light": scene_data)

    snapshot = capture_detector_snapshot(geometry, sequence=1)
    assert snapshot.visible_pixel_count > 0
    assert snapshot.shadow_pixel_count > 0
    assert snapshot.metadata["shadowed_ray_fraction"] == pytest.approx(
        snapshot.metadata["shadowed_pixel_fraction"]
    )
    assert snapshot.metadata["shadow_boundary_method"] == "projected_opaque_triangle_silhouette_v1"
    assert snapshot.metadata["shadow_projected_triangle_count"] == 2
    assert snapshot.metadata["modelled_beam_available"] is True
    assert snapshot.metadata["beam_note"].startswith(beam.note)
    assert snapshot.metadata["detector_center_lab_mm"] == pytest.approx(center.tolist())



def test_scan_preview_uses_the_palette_captured_with_each_snapshot():
    snapshot = _snapshot()
    snapshot.metadata["beam_appearance"] = normalize_beam_appearance({
        "outgoing_color": "#2A91C8",
        "shadow_mode": "distinct",
        "shadow_color": "#D85A43",
    })
    rgb = detector_mask_to_rgb(
        orient_detector_mask_for_beam_side_view(snapshot.image), snapshot.metadata["beam_appearance"]
    )
    # The beam-side presentation mirrors columns but preserves class labels.
    assert np.any(np.all(rgb == (0x2A, 0x91, 0xC8), axis=2))
    assert np.any(np.all(rgb == (0xD8, 0x5A, 0x43), axis=2))


def test_scan_preview_honours_hidden_shadow_mode_without_changing_mask():
    snapshot = _snapshot()
    original_mask = snapshot.image.copy()
    snapshot.metadata["beam_appearance"] = normalize_beam_appearance({
        "outgoing_color": "#2A91C8",
        "shadow_mode": "hidden",
        "shadow_color": "#D85A43",
    })
    rgb = detector_mask_to_rgb(
        orient_detector_mask_for_beam_side_view(snapshot.image), snapshot.metadata["beam_appearance"]
    )
    assert np.any(np.all(rgb == (0x2A, 0x91, 0xC8), axis=2))
    assert not np.any(np.all(rgb == (0xD8, 0x5A, 0x43), axis=2))
    np.testing.assert_array_equal(snapshot.image, original_mask)


def test_add_many_is_atomic_when_one_snapshot_is_invalid():
    session = ScanSession((_snapshot(1),))
    before_ids = tuple(item.scan_id for item in session.snapshots)
    before_revision = session._revision
    valid = _snapshot(2)
    invalid = _snapshot(3)
    invalid.configuration = "not-a-configuration-dict"
    with pytest.raises(ValueError):
        session.add_many((valid, invalid))
    assert tuple(item.scan_id for item in session.snapshots) == before_ids
    assert session._revision == before_revision


def test_add_many_commits_complete_batch_with_one_revision():
    session = ScanSession((_snapshot(1),))
    before_revision = session._revision
    added = session.add_many((_snapshot(2), _snapshot(3)))
    assert len(added) == 2
    assert session.count == 3
    assert session._revision == before_revision + 1
    assert [item.sequence for item in session.snapshots] == [1, 2, 3]
