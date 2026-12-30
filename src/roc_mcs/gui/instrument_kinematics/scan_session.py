from __future__ import annotations

"""Session-scoped detector snapshots for the instrument-kinematics workbench.

A snapshot stores a pixelated *geometrical footprint* (visible / shadowed), the
complete InstrumentGeometry input that produced it, and detector-plane LAB
metadata.  It is deliberately not a photon-count or RCI intensity simulator.
Nothing is written to disk until the user explicitly exports a scan bundle.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping
import copy
import json
import math
import os
import re
import tempfile
import uuid
import zipfile

import numpy as np

from roc_mcs.diffraction_geometry.detector_assembly import detector_assembly_geometry
from roc_mcs.diffraction_geometry.instrument_occlusion import project_occluder_polygons_to_detector
from roc_mcs.diffraction_geometry.instrument_kinematics import (
    InstrumentGeometry,
    LAB_COORDINATE_SYSTEM_ID,
    geometry_from_mapping,
    state,
)
from .beam_appearance_model import normalize_beam_appearance

SCAN_BUNDLE_FORMAT = "roc-mcs-detector-scans"
SCAN_BUNDLE_VERSION = 2
DETECTOR_PIXEL_COUNT = 256


class ScanCaptureError(RuntimeError):
    """The current instrument pose cannot be captured as a detector snapshot."""


def _json_copy(value: Any) -> Any:
    """Return a detached JSON-compatible copy, rejecting non-finite numbers."""
    def convert(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, (np.integer,)):
            return int(item)
        if isinstance(item, (np.floating,)):
            item = float(item)
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("Конфигурация снимка содержит NaN или бесконечность.")
        if isinstance(item, Mapping):
            return {str(k): convert(v) for k, v in item.items()}
        if isinstance(item, (tuple, list)):
            return [convert(v) for v in item]
        if item is None or isinstance(item, (str, int, float, bool)):
            return item
        raise TypeError(f"Неподдерживаемое значение конфигурации: {type(item).__name__}")
    return convert(value)


def _polygon_mask(
    polygon_lab_mm: np.ndarray,
    *,
    detector_center_lab_mm: np.ndarray,
    detector_tangent_lab: np.ndarray,
    matrix_size_mm: float,
    pixel_count: int,
) -> np.ndarray:
    """Rasterise one LAB polygon at detector pixel centres.

    Pixel columns increase along detector tangent (+u); rows decrease along
    LAB +Z, so the top row is the physically higher edge of the sensor.
    The mask is clipped to the active CdTe square by construction.
    """
    polygon = np.asarray(polygon_lab_mm, dtype=np.float64)
    empty = np.zeros((pixel_count, pixel_count), dtype=bool)
    if polygon.ndim != 2 or polygon.shape[1] != 3 or len(polygon) < 3:
        return empty
    if not np.isfinite(polygon).all():
        raise ValueError("Полигон следа на детекторе содержит нечисловые координаты.")

    relative = polygon - np.asarray(detector_center_lab_mm, dtype=np.float64)
    u = relative @ np.asarray(detector_tangent_lab, dtype=np.float64)
    v = relative @ np.array((0.0, 0.0, 1.0), dtype=np.float64)
    half = 0.5 * float(matrix_size_mm)
    pitch = float(matrix_size_mm) / int(pixel_count)
    # Pixel-centre coordinates, in millimetres on the active surface.
    x = (np.arange(pixel_count, dtype=np.float64) + 0.5) * pitch - half
    y = half - (np.arange(pixel_count, dtype=np.float64) + 0.5) * pitch
    xx, yy = np.meshgrid(x, y)
    inside = np.zeros_like(empty)
    # Even/odd crossing rule.  Horizontal edges are ignored; vertices are
    # treated with the standard half-open interval to avoid double counting.
    for index in range(len(u)):
        x0, y0 = float(u[index]), float(v[index])
        x1, y1 = float(u[(index + 1) % len(u)]), float(v[(index + 1) % len(v)])
        if abs(y1 - y0) <= 1.0e-14:
            continue
        crosses = ((y0 > yy) != (y1 > yy))
        x_cross = x0 + (yy - y0) * (x1 - x0) / (y1 - y0)
        inside ^= crosses & (xx < x_cross)
    return inside


def rasterise_detector_footprint(
    visible_polygons_lab_mm: Iterable[np.ndarray],
    shadow_polygons_lab_mm: Iterable[np.ndarray],
    *,
    detector_center_lab_mm: Iterable[float],
    detector_tangent_lab: Iterable[float],
    matrix_size_mm: float,
    pixel_count: int = DETECTOR_PIXEL_COUNT,
) -> np.ndarray:
    """Return uint8 image: 0=background, 1=visible, 2=shadowed counterfactual.

    Shadow is assigned last and therefore wins if rasterisation places the
    two geometrical regions into the same pixel.  No anti-aliasing or intensity
    interpolation is implied: this is a categorical footprint map.
    """
    size = int(pixel_count)
    matrix = float(matrix_size_mm)
    if size < 8 or size > 4096:
        raise ValueError("Недопустимое разрешение матрицы детектора.")
    if not math.isfinite(matrix) or matrix <= 0.0:
        raise ValueError("Размер активной матрицы должен быть положительным.")
    center = np.asarray(tuple(detector_center_lab_mm), dtype=np.float64)
    tangent = np.asarray(tuple(detector_tangent_lab), dtype=np.float64)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("Некорректный центр активной матрицы детектора.")
    if tangent.shape != (3,) or not np.isfinite(tangent).all():
        raise ValueError("Некорректная касательная ось детектора.")
    norm = float(np.linalg.norm(tangent))
    if norm <= 1.0e-12:
        raise ValueError("Касательная ось детектора не может быть нулевой.")
    tangent = tangent / norm

    image = np.zeros((size, size), dtype=np.uint8)
    for polygon in (() if visible_polygons_lab_mm is None else visible_polygons_lab_mm):
        image[_polygon_mask(
            polygon, detector_center_lab_mm=center, detector_tangent_lab=tangent,
            matrix_size_mm=matrix, pixel_count=size,
        )] = 1
    for polygon in (() if shadow_polygons_lab_mm is None else shadow_polygons_lab_mm):
        image[_polygon_mask(
            polygon, detector_center_lab_mm=center, detector_tangent_lab=tangent,
            matrix_size_mm=matrix, pixel_count=size,
        )] = 2
    return image


def orient_detector_mask_for_beam_side_view(image: np.ndarray) -> np.ndarray:
    """Reflect columns for display while preserving the stored physical U axis.

    Looking at the active detector face from the incident-beam side, the
    laboratory/local-U convention is mirrored about the vertical image axis.
    This is a presentation-only operation: callers must not mutate or replace
    the immutable-by-convention source mask with the returned view.
    """
    values = np.asarray(image)
    if values.ndim != 2:
        raise ValueError("Маска детектора должна быть двумерной.")
    return np.fliplr(values)


def projected_occluder_shadow_mask(
    source_polygon_lab_mm: np.ndarray,
    outgoing_direction_lab: Iterable[float],
    occluder_polygons_lab_mm: Iterable[np.ndarray],
    *,
    detector_center_lab_mm: Iterable[float],
    detector_radial_lab: Iterable[float],
    detector_tangent_lab: Iterable[float],
    matrix_size_mm: float,
    pixel_count: int = DETECTOR_PIXEL_COUNT,
) -> tuple[np.ndarray, int]:
    """Rasterise domain-level projected occluder silhouettes onto detector pixels.

    Geometry and finite source-to-detector clipping live in
    ``diffraction_geometry.instrument_occlusion``.  This GUI/session adapter
    performs only the final detector-local pixel classification.
    """
    center = np.asarray(tuple(detector_center_lab_mm), dtype=np.float64)
    radial = np.asarray(tuple(detector_radial_lab), dtype=np.float64)
    tangent = np.asarray(tuple(detector_tangent_lab), dtype=np.float64)
    size = int(pixel_count)
    if size < 8 or size > 4096:
        raise ValueError("Недопустимое разрешение матрицы детектора.")
    shadow = np.zeros((size, size), dtype=bool)
    polygons = project_occluder_polygons_to_detector(
        source_polygon_lab_mm,
        outgoing_direction_lab,
        occluder_polygons_lab_mm,
        detector_center_lab_mm=center,
        detector_radial_lab=radial,
    )
    for polygon in polygons:
        shadow |= _polygon_mask(
            polygon,
            detector_center_lab_mm=center,
            detector_tangent_lab=tangent,
            matrix_size_mm=matrix_size_mm,
            pixel_count=size,
        )
    return shadow, len(polygons)


@dataclass(slots=True)
class DetectorScanSnapshot:
    """One reproducible, in-memory detector state."""

    scan_id: str
    sequence: int
    label: str
    captured_at: str
    image: np.ndarray
    configuration: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    signal_total: np.ndarray | None = None
    signal_kalpha1: np.ndarray | None = None
    signal_kalpha2: np.ndarray | None = None
    signal_standard_error: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.scan_id = str(self.scan_id or uuid.uuid4().hex)
        if re.fullmatch(r"[A-Za-z0-9_-]{1,80}", self.scan_id) is None:
            raise ValueError("Идентификатор снимка содержит недопустимые символы.")
        self.sequence = int(self.sequence)
        self.label = str(self.label or f"Scan {self.sequence:03d}")
        self.captured_at = str(self.captured_at or datetime.now(timezone.utc).isoformat())
        if len(self.captured_at) > 80:
            raise ValueError("Метка времени снимка имеет недопустимую длину.")
        image = np.asarray(self.image)
        if image.ndim != 2 or image.shape[0] != image.shape[1]:
            raise ValueError("Маска детектора должна быть квадратным двумерным массивом.")
        if image.dtype.kind not in "ui" or np.any(image < 0) or np.any(image > 2):
            raise ValueError("Маска должна быть целочисленной и содержать только классы 0, 1 и 2.")
        if image.shape[0] < 8 or image.shape[0] > 4096:
            raise ValueError("Недопустимый размер изображения снимка.")
        self.image = np.ascontiguousarray(image.astype(np.uint8, copy=True))
        if self.sequence < 1:
            raise ValueError("Порядковый номер снимка должен быть положительным.")
        if len(self.label) > 120:
            raise ValueError("Название снимка не должно превышать 120 символов.")
        self.label = self.label.strip() or f"Scan {self.sequence:03d}"
        if not isinstance(self.configuration, Mapping):
            raise ValueError("Снимок не содержит словарь полной конфигурации прибора.")
        if not isinstance(self.metadata, Mapping):
            raise ValueError("Метаданные снимка должны быть словарём.")
        self.configuration = _json_copy(self.configuration)
        self.metadata = _json_copy(self.metadata)
        signal_values = (self.signal_total, self.signal_kalpha1, self.signal_kalpha2)
        if any(value is not None for value in signal_values):
            if any(value is None for value in signal_values):
                raise ValueError("Модельный сигнал должен содержать total, Kα₁ и Kα₂ карты совместно.")
            for field_name in ("signal_total", "signal_kalpha1", "signal_kalpha2"):
                array = np.asarray(getattr(self, field_name), dtype=np.float64)
                if (array.shape != image.shape or not np.isfinite(array).all()
                        or np.any(array < 0.0)):
                    raise ValueError(f"{field_name} должна быть конечной неотрицательной матрицей той же формы.")
                array = np.ascontiguousarray(array.copy())
                array.setflags(write=False)
                setattr(self, field_name, array)
            if self.signal_standard_error is not None:
                array = np.asarray(self.signal_standard_error, dtype=np.float64)
                if (array.shape != image.shape or not np.isfinite(array).all()
                        or np.any(array < 0.0)):
                    raise ValueError("signal_standard_error должна быть конечной неотрицательной матрицей той же формы.")
                array = np.ascontiguousarray(array.copy())
                array.setflags(write=False)
                self.signal_standard_error = array
            else:
                self.signal_standard_error = np.zeros_like(self.signal_total)
                self.signal_standard_error.setflags(write=False)
            expected_kind = "modelled_primary_beam_fluence_relative"
            if self.metadata.get("signal_kind", expected_kind) != expected_kind:
                raise ValueError("Модельные карты требуют signal_kind=modelled_primary_beam_fluence_relative.")
            self.metadata["signal_kind"] = expected_kind
            ratio = float(self.metadata.get("kalpha2_relative_weight", 1.0))
            if not math.isfinite(ratio) or ratio < 0.0:
                raise ValueError("kalpha2_relative_weight должен быть конечным и неотрицательным.")
            if not np.allclose(self.signal_total, self.signal_kalpha1 + ratio*self.signal_kalpha2,
                               rtol=2e-7, atol=1e-12):
                raise ValueError("Суммарная карта не совпадает с Kα₁ + вес(Kα₂)·Kα₂.")
            self.metadata["kalpha2_relative_weight"] = ratio
        else:
            if self.signal_standard_error is not None:
                raise ValueError("Карта ошибки не может храниться без модельных сигналов.")
            if self.metadata.get("signal_kind", "geometrical_footprint_not_measured_intensity") != (
                "geometrical_footprint_not_measured_intensity"
            ):
                raise ValueError("Неизвестный тип сигнала снимка без модельных карт.")
        if "beam_appearance" in self.metadata:
            self.metadata["beam_appearance"] = normalize_beam_appearance(
                self.metadata["beam_appearance"]
            )
        self.metadata.setdefault(
            "detector_view_orientation",
            "mirror_columns_viewed_from_incident_beam_side",
        )
        # A scan is meaningful only in the same explicitly named LAB datum as
        # the live application. Never silently migrate an old/ambiguous datum
        # during import: that could make Z-alignment and restore scientifically wrong.
        if self.configuration.get("lab_coordinate_system") != LAB_COORDINATE_SYSTEM_ID:
            raise ValueError("Конфигурация снимка использует неизвестную систему координат LAB.")
        if self.metadata.get("coordinate_system_id") != LAB_COORDINATE_SYSTEM_ID:
            raise ValueError("Метаданные снимка не подтверждают текущую систему координат LAB.")
        # Fail at construction/import time rather than later when a scan is restored.
        geometry, _migration_notices = geometry_from_mapping(self.configuration)
        geometry.validate()
        if not bool(geometry.detector_enabled):
            raise ValueError("Снимок не может ссылаться на конфигурацию с выключенным детектором.")
        expected_detector = detector_assembly_geometry(geometry)
        pixel_count = int(self.metadata.get("pixel_count", image.shape[0]))
        if pixel_count != image.shape[0]:
            raise ValueError("Разрешение маски не совпадает с метаданными снимка.")
        if pixel_count != DETECTOR_PIXEL_COUNT:
            raise ValueError(
                f"Версия формата снимка поддерживает матрицу {DETECTOR_PIXEL_COUNT}×{DETECTOR_PIXEL_COUNT}."
            )
        matrix_size = float(self.metadata.get("matrix_size_mm", self.metadata.get(
            "pixel_pitch_mm", 0.055
        ) * pixel_count))
        if not math.isfinite(matrix_size) or matrix_size <= 0.0:
            raise ValueError("Некорректный физический размер матрицы в метаданных снимка.")
        pixel_pitch = float(self.metadata.get("pixel_pitch_mm", matrix_size / pixel_count))
        if not math.isfinite(pixel_pitch) or pixel_pitch <= 0.0:
            raise ValueError("Некорректный размер пикселя в метаданных снимка.")
        if not math.isclose(pixel_pitch * pixel_count, matrix_size, rel_tol=1.0e-7, abs_tol=1.0e-7):
            raise ValueError("Размер пикселя не согласован с физическим размером матрицы.")
        center = np.asarray(self.metadata.get("detector_center_lab_mm", (0.0, 0.0, 0.0)), dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("Некорректная LAB-координата центра детектора в метаданных снимка.")
        if not np.allclose(center, expected_detector.active_center, atol=1.0e-6, rtol=0.0):
            raise ValueError("Центр матрицы в снимке не совпадает с центром детектора из конфигурации.")
        tangent_value = self.metadata.get("detector_tangent_lab")
        if tangent_value is None:
            raise ValueError("В снимке отсутствует локальная ось U активной матрицы детектора.")
        tangent = np.asarray(tangent_value, dtype=float)
        if tangent.shape != (3,) or not np.isfinite(tangent).all() or np.linalg.norm(tangent) <= 1.0e-12:
            raise ValueError("Некорректная локальная ось U детектора в метаданных снимка.")
        tangent = tangent / np.linalg.norm(tangent)
        if not np.allclose(tangent, expected_detector.tangent, atol=1.0e-8, rtol=0.0):
            raise ValueError("Ось U матрицы в снимке не совпадает с углом детектора в конфигурации.")
        self.metadata["detector_tangent_lab"] = tangent.tolist()
        vertical_value = self.metadata.get("detector_vertical_lab", (0.0, 0.0, 1.0))
        vertical = np.asarray(vertical_value, dtype=float)
        if (vertical.shape != (3,) or not np.isfinite(vertical).all()
                or not np.allclose(vertical, (0.0, 0.0, 1.0), atol=1.0e-9, rtol=0.0)):
            raise ValueError("Z-align поддерживает только вертикальную ось матрицы вдоль LAB +Z.")
        if not math.isclose(matrix_size, float(geometry.detector_matrix_size_mm), rel_tol=0.0, abs_tol=1.0e-7):
            raise ValueError("Размер активной матрицы не совпадает с размером из конфигурации.")
        for key in ("shadowed_ray_fraction",):
            if key in self.metadata:
                value = self.metadata[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ValueError(f"Метаданные снимка содержат некорректное поле {key}.")
        for key in ("shadowed_ray_fraction", "shadowed_pixel_fraction"):
            if key in self.metadata and not 0.0 <= float(self.metadata[key]) <= 1.0:
                raise ValueError(f"Доля затенения {key} должна находиться в диапазоне от 0 до 1.")
        expected_scalars = {
            "detector_angle_deg": float(geometry.detector_angle_deg),
            "detector_vertical_offset_mm": float(geometry.detector_vertical_offset_mm),
            "omega_deg": float(geometry.omega_deg),
            "psi_deg": float(geometry.psi_deg),
            "carrier_transverse_offset_mm": float(geometry.carrier_transverse_offset_mm),
            "incident_beam_height_above_omega_surface_mm": float(
                geometry.incident_beam_height_above_omega_surface_mm
            ),
        }
        for key, expected_value in expected_scalars.items():
            if key in self.metadata:
                value = self.metadata[key]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(float(value))):
                    raise ValueError(f"Метаданные снимка содержат некорректное поле {key}.")
                if not math.isclose(float(value), expected_value, rel_tol=0.0, abs_tol=1.0e-7):
                    raise ValueError(f"Поле {key} в метаданных не совпадает с конфигурацией.")
            else:
                self.metadata[key] = expected_value
        expected_normal = np.asarray(expected_detector.radial, dtype=float)
        normal_value = self.metadata.get("detector_normal_lab", expected_normal.tolist())
        normal = np.asarray(normal_value, dtype=float)
        if (normal.shape != (3,) or not np.isfinite(normal).all()
                or not np.allclose(normal / max(float(np.linalg.norm(normal)), 1.0e-15),
                                   expected_normal, atol=1.0e-8, rtol=0.0)):
            raise ValueError("Нормаль матрицы в снимке не совпадает с конфигурацией детектора.")
        expected_sample = np.asarray(state(geometry).sample_center, dtype=float)
        sample_value = self.metadata.get("sample_center_lab_mm", expected_sample.tolist())
        sample_center = np.asarray(sample_value, dtype=float)
        if (sample_center.shape != (3,) or not np.isfinite(sample_center).all()
                or not np.allclose(sample_center, expected_sample, atol=1.0e-6, rtol=0.0)):
            raise ValueError("Центр образца в метаданных не совпадает с конфигурацией.")
        visible_count = int(np.count_nonzero(self.image == 1))
        shadow_count = int(np.count_nonzero(self.image == 2))
        shadow_fraction = shadow_count / max(1, visible_count + shadow_count)
        expected_counts = {
            "visible_pixel_count": visible_count,
            "shadow_pixel_count": shadow_count,
        }
        for key, expected_value in expected_counts.items():
            if key in self.metadata and int(self.metadata[key]) != expected_value:
                raise ValueError(f"Счётчик {key} не совпадает с пиксельной маской.")
            self.metadata[key] = expected_value
        if "shadowed_pixel_fraction" in self.metadata and not math.isclose(
            float(self.metadata["shadowed_pixel_fraction"]), shadow_fraction,
            rel_tol=0.0, abs_tol=1.0e-9,
        ):
            raise ValueError("Доля затенённых пикселей не совпадает с маской детектора.")
        self.metadata["shadowed_pixel_fraction"] = shadow_fraction
        expected_z_bounds = {
            "detector_z_min_mm": float(center[2] - 0.5 * matrix_size),
            "detector_z_max_mm": float(center[2] + 0.5 * matrix_size),
        }
        for key, expected_value in expected_z_bounds.items():
            if key in self.metadata and not math.isclose(
                float(self.metadata[key]), expected_value, rel_tol=0.0, abs_tol=1.0e-7,
            ):
                raise ValueError(f"Граница матрицы {key} не согласована с её центром и размером.")
            self.metadata[key] = expected_value
        self.metadata.setdefault(
            "signal_kind",
            "modelled_primary_beam_fluence_relative" if self.signal_total is not None
            else "geometrical_footprint_not_measured_intensity",
        )
        self.metadata.setdefault("pixel_count", pixel_count)
        self.metadata.setdefault("matrix_size_mm", matrix_size)
        self.metadata.setdefault("pixel_pitch_mm", pixel_pitch)
        self.metadata.setdefault("detector_center_lab_mm", center.tolist())
        self.metadata.setdefault("detector_vertical_lab", [0.0, 0.0, 1.0])
        self.metadata["detector_normal_lab"] = expected_normal.tolist()
        self.metadata.setdefault("sample_center_lab_mm", expected_sample.tolist())
        self.metadata.setdefault("shadowed_ray_fraction", 0.0)
        self.metadata.setdefault("visible_pixel_count", visible_count)
        self.metadata.setdefault("shadow_pixel_count", shadow_count)

    @property
    def detector_z_mm(self) -> float:
        return float(self.metadata.get("detector_center_lab_mm", (0.0, 0.0, 0.0))[2])

    @property
    def detector_z_min_mm(self) -> float:
        return self.detector_z_mm - 0.5 * self.matrix_size_mm

    @property
    def detector_z_max_mm(self) -> float:
        return self.detector_z_mm + 0.5 * self.matrix_size_mm

    @property
    def detector_angle_deg(self) -> float:
        return float(self.metadata.get("detector_angle_deg", 0.0))

    @property
    def pixel_pitch_mm(self) -> float:
        return float(self.metadata.get("pixel_pitch_mm", 0.055))

    @property
    def matrix_size_mm(self) -> float:
        return float(self.metadata.get("matrix_size_mm", self.image.shape[0] * self.pixel_pitch_mm))

    @property
    def visible_pixel_count(self) -> int:
        return int(np.count_nonzero(self.image == 1))

    @property
    def shadow_pixel_count(self) -> int:
        return int(np.count_nonzero(self.image == 2))

    def detached(self) -> "DetectorScanSnapshot":
        return DetectorScanSnapshot(
            scan_id=self.scan_id,
            sequence=self.sequence,
            label=self.label,
            captured_at=self.captured_at,
            image=self.image.copy(),
            configuration=copy.deepcopy(self.configuration),
            metadata=copy.deepcopy(self.metadata),
            signal_total=None if self.signal_total is None else self.signal_total.copy(),
            signal_kalpha1=None if self.signal_kalpha1 is None else self.signal_kalpha1.copy(),
            signal_kalpha2=None if self.signal_kalpha2 is None else self.signal_kalpha2.copy(),
            signal_standard_error=None if self.signal_standard_error is None else self.signal_standard_error.copy(),
        )


def capture_detector_snapshot(
    geometry: InstrumentGeometry,
    *,
    sequence: int,
    label: str | None = None,
    beam_appearance: Mapping[str, Any] | None = None,
) -> DetectorScanSnapshot:
    """Capture a detector footprint from exact projected opaque-mesh silhouettes."""
    from .vtk_scene import OCCLUDER_MATERIAL_NAMES, build_instrument_scene_data

    geometry.validate()
    appearance = normalize_beam_appearance(dict(beam_appearance or {}))
    if not bool(geometry.detector_enabled):
        raise ScanCaptureError("Детектор выключен в текущей конфигурации.")

    detector = detector_assembly_geometry(geometry)
    # Use the same render-scene solids and diffraction solution as the live 3D
    # view, but rasterise occlusion from projected CAD triangles rather than
    # copying its coarse triangular ray-lattice approximation.
    scene_data = build_instrument_scene_data(geometry, theme="dark")
    diffracted = scene_data.diffracted_beam
    image = np.zeros((DETECTOR_PIXEL_COUNT, DETECTOR_PIXEL_COUNT), dtype=np.uint8)
    projected_occluder_count = 0

    if diffracted is not None:
        full_footprint = np.asarray(
            diffracted.detector_active_intersection_lab_mm, dtype=np.float64,
        )
        if full_footprint.ndim == 2 and full_footprint.shape[1:] == (3,) and len(full_footprint) >= 3:
            beam_mask = rasterise_detector_footprint(
                (full_footprint,), (),
                detector_center_lab_mm=detector.active_center,
                detector_tangent_lab=detector.tangent,
                matrix_size_mm=float(geometry.detector_matrix_size_mm),
                pixel_count=DETECTOR_PIXEL_COUNT,
            ) > 0
            occluder_polygons = tuple(
                polygon
                for material in OCCLUDER_MATERIAL_NAMES
                for polygon in scene_data.solids.get(material, ())
            )
            shadow_mask, projected_occluder_count = projected_occluder_shadow_mask(
                diffracted.outgoing_source_polygon_lab_mm,
                diffracted.outgoing_direction_lab,
                occluder_polygons,
                detector_center_lab_mm=detector.active_center,
                detector_radial_lab=detector.radial,
                detector_tangent_lab=detector.tangent,
                matrix_size_mm=float(geometry.detector_matrix_size_mm),
                pixel_count=DETECTOR_PIXEL_COUNT,
            )
            shadow_mask &= beam_mask
            image[beam_mask] = 1
            image[shadow_mask] = 2

    pitch = float(geometry.detector_matrix_size_mm) / DETECTOR_PIXEL_COUNT
    sample_center = np.asarray(state(geometry).sample_center, dtype=float)
    note = (
        str(diffracted.note) if diffracted is not None
        else "Дифрагированный след не рассчитан для текущей конфигурации "
             "(дифракция выключена или расчёт для текущей позы недоступен)."
    )
    shadowed_pixel_fraction = float(
        np.count_nonzero(image == 2) / max(1, np.count_nonzero(image > 0))
    )
    if diffracted is not None and projected_occluder_count:
        # The domain beam note may contain the older coarse-ray percentage.
        # Remove only that appended estimate so the snapshot never reports a
        # stale fraction next to the exact raster mask.
        stale_estimate = " Препятствия установки перекрывают около "
        if stale_estimate in note:
            note = note.split(stale_estimate, 1)[0].rstrip()
        note += (
            f" Для снимка граница затенения получена прямой проекцией "
            f"треугольных граней непрозрачных деталей на матрицу; по пиксельной "
            f"маске перекрыто {100.0 * shadowed_pixel_fraction:.2f}% площади "
            f"геометрического пятна. Классификация выполняется в центрах "
            f"пикселей; остаточная дискретность не превышает одного пикселя."
        )
    metadata = {
        "coordinate_system_id": LAB_COORDINATE_SYSTEM_ID,
        "coordinate_system_description": "LAB: top surface of omega graduated cylinder is Z=0; +Z upward; +X incident-beam direction.",
        "detector_center_lab_mm": np.asarray(detector.active_center, dtype=float).tolist(),
        "detector_vertical_lab": [0.0, 0.0, 1.0],
        "detector_tangent_lab": np.asarray(detector.tangent, dtype=float).tolist(),
        "detector_normal_lab": np.asarray(detector.radial, dtype=float).tolist(),
        "detector_angle_deg": float(geometry.detector_angle_deg),
        "detector_vertical_offset_mm": float(geometry.detector_vertical_offset_mm),
        "matrix_size_mm": float(geometry.detector_matrix_size_mm),
        "pixel_count": DETECTOR_PIXEL_COUNT,
        "pixel_pitch_mm": pitch,
        "detector_z_min_mm": float(detector.active_center[2]) - 0.5*float(geometry.detector_matrix_size_mm),
        "detector_z_max_mm": float(detector.active_center[2]) + 0.5*float(geometry.detector_matrix_size_mm),
        "sample_center_lab_mm": sample_center.tolist(),
        "omega_deg": float(geometry.omega_deg),
        "psi_deg": float(geometry.psi_deg),
        "carrier_transverse_offset_mm": float(geometry.carrier_transverse_offset_mm),
        "detector_gamma_deg": float(geometry.detector_angle_deg),
        "incident_beam_height_above_omega_surface_mm": float(
            geometry.incident_beam_height_above_omega_surface_mm
        ),
        # This fraction agrees with the exact pixel footprint stored below.
        # It is an area fraction on a uniform detector grid, not a sampled-ray
        # count and not a photon-intensity fraction.
        "shadowed_ray_fraction": shadowed_pixel_fraction,
        "visible_pixel_count": int(np.count_nonzero(image == 1)),
        "shadow_pixel_count": int(np.count_nonzero(image == 2)),
        "shadowed_pixel_fraction": shadowed_pixel_fraction,
        "shadow_boundary_method": "projected_opaque_triangle_silhouette_v1",
        "shadow_projected_triangle_count": int(projected_occluder_count),
        "detector_view_orientation": "mirror_columns_viewed_from_incident_beam_side",
        # Freeze the visual palette with the scan. A later palette edit must
        # not silently recolour an earlier experimental-geometry snapshot.
        "beam_appearance_schema_version": 1,
        "beam_appearance": appearance,
        "beam_note": note,
        "signal_kind": "geometrical_footprint_not_measured_intensity",
        "modelled_beam_available": bool(diffracted is not None),
        "has_visible_footprint": bool(np.any(image == 1)),
        "has_shadow_footprint": bool(np.any(image == 2)),
    }
    return DetectorScanSnapshot(
        scan_id=uuid.uuid4().hex,
        sequence=int(sequence),
        label=label or f"Scan {int(sequence):03d}",
        captured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        image=image,
        configuration=as_geometry_dict(geometry),
        metadata=metadata,
    )


def capture_modelled_detector_snapshot(
    geometry: InstrumentGeometry,
    result,
    *,
    sequence: int,
    label: str | None = None,
    scan_series: Mapping[str, Any] | None = None,
) -> DetectorScanSnapshot:
    """Store a modelled primary-beam fluence map in the shared scan session.

    ``image`` remains the legacy categorical mask shape (0/1/2), but for a
    modelled scan it means non-zero simulated fluence (0/1, no shadow class).
    The four float64 signal arrays are stored separately and survive archive
    export/import without being quantised into the legacy mask.
    """
    geometry.validate()
    if not bool(geometry.detector_enabled):
        raise ScanCaptureError("Детектор выключен в текущей конфигурации.")
    result_ratio = float(result.kalpha2_relative_weight)
    geometry_ratio = float(geometry.detector_kalpha2_relative_weight)
    if not math.isclose(result_ratio, geometry_ratio, rel_tol=0.0, abs_tol=1.0e-12):
        raise ScanCaptureError(
            "Спектральный вес Kα₂ в результате не совпадает с зафиксированной конфигурацией прибора."
        )
    total = np.asarray(result.total, dtype=np.float64)
    k1 = np.asarray(result.kalpha1, dtype=np.float64)
    k2 = np.asarray(result.kalpha2, dtype=np.float64)
    error = np.asarray(result.standard_error, dtype=np.float64)
    if total.shape != (DETECTOR_PIXEL_COUNT, DETECTOR_PIXEL_COUNT):
        raise ScanCaptureError("Модельный сигнал должен иметь размер 256×256.")
    if any(array.shape != total.shape for array in (k1, k2, error)):
        raise ScanCaptureError("Компоненты модельного сигнала имеют разные размеры.")
    if not all(np.isfinite(array).all() and np.all(array >= 0.0) for array in (total, k1, k2, error)):
        raise ScanCaptureError("Модельный сигнал содержит некорректные значения.")

    detector = detector_assembly_geometry(geometry)
    center = np.asarray(detector.active_center, dtype=np.float64)
    tangent = np.asarray(detector.tangent, dtype=np.float64)
    normal = np.asarray(detector.radial, dtype=np.float64)
    vertical = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    matrix_size = float(geometry.detector_matrix_size_mm)
    pixel_pitch = matrix_size / DETECTOR_PIXEL_COUNT
    mask = (total > 0.0).astype(np.uint8)
    visible_count = int(np.count_nonzero(mask))
    metadata = {
        "coordinate_system_id": LAB_COORDINATE_SYSTEM_ID,
        "coordinate_system_description": (
            "LAB: top surface of omega graduated cylinder is Z=0; +Z upward; +X incident-beam direction."
        ),
        "detector_center_lab_mm": center.tolist(),
        "detector_tangent_lab": tangent.tolist(),
        "detector_normal_lab": normal.tolist(),
        "detector_vertical_lab": vertical.tolist(),
        "detector_angle_deg": float(geometry.detector_angle_deg),
        "detector_vertical_offset_mm": float(geometry.detector_vertical_offset_mm),
        "matrix_size_mm": matrix_size,
        "pixel_count": DETECTOR_PIXEL_COUNT,
        "pixel_pitch_mm": pixel_pitch,
        "detector_z_min_mm": float(center[2] - 0.5*matrix_size),
        "detector_z_max_mm": float(center[2] + 0.5*matrix_size),
        "sample_center_lab_mm": np.asarray(state(geometry).sample_center, dtype=float).tolist(),
        "omega_deg": float(geometry.omega_deg),
        "psi_deg": float(geometry.psi_deg),
        "carrier_transverse_offset_mm": float(geometry.carrier_transverse_offset_mm),
        "detector_gamma_deg": float(geometry.detector_angle_deg),
        "incident_beam_height_above_omega_surface_mm": float(
            geometry.incident_beam_height_above_omega_surface_mm
        ),
        "shadowed_ray_fraction": 0.0,
        "visible_pixel_count": visible_count,
        "shadow_pixel_count": 0,
        "shadowed_pixel_fraction": 0.0,
        "detector_view_orientation": "mirror_columns_viewed_from_incident_beam_side",
        "beam_appearance_schema_version": 1,
        "beam_appearance": normalize_beam_appearance({}),
        "signal_kind": "modelled_primary_beam_fluence_relative",
        "modelled_beam_available": True,
        "fluence_unit": "relative_weight_per_normalized_characteristic_line",
        "kalpha2_relative_weight": float(result.kalpha2_relative_weight),
        "phase_space_power": int(result.phase_space_power),
        "phase_space_replicates": int(result.replicate_count),
        "phase_space_seed": int(result.phase_space_seed),
        "compute_backend": str(result.compute_backend),
        "quality": str(result.quality),
        "ray_count_kalpha1": int(result.ray_count_kalpha1),
        "ray_count_kalpha2": int(result.ray_count_kalpha2),
        "deposited_weight_kalpha1": float(result.deposited_weight_kalpha1),
        "deposited_weight_kalpha2": float(result.deposited_weight_kalpha2),
        "relative_transmission_kalpha1": float(result.relative_transmission_kalpha1),
        "relative_transmission_kalpha2": float(result.relative_transmission_kalpha2),
        "reflected_fraction_kalpha1": float(getattr(result, "reflected_fraction_kalpha1", 0.0)),
        "reflected_fraction_kalpha2": float(getattr(result, "reflected_fraction_kalpha2", 0.0)),
        "relative_slit_transmission_kalpha1": float(getattr(result, "relative_slit_transmission_kalpha1", 0.0)),
        "relative_slit_transmission_kalpha2": float(getattr(result, "relative_slit_transmission_kalpha2", 0.0)),
        "relative_collimator_transmission_kalpha1": float(getattr(result, "relative_collimator_transmission_kalpha1", 0.0)),
        "relative_collimator_transmission_kalpha2": float(getattr(result, "relative_collimator_transmission_kalpha2", 0.0)),
        "relative_sensor_capture_kalpha1": float(result.relative_sensor_capture_kalpha1),
        "relative_sensor_capture_kalpha2": float(result.relative_sensor_capture_kalpha2),
        "model_notes": list(result.notes),
        "scan_series": _json_copy(dict(scan_series or {})),
    }
    return DetectorScanSnapshot(
        scan_id=uuid.uuid4().hex, sequence=int(sequence),
        label=label or f"Scan {int(sequence):03d}",
        captured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        image=mask, configuration=as_geometry_dict(geometry), metadata=metadata,
        signal_total=total, signal_kalpha1=k1, signal_kalpha2=k2,
        signal_standard_error=error,
    )


def as_geometry_dict(geometry: InstrumentGeometry) -> dict[str, Any]:
    """Serialize every model field plus the explicit LAB datum version marker."""
    from dataclasses import asdict
    payload = asdict(geometry)
    # InstrumentGeometry's fields intentionally remain compatible with older
    # Python APIs.  The mapping marker prevents geometry_from_mapping from
    # interpreting a new-LAB snapshot as a pre-datum legacy JSON file.
    payload["lab_coordinate_system"] = LAB_COORDINATE_SYSTEM_ID
    return _json_copy(payload)


class ScanSession:
    """Ordered in-memory collection; persistence is always an explicit action."""

    def __init__(self, snapshots: Iterable[DetectorScanSnapshot] = ()) -> None:
        self._items: list[DetectorScanSnapshot] = []
        self._revision = 0
        self._saved_revision = 0
        for item in snapshots:
            self.add(item.detached(), mark_dirty=False)
        self._saved_revision = self._revision

    @property
    def snapshots(self) -> tuple[DetectorScanSnapshot, ...]:
        return tuple(sorted(self._items, key=lambda item: item.sequence))

    @property
    def count(self) -> int:
        return len(self._items)

    @property
    def dirty(self) -> bool:
        return self._revision != self._saved_revision

    @property
    def next_sequence(self) -> int:
        return max((item.sequence for item in self._items), default=0) + 1

    def get(self, scan_id: str) -> DetectorScanSnapshot | None:
        return next((item for item in self._items if item.scan_id == str(scan_id)), None)

    def add(self, snapshot: DetectorScanSnapshot, *, mark_dirty: bool = True) -> DetectorScanSnapshot:
        if not isinstance(snapshot, DetectorScanSnapshot):
            raise TypeError("В сессию можно добавить только DetectorScanSnapshot.")
        item = snapshot.detached()
        if self.get(item.scan_id) is not None:
            item.scan_id = uuid.uuid4().hex
        if any(existing.sequence == item.sequence for existing in self._items):
            item.sequence = self.next_sequence
            item.label = f"Scan {item.sequence:03d}" if item.label.startswith("Scan ") else item.label
        self._items.append(item)
        if mark_dirty:
            self._revision += 1
        return item

    def add_many(
        self,
        snapshots: Iterable[DetectorScanSnapshot],
        *,
        mark_dirty: bool = True,
    ) -> tuple[DetectorScanSnapshot, ...]:
        """Atomically append a batch after every item has been detached/validated.

        This is used for modelled scans: either every calculated point enters the
        shared Scans strip, or none do.  The session is untouched if validation
        of any member fails.
        """
        detached = []
        for snapshot in snapshots:
            if not isinstance(snapshot, DetectorScanSnapshot):
                raise TypeError("В сессию можно добавить только DetectorScanSnapshot.")
            detached.append(snapshot.detached())
        if not detached:
            return ()

        existing_ids = {item.scan_id for item in self._items}
        existing_sequences = {item.sequence for item in self._items}
        next_sequence = self.next_sequence
        for item in detached:
            if item.scan_id in existing_ids:
                item.scan_id = uuid.uuid4().hex
            existing_ids.add(item.scan_id)
            if item.sequence in existing_sequences:
                item.sequence = next_sequence
                item.label = f"Scan {item.sequence:03d}" if item.label.startswith("Scan ") else item.label
            existing_sequences.add(item.sequence)
            next_sequence = max(next_sequence, item.sequence + 1)

        # Single mutation point: all preceding validation and ID/sequence work
        # happened against local copies only.
        self._items.extend(detached)
        if mark_dirty:
            self._revision += 1
        return tuple(detached)

    def remove(self, scan_id: str) -> bool:
        before = len(self._items)
        self._items = [item for item in self._items if item.scan_id != str(scan_id)]
        changed = len(self._items) != before
        if changed:
            self._revision += 1
        return changed

    def rename(self, scan_id: str, label: str) -> bool:
        item = self.get(scan_id)
        clean = str(label).strip()
        if item is None or not clean or item.label == clean:
            return False
        if len(clean) > 120:
            raise ValueError("Название снимка не должно превышать 120 символов.")
        item.label = clean
        self._revision += 1
        return True

    def clear(self) -> None:
        if self._items:
            self._items.clear()
            self._revision += 1

    def export_bundle(self, path: str | Path, *, scan_ids: Iterable[str] | None = None) -> Path:
        requested = set(map(str, scan_ids)) if scan_ids is not None else None
        available = {item.scan_id for item in self._items}
        if requested is not None and not requested.issubset(available):
            raise ValueError("Для экспорта выбраны снимки, которых уже нет в текущей сессии.")
        items = [item for item in self.snapshots if requested is None or item.scan_id in requested]
        if not items:
            raise ValueError("Нет снимков для экспорта.")
        target = Path(path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        manifest_scans = []
        # Write beside the destination and atomically replace it only after the
        # complete zip archive has been closed successfully.
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent),
        )
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for item in items:
                    image_path = f"images/{item.scan_id}.npy"
                    buffer = BytesIO()
                    np.save(buffer, item.image, allow_pickle=False)
                    archive.writestr(image_path, buffer.getvalue())
                    signal_paths = {}
                    for field_name in ("signal_total", "signal_kalpha1", "signal_kalpha2", "signal_standard_error"):
                        values = getattr(item, field_name)
                        if values is None:
                            continue
                        signal_path = f"signals/{item.scan_id}_{field_name}.npy"
                        signal_buffer = BytesIO()
                        np.save(signal_buffer, values, allow_pickle=False)
                        archive.writestr(signal_path, signal_buffer.getvalue())
                        signal_paths[field_name] = signal_path
                    manifest_scans.append({
                        "scan_id": item.scan_id,
                        "sequence": item.sequence,
                        "label": item.label,
                        "captured_at": item.captured_at,
                        "image_path": image_path,
                        "signal_paths": signal_paths,
                        "configuration": item.configuration,
                        "metadata": item.metadata,
                    })
                manifest = {
                    "format": SCAN_BUNDLE_FORMAT,
                    "version": SCAN_BUNDLE_VERSION,
                    "image_encoding": "numpy-npy-uint8-mask-0-bg-1-visible-2-shadow",
                    "signal_encoding": "optional-numpy-npy-float64-relative-fluence",
                    "coordinate_system_id": LAB_COORDINATE_SYSTEM_ID,
                    "scan_count": len(manifest_scans),
                    "scans": manifest_scans,
                }
                archive.writestr("manifest.json", json.dumps(
                    manifest, ensure_ascii=False, indent=2, allow_nan=False,
                ).encode("utf-8"))
            os.replace(temporary, target)
        except Exception:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        if requested is None:
            self._saved_revision = self._revision
        return target

    def import_bundle(self, path: str | Path) -> tuple[DetectorScanSnapshot, ...]:
        source = Path(path).expanduser().resolve()
        loaded: list[DetectorScanSnapshot] = []
        with zipfile.ZipFile(source, "r") as archive:
            infos = archive.infolist()
            if len(infos) > 25002:
                raise ValueError("Коллекция содержит слишком много файлов.")
            names = {info.filename for info in infos}
            if len(names) != len(infos):
                raise ValueError("Архив содержит повторяющиеся имена файлов.")
            if "manifest.json" not in names:
                raise ValueError("В архиве отсутствует manifest.json.")
            manifest_info = archive.getinfo("manifest.json")
            if manifest_info.file_size > 16 * 1024 * 1024:
                raise ValueError("Манифест коллекции превышает допустимый размер.")
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
            if not isinstance(manifest, dict) or manifest.get("format") != SCAN_BUNDLE_FORMAT:
                raise ValueError("Это не архив снимков ROC–MCS.")
            bundle_version = int(manifest.get("version", -1))
            if bundle_version not in {1, SCAN_BUNDLE_VERSION}:
                raise ValueError(f"Неподдерживаемая версия архива снимков: {manifest.get('version')}.")
            if manifest.get("coordinate_system_id") != LAB_COORDINATE_SYSTEM_ID:
                raise ValueError("Архив снимков создан в неизвестной системе координат LAB.")
            rows = manifest.get("scans")
            if not isinstance(rows, list) or not rows or len(rows) > 5000:
                raise ValueError("Архив не содержит снимков или превышает лимит коллекции.")
            if int(manifest.get("scan_count", len(rows))) != len(rows):
                raise ValueError("Число снимков в манифесте не совпадает с содержимым коллекции.")
            total_image_bytes = 0
            for index, row in enumerate(rows, start=1):
                if not isinstance(row, dict):
                    raise ValueError(f"Запись снимка №{index} в манифесте повреждена.")
                image_path = str(row.get("image_path", ""))
                pure = PurePosixPath(image_path)
                if pure.is_absolute() or ".." in pure.parts or image_path not in names:
                    raise ValueError("Недопустимый путь изображения в архиве снимков.")
                info = archive.getinfo(image_path)
                if info.file_size > 16 * 1024 * 1024:
                    raise ValueError("Файл изображения в архиве превышает допустимый размер.")
                total_image_bytes += info.file_size
                if total_image_bytes > 512 * 1024 * 1024:
                    raise ValueError("Общий объём изображений в архиве превышает 512 МБ.")
                image = np.load(BytesIO(archive.read(image_path)), allow_pickle=False)
                signal_arrays = {}
                raw_signal_paths = row.get("signal_paths", {})
                if raw_signal_paths is not None and not isinstance(raw_signal_paths, dict):
                    raise ValueError("signal_paths в манифесте должны быть словарём.")
                for field_name, signal_path_value in (raw_signal_paths or {}).items():
                    if field_name not in {"signal_total", "signal_kalpha1", "signal_kalpha2", "signal_standard_error"}:
                        raise ValueError("Неизвестный массив модельного сигнала в архиве.")
                    signal_path = str(signal_path_value)
                    pure_signal = PurePosixPath(signal_path)
                    if pure_signal.is_absolute() or ".." in pure_signal.parts or signal_path not in names:
                        raise ValueError("Недопустимый путь модельного сигнала в архиве.")
                    signal_info = archive.getinfo(signal_path)
                    if signal_info.file_size > 16 * 1024 * 1024:
                        raise ValueError("Файл модельного сигнала превышает допустимый размер.")
                    total_image_bytes += signal_info.file_size
                    if total_image_bytes > 512 * 1024 * 1024:
                        raise ValueError("Общий объём изображений/сигналов в архиве превышает 512 МБ.")
                    signal_arrays[field_name] = np.load(BytesIO(archive.read(signal_path)), allow_pickle=False)
                snapshot = DetectorScanSnapshot(
                    scan_id=str(row.get("scan_id") or uuid.uuid4().hex),
                    sequence=int(row.get("sequence", index)),
                    label=str(row.get("label", f"Scan {index:03d}")),
                    captured_at=str(row.get("captured_at", "")),
                    image=image,
                    configuration=row.get("configuration", {}),
                    metadata=row.get("metadata", {}),
                    **signal_arrays,
                )
                restored_geometry, _migration_notices = geometry_from_mapping(snapshot.configuration)
                restored_geometry.validate()
                loaded.append(snapshot)
        # Mutate only after the complete bundle passes all validation.
        added = [self.add(item) for item in loaded]
        return tuple(added)

