from __future__ import annotations

"""Physics-based primary-beam fluence projection on the installed 2-D detector.

This is deliberately a fluence model, not an absolute photon-count or sensor
response simulation.  It reuses InstrumentGeometry, the installed optical
adapter, the silicon Bragg trace, finite-source phase-space integration, the
finite crystal, Darwin reflectivity and collimator clipping.  Only the final
LAB detector-plane intersection and pixel accumulation are specific here.
"""

from dataclasses import dataclass, replace
import math
from typing import Literal

import numpy as np

from roc_mcs.diffraction_geometry.detector_assembly import detector_assembly_geometry
from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from .instrument_adapter import optics_config_from_instrument, optics_frame_from_instrument
from .model import calculate_optics

try:
    from .finite_beam_engine import NUMBA_AVAILABLE as _NUMBA_AVAILABLE
    if _NUMBA_AVAILABLE:
        from numba import get_num_threads as _numba_get_num_threads
        from numba import get_thread_id as _numba_get_thread_id
        from numba import njit as _numba_njit, prange as _numba_prange
    else:  # pragma: no cover - optional acceleration fallback
        _numba_get_num_threads = None
        _numba_get_thread_id = None
        _numba_njit = None
        _numba_prange = range
except Exception:  # pragma: no cover - optional acceleration fallback
    _NUMBA_AVAILABLE = False
    _numba_get_num_threads = None
    _numba_get_thread_id = None
    _numba_njit = None
    _numba_prange = range


if _NUMBA_AVAILABLE:
    @_numba_njit(cache=True, parallel=True, fastmath=False)
    def _accumulate_detector_chunk_numba(
        raw_weights, crystal_points, directions, reflectivity,
        hit_crystal, passes_slit, passes_collimator, passes_system,
        frame_origin, detector_center, detector_u, detector_v, detector_n,
        matrix_size, pitch, pixels, local_histogram, local_stage_weights,
    ):
        """Project one bounded ray block into thread-private detector histograms."""
        count = raw_weights.shape[0]
        half = 0.5 * matrix_size
        for index in _numba_prange(count):
            thread_id = _numba_get_thread_id()
            raw = raw_weights[index]
            reflected_weight = raw * reflectivity[index]

            if hit_crystal[index]:
                local_stage_weights[thread_id, 0] += reflected_weight
                if passes_slit[index]:
                    local_stage_weights[thread_id, 1] += reflected_weight
                if passes_collimator[index]:
                    local_stage_weights[thread_id, 2] += reflected_weight
                if passes_system[index]:
                    local_stage_weights[thread_id, 3] += reflected_weight

            if not (hit_crystal[index] and passes_system[index]):
                continue
            if not (math.isfinite(reflected_weight) and reflected_weight > 0.0):
                continue

            # Crystal points are stored in the monochromator-local frame.
            px = crystal_points[index, 0] + frame_origin[0]
            py = crystal_points[index, 1] + frame_origin[1]
            pz = crystal_points[index, 2] + frame_origin[2]
            dx = directions[index, 0]
            dy = directions[index, 1]
            dz = directions[index, 2]

            denominator = dx*detector_n[0] + dy*detector_n[1] + dz*detector_n[2]
            numerator = ((detector_center[0]-px)*detector_n[0]
                         + (detector_center[1]-py)*detector_n[1]
                         + (detector_center[2]-pz)*detector_n[2])
            if not (math.isfinite(denominator) and math.isfinite(numerator)):
                continue
            if abs(denominator) <= 1.0e-12:
                continue
            distance = numerator / denominator
            if not (math.isfinite(distance) and distance >= 0.0):
                continue

            hit_x = px + distance*dx - detector_center[0]
            hit_y = py + distance*dy - detector_center[1]
            hit_z = pz + distance*dz - detector_center[2]
            u = hit_x*detector_u[0] + hit_y*detector_u[1] + hit_z*detector_u[2]
            v = hit_x*detector_v[0] + hit_y*detector_v[1] + hit_z*detector_v[2]
            if not (math.isfinite(u) and math.isfinite(v)):
                continue
            if u < -half or u > half or v < -half or v > half:
                continue

            column = int(math.floor((u + half) / pitch))
            row = int(math.floor((half - v) / pitch))
            # Match NumPy's inclusive right/top edge clipping convention.
            if column == pixels:
                column = pixels - 1
            if row == pixels:
                row = pixels - 1
            if 0 <= column < pixels and 0 <= row < pixels:
                local_histogram[thread_id, row*pixels + column] += reflected_weight

        return
else:
    _accumulate_detector_chunk_numba = None


@dataclass(frozen=True)
class DetectorFluenceResult:
    total: np.ndarray
    kalpha1: np.ndarray
    kalpha2: np.ndarray
    standard_error: np.ndarray
    kalpha2_relative_weight: float
    ray_count_kalpha1: int
    ray_count_kalpha2: int
    deposited_weight_kalpha1: float
    deposited_weight_kalpha2: float
    relative_transmission_kalpha1: float
    relative_transmission_kalpha2: float
    relative_sensor_capture_kalpha1: float
    relative_sensor_capture_kalpha2: float
    replicate_count: int
    phase_space_power: int
    phase_space_seed: int
    compute_backend: str
    detector_center_lab_mm: tuple[float, float, float]
    detector_normal_lab: tuple[float, float, float]
    detector_u_lab: tuple[float, float, float]
    detector_v_lab: tuple[float, float, float]
    pixel_pitch_mm: float
    matrix_size_mm: float
    quality: str
    notes: tuple[str, ...]
    reflected_fraction_kalpha1: float = 0.0
    reflected_fraction_kalpha2: float = 0.0
    relative_slit_transmission_kalpha1: float = 0.0
    relative_slit_transmission_kalpha2: float = 0.0
    relative_collimator_transmission_kalpha1: float = 0.0
    relative_collimator_transmission_kalpha2: float = 0.0

    def __post_init__(self) -> None:
        for name in ("total", "kalpha1", "kalpha2", "standard_error"):
            array = np.asarray(getattr(self, name), dtype=np.float64)
            if array.ndim != 2 or not np.isfinite(array).all() or np.any(array < -1e-14):
                raise ValueError(f"{name} must be a finite non-negative 2-D array")
            value = np.maximum(array, 0.0).copy()
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        shape = self.total.shape
        if any(getattr(self, name).shape != shape for name in ("kalpha1", "kalpha2", "standard_error")):
            raise ValueError("All detector images must have identical shape")
        if not math.isclose(self.pixel_pitch_mm * shape[0], self.matrix_size_mm,
                            rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("Detector pixel pitch and active matrix size are inconsistent")
        ratio = float(self.kalpha2_relative_weight)
        if not math.isfinite(ratio) or ratio < 0.0:
            raise ValueError("Kα₂ relative line weight must be finite and non-negative")
        if not np.allclose(self.total, self.kalpha1 + ratio*self.kalpha2, rtol=2e-12, atol=1e-14):
            raise ValueError("Total detector map must equal Kα₁ + ratio·Kα₂")
        for name in (
            "reflected_fraction_kalpha1", "reflected_fraction_kalpha2",
            "relative_transmission_kalpha1", "relative_transmission_kalpha2",
            "relative_sensor_capture_kalpha1", "relative_sensor_capture_kalpha2",
            "relative_slit_transmission_kalpha1", "relative_slit_transmission_kalpha2",
            "relative_collimator_transmission_kalpha1", "relative_collimator_transmission_kalpha2",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0 or value > 1.0 + 1e-9:
                raise ValueError(f"{name} must be a finite fraction in [0, 1]")


def _project_one_bundle(
    bundle,
    *,
    frame,
    detector_center: np.ndarray,
    detector_u: np.ndarray,
    detector_v: np.ndarray,
    detector_n: np.ndarray,
    matrix_size_mm: float,
    pixels: int,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Return mean image, replicate images, sensor weight, collimator transmission and sensor capture.

    ``bundle.weights`` already contains each independent replicate's normalized
    phase-space weights divided by the replicate count.  We multiply by Darwin
    reflectivity and the explicit finite-crystal/slit/collimator acceptance.
    No extra inverse-square factor is introduced: source position and direction
    are integrated in phase space with the exact solid-angle Jacobian upstream.
    """
    count = int(bundle.replicate_count)
    pitch = float(matrix_size_mm) / int(pixels)
    local_crystal = np.asarray(bundle.crystal_points, dtype=np.float64)
    directions = np.asarray(bundle.exit_directions, dtype=np.float64)
    if local_crystal.shape != directions.shape or local_crystal.ndim != 2 or local_crystal.shape[1] != 3:
        raise ValueError("Ray bundle has inconsistent crystal point and direction arrays")
    # Missed rays have NaN crystal points by contract; preserve them so the
    # detector projection mask can discard them rather than failing the frame
    # adapter's public finite-coordinate guard.
    crystal_lab = local_crystal + frame.origin_lab_mm[None, :]
    denom = directions @ detector_n
    numerator = (detector_center[None, :] - crystal_lab) @ detector_n
    valid = np.asarray(bundle.passes_system, dtype=bool) & np.asarray(bundle.hit_crystal, dtype=bool)
    valid &= np.isfinite(denom) & np.isfinite(numerator) & (np.abs(denom) > 1e-12)
    distance = np.full(len(directions), np.nan, dtype=np.float64)
    distance[valid] = numerator[valid] / denom[valid]
    valid &= np.isfinite(distance) & (distance >= 0.0)

    image_replicates = np.zeros((count, pixels * pixels), dtype=np.float64)
    if np.any(valid):
        hits = crystal_lab[valid] + distance[valid, None] * directions[valid]
        relative = hits - detector_center[None, :]
        u = relative @ detector_u
        v = relative @ detector_v
        half = 0.5 * float(matrix_size_mm)
        inside = (u >= -half) & (u <= half) & (v >= -half) & (v <= half)
        if np.any(inside):
            u = u[inside]
            v = v[inside]
            # Columns follow detector-local +U. Rows run from +V at top to -V.
            col = np.floor((u + half) / pitch).astype(np.int64)
            row = np.floor((half - v) / pitch).astype(np.int64)
            np.clip(col, 0, pixels - 1, out=col)
            np.clip(row, 0, pixels - 1, out=row)
            flat = row * pixels + col
            selected_indices = np.flatnonzero(valid)[inside]
            selected_rep = np.asarray(bundle.replicate_ids, dtype=np.int64)[selected_indices]
            signal = (
                np.asarray(bundle.weights, dtype=np.float64)[selected_indices]
                * np.asarray(bundle.reflectivity, dtype=np.float64)[selected_indices]
                * count
            )
            for rep in range(count):
                take = selected_rep == rep
                if np.any(take):
                    image_replicates[rep] += np.bincount(
                        flat[take], weights=signal[take], minlength=pixels*pixels,
                    )
    image_replicates = image_replicates.reshape(count, pixels, pixels)
    image = np.mean(image_replicates, axis=0)
    weights = np.asarray(bundle.weights, dtype=np.float64)
    reflectivity = np.asarray(bundle.reflectivity, dtype=np.float64)
    reflected_weight = float(np.sum(weights * reflectivity * np.asarray(bundle.hit_crystal, dtype=bool)))
    transmitted_weight = float(np.sum(weights * reflectivity * np.asarray(bundle.passes_system, dtype=bool)))
    deposited = float(np.sum(image))
    transmission = transmitted_weight / reflected_weight if reflected_weight > 0.0 else 0.0
    sensor_capture = deposited / reflected_weight if reflected_weight > 0.0 else 0.0
    return image, image_replicates, deposited, transmission, sensor_capture


def _bundle_stage_transmission(bundle, attribute: str) -> float:
    """Conditional weighted acceptance of one aperture stage among reflected rays."""
    weights = np.asarray(bundle.weights, dtype=np.float64)
    reflectivity = np.asarray(bundle.reflectivity, dtype=np.float64)
    hit = np.asarray(bundle.hit_crystal, dtype=bool)
    accepted = np.asarray(getattr(bundle, attribute), dtype=bool)
    reflected = weights * reflectivity * hit
    denominator = float(np.sum(reflected, dtype=np.float64))
    if denominator <= 0.0:
        return 0.0
    return float(np.sum(reflected * accepted, dtype=np.float64) / denominator)


class _StreamingDetectorAccumulator:
    """Accumulate detector pixels and stage weights from bounded ray chunks.

    Storage is O(replicates * pixels**2), independent of ray count. Raw
    importance weights are accumulated per replicate and normalized exactly
    once the full Sobol replicate has been consumed.
    """

    def __init__(
        self, *, frame, detector_center, detector_u, detector_v, detector_n,
        matrix_size_mm: float, pixels: int, replicates: int,
    ):
        self.frame = frame
        self.center = np.asarray(detector_center, dtype=np.float64)
        self.axis_u = np.asarray(detector_u, dtype=np.float64)
        self.axis_v = np.asarray(detector_v, dtype=np.float64)
        self.axis_n = np.asarray(detector_n, dtype=np.float64)
        self.matrix_size = float(matrix_size_mm)
        self.pixels = int(pixels)
        self.replicates = int(replicates)
        self.pitch = self.matrix_size / self.pixels
        shape = (2, self.replicates, self.pixels, self.pixels)
        self._images_raw = np.zeros(shape, dtype=np.float64)
        metric_shape = (2, self.replicates)
        self._reflected_raw = np.zeros(metric_shape, dtype=np.float64)
        self._slit_raw = np.zeros(metric_shape, dtype=np.float64)
        self._collimator_raw = np.zeros(metric_shape, dtype=np.float64)
        self._transmitted_raw = np.zeros(metric_shape, dtype=np.float64)
        self._weight_sums = np.zeros(metric_shape, dtype=np.float64)
        self._completed = np.zeros(metric_shape, dtype=bool)
        self._thread_histogram = None
        self._thread_stage_weights = None
        self._thread_count = 0

    def on_chunk(self, chunk) -> None:
        branch = int(chunk.branch_index)
        replicate = int(chunk.replicate_index)
        if branch not in (0, 1) or not 0 <= replicate < self.replicates:
            raise ValueError("Streaming detector received an invalid branch/replicate index")
        if self._completed[branch, replicate]:
            raise RuntimeError("Streaming detector received rays after replicate completion")
        trace = chunk.ray_trace
        raw = np.asarray(chunk.importance_weights, dtype=np.float64)
        local_crystal = np.asarray(trace.crystal_points, dtype=np.float64)
        directions = np.asarray(trace.exit_directions, dtype=np.float64)
        reflectivity = np.asarray(trace.reflectivity, dtype=np.float64)
        hit_crystal = np.asarray(trace.hit_crystal, dtype=bool)
        passes_system = np.asarray(trace.passes_system, dtype=bool)
        passes_slit = np.asarray(trace.passes_slit, dtype=bool)
        passes_collimator = np.asarray(trace.passes_collimator, dtype=bool)
        count = raw.size
        if (raw.shape != (count,) or local_crystal.shape != (count, 3)
                or directions.shape != (count, 3) or reflectivity.shape != (count,)
                or hit_crystal.shape != (count,) or passes_system.shape != (count,)
                or passes_slit.shape != (count,) or passes_collimator.shape != (count,)):
            raise ValueError("Streaming detector chunk arrays have inconsistent shapes")
        if not (np.isfinite(raw).all() and np.isfinite(reflectivity).all()):
            raise FloatingPointError("Streaming detector received non-finite ray weights")

        # Numba path: the detector-plane projection and pixel accumulation are
        # performed in a second fused pass with a private histogram per native
        # worker. No shared-pixel writes, atomics or per-ray projection arrays
        # are needed. The NumPy implementation below remains the reference.
        if _NUMBA_AVAILABLE and str(getattr(trace, "backend", "")) == "numba":
            thread_count = max(1, int(_numba_get_num_threads()))
            histogram_size = self.pixels * self.pixels
            if (self._thread_histogram is None
                    or self._thread_count != thread_count
                    or self._thread_histogram.shape[1] != histogram_size):
                self._thread_count = thread_count
                self._thread_histogram = np.zeros(
                    (thread_count, histogram_size), dtype=np.float64,
                )
                self._thread_stage_weights = np.zeros(
                    (thread_count, 4), dtype=np.float64,
                )
            else:
                self._thread_histogram.fill(0.0)
                self._thread_stage_weights.fill(0.0)
            _accumulate_detector_chunk_numba(
                raw, local_crystal, directions, reflectivity,
                hit_crystal, passes_slit, passes_collimator, passes_system,
                np.asarray(self.frame.origin_lab_mm, dtype=np.float64),
                self.center, self.axis_u, self.axis_v, self.axis_n,
                self.matrix_size, self.pitch, self.pixels,
                self._thread_histogram, self._thread_stage_weights,
            )
            stage = np.sum(self._thread_stage_weights, axis=0, dtype=np.float64)
            self._reflected_raw[branch, replicate] += float(stage[0])
            self._slit_raw[branch, replicate] += float(stage[1])
            self._collimator_raw[branch, replicate] += float(stage[2])
            self._transmitted_raw[branch, replicate] += float(stage[3])
            self._images_raw[branch, replicate] += np.sum(
                self._thread_histogram, axis=0, dtype=np.float64,
            ).reshape(self.pixels, self.pixels)
            return

        weighted_reflection = raw * reflectivity
        reflected = hit_crystal
        self._reflected_raw[branch, replicate] += float(
            np.sum(weighted_reflection[reflected], dtype=np.float64)
        )
        slit_accepted = reflected & passes_slit
        bore_accepted = reflected & passes_collimator
        self._slit_raw[branch, replicate] += float(
            np.sum(weighted_reflection[slit_accepted], dtype=np.float64)
        )
        self._collimator_raw[branch, replicate] += float(
            np.sum(weighted_reflection[bore_accepted], dtype=np.float64)
        )
        transmitted = reflected & passes_system
        self._transmitted_raw[branch, replicate] += float(
            np.sum(weighted_reflection[transmitted], dtype=np.float64)
        )
        valid = transmitted & np.isfinite(local_crystal).all(axis=1)
        if not np.any(valid):
            return

        crystal_lab = local_crystal[valid] + np.asarray(self.frame.origin_lab_mm, dtype=np.float64)[None, :]
        dirs = directions[valid]
        denom = dirs @ self.axis_n
        numerator = (self.center[None, :] - crystal_lab) @ self.axis_n
        intersects = np.isfinite(denom) & np.isfinite(numerator) & (np.abs(denom) > 1e-12)
        distance = np.full(len(dirs), np.nan, dtype=np.float64)
        distance[intersects] = numerator[intersects] / denom[intersects]
        intersects &= np.isfinite(distance) & (distance >= 0.0)
        if not np.any(intersects):
            return
        hits = crystal_lab[intersects] + distance[intersects, None] * dirs[intersects]
        relative = hits - self.center[None, :]
        u = relative @ self.axis_u
        v = relative @ self.axis_v
        half = 0.5 * self.matrix_size
        inside = (
            np.isfinite(u) & np.isfinite(v)
            & (u >= -half) & (u <= half)
            & (v >= -half) & (v <= half)
        )
        if not np.any(inside):
            return
        u = u[inside]
        v = v[inside]
        col = np.floor((u + half) / self.pitch).astype(np.int64)
        row = np.floor((half - v) / self.pitch).astype(np.int64)
        np.clip(col, 0, self.pixels - 1, out=col)
        np.clip(row, 0, self.pixels - 1, out=row)
        flat = row * self.pixels + col

        valid_indices = np.flatnonzero(valid)
        selected_indices = valid_indices[intersects][inside]
        signal = weighted_reflection[selected_indices]
        histogram = np.bincount(flat, weights=signal, minlength=self.pixels*self.pixels)
        self._images_raw[branch, replicate] += histogram.reshape(self.pixels, self.pixels)

    def on_replicate_complete(
        self, branch_index: int, branch_name: str, replicate_index: int, weight_sum: float,
    ) -> None:
        branch = int(branch_index)
        replicate = int(replicate_index)
        total = float(weight_sum)
        if branch not in (0, 1) or not 0 <= replicate < self.replicates:
            raise ValueError("Streaming detector replicate completion index is invalid")
        if self._completed[branch, replicate]:
            raise RuntimeError("Streaming detector replicate was completed more than once")
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("Streaming detector replicate has invalid importance-weight normalization")
        self._images_raw[branch, replicate] /= total
        self._reflected_raw[branch, replicate] /= total
        self._slit_raw[branch, replicate] /= total
        self._collimator_raw[branch, replicate] /= total
        self._transmitted_raw[branch, replicate] /= total
        self._weight_sums[branch, replicate] = total
        self._completed[branch, replicate] = True

    def finish(self):
        if not np.all(self._completed):
            missing = np.argwhere(~self._completed)
            raise RuntimeError(f"Streaming detector is missing completed Sobol replicates: {missing.tolist()}")
        means = np.mean(self._images_raw, axis=1)
        reflected = np.mean(self._reflected_raw, axis=1)
        slit = np.mean(self._slit_raw, axis=1)
        collimator = np.mean(self._collimator_raw, axis=1)
        transmitted = np.mean(self._transmitted_raw, axis=1)
        deposited = np.sum(means, axis=(1, 2))
        transmission = np.divide(
            transmitted, reflected, out=np.zeros_like(transmitted), where=reflected > 0.0,
        )
        sensor_capture = np.divide(
            deposited, reflected, out=np.zeros_like(deposited), where=reflected > 0.0,
        )
        return {
            "images": means,
            "replicate_images": self._images_raw.copy(),
            "deposited": deposited,
            "reflected": reflected,
            "slit_transmission": np.divide(
                slit, reflected, out=np.zeros_like(slit), where=reflected > 0.0,
            ),
            "collimator_transmission": np.divide(
                collimator, reflected, out=np.zeros_like(collimator), where=reflected > 0.0,
            ),
            "transmission": transmission,
            "sensor_capture": sensor_capture,
        }


def simulate_instrument_detector(
    geometry: InstrumentGeometry,
    *,
    quality: Literal["preview", "full"] = "preview",
    compute_backend: Literal["auto", "numba", "numpy"] = "auto",
    kalpha2_relative_weight: float | None = None,
    cancel_event=None,
    finite_beam_chunk_size: int = 4096,
    streaming: bool = True,
    progress_callback=None,
) -> DetectorFluenceResult:
    """Calculate primary-beam relative fluence on the active installed matrix.

    Preview mode intentionally uses a smaller *sample count*, not altered
    physics or a different estimator. Full mode uses the authoritative settings
    in InstrumentGeometry. Both use the same scrambled Sobol seed so paired
    geometry changes are less noisy (common random numbers).
    """
    if not isinstance(geometry, InstrumentGeometry):
        raise TypeError("geometry must be InstrumentGeometry")
    geometry.validate()
    if not geometry.monochromator_enabled:
        raise ValueError("Включите монохроматор, чтобы рассчитать отражённый пучок")
    if not geometry.detector_enabled:
        raise ValueError("Включите детектор, чтобы рассчитать сигнал на матрице")
    if quality not in {"preview", "full"}:
        raise ValueError("quality must be 'preview' or 'full'")
    ratio = float(
        getattr(geometry, "detector_kalpha2_relative_weight", 1.0)
        if kalpha2_relative_weight is None else kalpha2_relative_weight
    )
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 10.0:
        raise ValueError("kalpha2_relative_weight must be finite and in [0, 10]")

    config = optics_config_from_instrument(geometry, finite_beam_enabled=True)
    if quality == "preview":
        # Same source/Bragg/Darwin/geometry calculations; only the declared
        # preview integration count is reduced for responsive visual feedback.
        config = replace(
            config,
            phase_space_power=min(int(config.phase_space_power), 14),
            phase_space_replicates=min(int(config.phase_space_replicates), 4),
        )

    frame = optics_frame_from_instrument(geometry)
    assembly = detector_assembly_geometry(geometry)
    center = np.asarray(assembly.active_center, dtype=np.float64)
    axis_u = np.asarray(assembly.tangent, dtype=np.float64)
    axis_v = np.array((0.0, 0.0, 1.0), dtype=np.float64)
    axis_n = np.asarray(assembly.radial, dtype=np.float64)
    # Guard the detector basis because this mapping is the physical image frame.
    for axis in (axis_u, axis_v, axis_n):
        if not np.isfinite(axis).all() or abs(float(np.linalg.norm(axis))-1.0) > 1e-8:
            raise ValueError("Detector local basis is not unit-normalized")
    if max(abs(float(np.dot(axis_u, axis_v))), abs(float(np.dot(axis_u, axis_n))),
           abs(float(np.dot(axis_v, axis_n)))) > 1e-8:
        raise ValueError("Detector local U/V/normal axes are not orthogonal")

    pixels = 256
    matrix_size = float(geometry.detector_matrix_size_mm)
    if streaming:
        accumulator = _StreamingDetectorAccumulator(
            frame=frame, detector_center=center, detector_u=axis_u,
            detector_v=axis_v, detector_n=axis_n,
            matrix_size_mm=matrix_size, pixels=pixels,
            replicates=int(config.phase_space_replicates),
        )
        optics = calculate_optics(
            config, compute_backend=compute_backend, cancel_event=cancel_event,
            ray_chunk_callback=accumulator.on_chunk,
            replicate_complete_callback=accumulator.on_replicate_complete,
            finite_beam_chunk_size=finite_beam_chunk_size,
            progress_callback=progress_callback,
        )
        finite = optics.finite_beam
        if finite is None:
            raise RuntimeError("Конечнопучковая модель выключена и не создала поток лучей")
        accumulated = accumulator.finish()
        image1, image2 = accumulated["images"]
        reps1, reps2 = accumulated["replicate_images"]
        dep1, dep2 = accumulated["deposited"]
        refl1, refl2 = accumulated["reflected"]
        slit1, slit2 = accumulated["slit_transmission"]
        bore1, bore2 = accumulated["collimator_transmission"]
        trans1, trans2 = accumulated["transmission"]
        sensor1, sensor2 = accumulated["sensor_capture"]
        k1_count = k2_count = (1 << int(finite.phase_space_power)) * int(finite.phase_space_replicates)
        backend_label = str(getattr(finite, "compute_backend", compute_backend))
    else:
        # Reference/diagnostic route: preserve the historical full ray bundles
        # for users/tests that explicitly need per-ray details.
        optics = calculate_optics(config, compute_backend=compute_backend, cancel_event=cancel_event)
        finite = optics.finite_beam
        if finite is None:
            raise RuntimeError("Конечнопучковая модель выключена и не создала массив лучей")
        k1, k2 = finite.bundles
        image1, reps1, dep1, trans1, sensor1 = _project_one_bundle(
            k1, frame=frame, detector_center=center, detector_u=axis_u,
            detector_v=axis_v, detector_n=axis_n, matrix_size_mm=matrix_size, pixels=pixels,
        )
        image2, reps2, dep2, trans2, sensor2 = _project_one_bundle(
            k2, frame=frame, detector_center=center, detector_u=axis_u,
            detector_v=axis_v, detector_n=axis_n, matrix_size_mm=matrix_size, pixels=pixels,
        )
        k1_count = k1.ray_count
        k2_count = k2.ray_count
        refl1 = float(k1.reflected_fraction_of_local_window)
        refl2 = float(k2.reflected_fraction_of_local_window)
        slit1 = _bundle_stage_transmission(k1, "passes_slit")
        slit2 = _bundle_stage_transmission(k2, "passes_slit")
        bore1 = _bundle_stage_transmission(k1, "passes_collimator")
        bore2 = _bundle_stage_transmission(k2, "passes_collimator")
        backend_label = str(getattr(finite, "compute_backend", compute_backend))

    combined_replicates = reps1 + ratio * reps2
    combined = image1 + ratio * image2
    if combined_replicates.shape[0] > 1:
        standard_error = np.std(combined_replicates, axis=0, ddof=1) / math.sqrt(combined_replicates.shape[0])
    else:
        standard_error = np.zeros_like(combined)

    notes = (
        "Relative primary-beam fluence; not an absolute photon-count prediction.",
        "No sample scattering/diffraction is included between monochromator and detector.",
        "No sensor efficiency, charge sharing, threshold, dead-time, noise or pixel-response correction is included.",
        "Kα₂ relative line weight is an explicit user/model assumption; default 1.0 is not a calibrated tube spectrum.",
        "Streaming mode accumulates exact ray weights into per-replicate detector histograms; individual ray arrays are not retained.",
    )
    return DetectorFluenceResult(
        total=combined, kalpha1=image1, kalpha2=image2, standard_error=standard_error,
        kalpha2_relative_weight=ratio,
        ray_count_kalpha1=k1_count, ray_count_kalpha2=k2_count,
        deposited_weight_kalpha1=dep1, deposited_weight_kalpha2=dep2,
        relative_transmission_kalpha1=trans1, relative_transmission_kalpha2=trans2,
        relative_sensor_capture_kalpha1=sensor1, relative_sensor_capture_kalpha2=sensor2,
        replicate_count=int(finite.phase_space_replicates),
        phase_space_power=int(finite.phase_space_power), phase_space_seed=int(finite.phase_space_seed),
        compute_backend=backend_label,
        detector_center_lab_mm=tuple(float(v) for v in center),
        detector_normal_lab=tuple(float(v) for v in axis_n),
        detector_u_lab=tuple(float(v) for v in axis_u),
        detector_v_lab=tuple(float(v) for v in axis_v),
        pixel_pitch_mm=matrix_size/pixels, matrix_size_mm=matrix_size,
        quality=str(quality), notes=notes,
        reflected_fraction_kalpha1=float(refl1),
        reflected_fraction_kalpha2=float(refl2),
        relative_slit_transmission_kalpha1=float(slit1),
        relative_slit_transmission_kalpha2=float(slit2),
        relative_collimator_transmission_kalpha1=float(bore1),
        relative_collimator_transmission_kalpha2=float(bore2),
    )


__all__ = ["DetectorFluenceResult", "simulate_instrument_detector"]
