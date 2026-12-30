from __future__ import annotations

"""Background tasks for live modelled-detector calculations and scans."""

from dataclasses import asdict, replace
from threading import Event

import numpy as np

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry
from roc_mcs.monochromator_optics.instrument_detector import simulate_instrument_detector
from .scan_session import capture_modelled_detector_snapshot


class _DetectorTaskSignals(QObject):
    completed = pyqtSignal(int, object, object)
    failed = pyqtSignal(int, str)
    progress = pyqtSignal(int, int, str)
    cancelled = pyqtSignal(int)


class DetectorCalculationTask(QRunnable):
    """One immutable-geometry detector preview/full calculation."""

    def __init__(self, generation: int, geometry_values: dict, *, quality: str,
                 backend: str = "auto", cancel_event: Event | None = None):
        super().__init__()
        self.generation = int(generation)
        self.geometry_values = dict(geometry_values)
        self.quality = str(quality)
        self.backend = str(backend)
        self.cancel_event = cancel_event or Event()
        self.signals = _DetectorTaskSignals()
        self.setAutoDelete(True)

    def run(self) -> None:
        try:
            geometry = InstrumentGeometry(**self.geometry_values)
            geometry.validate()
            if self.cancel_event.is_set():
                self.signals.cancelled.emit(self.generation)
                return
            result = simulate_instrument_detector(
                geometry, quality=self.quality, compute_backend=self.backend,
                cancel_event=self.cancel_event,
                progress_callback=lambda completed, total, message: self.signals.progress.emit(
                    self.generation, int(completed),
                    f"{message} · блок {int(completed)}/{int(total)}",
                ),
            )
            if self.cancel_event.is_set():
                self.signals.cancelled.emit(self.generation)
                return
            self.signals.completed.emit(self.generation, self.geometry_values, result)
        except Exception as exc:
            if self.cancel_event.is_set():
                self.signals.cancelled.emit(self.generation)
            else:
                self.signals.failed.emit(
                    self.generation, f"{type(exc).__name__}: {exc}"
                )


class DetectorScanTask(QRunnable):
    """Calculate an entire scan off-thread, committing no partial session data."""

    def __init__(self, generation: int, base_geometry_values: dict, spec: dict,
                 *, first_sequence: int, cancel_event: Event | None = None):
        super().__init__()
        self.generation = int(generation)
        self.base_geometry_values = dict(base_geometry_values)
        self.spec = dict(spec)
        self.first_sequence = int(first_sequence)
        self.cancel_event = cancel_event or Event()
        self.signals = _DetectorTaskSignals()
        self.setAutoDelete(True)

    def run(self) -> None:
        try:
            parameter = str(self.spec["parameter"])
            values = tuple(float(value) for value in self.spec["values"])
            quality = str(self.spec["quality"])
            backend = str(self.spec.get("backend", "auto"))
            series_id = str(self.spec["series_id"])
            label_prefix = str(self.spec.get("label", parameter))[:60]
            snapshots = []
            for index, value in enumerate(values):
                if self.cancel_event.is_set():
                    self.signals.cancelled.emit(self.generation)
                    return
                base = InstrumentGeometry(**self.base_geometry_values)
                geometry = replace(base, **{parameter: value})
                geometry.validate()
                result = simulate_instrument_detector(
                    geometry, quality=quality, compute_backend=backend,
                    cancel_event=self.cancel_event,
                )
                if self.cancel_event.is_set():
                    self.signals.cancelled.emit(self.generation)
                    return
                series = {
                    "series_id": series_id,
                    "parameter": parameter,
                    "value": value,
                    "unit": str(self.spec.get("unit", "")),
                    "point_index": index,
                    "point_count": len(values),
                    "quality": quality,
                }
                label = f"{label_prefix} {value:+.4g}{series['unit']}"
                snapshot = capture_modelled_detector_snapshot(
                    geometry, result, sequence=self.first_sequence + index,
                    label=label, scan_series=series,
                )
                snapshots.append(snapshot)
                self.signals.progress.emit(
                    self.generation, index + 1,
                    f"Точка {index + 1}/{len(values)} · {parameter}={value:+.6g}{series['unit']}",
                )
            if self.cancel_event.is_set():
                self.signals.cancelled.emit(self.generation)
                return
            # Shared robust display ceiling makes scan thumbnails quantitatively
            # comparable within this series.  Original float64 arrays are untouched.
            positive_scales = [
                float(np.quantile(item.signal_total[item.signal_total > 0.0], 0.995))
                for item in snapshots if item.signal_total is not None
                and np.any(item.signal_total > 0.0)
            ]
            display_vmax = max(positive_scales, default=0.0)
            for item in snapshots:
                item.metadata["scan_series_display_vmax"] = display_vmax
            self.signals.completed.emit(self.generation, self.spec, tuple(snapshots))
        except Exception as exc:
            if self.cancel_event.is_set():
                self.signals.cancelled.emit(self.generation)
            else:
                self.signals.failed.emit(
                    self.generation, f"{type(exc).__name__}: {exc}"
                )


__all__ = ["DetectorCalculationTask", "DetectorScanTask"]
