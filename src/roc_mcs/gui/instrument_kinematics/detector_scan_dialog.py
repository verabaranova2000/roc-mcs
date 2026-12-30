from __future__ import annotations

"""Configuration/progress dialog for reproducible modelled-detector scans."""

import uuid

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel,
    QProgressBar, QPushButton, QSpinBox, QVBoxLayout,
)


SCAN_PARAMETERS = {
    "monochromator_roll_deg": ("Наклон монохроматора · roll", "°", -180.0, 180.0, 0.25),
    "monochromator_asymmetry_deg": ("Асимметрия кристалла", "°", -30.0, 30.0, 0.1),
    "monochromator_source_distance_mm": ("Расстояние источник → кристалл", " мм", 1.0, 2000.0, 0.5),
    "detector_kalpha2_relative_weight": ("Относительный вес Kα₂/Kα₁", "", 0.0, 10.0, 0.05),
    "detector_angle_deg": ("Азимут детектора γD", "°", -180.0, 180.0, 0.25),
    "detector_distance_mm": ("Расстояние до детектора", " мм", 1.0, 2000.0, 0.5),
    "detector_vertical_offset_mm": ("Вертикальное смещение детектора", " мм", -500.0, 500.0, 0.5),
}


class DetectorScanDialog(QDialog):
    """A scan is a sequence of independent detector calculations, not a shadow sweep."""

    start_requested = pyqtSignal(dict)
    cancel_requested = pyqtSignal()

    def __init__(self, geometry, parent=None):
        super().__init__(parent)
        self.setObjectName("instrumentModelledDetectorScanDialog")
        self.setWindowTitle("Модельный скан 2D-детектора")
        self.setModal(True)
        self.setMinimumWidth(480)
        self._running = False
        self._series_id = uuid.uuid4().hex
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        description = QLabel(
            "Каждая точка — отдельный расчёт первичной флюенс на активной матрице. "
            "При старте фиксируется снимок конфигурации; изменения в главном окне "
            "не влияют на уже запущенную серию. Результаты добавляются "
            "в общую ленту Scans только после успешного завершения всей серии.\n\n"
            "Это модельная относительная флюенс, не абсолютные photon counts и не "
            "изображение рассеяния образца.", self,
        )
        description.setWordWrap(True)
        root.addWidget(description)

        form = QFormLayout()
        self.parameter_combo = QComboBox(self)
        for key, (label, unit, *_range) in SCAN_PARAMETERS.items():
            self.parameter_combo.addItem(f"{label} ({key})", key)
        self.parameter_combo.currentIndexChanged.connect(self._sync_limits)
        form.addRow("Сканируемый параметр:", self.parameter_combo)

        self.start_spin = QDoubleSpinBox(self)
        self.end_spin = QDoubleSpinBox(self)
        for spin in (self.start_spin, self.end_spin):
            spin.setDecimals(5)
            spin.setKeyboardTracking(False)
        self.start_spin.valueChanged.connect(self._sync_endpoint_order)
        self.end_spin.valueChanged.connect(self._sync_endpoint_order)
        form.addRow("Начальное значение:", self.start_spin)
        form.addRow("Конечное значение:", self.end_spin)

        self.points_spin = QSpinBox(self)
        self.points_spin.setRange(2, 51)
        self.points_spin.setValue(9)
        self.points_spin.setToolTip("Максимум 51 точка, чтобы ограничить время и объём серии.")
        form.addRow("Число точек:", self.points_spin)

        self.quality_combo = QComboBox(self)
        self.quality_combo.addItem("Предпросмотр · быстро, по той же физической модели", "preview")
        self.quality_combo.addItem("Полный расчёт · настройки интегратора из конфига", "full")
        form.addRow("Точность интеграции:", self.quality_combo)
        root.addLayout(form)

        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        root.addWidget(self.progress)
        self.status = QLabel("Готов к запуску", self)
        self.status.setWordWrap(True)
        root.addWidget(self.status)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.start_button = QPushButton("Запустить скан", self)
        self.start_button.clicked.connect(self._start)
        buttons.addWidget(self.start_button)
        self.cancel_button = QPushButton("Закрыть", self)
        self.cancel_button.clicked.connect(self._close_or_cancel)
        buttons.addWidget(self.cancel_button)
        root.addLayout(buttons)

        self._geometry = geometry
        self._sync_limits()

    def _parameter(self):
        return str(self.parameter_combo.currentData())

    def _sync_limits(self, *_args):
        key = self._parameter()
        label, unit, minimum, maximum, step = SCAN_PARAMETERS[key]
        current = float(getattr(self._geometry, key))
        for spin in (self.start_spin, self.end_spin):
            spin.blockSignals(True)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(step)
            spin.setSuffix(unit)
            spin.setValue(current)
            spin.blockSignals(False)
        span = max(step * 4.0, min((maximum-minimum)*0.02, abs(current)*0.05 + step*4.0))
        self.start_spin.setValue(max(minimum, current-span))
        self.end_spin.setValue(min(maximum, current+span))
        if self.start_spin.value() >= self.end_spin.value():
            self.end_spin.setValue(min(maximum, self.start_spin.value()+step))

    def _sync_endpoint_order(self, *_args):
        if self.start_spin.value() > self.end_spin.value():
            self.status.setText("Начало больше конца: будет выполнен скан в обратном направлении.")
        else:
            self.status.setText("Проверьте диапазон и точность интеграции перед запуском.")

    def _start(self):
        if self._running:
            return
        parameter = self._parameter()
        _label, unit, minimum, maximum, _step = SCAN_PARAMETERS[parameter]
        start = float(self.start_spin.value())
        end = float(self.end_spin.value())
        count = int(self.points_spin.value())
        if not (minimum <= start <= maximum and minimum <= end <= maximum):
            self.status.setText("Диапазон параметра выходит за допустимые пределы.")
            return
        if start == end:
            self.status.setText("Начало и конец совпадают: для скана задайте ненулевой диапазон.")
            return
        from numpy import linspace
        spec = {
            "series_id": self._series_id,
            "parameter": parameter,
            "start": start,
            "end": end,
            "values": tuple(float(value) for value in linspace(start, end, count)),
            "point_count": count,
            "quality": str(self.quality_combo.currentData()),
            "unit": unit,
            "label": _label,
            "backend": "auto",
        }
        self._running = True
        self.start_button.setEnabled(False)
        self.parameter_combo.setEnabled(False)
        self.start_spin.setEnabled(False)
        self.end_spin.setEnabled(False)
        self.points_spin.setEnabled(False)
        self.quality_combo.setEnabled(False)
        self.cancel_button.setText("Отменить")
        self.progress.setRange(0, count)
        self.progress.setValue(0)
        self.status.setText("Запуск вычислений…")
        self.start_requested.emit(spec)

    def _close_or_cancel(self):
        if self._running:
            self.status.setText("Отмена запрошена; текущий вычислительный блок будет завершён безопасно.")
            self.cancel_button.setEnabled(False)
            self.cancel_requested.emit()
            return
        self.reject()

    def reject(self):  # noqa: D401 - QDialog override
        """Do not destroy a running dialog before its worker acknowledges cancellation."""
        if self._running:
            self._close_or_cancel()
            return
        super().reject()

    def closeEvent(self, event):  # noqa: N802 - Qt override
        if self._running:
            event.ignore()
            self._close_or_cancel()
            return
        event.accept()

    def set_progress(self, completed: int, total: int, message: str):
        self.progress.setRange(0, max(1, int(total)))
        self.progress.setValue(int(completed))
        self.status.setText(str(message))

    def set_finished(self, count: int):
        self._running = False
        self.progress.setValue(self.progress.maximum())
        self.status.setText(f"Готово: рассчитано {int(count)} модельных карт. Они добавлены в общую ленту Scans.")
        self.cancel_button.setText("Закрыть")
        self.cancel_button.setEnabled(True)
        self.start_button.setEnabled(False)

    def set_failed(self, message: str):
        self._running = False
        self.status.setText(f"Скан не добавлен: {message}")
        self.start_button.setEnabled(True)
        self.parameter_combo.setEnabled(True)
        self.start_spin.setEnabled(True)
        self.end_spin.setEnabled(True)
        self.points_spin.setEnabled(True)
        self.quality_combo.setEnabled(True)
        self.cancel_button.setText("Закрыть")
        self.cancel_button.setEnabled(True)

    def set_cancelled(self):
        self._running = False
        self.status.setText("Скан отменён. Неполная серия не добавлена в Scans.")
        self.cancel_button.setText("Закрыть")
        self.cancel_button.setEnabled(True)


__all__ = ["DetectorScanDialog", "SCAN_PARAMETERS"]
