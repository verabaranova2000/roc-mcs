from __future__ import annotations

"""Interactive 2-D modelled detector panel used by instrument kinematics."""

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure

from roc_mcs.gui.components.qt_window_utils import point_sized_font
from roc_mcs.gui.roi_explorer.theme import apply_widget_palette, resolve_theme
from .detector_tools_widget import DetectorToolsWidget


class ModelledDetectorPanel(QWidget):
    scan_requested = pyqtSignal()
    full_calculation_requested = pyqtSignal()
    kalpha2_ratio_changed = pyqtSignal(float)

    _VIEWS = (
        ("total", "Сумма Kα₁ + Kα₂"),
        ("kalpha1", "Линия Kα₁"),
        ("kalpha2", "Линия Kα₂"),
        ("error", "Стандартная ошибка"),
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("instrumentModelledDetectorPanel")
        self.setFont(point_sized_font(parent if isinstance(parent, QWidget) else self, fallback=9.0))
        self._result = None
        self._theme = resolve_theme(parent if parent is not None else self)
        self._colorbar = None

        root = QVBoxLayout(self)
        root.setContentsMargins(5, 4, 5, 4)
        root.setSpacing(3)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(6)
        self.tools_widget = DetectorToolsWidget(self)
        self.tools_widget.full_calculation_requested.connect(self.full_calculation_requested.emit)
        self.tools_widget.scan_requested.connect(self.scan_requested.emit)
        controls.addWidget(self.tools_widget, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        controls.addWidget(QLabel("Карта", self), 0, Qt.AlignmentFlag.AlignVCenter)
        self.view_selector = QComboBox(self)
        self.view_selector.setObjectName("modelledDetectorViewSelector")
        self.view_selector.setMinimumWidth(142)
        self.view_selector.setMaximumWidth(190)
        for key, label in self._VIEWS:
            self.view_selector.addItem(label, key)
        self.view_selector.currentIndexChanged.connect(self._render)
        controls.addWidget(self.view_selector, 0)

        controls.addWidget(QLabel("Kα₂/Kα₁", self), 0, Qt.AlignmentFlag.AlignVCenter)
        self.kalpha2_ratio_spin = QDoubleSpinBox(self)
        self.kalpha2_ratio_spin.setObjectName("modelledDetectorKalpha2Ratio")
        self.kalpha2_ratio_spin.setRange(0.0, 10.0)
        self.kalpha2_ratio_spin.setDecimals(4)
        self.kalpha2_ratio_spin.setSingleStep(0.05)
        self.kalpha2_ratio_spin.setValue(1.0)
        self.kalpha2_ratio_spin.setFixedWidth(78)
        self.kalpha2_ratio_spin.setToolTip(
            "Относительный вес линии Kα₂ при суммировании с Kα₁. Значение 1.0 — условное, "
            "не калибровка спектра трубки. Изменение сохраняется в конфигурации прибора."
        )
        self.kalpha2_ratio_spin.valueChanged.connect(self.kalpha2_ratio_changed.emit)
        controls.addWidget(self.kalpha2_ratio_spin, 0)
        controls.addStretch(1)
        root.addLayout(controls)

        self.figure = Figure(figsize=(5.0, 4.5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setObjectName("instrumentModelledDetectorCanvas")
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.axes = self.figure.add_subplot(111)
        self.axes.set_facecolor("#101820")
        self._draw_empty_message(
            "Детектор выключен или расчёт ещё не выполнен\n\n"
            "Включите монохроматор и детектор, затем запустите расчёт."
        )
        root.addWidget(self.canvas, 1)

        footer = QHBoxLayout()
        self.status_label = QLabel("Ожидание расчёта", self)
        self.status_label.setObjectName("modelledDetectorStatus")
        self.status_label.setWordWrap(True)
        footer.addWidget(self.status_label, 1)
        self.quality_label = QLabel("Относительная флюенса · не photon counts", self)
        self.quality_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.quality_label.setToolTip(
            "Показаны условные весовые доли после отражения, щели, канала коллиматора "
            "и попадания на активную матрицу. Рассеяние на образце, абсолютный поток "
            "и отклик Timepix3 пока не моделируются."
        )
        self.quality_label.setWordWrap(True)
        footer.addWidget(self.quality_label)
        root.addLayout(footer)
        self.setMinimumWidth(240)

    @property
    def result(self):
        return self._result

    @property
    def kalpha2_relative_weight(self) -> float:
        return float(self.kalpha2_ratio_spin.value())

    def set_kalpha2_relative_weight(self, value: float) -> None:
        self.kalpha2_ratio_spin.blockSignals(True)
        self.kalpha2_ratio_spin.setValue(float(value))
        self.kalpha2_ratio_spin.blockSignals(False)

    def _remove_colorbar(self) -> None:
        """Remove a colorbar while its mappable axes/callbacks are still alive.

        Matplotlib's Colorbar.remove() disconnects a callback stored on the
        mappable. Calling axes.clear() first can detach that callback and make
        ``remove`` raise ``AxesImage has no attribute colorbar_cid``. Always
        remove the colorbar before clearing/replacing the main axes.
        """
        colorbar, self._colorbar = self._colorbar, None
        if colorbar is None:
            return
        colorbar_axes = getattr(colorbar, "ax", None)
        try:
            colorbar.remove()
        except (AttributeError, KeyError, ValueError, RuntimeError):
            # Defensive recovery for a colorbar already detached by a previous
            # Matplotlib operation. Removing its axes is safe and idempotent.
            try:
                if colorbar_axes is not None and colorbar_axes in self.figure.axes:
                    colorbar_axes.remove()
            except (AttributeError, KeyError, ValueError, RuntimeError):
                pass
        finally:
            try:
                if colorbar_axes is not None and colorbar_axes in self.figure.axes:
                    colorbar_axes.remove()
            except (AttributeError, KeyError, ValueError, RuntimeError):
                pass

    def _draw_empty_message(self, message: str) -> None:
        self.axes.clear()
        self.axes.text(
            0.5, 0.5, str(message), color="#d5dde5", ha="center", va="center",
            transform=self.axes.transAxes, wrap=True,
        )
        self.axes.set_axis_off()

    def set_busy(self, message: str) -> None:
        self.status_label.setText(str(message))
        self.tools_widget.set_busy(True)

    def set_progress(self, message: str) -> None:
        """Update worker progress without changing the toolbar busy state."""
        self.status_label.setText(str(message))

    def set_status(self, message: str, *, error: bool = False) -> None:
        self.status_label.setText(str(message))
        self.status_label.setStyleSheet("color:#d66b55;" if error else "")
        self.tools_widget.set_busy(False)
        self.tools_widget.set_result_available(self._result is not None)

    def clear_result(self, message: str) -> None:
        self._result = None
        self._remove_colorbar()
        self.quality_label.setText("Относительная флюенса · не photon counts")
        self._draw_empty_message(str(message))
        self.canvas.draw_idle()
        self.set_status(message)

    def set_result(self, result, *, geometry_summary: str = "") -> None:
        self._result = result
        self.tools_widget.set_result_available(True)
        self.tools_widget.set_busy(False)
        self.set_status(
            f"{result.quality.upper()} · {result.ray_count_kalpha1:,} лучей на линию · "
            f"{result.replicate_count} независимых Sobol-реплик · {result.compute_backend}"
            + (f" · {geometry_summary}" if geometry_summary else "")
        )
        pct = lambda value: f"{100.0 * float(value):.1f}%"
        # ``getattr`` keeps the panel compatible with results produced by older
        # plugins/tests while the current result schema exposes all stage metrics.
        self.quality_label.setText(
            "Kα₁ · отражено " + pct(getattr(result, "reflected_fraction_kalpha1", 0.0))
            + " · щель " + pct(getattr(result, "relative_slit_transmission_kalpha1", 0.0))
            + " · канал " + pct(getattr(result, "relative_collimator_transmission_kalpha1", 0.0))
            + " · тракт " + pct(result.relative_transmission_kalpha1)
            + " · матрица " + pct(result.relative_sensor_capture_kalpha1)
            + "    |    Kα₂ · отражено " + pct(getattr(result, "reflected_fraction_kalpha2", 0.0))
            + " · щель " + pct(getattr(result, "relative_slit_transmission_kalpha2", 0.0))
            + " · канал " + pct(getattr(result, "relative_collimator_transmission_kalpha2", 0.0))
            + " · тракт " + pct(result.relative_transmission_kalpha2)
            + " · матрица " + pct(result.relative_sensor_capture_kalpha2)
        )
        self._render()

    def _render(self, *_args) -> None:
        result = self._result
        if result is None:
            return
        key = self.view_selector.currentData()
        if key == "kalpha1":
            image = result.kalpha1
            title = "Модельная флюенса Kα₁"
        elif key == "kalpha2":
            image = result.kalpha2
            title = "Модельная флюенса Kα₂"
        elif key == "error":
            image = result.standard_error
            title = "Стандартная ошибка среднего по Sobol-репликам"
        else:
            image = result.total
            title = (
                "Суммарная модельная флюенса · "
                f"Kα₂/Kα₁ = {result.kalpha2_relative_weight:.4g}"
            )

        shown = np.fliplr(np.asarray(image, dtype=np.float64))
        # Remove the old colorbar before clearing axes; this ordering is
        # essential when the next selected line has a zero map.
        self._remove_colorbar()
        self.axes.clear()
        if not np.any(shown > 0.0):
            self.axes.text(
                0.5, 0.5,
                "На активную область матрицы не попали лучи.\n\n"
                "Это допустимый нулевой результат, а не ошибка расчёта. "
                "Проверьте диагностические доли прохождения и геометрию: "
                "текущая модель продолжает первичный пучок напрямую от кристалла "
                "через коллиматор; рассеяние на образце не рассчитывается.",
                color="#d5dde5", ha="center", va="center", transform=self.axes.transAxes,
                wrap=True,
            )
            self.axes.set_axis_off()
        else:
            positive = shown[shown > 0.0]
            vmax = float(np.quantile(positive, 0.995))
            norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=max(vmax, np.finfo(float).tiny))
            artist = self.axes.imshow(
                shown, origin="upper", interpolation="nearest", cmap="magma", norm=norm,
                extent=(0.5*result.matrix_size_mm, -0.5*result.matrix_size_mm,
                        -0.5*result.matrix_size_mm, 0.5*result.matrix_size_mm),
            )
            self.axes.set_xlabel("Детекторная координата U, мм")
            self.axes.set_ylabel("Детекторная координата V, мм")
            self.axes.set_aspect("equal", adjustable="box")
            self.axes.set_title(title)
            self.axes.grid(False)
            self._colorbar = self.figure.colorbar(artist, ax=self.axes, fraction=0.046, pad=0.04)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def apply_theme(self, theme: str | None = None) -> None:
        self._theme = apply_widget_palette(self, theme or self._theme)
        self.tools_widget.apply_theme(self._theme)


__all__ = ["ModelledDetectorPanel"]
