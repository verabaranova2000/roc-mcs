"""Compact interactive visual explanation of the Fit ``theta0`` bounds."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, QSize, QPointF, QRectF
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QPolygonF, QPalette
from PyQt6.QtWidgets import QWidget, QSizePolicy

from .fit_preview_data import theta0_fit_bounds


class FitCenterWindowPreview(QWidget):
    """Draw a synthetic or measured single-pixel ROC with exact theta0 ranges.

    The plot is a visual aid only: its interval endpoints are calculated by the
    same pure helper as the fitting preparation contract. It never performs or
    approximates a fit.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._real_input: dict | None = None
        self._center_window = 40.0
        self._allow_center_shift = True
        self._pixel_pick_button = None
        self._theta, self._intensity, self._centers = self._make_demo_data()
        self.setMinimumSize(250, 126)
        self.setMaximumHeight(154)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip(
            "Пунктир показывает границы theta0 = theta_detected ± center_window, "
            "обрезанные фактическим диапазоном θ. center_window — полуширина окна. "
            "При отключённом смещении центр фиксирован в theta_detected. "
            "Выберите пиксель на 2D-карте кнопкой справа, чтобы показать реальную ROC."
        )

    @staticmethod
    def _make_demo_data() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = np.linspace(0.0, 240.0, 420, dtype=float)
        intensity = 3.0 + 0.012 * theta
        for center, height, width in (
            (36.0, 14.0, 5.2),
            (108.0, 19.0, 8.5),
            (188.0, 12.0, 6.8),
        ):
            intensity += height * np.exp(-0.5 * ((theta - center) / width) ** 2)
        intensity += 0.34 * np.sin(theta * 0.22) + 0.13 * np.sin(theta * 0.83 + 0.4)
        return theta, intensity, np.asarray((36.0, 108.0, 188.0), dtype=float)

    def sizeHint(self) -> QSize:
        return QSize(350, 138)

    @property
    def has_real_input(self) -> bool:
        return self._real_input is not None

    @property
    def real_detector_coordinates(self) -> tuple[float, float] | None:
        if self._real_input is None:
            return None
        return (
            float(self._real_input["detector_x"]),
            float(self._real_input["detector_y"]),
        )

    def set_pixel_pick_button(self, button) -> None:
        self._pixel_pick_button = button
        button.setParent(self)
        button.show()
        button.raise_()
        self._position_pixel_pick_button()

    def _position_pixel_pick_button(self) -> None:
        button = self._pixel_pick_button
        if button is None:
            return
        button.move(max(3, self.width() - button.width() - 3), 3)
        button.raise_()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._position_pixel_pick_button()

    def set_center_window(self, value: float) -> None:
        value = float(value)
        if not np.isfinite(value) or value <= 0.0:
            return
        if not np.isclose(value, self._center_window, rtol=0.0, atol=1e-12):
            self._center_window = value
            self.update()

    def set_center_shift_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled != self._allow_center_shift:
            self._allow_center_shift = enabled
            self.update()

    def set_real_input(self, payload: dict) -> None:
        theta = np.asarray(payload.get("theta"), dtype=float)
        intensity = np.asarray(payload.get("intensity"), dtype=float)
        centers = np.asarray(payload.get("peak_centers", ()), dtype=float)
        if theta.ndim != 1 or theta.size < 2 or intensity.shape != theta.shape:
            raise ValueError("Реальная ROC для Fit preview должна быть согласованной 1D-кривой")
        if not np.isfinite(theta).all() or np.any(np.diff(theta) <= 0.0):
            raise ValueError("Реальная θ-ось должна быть конечной и строго возрастающей")
        if centers.ndim != 1 or not np.isfinite(centers).all():
            raise ValueError("Peak centers должны быть конечным одномерным массивом")
        self._real_input = dict(payload)
        self._theta = theta.copy()
        self._intensity = intensity.copy()
        self._centers = centers.copy()
        self.update()

    def clear_real_input(self) -> None:
        self._real_input = None
        self._theta, self._intensity, self._centers = self._make_demo_data()
        self.update()

    def _label(self) -> str:
        if self._real_input is None:
            return "СХЕМА FIT · синтетическая ROC"
        return (
            f"РЕАЛЬНАЯ ROC · X={int(self._real_input['pixel_x'])}, "
            f"Y={int(self._real_input['pixel_y'])}"
        )

    def _palette_color(self, role: QPalette.ColorRole, alpha: int | None = None) -> QColor:
        color = self.palette().color(role)
        if alpha is not None:
            color.setAlpha(int(alpha))
        return color

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        window = self._palette_color(QPalette.ColorRole.Window)
        base = self._palette_color(QPalette.ColorRole.Base)
        text = self._palette_color(QPalette.ColorRole.Text)
        muted = self._palette_color(QPalette.ColorRole.PlaceholderText)
        grid = self._palette_color(QPalette.ColorRole.Mid, 135)
        accent = self._palette_color(QPalette.ColorRole.Highlight)
        accent_fill = QColor(accent)
        accent_fill.setAlpha(42)

        painter.fillRect(self.rect(), window)
        painter.setPen(QPen(grid, 0.7))
        painter.setBrush(base)
        painter.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), 4.0, 4.0)

        title_font = QFont(self.font())
        title_font.setPointSizeF(max(7.0, self.font().pointSizeF() - 1.0))
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.setPen(muted)
        title_width = max(40, self.width() - 45 - (28 if self._pixel_pick_button else 0))
        title = QFontMetrics(title_font).elidedText(
            self._label(), Qt.TextElideMode.ElideRight, title_width
        )
        painter.drawText(QRectF(8, 3, title_width, 17), Qt.AlignmentFlag.AlignVCenter, title)

        left, right = 33.0, float(max(60, self.width() - 9))
        top, bottom = 27.0, float(max(70, self.height() - 29))
        plot = QRectF(left, top, max(10.0, right - left), max(10.0, bottom - top))
        theta = np.asarray(self._theta, dtype=float)
        values = np.asarray(self._intensity, dtype=float)
        finite = np.isfinite(theta) & np.isfinite(values)
        if theta.size < 2 or not np.any(finite):
            painter.setPen(muted)
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Нет валидных измерений")
            painter.end()
            return

        theta_low = float(theta[0])
        theta_high = float(theta[-1])
        if theta_high <= theta_low:
            painter.setPen(muted)
            painter.drawText(plot, Qt.AlignmentFlag.AlignCenter, "Некорректная ось θ")
            painter.end()
            return
        y_values = values[finite]
        low_y = float(np.min(y_values))
        high_y = float(np.max(y_values))
        amplitude = max(high_y - low_y, abs(high_y) * 1e-6, 1e-9)
        low_y -= amplitude * 0.10
        high_y += amplitude * 0.10

        def x_pixel(value: float) -> float:
            return plot.left() + (float(value) - theta_low) / (theta_high - theta_low) * plot.width()

        def y_pixel(value: float) -> float:
            return plot.bottom() - (float(value) - low_y) / (high_y - low_y) * plot.height()

        # Quarter-grid lines and their quiet border provide a stable visual frame.
        painter.setPen(QPen(grid, 0.55, Qt.PenStyle.DotLine))
        for fraction in (0.25, 0.5, 0.75):
            x = plot.left() + fraction * plot.width()
            y = plot.top() + fraction * plot.height()
            painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        painter.setPen(QPen(grid, 0.75))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(plot)

        centers = np.asarray(self._centers, dtype=float)
        interval_labels: list[tuple[float, float, float]] = []
        for center in centers:
            try:
                bound_low, bound_high = theta0_fit_bounds(
                    theta, float(center), self._center_window,
                    allow_center_shift=self._allow_center_shift,
                )
            except ValueError:
                # A seed outside the acquired θ domain cannot be fitted; do not
                # invent a visual interval for it.
                continue
            interval_labels.append((float(center), bound_low, bound_high))
            if self._allow_center_shift:
                band_left = x_pixel(bound_low)
                band_right = x_pixel(bound_high)
                band = QRectF(
                    min(band_left, band_right), plot.top(),
                    max(0.0, abs(band_right - band_left)), plot.height(),
                )
                painter.fillRect(band, accent_fill)
                dashed = QPen(accent, 0.9, Qt.PenStyle.DashLine)
                painter.setPen(dashed)
                painter.drawLine(QPointF(band_left, plot.top()), QPointF(band_left, plot.bottom()))
                painter.drawLine(QPointF(band_right, plot.top()), QPointF(band_right, plot.bottom()))
            seed_pen = QPen(accent, 1.05, Qt.PenStyle.SolidLine)
            painter.setPen(seed_pen)
            seed_x = x_pixel(float(center))
            painter.drawLine(QPointF(seed_x, plot.top()), QPointF(seed_x, plot.bottom()))

        # Draw finite signal runs separately so masked θ points remain true gaps.
        signal_pen = QPen(text, 1.35, Qt.PenStyle.SolidLine)
        signal_pen.setCosmetic(True)
        painter.setPen(signal_pen)
        start = 0
        while start < values.size:
            while start < values.size and not finite[start]:
                start += 1
            end = start
            while end < values.size and finite[end]:
                end += 1
            if end - start >= 2:
                points = QPolygonF([
                    QPointF(x_pixel(theta[i]), y_pixel(values[i]))
                    for i in range(start, end)
                ])
                painter.drawPolyline(points)
            elif end - start == 1:
                painter.drawPoint(QPointF(x_pixel(theta[start]), y_pixel(values[start])))
            start = max(end, start + 1)

        # The footer reports the first seed's actual clipped min/max; all other
        # seeds have their own corresponding bands in the plot.
        footer_font = QFont(self.font())
        footer_font.setPointSizeF(max(7.0, self.font().pointSizeF() - 1.5))
        painter.setFont(footer_font)
        painter.setPen(muted)
        if interval_labels:
            center, low, high = interval_labels[0]
            if self._allow_center_shift:
                footer = (
                    f"θ₀: [{low:.3g}; {high:.3g}] arcsec  ·  "
                    f"θdet={center:.3g}  ·  ±{self._center_window:.3g}"
                )
            else:
                footer = f"θ₀ фиксирован: {center:.3g} arcsec"
            if len(interval_labels) > 1:
                footer += f"  ·  семян: {len(interval_labels)}"
        else:
            footer = "Для выбранного пикселя нет seed в peak_catalog"
        if self._real_input is not None:
            n_valid = int(self._real_input.get("n_valid", int(np.count_nonzero(finite))))
            n_total = int(self._real_input.get("n_total", theta.size))
            footer += f"  ·  valid {n_valid}/{n_total}"
        footer = QFontMetrics(footer_font).elidedText(
            footer, Qt.TextElideMode.ElideRight, max(30, self.width() - 14)
        )
        painter.drawText(
            QRectF(7, self.height() - 22, self.width() - 14, 17),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            footer,
        )
        painter.end()
