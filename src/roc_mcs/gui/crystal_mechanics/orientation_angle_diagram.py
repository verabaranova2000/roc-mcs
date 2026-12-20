"""Compact explanatory diagram for cut twist and miscut parameters.

The widget is explanatory only. The authoritative orientation is always
calculated by diffraction_geometry.kinematics.build_sample_orientation().
"""
from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget


class CutOrientationAnglesWidget(QWidget):
    """Show twist φs, miscut azimuth ψ and miscut tilt α without extra controls."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._twist_deg = 0.0
        self._miscut_deg = 0.0
        self._azimuth_deg = 0.0
        self.setObjectName("CrystalCutOrientationAngleDiagram")
        self.setMinimumHeight(140)
        self.setMaximumHeight(144)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setToolTip(
            "Схема соглашений build_sample_orientation(): сначала twist φs вокруг n₀, "
            "затем miscut α в направлении dψ; ψ задаёт азимут dψ в исходной плоскости."
        )

    def set_angles(self, twist_deg: float, miscut_deg: float, azimuth_deg: float) -> None:
        values = tuple(float(v) for v in (twist_deg, miscut_deg, azimuth_deg))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Углы среза должны быть конечными")
        self._twist_deg, self._miscut_deg, self._azimuth_deg = values
        self.update()

    @staticmethod
    def _point(center: QPointF, radius: float, angle_deg: float) -> QPointF:
        angle = math.radians(angle_deg)
        return QPointF(center.x() + radius * math.cos(angle),
                       center.y() - radius * math.sin(angle))

    @classmethod
    def _arrow(cls, painter: QPainter, start: QPointF, end: QPointF,
               color: QColor, width: float = 1.65) -> None:
        vector = end - start
        length = math.hypot(vector.x(), vector.y())
        if length <= 1.0e-8:
            return
        ux, uy = vector.x() / length, vector.y() / length
        head = min(7.0, max(4.0, length * 0.22))
        base = QPointF(end.x() - ux * head, end.y() - uy * head)
        perp = QPointF(-uy * head * 0.52, ux * head * 0.52)
        painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(start, base)
        painter.setBrush(color)
        painter.drawPolygon(QPolygonF([end, base + perp, base - perp]))

    @classmethod
    def _arc(cls, painter: QPainter, center: QPointF, radius: float,
             start_deg: float, end_deg: float, color: QColor) -> None:
        delta = end_deg - start_deg
        steps = max(8, int(abs(delta) / 5.0))
        points = [cls._point(center, radius, start_deg + delta * i / steps)
                  for i in range(steps + 1)]
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(color, 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPolyline(QPolygonF(points))

    def paintEvent(self, event):  # noqa: N802 - Qt override
        painter = QPainter(self)
        if not painter.isActive():
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        palette = self.palette()
        ink = palette.color(palette.ColorRole.Text)
        muted = palette.color(palette.ColorRole.Mid)
        border = palette.color(palette.ColorRole.Mid)
        panel = palette.color(palette.ColorRole.Base)
        twist_color = QColor("#2674a6")
        azimuth_color = QColor("#16806b")
        tilt_color = QColor("#b44b45")

        painter.setPen(QPen(border, 0.75))
        painter.setBrush(panel)
        painter.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0), 4, 4)

        # Left: looking along +n0, all azimuths are explicitly in the nominal cut plane.
        left_center = QPointF(self.width() * 0.27, 77.0)
        painter.setPen(QPen(ink, 1.0))
        painter.drawText(QRectF(8, 5, self.width() * 0.48, 16),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         "ПЛОСКОСТЬ СРЕЗА · ВИД ВДОЛЬ n₀")
        painter.setPen(QPen(muted, 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(left_center, 5.0, 5.0)
        painter.setBrush(muted)
        painter.drawEllipse(left_center, 1.6, 1.6)
        painter.setPen(QPen(muted, 1.0))
        painter.drawText(QPointF(left_center.x() + 8, left_center.y() - 7), "n₀ ⊙")

        u0_end = self._point(left_center, 46.0, 0.0)
        v0_end = self._point(left_center, 39.0, 90.0)
        u_twist_end = self._point(left_center, 46.0, self._twist_deg)
        dpsi_end = self._point(left_center, 37.0, self._twist_deg + self._azimuth_deg)
        self._arrow(painter, left_center, u0_end, muted, 1.15)
        self._arrow(painter, left_center, v0_end, muted, 1.15)
        if abs(self._twist_deg) > 1.0e-8:
            self._arrow(painter, left_center, u_twist_end, twist_color, 1.7)
        if abs(self._miscut_deg) > 1.0e-8:
            self._arrow(painter, left_center, dpsi_end, azimuth_color, 1.7)
        painter.setPen(QPen(ink, 1.0))
        painter.drawText(u0_end + QPointF(3, 10), "u₀")
        painter.drawText(v0_end + QPointF(-1, -4), "v₀")
        painter.setPen(QPen(twist_color, 1.0))
        painter.drawText(u_twist_end + QPointF(3, -2), "uφ" if abs(self._twist_deg) > 1.0e-8 else "uφ=u₀")
        if abs(self._miscut_deg) > 1.0e-8:
            painter.setPen(QPen(azimuth_color, 1.0))
            painter.drawText(dpsi_end + QPointF(3, 11), "dψ")
        self._arc(painter, left_center, 20.0, 0.0, self._twist_deg, twist_color)
        self._arc(painter, left_center, 28.0, self._twist_deg,
                  self._twist_deg + self._azimuth_deg, azimuth_color)
        painter.setPen(QPen(twist_color, 1.0))
        painter.drawText(QPointF(left_center.x() + 25, left_center.y() - 24),
                         f"φs {self._twist_deg:+.2f}°")
        painter.setPen(QPen(azimuth_color, 1.0))
        painter.drawText(QPointF(left_center.x() + 25, left_center.y() + 38),
                         f"ψ {self._azimuth_deg:+.2f}°")

        # Right: section normal view; n tilts away from n0 toward dψ by α.
        right_x = self.width() * 0.73
        center = QPointF(right_x, 78.0)
        painter.setPen(QPen(ink, 1.0))
        painter.drawText(QRectF(self.width() * 0.53, 5, self.width() * 0.45, 16),
                         int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                         "НАКЛОН НОРМАЛИ СРЕЗА")
        self._arrow(painter, center, self._point(center, 46.0, 90.0), muted, 1.25)
        self._arrow(painter, center, self._point(center, 38.0, 0.0), azimuth_color, 1.25)
        actual_normal = self._point(center, 46.0, 90.0 - self._miscut_deg)
        if abs(self._miscut_deg) > 1.0e-8:
            self._arrow(painter, center, actual_normal, tilt_color, 1.9)
        painter.setPen(QPen(muted, 1.0))
        painter.drawText(QPointF(center.x() - 18, center.y() - 51), "n₀")
        painter.setPen(QPen(tilt_color if abs(self._miscut_deg) > 1.0e-8 else muted, 1.0))
        painter.drawText(actual_normal + QPointF(4, -1), "n" if abs(self._miscut_deg) > 1.0e-8 else "n=n₀")
        painter.setPen(QPen(azimuth_color, 1.0))
        painter.drawText(QPointF(center.x() + 37, center.y() + 12), "dψ")
        self._arc(painter, center, 24.0, 90.0, 90.0 - self._miscut_deg, tilt_color)
        painter.setPen(QPen(tilt_color, 1.0))
        painter.drawText(QPointF(center.x() + 16, center.y() - 26),
                         f"α {self._miscut_deg:.2f}°")
        painter.setPen(QPen(muted, 1.0))
        painter.drawText(QRectF(self.width() * 0.52, 105, self.width() * 0.46, 15),
                         int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                         "ось наклона: aψ = n₀ × dψ")
        painter.drawText(QRectF(self.width() * 0.52, 121, self.width() * 0.46, 16),
                         int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
                         "n = cos α · n₀ + sin α · dψ" if abs(self._miscut_deg) > 1.0e-8
                         else "при α=0° азимут ψ не влияет")
        painter.end()


__all__ = ["CutOrientationAnglesWidget"]
