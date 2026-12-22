"""Live front-face view of the receiving ring in its local X'Y'Z' frame."""
from __future__ import annotations

from typing import Any, Mapping
import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QBrush
from PyQt6.QtWidgets import QWidget

from roc_mcs.diffraction_geometry.instrument_kinematics import ring_profile_derived_values


_DEFAULTS = {
    "ring_radius_mm": 53.0,
    "ring_radial_width_mm": 22.0,
    "ring_lower_web_height_mm": 32.0,
    "ring_axial_thickness_mm": 33.5,
    "psi_axis_height_mm": 161.0,
    "ring_face_to_omega_axis_mm": 61.0,
    "plate_lower_thickness_mm": 10.0,
    "plate_upper_thickness_mm": 20.0,
    "washer_lower_thickness_mm": 3.0,
    "washer_upper_thickness_mm": 3.0,
}


class RingProfilePreview(QWidget):
    """Compact front elevation of the ring, centred on the hole-centred RING origin.

    The view looks along +X' (the ψ axis). Screen horizontal is +Y', screen
    vertical is +Z'. The origin O_R=(0,0,0) is the centre of the circular
    opening; the physical joint line is parallel to Y' at Z'=-h_hole.
    """
    parameter_dependencies = frozenset({
        "ring_radius_mm", "ring_radial_width_mm", "ring_lower_web_height_mm",
        "ring_axial_thickness_mm", "psi_axis_height_mm",
        "ring_face_to_omega_axis_mm", "plate_lower_thickness_mm",
    })
    derived_dependencies = frozenset({
        "ring_radius_mm", "ring_radial_width_mm", "ring_lower_web_height_mm",
        "psi_axis_height_mm", "plate_lower_thickness_mm",
        "ring_face_to_omega_axis_mm", "ring_axial_thickness_mm",
    })


    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._values = dict(_DEFAULTS)
        self._derived: dict[str, float] = ring_profile_derived_values(
            _DEFAULTS["ring_radius_mm"], _DEFAULTS["ring_radial_width_mm"],
            _DEFAULTS["ring_lower_web_height_mm"], _DEFAULTS["psi_axis_height_mm"],
            _DEFAULTS["plate_lower_thickness_mm"],
        )
        self._derived["ring_to_sample_mm"] = (
            _DEFAULTS["ring_face_to_omega_axis_mm"]
            + 0.5 * _DEFAULTS["ring_axial_thickness_mm"]
        )
        self._dark = True
        self.setObjectName("ringProfilePreview")
        self.setMinimumHeight(216)
        self.setMaximumHeight(250)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setToolTip(
            "Вид на лицевую поверхность кольца вдоль +X′. Начало RING O_R=(0,0,0) "
            "— центр отверстия и точка на оси ψ. +Y′ параллельна линии стыка; "
            "+Z′ направлена вверх. Физическая линия стыка находится на Z′=-h_отв."
        )

    def set_parameters(self, values: Mapping[str, Any]) -> None:
        changed = False
        derived_changed = False
        for key in _DEFAULTS:
            if key in values and values[key] is not None:
                value = float(values[key])
                if value != self._values[key]:
                    self._values[key] = value
                    changed = True
                    if key in self.derived_dependencies:
                        derived_changed = True
        if changed:
            if derived_changed:
                self._derived = ring_profile_derived_values(
                    self._values["ring_radius_mm"],
                    self._values["ring_radial_width_mm"],
                    self._values["ring_lower_web_height_mm"],
                    self._values["psi_axis_height_mm"],
                    self._values["plate_lower_thickness_mm"],
                )
                self._derived["ring_to_sample_mm"] = (
                    self._values["ring_face_to_omega_axis_mm"]
                    + 0.5 * self._values["ring_axial_thickness_mm"]
                )
            self.update()

    def derived_values(self) -> dict[str, float]:
        """Return the cached derived values used by read-only Settings fields."""
        return dict(self._derived)

    def set_theme(self, theme: str) -> None:
        self._dark = str(theme).lower() != "light"
        self.update()

    def _palette(self) -> dict[str, QColor]:
        if self._dark:
            return {
                "bg": QColor("#151c27"), "panel": QColor("#1b2430"),
                "text": QColor("#d8e0ec"), "muted": QColor("#9eafc3"),
                "grid": QColor("#394657"), "ring": QColor("#8799ad"),
                "ring_fill": QColor(117, 139, 162, 85),
                "hole": QColor("#101720"), "axis": QColor("#f0c36d"),
                "lower": QColor("#d49a70"), "upper": QColor("#72b3d2"),
            }
        return {
            "bg": QColor("#ffffff"), "panel": QColor("#f4f6f9"),
            "text": QColor("#263445"), "muted": QColor("#65758b"),
            "grid": QColor("#d7dee8"), "ring": QColor("#71849a"),
            "ring_fill": QColor(138, 158, 180, 90),
            "hole": QColor("#ffffff"), "axis": QColor("#a56b08"),
            "lower": QColor("#a46b43"), "upper": QColor("#397b9a"),
        }

    @staticmethod
    def _arrow(p: QPainter, a: QPointF, b: QPointF, color: QColor,
               label: str, label_offset: QPointF = QPointF(0.0, 0.0)) -> None:
        p.setPen(QPen(color, 1.0))
        p.drawLine(a, b)
        angle = math.atan2(b.y() - a.y(), b.x() - a.x())
        size = 4.0
        for point, direction in ((a, angle), (b, angle + math.pi)):
            for da in (-0.48, 0.48):
                tip = QPointF(
                    point.x() + size * math.cos(direction + da),
                    point.y() + size * math.sin(direction + da),
                )
                p.drawLine(point, tip)
        mid = QPointF((a.x() + b.x()) * 0.5, (a.y() + b.y()) * 0.5) + label_offset
        p.setPen(QPen(color, 1.0))
        p.drawText(QRectF(mid.x() - 28, mid.y() - 10, 56, 18),
                   Qt.AlignmentFlag.AlignCenter, label)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = self._palette()
        p.fillRect(self.rect(), c["bg"])
        w, h = float(self.width()), float(self.height())
        p.setPen(QPen(c["grid"], 0.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 6.0, 6.0)

        title_font = QFont(self.font())
        title_font.setPointSizeF(max(7.5, title_font.pointSizeF() - 0.5))
        title_font.setWeight(QFont.Weight.DemiBold)
        p.setFont(title_font)
        p.setPen(c["text"])
        p.drawText(10, 17, "ЛИЦЕВАЯ ПОВЕРХНОСТЬ КОЛЬЦА · ЛОКАЛЬНАЯ СИСТЕМА X′Y′Z′")

        outer = max(1.0, float(self._values["ring_radius_mm"]))
        rim = max(0.1, float(self._values["ring_radial_width_mm"]))
        inner = max(0.1, outer - rim)
        lower = max(0.1, float(self._values["ring_lower_web_height_mm"]))
        axial = max(0.1, float(self._values["ring_axial_thickness_mm"]))
        hole_diameter = 2.0 * inner
        hole_center_above_joint = lower + inner
        seam_z = -hole_center_above_joint
        top_z = outer
        upper_rim = outer - inner

        # Keep the schematic legible while the user is in the middle of
        # typing an inconsistent value; domain validation remains authoritative.
        drawing_left = 18.0
        drawing_right = min(w * 0.55, 190.0)
        drawing_top = 34.0
        drawing_bottom = h - 25.0
        vertical_span = top_z - seam_z
        scale = min(
            (drawing_right - drawing_left - 22.0) / (2.0 * outer),
            (drawing_bottom - drawing_top) / max(vertical_span, 1.0),
        )
        scale = max(0.55, min(scale, 1.65))
        # Screen coordinate of O_R: the physical seam (Z'=-h_hole) sits on
        # the drawing baseline while the hole centre remains the true origin.
        origin = QPointF(
            (drawing_left + drawing_right) * 0.5,
            drawing_bottom + seam_z * scale,
        )

        def xy(y_local: float, z_local: float) -> QPointF:
            return QPointF(origin.x() + y_local * scale,
                           origin.y() - z_local * scale)

        # Outer crown is centred at O_R. The two spring-line ends descend to
        # the physical joint plane Z'=-h_hole; the through-hole is centred at
        # O_R and is therefore also the common point of all three RING axes.
        path = QPainterPath()
        for i in range(81):
            theta = math.pi - math.pi * i / 80.0
            point = xy(outer * math.cos(theta), outer * math.sin(theta))
            if i == 0:
                path.moveTo(point)
            else:
                path.lineTo(point)
        path.lineTo(xy(outer, seam_z))
        path.lineTo(xy(-outer, seam_z))
        path.closeSubpath()
        p.setPen(QPen(c["ring"], 1.5))
        p.setBrush(QBrush(c["ring_fill"]))
        p.drawPath(path)

        hole_rect = QRectF(
            origin.x() - inner * scale,
            origin.y() - inner * scale,
            2.0 * inner * scale,
            2.0 * inner * scale,
        )
        p.setPen(QPen(c["ring"], 1.35))
        p.setBrush(QBrush(c["hole"]))
        p.drawEllipse(hole_rect)

        # O_R is the intersection of X', Y' and Z'. In this face-on view
        # X'=ψ points out of the page (dot symbol); Y' and Z' are in the page.
        centre = xy(0.0, 0.0)
        p.setPen(QPen(c["axis"], 1.0, Qt.PenStyle.DashLine))
        p.drawLine(xy(-outer - 5.0, 0.0), xy(outer + 5.0, 0.0))
        p.drawLine(xy(0.0, seam_z - 4.0), xy(0.0, top_z + 4.0))
        p.setPen(QPen(c["axis"], 1.25))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(centre, 4.1, 4.1)
        p.setBrush(QBrush(c["axis"]))
        p.drawEllipse(centre, 1.35, 1.35)

        # Explicit radial dimension: the arrow follows a true radius from the
        # hole centre to the outer semicircular contour. It makes the R field
        # visually identifiable rather than leaving it only in the legend.
        radial_tip = xy(
            outer / math.sqrt(2.0),
            outer / math.sqrt(2.0),
        )
        self._arrow(
            p, centre, radial_tip, c["ring"], f"R={outer:.0f}",
            QPointF(18.0, -4.0),
        )

        # The seam is a real line parallel to Y', located at Z'=-h_hole.
        seam_y = xy(-outer, seam_z).y()
        p.setPen(QPen(c["lower"], 1.35))
        p.drawLine(xy(-outer - 7.0, seam_z), xy(outer + 7.0, seam_z))
        p.setPen(QPen(c["lower"], 1.0))
        p.drawText(QRectF(drawing_left - 4.0, seam_y + 2.0, 74.0, 15.0),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   f"стык · Z′={seam_z:.0f}")

        # Dimension witnesses: lower web is seam -> lower hole tangent;
        # upper rim is upper hole tangent -> outer crown.
        dim_x_left = origin.x() - outer * scale - 11.0
        bottom_hole = xy(0.0, -inner)
        p.setPen(QPen(c["lower"], 0.9))
        p.drawLine(QPointF(dim_x_left, seam_y), QPointF(dim_x_left, bottom_hole.y()))
        p.drawLine(QPointF(dim_x_left - 3.0, seam_y), QPointF(dim_x_left + 3.0, seam_y))
        p.drawLine(QPointF(dim_x_left - 3.0, bottom_hole.y()), QPointF(dim_x_left + 3.0, bottom_hole.y()))
        p.setPen(QPen(c["lower"], 1.0))
        p.drawText(QRectF(dim_x_left - 24.0, (seam_y + bottom_hole.y()) / 2.0 - 8.0,
                          45.0, 16.0), Qt.AlignmentFlag.AlignCenter, f"{lower:.0f}")

        dim_x_right = origin.x() + outer * scale + 11.0
        hole_top = xy(0.0, inner)
        outer_top = xy(0.0, top_z)
        p.setPen(QPen(c["upper"], 0.9))
        p.drawLine(QPointF(dim_x_right, hole_top.y()), QPointF(dim_x_right, outer_top.y()))
        p.drawLine(QPointF(dim_x_right - 3.0, hole_top.y()), QPointF(dim_x_right + 3.0, hole_top.y()))
        p.drawLine(QPointF(dim_x_right - 3.0, outer_top.y()), QPointF(dim_x_right + 3.0, outer_top.y()))
        p.setPen(QPen(c["upper"], 1.0))
        p.drawText(QRectF(dim_x_right + 2.0, (hole_top.y() + outer_top.y()) / 2.0 - 8.0,
                          28.0, 16.0), Qt.AlignmentFlag.AlignLeft, f"{upper_rim:.0f}")

        # Ring legend and computed geometry.
        legend_x = max(205.0, w * 0.59)
        legend_w = max(95.0, w - legend_x - 8.0)
        p.setPen(QPen(c["grid"], 0.8))
        p.setBrush(QBrush(c["panel"]))
        p.drawRoundedRect(QRectF(legend_x, 29.0, legend_w, h - 38.0), 5.0, 5.0)
        font = QFont(self.font())
        font.setPointSizeF(max(6.6, font.pointSizeF() - 1.0))
        p.setFont(font)
        rows = (
            (c["ring"], "Rнаруж", f"{outer:.1f} мм"),
            (c["ring"], "tобод", f"{rim:.1f} мм"),
            (c["ring"], "Rотв", f"{inner:.1f} мм"),
            (c["ring"], "Ø отверстия", f"{hole_diameter:.1f} мм"),
            (c["lower"], "hнижн", f"{lower:.1f} мм"),
            (c["axis"], "Z′ центра O_R", "0.0 мм"),
            (c["lower"], "h стык → O_R", f"{hole_center_above_joint:.1f} мм"),
            (c["upper"], "hверх", f"{upper_rim:.1f} мм"),
            (c["ring"], "Z′ верх кольца", f"+{top_z:.1f} мм"),
            (c["lower"], "Z′ линии стыка", f"{seam_z:.1f} мм"),
            (c["axis"], "hψ над LAB X", f"{self._values['psi_axis_height_mm']:.1f} мм"),
            (c["lower"], "Zстыка в LAB", f"{self._derived['ring_joint_line_height_lab_mm']:.1f} мм"),
            (c["muted"], "t вдоль X′", f"{axial:.1f} мм"),
        )
        y = 44.0
        line_h = min(17.0, (h - 55.0) / len(rows))
        for color, name, value in rows:
            p.setPen(QPen(color, 2.0))
            p.drawLine(QPointF(legend_x + 8.0, y - 3.0), QPointF(legend_x + 17.0, y - 3.0))
            p.setPen(QPen(c["text"], 1.0))
            p.drawText(QRectF(legend_x + 22.0, y - 11.0, legend_w - 25.0, line_h),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       f"{name}  {value}")
            y += line_h

        # Local right-handed axes are made explicit in the lower margin.
        p.setPen(QPen(c["muted"], 1.0))
        p.drawText(QRectF(8.0, h - 19.0, w - 16.0, 14.0),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   "O_R — центр отверстия   ·   +X′/ψ — из плоскости   ·   +Y′ — вдоль стыка   ·   +Z′ — вверх")
        p.end()
