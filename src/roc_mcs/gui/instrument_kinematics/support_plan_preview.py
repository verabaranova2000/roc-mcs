"""Compact live top-view schematic for the ring / plate / washer stack."""
from __future__ import annotations

from typing import Mapping, Any
import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QBrush
from PyQt6.QtWidgets import QWidget


_DEFAULTS = {
    "plate_lower_attachment_edge_mm": 106.0,
    "plate_lower_side_length_mm": 100.0,
    "plate_upper_width_mm": 90.0,
    "plate_upper_straight_side_mm": 78.0,
    "ring_face_to_omega_axis_mm": 61.0,
    "plate_lower_corner_cut_mm": 6.0,
    "plate_upper_corner_cut_mm": 6.0,
    "plate_lower_far_edge_mm": 94.0,
    "washer_lower_circumference_mm": 173.0,
    "washer_upper_radius_reduction_mm": 2.5,
    "washer_lower_outer_radius_mm": 27.533805154897895,
    "washer_upper_outer_radius_mm": 25.033805154897895,
    "washer_lower_thickness_mm": 3.0,
    "washer_upper_thickness_mm": 3.0,
    "washer_bore_diameter_mm": 18.0,
}


class SupportPlanPreview(QWidget):
    """Live, scaled plan-view: ring interface at left, sample/omega axis right."""
    parameter_dependencies = frozenset({
        "plate_lower_attachment_edge_mm", "plate_lower_side_length_mm",
        "plate_upper_width_mm", "plate_upper_straight_side_mm",
        "washer_lower_circumference_mm", "washer_upper_radius_reduction_mm",
        "washer_bore_diameter_mm", "washer_lower_thickness_mm",
        "washer_upper_thickness_mm",
    })
    plan_dependencies = frozenset({
        "plate_lower_attachment_edge_mm", "plate_lower_side_length_mm",
        "plate_upper_width_mm", "plate_upper_straight_side_mm",
    })
    washer_radius_dependencies = frozenset({
        "washer_lower_circumference_mm", "washer_upper_radius_reduction_mm",
    })


    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._values = dict(_DEFAULTS)
        self._dark = True
        self.setObjectName("supportPlanPreview")
        self.setMinimumHeight(190)
        self.setMaximumHeight(230)
        self.setToolTip(
            "Вид сверху. u=0 — линия стыка plate_lower с лицевой поверхностью кольца; "
            "+u направлена от кольца к образцу. Начало RING находится в центре отверстия. "
            "Центр plate_upper и обеих шайб "
            "лежит на оси ω при ψ=ω=s⊥=0."
        )

    def set_parameters(self, values: Mapping[str, Any]) -> None:
        """Update only values that changed, deriving the plan only when needed."""
        changed_keys: set[str] = set()
        for key in _DEFAULTS:
            if key in values and values[key] is not None:
                value = float(values[key])
                if value != self._values[key]:
                    self._values[key] = value
                    changed_keys.add(key)
        if not changed_keys:
            return

        if changed_keys & self.plan_dependencies:
            from roc_mcs.diffraction_geometry.instrument_support_geometry import (
                support_plan_derived_values,
            )
            self._values.update(support_plan_derived_values(
                self._values["plate_lower_attachment_edge_mm"],
                self._values["plate_lower_side_length_mm"],
                self._values["plate_upper_width_mm"],
                self._values["plate_upper_straight_side_mm"],
            ))

        if changed_keys & self.washer_radius_dependencies:
            circumference = self._values["washer_lower_circumference_mm"]
            reduction = self._values["washer_upper_radius_reduction_mm"]
            if circumference > 0.0:
                lower_radius = circumference / (2.0 * math.pi)
                self._values["washer_lower_outer_radius_mm"] = lower_radius
                self._values["washer_upper_outer_radius_mm"] = max(
                    0.0, lower_radius - reduction
                )
        self.update()

    def derived_values(self) -> dict[str, float]:
        """Expose the exact derived plan dimensions to read-only Settings fields."""
        lower_radius = float(self._values["washer_lower_outer_radius_mm"])
        upper_radius = float(self._values["washer_upper_outer_radius_mm"])
        return {
            key: float(self._values[key])
            for key in (
                "plate_lower_corner_cut_mm", "plate_upper_corner_cut_mm",
                "plate_lower_far_edge_mm", "ring_face_to_omega_axis_mm",
                "washer_lower_outer_radius_mm", "washer_upper_outer_radius_mm",
            )
        } | {
            "washer_lower_outer_diameter_mm": 2.0 * lower_radius,
            "washer_upper_outer_diameter_mm": 2.0 * upper_radius,
        }

    def set_theme(self, theme: str) -> None:
        self._dark = str(theme).lower() != "light"
        self.update()

    def _palette(self) -> dict[str, QColor]:
        if self._dark:
            return {
                "bg": QColor("#151c27"), "panel": QColor("#1b2430"),
                "text": QColor("#d8e0ec"), "muted": QColor("#9eafc3"),
                "grid": QColor("#394657"), "lower": QColor("#c47a78"),
                "lower_fill": QColor(196, 122, 120, 55),
                "upper": QColor("#91b49b"), "upper_fill": QColor(112, 166, 128, 62),
                "washer": QColor("#c3ccd5"), "washer_fill": QColor(170, 184, 198, 100),
                "axis": QColor("#f0c36d"), "ring": QColor("#92a2b6"),
            }
        return {
            "bg": QColor("#ffffff"), "panel": QColor("#f4f6f9"),
            "text": QColor("#263445"), "muted": QColor("#65758b"),
            "grid": QColor("#d7dee8"), "lower": QColor("#a94e4e"),
            "lower_fill": QColor(205, 112, 108, 48),
            "upper": QColor("#568565"), "upper_fill": QColor(105, 165, 121, 55),
            "washer": QColor("#66788a"), "washer_fill": QColor(170, 184, 198, 115),
            "axis": QColor("#a56b08"), "ring": QColor("#71849a"),
        }

    @staticmethod
    def _polygon(points: list[tuple[float, float]], origin: QPointF, scale: float):
        # Screen y is inverted so positive transverse v points upward.
        from PyQt6.QtGui import QPolygonF
        return QPolygonF([
            QPointF(origin.x() + u * scale, origin.y() - v * scale)
            for u, v in points
        ])

    @staticmethod
    def _dimension_line(painter: QPainter, a: QPointF, b: QPointF,
                        label: str, color: QColor, offset: QPointF = QPointF(0, 0)) -> None:
        aa, bb = a + offset, b + offset
        pen = QPen(color, 1.0)
        painter.setPen(pen)
        painter.drawLine(aa, bb)
        import math
        angle = math.atan2(bb.y() - aa.y(), bb.x() - aa.x())
        for point, direction in ((aa, angle), (bb, angle + math.pi)):
            size = 4.0
            p1 = QPointF(point.x() + size * math.cos(direction + 0.48),
                         point.y() + size * math.sin(direction + 0.48))
            p2 = QPointF(point.x() + size * math.cos(direction - 0.48),
                         point.y() + size * math.sin(direction - 0.48))
            painter.drawLine(point, p1)
            painter.drawLine(point, p2)
        painter.setPen(QPen(color, 1))
        painter.drawText(QRectF((aa.x()+bb.x())/2 - 25, (aa.y()+bb.y())/2 - 11, 50, 18),
                                Qt.AlignmentFlag.AlignCenter, label)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        del event
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        c = self._palette()
        p.fillRect(self.rect(), c["bg"])
        width, height = float(self.width()), float(self.height())
        p.setPen(QPen(c["grid"], 0.8))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(0.5, 0.5, width-1, height-1), 6, 6)

        title_font = QFont(self.font())
        title_font.setPointSizeF(max(7.5, title_font.pointSizeF() - 0.5))
        title_font.setWeight(QFont.Weight.DemiBold)
        p.setFont(title_font)
        p.setPen(c["text"])
        p.drawText(10, 17, "ПЛАН · P₀ = центр отверстия ψ · +u от кольца к образцу")

        lower_joint = self._values["plate_lower_attachment_edge_mm"]
        lower_side = self._values["plate_lower_side_length_mm"]
        upper_width = self._values["plate_upper_width_mm"]
        upper_straight = self._values["plate_upper_straight_side_mm"]
        axis_u = self._values["ring_face_to_omega_axis_mm"]
        cut_l = lower_joint - lower_side
        far_edge = lower_joint - 2.0 * cut_l
        cut_u = 0.5 * (upper_width - upper_straight)
        half_l = 0.5 * lower_joint
        half_far = 0.5 * far_edge
        half_u = 0.5 * upper_width

        legend_x = width * 0.60
        # Leave a small but real left margin for the 106 mm dimension witness;
        # the ring-face joint itself stays at the left of the complete assembly.
        diagram_left = 48.0
        diagram_right = max(diagram_left + 130.0, legend_x - 12.0)
        scale = min((diagram_right - diagram_left - 8.0) / max(lower_joint, 1.0),
                    (height - 52.0) / max(lower_joint + 8.0, 1.0))
        scale = max(0.65, min(scale, 1.45))
        origin = QPointF(diagram_left, height * 0.58)

        lower_plan = [
            (0.0, -half_l), (lower_side, -half_l),
            (lower_joint, -half_far), (lower_joint, half_far),
            (lower_side, half_l), (0.0, half_l),
        ]
        u0, u1 = axis_u - half_u, axis_u + half_u
        upper_plan = [
            (u0, -half_u + cut_u), (u0 + cut_u, -half_u),
            (u1 - cut_u, -half_u), (u1, -half_u + cut_u),
            (u1, half_u - cut_u), (u1 - cut_u, half_u),
            (u0 + cut_u, half_u), (u0, half_u - cut_u),
        ]
        # Lower red plate first, then upper green plate; their outlines remain
        # distinguishable where they overlap in the top projection.
        p.setPen(QPen(c["lower"], 1.5))
        p.setBrush(QBrush(c["lower_fill"]))
        p.drawPolygon(self._polygon(lower_plan, origin, scale))
        p.setPen(QPen(c["upper"], 1.5))
        p.setBrush(QBrush(c["upper_fill"]))
        p.drawPolygon(self._polygon(upper_plan, origin, scale))

        # Ring-front-face joint datum and its central ψ-axis hole.
        seam_top = QPointF(origin.x(), origin.y() - half_l*scale)
        seam_bottom = QPointF(origin.x(), origin.y() + half_l*scale)
        p.setPen(QPen(c["ring"], 2.0, Qt.PenStyle.SolidLine))
        p.drawLine(seam_top, seam_bottom)
        p.setBrush(QBrush(c["bg"]))
        p.setPen(QPen(c["ring"], 1.3))
        p.drawEllipse(origin, 6.0, 6.0)
        p.drawLine(origin + QPointF(-9, 0), origin + QPointF(9, 0))
        p.drawLine(origin + QPointF(0, -9), origin + QPointF(0, 9))
        p.setPen(QPen(c["ring"], 1.0))
        p.drawText(QRectF(origin.x()-4, origin.y()+9, 60, 14),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "P₀ · ψ")

        # Both washers share the upper-plate / omega-axis centre.
        centre = QPointF(origin.x() + axis_u * scale, origin.y())
        r_lower = self._values["washer_lower_outer_radius_mm"] * scale
        r_upper = self._values["washer_upper_outer_radius_mm"] * scale
        p.setPen(QPen(c["washer"], 1.2))
        p.setBrush(QBrush(c["washer_fill"]))
        p.drawEllipse(centre, r_lower, r_lower)
        p.setPen(QPen(c["axis"], 1.2))
        p.setBrush(QBrush(c["panel"]))
        p.drawEllipse(centre, r_upper, r_upper)
        p.setPen(QPen(c["axis"], 1.0, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(centre.x(), centre.y()-r_lower-5),
                   QPointF(centre.x(), centre.y()+r_lower+5))
        p.drawLine(QPointF(centre.x()-r_lower-5, centre.y()),
                   QPointF(centre.x()+r_lower+5, centre.y()))
        p.setPen(QPen(c["axis"], 1.2))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(centre, 2.6, 2.6)

        # Dimension witnesses correspond to editable fields, not decorative sizes.
        small_font = QFont(self.font())
        small_font.setPointSizeF(max(6.7, small_font.pointSizeF() - 1.0))
        p.setFont(small_font)
        self._dimension_line(
            p, QPointF(origin.x(), origin.y()-half_l*scale),
            QPointF(origin.x(), origin.y()+half_l*scale),
            f"{lower_joint:.0f}", c["lower"], QPointF(-10, 0),
        )
        self._dimension_line(
            p, QPointF(origin.x(), origin.y()-half_l*scale),
            QPointF(origin.x()+lower_side*scale, origin.y()-half_l*scale),
            f"{lower_side:.0f}", c["lower"], QPointF(0, -8),
        )
        # Straight top edge of plate_upper: the measured 78 mm segment.
        upper_edge_start = QPointF(origin.x() + (u0 + cut_u) * scale,
                                   origin.y() - half_u * scale)
        upper_edge_end = QPointF(origin.x() + (u1 - cut_u) * scale,
                                 origin.y() - half_u * scale)
        self._dimension_line(
            p, upper_edge_start, upper_edge_end,
            f"{upper_straight:.0f}", c["upper"], QPointF(0, -7),
        )
        # The far-edge value is shown adjacent to the rear edge.
        p.setPen(QPen(c["lower"], 1.0))
        p.drawText(QRectF(origin.x()+lower_joint*scale-22,
                          origin.y()-8, 44, 16), Qt.AlignmentFlag.AlignCenter,
                   f"{far_edge:.0f}")
        p.setPen(QPen(c["upper"], 1.0))
        p.drawText(QRectF(centre.x()-24, centre.y()-r_upper-19, 48, 15),
                   Qt.AlignmentFlag.AlignCenter, f"{upper_width:.0f}")
        p.drawText(QRectF(centre.x()-21, centre.y()+r_upper+4, 42, 14),
                   Qt.AlignmentFlag.AlignCenter, f"R={self._values['washer_upper_outer_radius_mm']:.2f}")

        # Axis and direction labels.
        p.setPen(QPen(c["axis"], 1.1))
        p.drawLine(centre, QPointF(centre.x()+24, centre.y()))
        p.drawLine(QPointF(centre.x()+24, centre.y()), QPointF(centre.x()+19, centre.y()-3))
        p.drawLine(QPointF(centre.x()+24, centre.y()), QPointF(centre.x()+19, centre.y()+3))
        p.drawText(QRectF(centre.x()+26, centre.y()-10, 72, 18),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "u →")

        # Dense but legible parameter legend on the right.
        p.setPen(QPen(c["grid"], 0.8))
        p.setBrush(QBrush(c["panel"]))
        p.drawRoundedRect(QRectF(legend_x, 27, width-legend_x-8, height-37), 5, 5)
        x = legend_x + 8
        y = 42
        line_h = 15
        def legend_line(color: QColor, head: str, body: str) -> None:
            nonlocal y
            p.setPen(QPen(color, 2.2))
            p.drawLine(QPointF(x, y-3), QPointF(x+11, y-3))
            p.setPen(QPen(c["text"], 1))
            p.drawText(QRectF(x+16, y-12, width-legend_x-36, line_h),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       f"{head}  {body}")
            y += line_h
        legend_line(c["lower"], "plate_lower", f"стык {lower_joint:.0f} · ширина {lower_joint:.0f}")
        legend_line(c["lower"], "бок / торец", f"{lower_side:.0f} / {far_edge:.0f} · скос {cut_l:.0f}×{cut_l:.0f}")
        legend_line(c["upper"], "plate_upper", f"сторона {upper_width:.0f} · прямые {upper_straight:.0f} · скос {cut_u:.0f}")
        legend_line(c["washer"], "washer_lower", f"R {self._values['washer_lower_outer_radius_mm']:.2f} · отв. Ø{self._values['washer_bore_diameter_mm']:.1f} · t{self._values['washer_lower_thickness_mm']:.1f}")
        legend_line(c["axis"], "washer_upper", f"R {self._values['washer_upper_outer_radius_mm']:.2f} · t {self._values['washer_upper_thickness_mm']:.1f}")
        p.setPen(QPen(c["muted"], 1))
        p.drawText(QRectF(x, y-10, width-legend_x-20, 25),
                   Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                   f"Ось ω / центры: u={axis_u:.2f} мм от кольца")
        p.end()
