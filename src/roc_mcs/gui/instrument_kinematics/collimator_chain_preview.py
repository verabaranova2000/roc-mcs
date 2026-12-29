"""Live dimensional-chain readout for the monochromator/collimator settings."""
from __future__ import annotations

from typing import Any, Mapping

from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget


_DEFAULTS = {
    "collimator_start_x_mm": 96.0,
    "collimator_length_mm": 255.0,
    "collimator_exit_to_omega_axis_mm": 210.0,
    "omega_stage_radius_mm": 130.0,
}


class CollimatorChainPreview(QWidget):
    """Display and expose the live derived distances for read-only controls."""

    parameter_dependencies = frozenset(_DEFAULTS)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._values = dict(_DEFAULTS)
        self.setObjectName("collimatorDimensionChainPreview")
        self.setMinimumHeight(56)
        self.setMaximumHeight(76)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 5, 8, 5)
        layout.setSpacing(2)
        self._summary = QLabel(self)
        self._summary.setObjectName("collimatorDimensionChainSummary")
        self._summary.setWordWrap(True)
        layout.addWidget(self._summary)
        self.setToolTip(
            "Живая размерная цепь: оптический датум Si → выход коллиматора → ось ω. "
            "Расстояние до образца и свободный зазор являются производными величинами."
        )
        self._refresh_text()

    def set_parameters(self, values: Mapping[str, Any]) -> None:
        changed = False
        for key in _DEFAULTS:
            if key not in values or values[key] is None:
                continue
            value = float(values[key])
            if value != self._values[key]:
                self._values[key] = value
                changed = True
        if changed:
            self._refresh_text()

    def derived_values(self) -> dict[str, float]:
        """Exact dimensions consumed by the read-only Settings editors."""
        start = self._values["collimator_start_x_mm"]
        length = self._values["collimator_length_mm"]
        outlet_to_axis = self._values["collimator_exit_to_omega_axis_mm"]
        omega_radius = self._values["omega_stage_radius_mm"]
        return {
            "collimator_exit_to_omega_clearance_mm": outlet_to_axis - omega_radius,
            "monochromator_to_sample_mm": start + length + outlet_to_axis,
        }

    def _refresh_text(self) -> None:
        derived = self.derived_values()
        self._summary.setText(
            "Si → образец: "
            f"{self._values['collimator_start_x_mm']:.1f} + "
            f"{self._values['collimator_length_mm']:.1f} + "
            f"{self._values['collimator_exit_to_omega_axis_mm']:.1f} = "
            f"{derived['monochromator_to_sample_mm']:.1f} мм    ·    "
            "Выход → ближняя кромка ω: "
            f"{self._values['collimator_exit_to_omega_axis_mm']:.1f} − "
            f"{self._values['omega_stage_radius_mm']:.1f} = "
            f"{derived['collimator_exit_to_omega_clearance_mm']:.1f} мм"
        )


__all__ = ["CollimatorChainPreview"]
