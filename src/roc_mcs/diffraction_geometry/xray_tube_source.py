"""Installed X-ray tube preset and line-focus projection geometry.

The ROC-MCS hardware preset identifies an Oxford Diffraction OD 2275/20 Mo
source as LONG FINE FOCUS, with nominal anode dimensions 0.4 x 12 mm. The
current product preset preserves the pre-existing line-focus orientation, but
the exact tube variant and installed output window have not been verified by
metrology. The literature PW2275/20 point-focus reference in j_lab is a
different orientation and must not silently overwrite this installation
preset.

This module retains the older projected-size helper for compatibility and
simple diagnostics. The physical source calculation now lives in
``diffraction_geometry.source_model`` and uses the complete 3-D anode frame.
This module does not model tube spectrum, absolute photon yield, heel effect,
or dynamical diffraction.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

ProjectionMode = Literal["line", "spot"]


@dataclass(frozen=True)
class XRayTubeProfile:
    """Immutable hardware profile for one installed sealed X-ray tube."""

    profile_id: str
    manufacturer: str
    model_code: str
    anode_material: str
    focus_class: str
    physical_focus_short_mm: float
    physical_focus_long_mm: float
    installed_projection: ProjectionMode

    def __post_init__(self) -> None:
        if self.installed_projection not in {"line", "spot"}:
            raise ValueError("installed_projection должен быть 'line' или 'spot'")
        if (not math.isfinite(self.physical_focus_short_mm)
                or not math.isfinite(self.physical_focus_long_mm)
                or self.physical_focus_short_mm <= 0.0
                or self.physical_focus_long_mm <= 0.0):
            raise ValueError("Размеры физического фокуса должны быть положительными")


# Installed hardware identity used by the current ROC-MCS preset. The
# nominal dimensions are Long Fine Focus; installed_projection is a retained
# software assumption until the actual tube label/window is checked.
INSTALLED_XRAY_TUBE = XRayTubeProfile(
    profile_id="oxford_diffraction_od_2275_20_mo_long_fine_focus_line",
    manufacturer="Oxford Diffraction",
    model_code="OD 2275/20",
    anode_material="Mo",
    focus_class="Long Fine Focus",
    physical_focus_short_mm=0.4,
    physical_focus_long_mm=12.0,
    installed_projection="line",
)


def effective_focal_spot_dimensions_mm(
    takeoff_angle_deg: float,
    *,
    profile: XRayTubeProfile = INSTALLED_XRAY_TUBE,
    projection: ProjectionMode | None = None,
) -> tuple[float, float]:
    """Return the projected focal-spot dimensions for an output direction.

    For line focus the short anode dimension is foreshortened:
        (A_short * sin(phi), A_long)
    For spot/point focus the projection is viewed 90 degrees around the tube:
        (A_short, A_long * sin(phi))

    The helper uses ``profile.installed_projection`` (currently the ROC-MCS
    line-focus preset). This is not evidence that the actual tube window has
    been measured. The physical source calculation must use source_model.py;
    this helper exists for compatibility and elementary projection checks.
    """
    phi = float(takeoff_angle_deg)
    if not math.isfinite(phi) or not 0.0 < phi < 90.0:
        raise ValueError("Take-off angle φ должен лежать строго между 0° и 90°")
    mode = profile.installed_projection if projection is None else projection
    if mode not in {"line", "spot"}:
        raise ValueError("projection должен быть 'line' или 'spot'")

    sine = math.sin(math.radians(phi))
    short = float(profile.physical_focus_short_mm)
    long = float(profile.physical_focus_long_mm)
    if mode == "line":
        return short * sine, long
    return short, long * sine


def tube_profile_summary() -> str:
    """Compact human-readable description of the installed tube."""
    p = INSTALLED_XRAY_TUBE
    return (
        f"{p.manufacturer} {p.model_code} · {p.anode_material} · "
        f"{p.focus_class} · Line focus"
    )
