"""Pure data model and validation for 3D beam display preferences.

This module deliberately has no Qt imports so the geometry layer, settings
persistence and headless tests can validate the same appearance contract.
"""
from __future__ import annotations

from copy import deepcopy
import math
import re
from typing import Any

DEFAULT_BEAM_APPEARANCE: dict[str, Any] = {
    "incident_color": "#E7B74A",
    "incident_opacity": 0.11,
    "interaction_color": "#F0A04B",
    "interaction_opacity": 0.28,
    "outgoing_color": "#54D4C2",
    "outgoing_opacity": 0.15,
    # hidden: omit shadow geometry; same: use outgoing colour; distinct: own colour.
    "shadow_mode": "distinct",
    "shadow_color": "#FF8B67",
    "shadow_opacity": 0.30,
}

_COLOR_KEYS = (
    "incident_color", "interaction_color", "outgoing_color", "shadow_color",
)
_OPACITY_KEYS = (
    "incident_opacity", "interaction_opacity", "outgoing_opacity", "shadow_opacity",
)
_SHADOW_MODES = {"hidden", "same", "distinct"}
_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")


def normalize_beam_appearance(values: dict | None) -> dict[str, Any]:
    """Return a complete, validated style mapping safe for QSettings/JSON."""
    source = dict(values or {})
    result = deepcopy(DEFAULT_BEAM_APPEARANCE)
    for key in _COLOR_KEYS:
        raw = str(source.get(key, result[key])).strip()
        if not _HEX_COLOR.fullmatch(raw):
            raise ValueError(f"Некорректный цвет отображения лучей {key}: {raw!r}; ожидается #RRGGBB.")
        result[key] = raw.upper()
    for key in _OPACITY_KEYS:
        raw = source.get(key, result[key])
        try:
            number = float(raw)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Некорректная прозрачность {key}: {raw!r}") from exc
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"Прозрачность {key} должна быть конечной и находиться в диапазоне 0…1.")
        result[key] = number
    mode = str(source.get("shadow_mode", result["shadow_mode"])).strip().lower()
    if mode not in _SHADOW_MODES:
        raise ValueError("shadow_mode должен быть hidden, same или distinct.")
    result["shadow_mode"] = mode
    return result
