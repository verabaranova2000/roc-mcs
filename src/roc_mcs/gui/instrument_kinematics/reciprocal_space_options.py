"""Validated display settings for the reciprocal-lattice overlay."""
from __future__ import annotations

from copy import deepcopy
import math
import re

from roc_mcs.diffraction_geometry.reciprocal_space import DEFAULT_INDEX_LIMIT, MAX_INDEX_LIMIT

DEFAULT_RECIPROCAL_SPACE_OPTIONS = {
    "visible": False,
    "show_ewald_sphere": True,
    "show_nodes": True,
    "show_hkl_labels": False,
    # Default physical range (±5). For nominal α-quartz this
    # displays about 1,330 geometrically accessible reciprocal-lattice nodes.
    # The user can reduce this range in the options dialog when needed.
    "index_limit": DEFAULT_INDEX_LIMIT,
    # Pure display multiplier. At 2, R_Ewald,display = 3.4 * D_eff.
    # It is NOT a conversion that equates millimetres and inverse angstroms.
    "display_scale": 2.0,
    "node_size_factor": 0.90,
    "node_opacity": 0.90,
    "node_color": "#A5B0B5",
    "ewald_candidate_color": "#36A69A",
    "configured_reflection_color": "#E7A447",
    "selected_node_color": "#FFF0A6",
    "occluded_node_color": "#87949B",
    "ewald_color": "#82999D",
    "ewald_line_width": 0.70,
    "ewald_opacity": 0.20,
    "show_occluded_nodes": False,
    "occluded_opacity": 0.22,
    "depth_cue_enabled": False,
    "depth_cue_strength": 0.65,
}

_COLOR_KEYS = (
    "node_color", "ewald_candidate_color", "configured_reflection_color",
    "selected_node_color", "occluded_node_color", "ewald_color",
)
_BOOLEAN_KEYS = (
    "visible", "show_ewald_sphere", "show_nodes", "show_hkl_labels",
    "show_occluded_nodes", "depth_cue_enabled",
)
_FLOAT_RANGES = {
    "display_scale": (0.10, 10.0),
    "node_size_factor": (0.20, 4.0),
    "node_opacity": (0.05, 1.0),
    "ewald_line_width": (0.35, 4.0),
    "ewald_opacity": (0.05, 1.0),
    "occluded_opacity": (0.05, 0.60),
    "depth_cue_strength": (0.0, 1.0),
}
_HEX_COLOR = re.compile(r"^#[0-9A-Fa-f]{6}$")


def normalize_reciprocal_space_options(values: dict | None) -> dict:
    """Return a defensive, schema-checked options dictionary."""
    result = deepcopy(DEFAULT_RECIPROCAL_SPACE_OPTIONS)
    if values is not None:
        if not isinstance(values, dict):
            raise TypeError("Настройки обратного пространства должны быть словарём")
        unknown = set(values) - set(result)
        if unknown:
            raise ValueError(f"Неизвестные настройки обратного пространства: {sorted(unknown)}")
        result.update(values)

    for key in _BOOLEAN_KEYS:
        if not isinstance(result[key], bool):
            raise ValueError(f"{key} должен иметь логический тип")

    raw_index = result["index_limit"]
    try:
        index_limit = int(raw_index)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("index_limit должен быть целым числом") from exc
    if isinstance(raw_index, bool) or index_limit != raw_index or not 1 <= index_limit <= MAX_INDEX_LIMIT:
        raise ValueError(f"index_limit должен лежать в диапазоне 1…{MAX_INDEX_LIMIT}")
    result["index_limit"] = index_limit

    for key, (lower, upper) in _FLOAT_RANGES.items():
        try:
            value = float(result[key])
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{key} должен быть конечным числом") from exc
        if not math.isfinite(value) or not lower <= value <= upper:
            raise ValueError(f"{key} должен лежать в диапазоне {lower}…{upper}")
        result[key] = value

    for key in _COLOR_KEYS:
        value = str(result[key]).strip()
        if not _HEX_COLOR.fullmatch(value):
            raise ValueError(f"{key} должен быть цветом в формате #RRGGBB")
        result[key] = value.upper()

    if not result["show_nodes"]:
        result["show_hkl_labels"] = False
        result["show_occluded_nodes"] = False
    if not result["visible"]:
        result["show_occluded_nodes"] = False
    return result


__all__ = ["DEFAULT_RECIPROCAL_SPACE_OPTIONS", "normalize_reciprocal_space_options"]
