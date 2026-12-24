"""Validated settings for the reciprocal-space constellation in the main 3D scene."""
from __future__ import annotations

from copy import deepcopy
import math

from roc_mcs.diffraction_geometry.reciprocal_space import DEFAULT_INDEX_LIMIT, MAX_INDEX_LIMIT

DEFAULT_RECIPROCAL_SPACE_OPTIONS = {
    "visible": False,
    "show_ewald_sphere": True,
    "show_nodes": True,
    "show_hkl_labels": False,
    "index_limit": DEFAULT_INDEX_LIMIT,
    # Dimensionless visual multiplier. At 1.0, the Ewald radius is 1.7 times
    # the specimen's largest dimension in the mixed real/reciprocal overlay.
    "display_scale": 1.0,
}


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
    for key in ("visible", "show_ewald_sphere", "show_nodes", "show_hkl_labels"):
        if not isinstance(result[key], bool):
            raise ValueError(f"{key} должен иметь логический тип")
    value = result["index_limit"]
    try:
        index_limit = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("index_limit должен быть целым числом") from exc
    if isinstance(value, bool) or index_limit != value or not 1 <= index_limit <= MAX_INDEX_LIMIT:
        raise ValueError(f"index_limit должен лежать в диапазоне 1…{MAX_INDEX_LIMIT}")
    result["index_limit"] = index_limit
    try:
        display_scale = float(result["display_scale"])
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("display_scale должен быть конечным числом") from exc
    if not math.isfinite(display_scale) or not 0.25 <= display_scale <= 3.0:
        raise ValueError("display_scale должен лежать в диапазоне 0.25…3.0")
    result["display_scale"] = display_scale
    if not result["show_nodes"]:
        result["show_hkl_labels"] = False
    return result


__all__ = ["DEFAULT_RECIPROCAL_SPACE_OPTIONS", "normalize_reciprocal_space_options"]
