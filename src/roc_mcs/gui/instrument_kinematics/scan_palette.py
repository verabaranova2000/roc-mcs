"""Pure RGB palette mapping for categorical detector scan masks.

The scan mask is a geometrical class map (0 background, 1 open footprint,
2 shadowed footprint). Rendering it as a palette is deliberately separate
from Qt so it can be verified headlessly and reused by exports.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from .beam_appearance_model import normalize_beam_appearance


DEFAULT_SCAN_BACKGROUND_RGB = (16, 24, 32)


def _rgb_from_hex(value: str) -> tuple[int, int, int]:
    text = str(value).strip()
    if len(text) != 7 or not text.startswith("#"):
        raise ValueError(f"Ожидался цвет #RRGGBB, получено {value!r}.")
    try:
        return tuple(int(text[index:index + 2], 16) for index in (1, 3, 5))
    except ValueError as exc:
        raise ValueError(f"Некорректный RGB-цвет {value!r}.") from exc


def detector_mask_to_rgb(
    detector_mask: np.ndarray,
    beam_appearance: Mapping[str, Any] | None = None,
    *,
    background_rgb: tuple[int, int, int] = DEFAULT_SCAN_BACKGROUND_RGB,
) -> np.ndarray:
    """Return an RGB view of a categorical scan mask using its beam palette.

    Pixel labels are opaque categorical values, not semi-transparent ray
    volumes or measured counts. Consequently the selected component colours
    are used at full strength; the 3D alpha controls do not dilute the map or
    suggest a photon-intensity interpretation. Shadow mode still determines
    whether the shadow class is distinguished, merged or hidden.
    """
    mask = np.asarray(detector_mask)
    if (
        mask.ndim != 2 or mask.dtype.kind not in "ui"
        or np.any(mask < 0) or np.any(mask > 2)
    ):
        raise ValueError("Маска детектора должна быть двумерной и содержать классы 0, 1 и 2.")
    background = tuple(int(value) for value in background_rgb)
    if len(background) != 3 or any(value < 0 or value > 255 for value in background):
        raise ValueError("Цвет фона должен быть RGB-тройкой в диапазоне 0…255.")

    style = normalize_beam_appearance(dict(beam_appearance or {}))
    image = np.empty((*mask.shape, 3), dtype=np.uint8)
    image[:] = background
    image[mask == 1] = _rgb_from_hex(style["outgoing_color"])
    if style["shadow_mode"] != "hidden":
        shadow_hex = (
            style["outgoing_color"] if style["shadow_mode"] == "same"
            else style["shadow_color"]
        )
        image[mask == 2] = _rgb_from_hex(shadow_hex)
    return image


def detector_fluence_to_rgb(
    fluence: np.ndarray,
    *,
    vmax: float | None = None,
    background_rgb: tuple[int, int, int] = DEFAULT_SCAN_BACKGROUND_RGB,
) -> np.ndarray:
    """Render relative primary-beam fluence with a fixed-comparable log scale.

    This is display normalization only; the float64 signal remains unchanged
    in the snapshot.  ``vmax`` should be shared across a scan series to retain
    meaningful visual comparison between parameter points.
    """
    values = np.asarray(fluence, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("Флюенс должна быть конечной неотрицательной 2D-картой.")
    background = tuple(int(value) for value in background_rgb)
    if len(background) != 3 or any(value < 0 or value > 255 for value in background):
        raise ValueError("Цвет фона должен быть RGB-тройкой в диапазоне 0…255.")
    positive = values[values > 0.0]
    scale = float(vmax) if vmax is not None else (
        float(np.quantile(positive, 0.995)) if positive.size else 0.0
    )
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError("vmax должен быть конечным и неотрицательным.")
    image = np.empty((*values.shape, 3), dtype=np.uint8)
    image[:] = background
    if scale <= 0.0:
        return image
    normalized = np.clip(values / scale, 0.0, 1.0)
    intensity = np.log1p(999.0 * normalized) / np.log1p(999.0)
    # Compact perceptually ordered magma-like ramp; no values are modified.
    stops = np.array((0.0, 0.18, 0.42, 0.68, 0.86, 1.0), dtype=np.float64)
    colors = np.array((
        (24, 22, 42), (73, 35, 91), (150, 45, 93),
        (220, 91, 67), (250, 168, 70), (255, 245, 180),
    ), dtype=np.float64)
    flat = intensity.ravel()
    rgb = np.column_stack([
        np.interp(flat, stops, colors[:, channel]) for channel in range(3)
    ]).reshape(*values.shape, 3)
    image[values > 0.0] = np.clip(np.rint(rgb[values > 0.0]), 0, 255).astype(np.uint8)
    return image
