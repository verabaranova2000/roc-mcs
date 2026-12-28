from __future__ import annotations

"""Geometric aperture primitives shared by the analytical and Monte-Carlo models.

The transition-port opening on the supplied ROC-MCS finish drawing is a vertical
obround (capsule): its width is the diameter of the semicircular ends and its
height is the total end-to-end dimension.
"""

import numpy as np


def capsule_mask(
    y: np.ndarray | float,
    z: np.ndarray | float,
    width_mm: float,
    height_mm: float,
    *,
    center_y_mm: float = 0.0,
    center_z_mm: float = 0.0,
    tolerance_mm: float = 1.0e-12,
) -> np.ndarray:
    """Return points lying in a vertical capsule-shaped aperture.

    Parameters
    ----------
    y, z:
        Coordinates in the aperture plane. They follow NumPy broadcasting.
    width_mm:
        Capsule width, equal to the diameter of each semicircular end.
    height_mm:
        Overall height, including both semicircular ends; must be >= width.
    center_y_mm, center_z_mm:
        Aperture centre in the local Y-Z plane.
    tolerance_mm:
        Small non-negative boundary tolerance in millimetres.

    For radius ``r = width/2`` and half-length of the straight centre section
    ``a = (height-width)/2``, a point is inside iff

        y_rel**2 + max(abs(z_rel)-a, 0)**2 <= r**2.

    This is the exact Euclidean distance test to the capsule's centre segment.
    """
    width = float(width_mm)
    height = float(height_mm)
    cy = float(center_y_mm)
    cz = float(center_z_mm)
    tol = float(tolerance_mm)
    if not np.isfinite((width, height, cy, cz, tol)).all():
        raise ValueError("Размеры и центр капсульной апертуры должны быть конечными")
    if width <= 0.0 or height < width or tol < 0.0:
        raise ValueError("Для капсульной апертуры требуется height >= width > 0 и tolerance >= 0")

    yy, zz = np.broadcast_arrays(np.asarray(y, dtype=float), np.asarray(z, dtype=float))
    y_rel = yy - cy
    z_rel = np.maximum(np.abs(zz - cz) - 0.5 * (height - width), 0.0)
    radius = 0.5 * width
    return y_rel * y_rel + z_rel * z_rel <= (radius + tol) ** 2


__all__ = ["capsule_mask"]
