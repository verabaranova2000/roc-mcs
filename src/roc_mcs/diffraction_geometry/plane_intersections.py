"""Exact plane/rectangular-prism intersection geometry shared by crystal views.

The returned polygon is expressed in the same Cartesian frame as ``basis`` and
is centred on the prism origin.  ``basis`` stores the three unit box axes as
columns; ``dimensions`` stores their full edge lengths.
"""
from __future__ import annotations

from itertools import product
import math
from typing import Iterable

import numpy as np


def _unit(vector: Iterable[float]) -> np.ndarray:
    value = np.asarray(tuple(vector), dtype=np.float64)
    norm = float(np.linalg.norm(value))
    if value.shape != (3,) or not np.isfinite(value).all() or norm <= 1.0e-12:
        raise ValueError("Нормаль плоскости должна быть ненулевым конечным 3D-вектором")
    return value / norm


def plane_box_intersection(
    normal: Iterable[float],
    offset: float,
    basis: np.ndarray,
    dimensions: Iterable[float],
    tolerance: float = 1.0e-10,
) -> np.ndarray:
    """Return the exact polygon cut by ``n·r = offset`` through an oriented box.

    ``basis`` columns are the orthonormal box axes expressed in the plane's
    Cartesian frame. ``offset`` is measured from the box centre in that frame.
    Empty ``(0, 3)`` is returned for a plane which does not cut a polygonal area.
    """
    n = _unit(normal)
    B = np.asarray(basis, dtype=np.float64)
    dims = np.asarray(tuple(dimensions), dtype=np.float64)
    offset = float(offset)
    tolerance = float(tolerance)
    if not math.isfinite(offset):
        raise ValueError("Смещение плоскости должно быть конечным")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Допуск сечения должен быть конечным и неотрицательным")
    if (B.shape != (3, 3) or dims.shape != (3,) or not np.isfinite(B).all()
            or not np.isfinite(dims).all() or np.any(dims <= 0.0)):
        raise ValueError("Для сечения нужны конечный базис 3×3 и три положительных размера")
    determinant = float(np.linalg.det(B))
    if not math.isfinite(determinant) or abs(determinant) <= 1.0e-12:
        raise ValueError("Базис параллелепипеда вырожден")
    if not np.allclose(B.T @ B, np.eye(3), atol=1.0e-8, rtol=0.0):
        raise ValueError("Оси параллелепипеда должны образовывать ортонормированный базис")
    if determinant < 1.0 - 1.0e-8:
        raise ValueError("Базис параллелепипеда должен быть правым (det=+1)")

    half = 0.5 * dims
    signs = np.asarray(list(product((-1.0, 1.0), repeat=3)), dtype=np.float64)
    vertices = (B @ (signs * half).T).T
    signed = vertices @ n - offset
    scale = max(float(np.max(dims)), 1.0)
    eps = max(tolerance * scale, np.finfo(float).eps * scale * 32.0)
    points: list[np.ndarray] = []
    edges = [
        (i, j) for i in range(len(signs)) for j in range(i + 1, len(signs))
        if np.count_nonzero(signs[i] != signs[j]) == 1
    ]
    for i, j in edges:
        d0, d1 = float(signed[i]), float(signed[j])
        if abs(d0) <= eps and abs(d1) <= eps:
            points.extend((vertices[i], vertices[j]))
        elif abs(d0) <= eps:
            points.append(vertices[i])
        elif abs(d1) <= eps:
            points.append(vertices[j])
        elif d0 * d1 < 0.0:
            fraction = d0 / (d0 - d1)
            points.append(vertices[i] + fraction * (vertices[j] - vertices[i]))

    unique: list[np.ndarray] = []
    for point in points:
        if not any(float(np.linalg.norm(point - old)) <= eps * 4.0 for old in unique):
            unique.append(np.asarray(point, dtype=np.float64))
    if len(unique) < 3:
        return np.empty((0, 3), dtype=np.float64)

    polygon = np.asarray(unique, dtype=np.float64)
    centre = polygon.mean(axis=0)
    seed = np.array((1.0, 0.0, 0.0)) if abs(n[0]) < 0.8 else np.array((0.0, 1.0, 0.0))
    u = _unit(seed - n * float(np.dot(seed, n)))
    v = _unit(np.cross(n, u))
    relative = polygon - centre
    angles = np.arctan2(relative @ v, relative @ u)
    return polygon[np.argsort(angles)]


__all__ = ["plane_box_intersection"]
