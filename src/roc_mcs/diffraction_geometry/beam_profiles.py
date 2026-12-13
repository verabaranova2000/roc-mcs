"""Normalized one-dimensional spatial beam profiles and deterministic sampling.

The spatial profile is a probability density for ray positions in one transverse
coordinate. Gaussian and super-Gaussian widths are FWHM; a uniform profile's
width is its finite support. The super-Gaussian exponent p follows

    I(x) = exp[-ln(2) * (2 |x| / FWHM)**p],  p >= 2,

so p=2 is exactly Gaussian and p>2 progressively approaches a flat top.

Sampling from this density with equal ray weights is importance sampling of
incident photon intensity, not a post-hoc visual brightness adjustment.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

ProfileKind = Literal["gaussian", "super_gaussian", "uniform"]


def validate_profile(profile: str, exponent: float, *, name: str = "профиль") -> None:
    if profile not in {"gaussian", "super_gaussian", "uniform"}:
        raise ValueError(f"{name}: допустимы gaussian, super_gaussian или uniform")
    if not math.isfinite(float(exponent)):
        raise ValueError(f"{name}: показатель профиля должен быть конечным числом")
    if profile == "super_gaussian" and not 2.0 <= float(exponent) <= 16.0:
        raise ValueError(f"{name}: показатель super-Gaussian должен лежать в диапазоне [2, 16]")


def profile_quantile(
    probabilities: np.ndarray | float,
    width: float,
    profile: ProfileKind,
    exponent: float = 4.0,
) -> np.ndarray:
    """Inverse-CDF map from U(0,1) to a normalized spatial profile.

    For Gaussian/super-Gaussian profiles ``width`` is the intensity FWHM.
    For ``uniform`` it is the full top-hat support. The returned samples are
    suitable for equal-weight Monte Carlo or quasi-Monte Carlo integration.
    """
    q = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(q).all() or np.any((q < 0.0) | (q > 1.0)):
        raise ValueError("Вероятности должны лежать в [0, 1]")
    w = float(width)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError("Ширина профиля должна быть конечной и неотрицательной")
    validate_profile(profile, exponent)
    if w == 0.0:
        return np.zeros_like(q)
    if profile == "uniform":
        return (q - 0.5) * w

    try:
        from scipy.special import gammaincinv, ndtri
    except ImportError as exc:  # pragma: no cover - SciPy is a project dependency
        raise RuntimeError(
            "Для Gaussian/super-Gaussian квантильного преобразования необходим SciPy."
        ) from exc

    if profile == "gaussian":
        sigma = w / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        eps = np.finfo(np.float64).eps
        return sigma * ndtri(np.clip(q, eps, 1.0 - eps))

    p = float(exponent)
    # If X has density proportional to exp(-ln(2)*(2|x|/w)^p),
    # T=ln(2)*(2|X|/w)^p follows Gamma(shape=1/p, scale=1).
    # Symmetry gives P(T<=t)=|2q-1|.
    tail_probability = np.abs(2.0 * q - 1.0)
    eps = np.finfo(np.float64).eps
    gamma_quantile = gammaincinv(1.0 / p, np.clip(tail_probability, eps, 1.0 - eps))
    magnitude = 0.5 * w * np.power(gamma_quantile / math.log(2.0), 1.0 / p)
    return np.where(q < 0.5, -magnitude, np.where(q > 0.5, magnitude, 0.0))


def profile_quadrature(
    order: int,
    width: float,
    profile: ProfileKind,
    exponent: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalized deterministic quadrature for a 1D spatial profile.

    Gaussian uses Gauss-Hermite quadrature; uniform uses Gauss-Legendre on its
    compact support; super-Gaussian uses Gauss-Legendre in probability space
    followed by its exact inverse CDF. Weights sum to one in all cases.
    """
    if isinstance(order, bool) or int(order) != order or not 1 <= int(order) <= 101:
        raise ValueError("Порядок квадратуры должен быть целым числом от 1 до 101")
    w = float(width)
    if not math.isfinite(w) or w < 0.0:
        raise ValueError("Ширина профиля должна быть конечной и неотрицательной")
    validate_profile(profile, exponent)
    if w == 0.0 or int(order) == 1:
        return np.array([0.0]), np.array([1.0])

    if profile == "gaussian" or (profile == "super_gaussian" and float(exponent) == 2.0):
        from numpy.polynomial.hermite import hermgauss
        x, weights = hermgauss(int(order))
        sigma = w / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        return math.sqrt(2.0) * sigma * x, weights / math.sqrt(math.pi)

    if profile == "uniform":
        from numpy.polynomial.legendre import leggauss
        x, weights = leggauss(int(order))
        return 0.5 * w * x, 0.5 * weights

    from numpy.polynomial.legendre import leggauss
    nodes, weights = leggauss(int(order))
    probabilities = 0.5 * (nodes + 1.0)
    values = profile_quantile(probabilities, w, profile, exponent)
    return values, 0.5 * weights


def profile_intensity(
    coordinate: np.ndarray | float,
    width: float,
    profile: ProfileKind,
    exponent: float = 4.0,
) -> np.ndarray:
    """Peak-normalized intensity profile, useful for diagnostics and fitting."""
    x = np.asarray(coordinate, dtype=np.float64)
    w = float(width)
    if not np.isfinite(x).all() or not math.isfinite(w) or w <= 0.0:
        raise ValueError("Координата должна быть конечной, ширина — положительной")
    validate_profile(profile, exponent)
    if profile == "uniform":
        return (np.abs(x) <= 0.5 * w).astype(np.float64)
    p = 2.0 if profile == "gaussian" else float(exponent)
    return np.exp(-math.log(2.0) * np.power(2.0 * np.abs(x) / w, p))


def separable_profile_intensity(
    horizontal: np.ndarray | float,
    vertical: np.ndarray | float,
    width_h: float,
    width_v: float,
    profile_h: ProfileKind,
    profile_v: ProfileKind,
    order_h: float = 4.0,
    order_v: float = 4.0,
) -> np.ndarray:
    """Evaluate the peak-normalized separable 2D transverse intensity.

    The model is ``I(H,V)=I0*fH(H)*fV(V)``. It includes an elliptical Gaussian
    when both profiles are Gaussian, and e.g. a Gaussian stripe when H is
    Gaussian and V is uniform. It intentionally does not infer the V profile
    from horizontal line cuts.
    """
    h, v = np.broadcast_arrays(
        np.asarray(horizontal, dtype=np.float64),
        np.asarray(vertical, dtype=np.float64),
    )
    return (
        profile_intensity(h, width_h, profile_h, order_h)
        * profile_intensity(v, width_v, profile_v, order_v)
    )
