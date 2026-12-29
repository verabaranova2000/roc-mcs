"""Finite X-ray focal-spot source geometry and source-radiance model.

This module is a product-side port of the independently developed ``j_lab``
source model.  It deliberately owns only source physics: finite anode patch,
spatial source distributions, take-off geometry and angular/self-absorption
weights.  Crystal diffraction and downstream apertures remain in their own
modules.

All lengths are mm, all angles are degrees at the configuration boundary, and
all returned direction/axis vectors are unit vectors in the declared frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

import numpy as np

Array = np.ndarray
ProfileKind = Literal["uniform", "gaussian", "super_gaussian"]
AngularLaw = Literal["isotropic_per_sr", "cosine_power"]
FocusView = Literal["point", "line", "custom"]
_EPS = 1.0e-12


def _finite_vec3(value, name: str) -> Array:
    arr = np.asarray(value, dtype=float)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} должен быть конечным 3-вектором")
    return arr


def _unit(value, name: str) -> Array:
    arr = _finite_vec3(value, name)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= _EPS:
        raise ValueError(f"{name} не должен быть нулевым вектором")
    return arr / norm


def rotation_xyz_deg(yaw_pitch_roll_deg) -> Array:
    """Return the right-handed rotation ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    angles = np.asarray(yaw_pitch_roll_deg, dtype=float)
    if angles.shape != (3,) or not np.isfinite(angles).all():
        raise ValueError("world_rotation_deg должен быть конечной тройкой (yaw, pitch, roll)")
    yaw, pitch, roll = np.deg2rad(angles)
    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)
    rz = np.array(((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0)))
    ry = np.array(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)))
    rx = np.array(((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx)))
    return rz @ ry @ rx


@dataclass(frozen=True)
class Profile1D:
    """Normalized 1-D intensity law on a finite nominal support.

    ``support_mm`` is passed separately from the focal-spot catalog dimension;
    it is the full coordinate envelope and is not the FWHM.  Gaussian and
    super-Gaussian profiles therefore require a separately supplied FWHM.
    """
    kind: ProfileKind = "uniform"
    fwhm_mm: float | None = None
    exponent: float = 4.0

    def __post_init__(self) -> None:
        if self.kind not in {"uniform", "gaussian", "super_gaussian"}:
            raise ValueError("Тип профиля должен быть uniform, gaussian или super_gaussian")
        if not math.isfinite(float(self.exponent)):
            raise ValueError("Показатель профиля должен быть конечным")
        if self.kind != "uniform":
            if self.fwhm_mm is None or not math.isfinite(float(self.fwhm_mm)) or float(self.fwhm_mm) <= 0.0:
                raise ValueError("Для Gaussian/super-Gaussian необходимо отдельно задать положительный FWHM")
        if self.kind == "super_gaussian" and not 2.0 <= float(self.exponent) <= 16.0:
            raise ValueError("Показатель super-Gaussian должен лежать в диапазоне [2, 16]")

    @property
    def power(self) -> float:
        return 2.0 if self.kind == "gaussian" else float(self.exponent)

    def intensity(self, x_mm: Array | float) -> Array:
        x = np.asarray(x_mm, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Координаты профиля должны быть конечными")
        if self.kind == "uniform":
            return np.ones_like(x)
        return np.exp(-math.log(2.0) * np.power(2.0 * np.abs(x) / float(self.fwhm_mm), self.power))

    def pdf(self, x_mm: Array | float, support_mm: float) -> Array:
        """Probability density normalized on ``[-support/2, +support/2]``."""
        support = float(support_mm)
        if not math.isfinite(support) or support <= 0.0:
            raise ValueError("support_mm должен быть положительным")
        x = np.asarray(x_mm, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Координаты профиля должны быть конечными")
        inside = np.abs(x) <= 0.5 * support
        if self.kind == "uniform":
            return np.where(inside, 1.0 / support, 0.0)
        # Integration is stable and explicit; the finite-support normalization
        # is deliberately evaluated at high resolution, not inferred from FWHM.
        grid = np.linspace(-0.5 * support, 0.5 * support, 20001)
        integrator = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        norm = float(integrator(self.intensity(grid), grid))
        if not math.isfinite(norm) or norm <= 0.0:
            raise RuntimeError("Не удалось нормировать конечный профиль источника")
        return np.where(inside, self.intensity(x) / norm, 0.0)

    def quantile(self, probabilities: Array | float, support_mm: float) -> Array:
        """Exact inverse-CDF map for a profile truncated to its finite support."""
        q = np.asarray(probabilities, dtype=np.float64)
        if not np.isfinite(q).all() or np.any((q < 0.0) | (q > 1.0)):
            raise ValueError("Вероятности профиля должны лежать в [0, 1]")
        support = float(support_mm)
        if not math.isfinite(support) or support <= 0.0:
            raise ValueError("support_mm должен быть положительным")
        if self.kind == "uniform":
            return (q - 0.5) * support
        try:
            from scipy.special import gammainc, gammaincinv, ndtr, ndtri
        except ImportError as exc:  # pragma: no cover - SciPy is a project dependency
            raise RuntimeError("Для квантилей профиля необходим scipy.special") from exc
        eps = np.finfo(np.float64).eps
        qq = np.clip(q, eps, 1.0 - eps)
        fwhm = float(self.fwhm_mm)
        if self.kind == "gaussian":
            sigma = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
            half_probability = float(ndtr(0.5 * support / sigma))
            lower = 1.0 - half_probability
            upper = half_probability
            return sigma * ndtri(np.clip(lower + qq * (upper - lower), eps, 1.0 - eps))
        p = float(self.exponent)
        gamma_shape = 1.0 / p
        t_max = math.log(2.0) * (support / fwhm) ** p
        truncated_gamma_cdf = float(gammainc(gamma_shape, t_max))
        signed_probability = np.clip(np.abs(2.0 * qq - 1.0) * truncated_gamma_cdf, eps, 1.0 - eps)
        t = gammaincinv(gamma_shape, signed_probability)
        magnitude = 0.5 * fwhm * np.power(t / math.log(2.0), 1.0 / p)
        return np.where(qq < 0.5, -magnitude, np.where(qq > 0.5, magnitude, 0.0))


@dataclass(frozen=True)
class SourceConfig:
    """Source-side physical and statistical parameters.

    In the standalone frame, ``source_center_mm`` and ``world_rotation_deg``
    are absolute coordinates/pose.  The optics adapter can instead constrain
    the source frame to a Bragg-traced central ray; in that case the Euler
    angles orient the mount reference *within the transverse plane* and do not
    rotate the Bragg central ray itself.
    """
    tube_label: str = "Oxford Diffraction OD 2275/20 · установленный профиль; сверить маркировку"
    target_material: str = "Mo"
    focal_long_mm: float = 12.0
    focal_short_mm: float = 0.4
    # Defaults mirror the imported j_lab reference model. The instrument
    # adapter overrides beta to the ROC-MCS installed-profile preset (line).
    takeoff_angle_deg: float = 6.0
    focus_view: FocusView = "point"
    view_azimuth_deg: float | None = None
    source_center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    world_rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    long_profile: Profile1D = field(default_factory=Profile1D)
    short_profile: Profile1D = field(default_factory=Profile1D)
    angular_law: AngularLaw = "isotropic_per_sr"
    angular_power: float = 1.0
    self_absorption_tau: float = 0.0

    def __post_init__(self) -> None:
        numeric = (self.focal_long_mm, self.focal_short_mm, self.takeoff_angle_deg,
                   self.angular_power, self.self_absorption_tau)
        if not all(math.isfinite(float(v)) for v in numeric):
            raise ValueError("Все численные параметры источника должны быть конечными")
        if float(self.focal_long_mm) <= 0.0 or float(self.focal_short_mm) <= 0.0:
            raise ValueError("Размеры пятна на аноде должны быть положительными")
        if not 0.0 < float(self.takeoff_angle_deg) < 90.0:
            raise ValueError("Угол выхода должен лежать строго между 0° и 90°")
        if self.focus_view not in {"point", "line", "custom"}:
            raise ValueError("focus_view должен быть point, line или custom")
        if self.focus_view == "custom" and self.view_azimuth_deg is None:
            raise ValueError("Для custom необходимо задать view_azimuth_deg")
        if self.view_azimuth_deg is not None and not math.isfinite(float(self.view_azimuth_deg)):
            raise ValueError("view_azimuth_deg должен быть конечным")
        if self.angular_law not in {"isotropic_per_sr", "cosine_power"}:
            raise ValueError("angular_law должен быть isotropic_per_sr или cosine_power")
        if float(self.angular_power) < 0.0 or float(self.self_absorption_tau) < 0.0:
            raise ValueError("angular_power и self_absorption_tau не могут быть отрицательными")
        _finite_vec3(self.source_center_mm, "source_center_mm")
        rotation_xyz_deg(self.world_rotation_deg)
        if self.target_material != "Mo":
            raise ValueError("Эта модель связана с установленным Mo-источником; материал мишени должен быть Mo")

    @property
    def effective_view_azimuth_deg(self) -> float:
        if self.view_azimuth_deg is not None:
            return float(self.view_azimuth_deg)
        return 0.0 if self.focus_view == "point" else 90.0

    def build_frame(self) -> "SourceFrame":
        """Build the source frame from local anode axes and absolute Euler pose."""
        alpha = math.radians(float(self.takeoff_angle_deg))
        beta = math.radians(self.effective_view_azimuth_deg)
        # Right-handed local anode frame: long × short = target normal.
        e_long = np.array((1.0, 0.0, 0.0))
        e_short = np.array((0.0, 1.0, 0.0))
        normal = np.array((0.0, 0.0, 1.0))
        view_in_plane = math.cos(beta) * e_long + math.sin(beta) * e_short
        beam = math.cos(alpha) * view_in_plane + math.sin(alpha) * normal
        rotation = rotation_xyz_deg(self.world_rotation_deg)
        e_long, e_short, normal, beam = (rotation @ v for v in (e_long, e_short, normal, beam))
        projected_long = e_long - float(np.dot(e_long, beam)) * beam
        if float(np.linalg.norm(projected_long)) <= _EPS:
            projected_long = e_short - float(np.dot(e_short, beam)) * beam
        screen_u = _unit(projected_long, "оси screen_u")
        screen_v = _unit(np.cross(beam, screen_u), "оси screen_v")
        return SourceFrame(_finite_vec3(self.source_center_mm, "source_center_mm"),
                           e_long, e_short, normal, beam, screen_u, screen_v)

    def build_frame_aligned(
        self,
        beam_direction: Array,
        meridional_axis: Array,
        sagittal_axis: Array,
        *,
        center_world_mm: Array,
        focus_azimuth_deg: float = 0.0,
    ) -> "SourceFrame":
        """Constrain the source to a Bragg central ray without rotating that ray.

        The central ray fixes five of the six orientation constraints.  The
        remaining physical degree of freedom is the azimuth of the target
        normal around the ray.  The Euler triplet rotates a reference direction
        in the local (meridional, sagittal, beam) basis; its component parallel
        to the beam is projected out before the take-off constraint is imposed.
        This avoids the unphysical situation where a mount edit silently moves
        the central Bragg ray off the crystal.
        """
        k = _unit(beam_direction, "центрального направления")
        m = _unit(meridional_axis, "меридиональной оси")
        m = _unit(m - float(np.dot(m, k)) * k, "поперечной меридиональной оси")
        s_expected = _unit(sagittal_axis, "сагиттальной оси")
        s = _unit(np.cross(k, m), "сагиттальной оси источника")
        if float(np.dot(s, s_expected)) < 0.0:
            s = -s
        gamma = math.radians(float(focus_azimuth_deg))
        reference = np.array((math.cos(gamma), math.sin(gamma), 0.0), dtype=float)
        local_rotation = rotation_xyz_deg(self.world_rotation_deg)
        reference = local_rotation @ reference
        p_seed = reference[0] * m + reference[1] * s + reference[2] * k
        p = p_seed - float(np.dot(p_seed, k)) * k
        p = _unit(p, "проекции оси нормали мишени")
        r = _unit(np.cross(p, k), "сагиттальной оси анода")

        alpha = math.radians(float(self.takeoff_angle_deg))
        beta = math.radians(self.effective_view_azimuth_deg)
        view_in_plane = math.cos(alpha) * k - math.sin(alpha) * p
        target_normal = math.sin(alpha) * k + math.cos(alpha) * p
        e_long = math.cos(beta) * view_in_plane - math.sin(beta) * r
        e_short = math.sin(beta) * view_in_plane + math.cos(beta) * r
        center = _finite_vec3(center_world_mm, "center_world_mm") + rotation_xyz_deg(self.world_rotation_deg) @ np.asarray(self.source_center_mm, dtype=float)
        screen_u = p
        screen_v = r
        frame = SourceFrame(center, _unit(e_long, "длинной оси анода"),
                            _unit(e_short, "короткой оси анода"),
                            _unit(target_normal, "нормали мишени"), k, screen_u, screen_v)
        # Guard the defining geometry, not merely vector normalization.
        if not math.isclose(float(np.dot(frame.target_normal, frame.beam_axis)),
                            math.sin(alpha), rel_tol=0.0, abs_tol=2.0e-10):
            raise RuntimeError("Не выполнено условие заданного take-off angle")
        if abs(float(np.dot(frame.e_long, frame.e_short))) > 2.0e-10:
            raise RuntimeError("Оси пятна источника потеряли ортогональность")
        return frame


@dataclass(frozen=True)
class SourceFrame:
    center_mm: Array
    e_long: Array
    e_short: Array
    target_normal: Array
    beam_axis: Array
    screen_u: Array
    screen_v: Array

    def __post_init__(self) -> None:
        vectors = {
            "center_mm": _finite_vec3(self.center_mm, "center_mm"),
            "e_long": _unit(self.e_long, "e_long"),
            "e_short": _unit(self.e_short, "e_short"),
            "target_normal": _unit(self.target_normal, "target_normal"),
            "beam_axis": _unit(self.beam_axis, "beam_axis"),
            "screen_u": _unit(self.screen_u, "screen_u"),
            "screen_v": _unit(self.screen_v, "screen_v"),
        }
        for name, value in vectors.items():
            object.__setattr__(self, name, value.copy())
        for first, second, label in ((self.e_long, self.e_short, "оси анода"),
                                     (self.screen_u, self.screen_v, "оси проекции")):
            if abs(float(np.dot(first, second))) > 2.0e-9:
                raise ValueError(f"{label} должны быть ортогональны")
        if abs(float(np.dot(self.e_long, self.target_normal))) > 2.0e-9 or abs(
            float(np.dot(self.e_short, self.target_normal))
        ) > 2.0e-9:
            raise ValueError("Оси пятна должны лежать в плоскости анода")
        if abs(float(np.dot(self.screen_u, self.beam_axis))) > 2.0e-9 or abs(
            float(np.dot(self.screen_v, self.beam_axis))
        ) > 2.0e-9:
            raise ValueError("Оси экранной проекции должны быть поперечны центральному лучу")


@dataclass(frozen=True)
class ProjectedSpot:
    long_edge_vector_uv_mm: Array
    short_edge_vector_uv_mm: Array
    long_edge_length_mm: float
    short_edge_length_mm: float
    covariance_uv_mm2: Array
    principal_sigma_mm: Array
    principal_axes_uv: Array
    corners_uv_mm: Array
    corners_world_mm: Array


def projected_spot(config: SourceConfig, frame: SourceFrame | None = None) -> ProjectedSpot:
    """Project the real rectangular anode patch onto the central-ray-normal plane."""
    f = config.build_frame() if frame is None else frame
    projector = np.eye(3) - np.outer(f.beam_axis, f.beam_axis)
    long_vec_3d = float(config.focal_long_mm) * (projector @ f.e_long)
    short_vec_3d = float(config.focal_short_mm) * (projector @ f.e_short)
    long_vec = np.array((np.dot(long_vec_3d, f.screen_u), np.dot(long_vec_3d, f.screen_v)))
    short_vec = np.array((np.dot(short_vec_3d, f.screen_u), np.dot(short_vec_3d, f.screen_v)))
    covariance = (np.outer(long_vec, long_vec) + np.outer(short_vec, short_vec)) / 12.0
    eigvals, eigvecs = np.linalg.eigh(covariance)
    order = np.argsort(eigvals)[::-1]
    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
    corners_world = []
    corners_uv = []
    for a in (-0.5, 0.5):
        for b in (-0.5, 0.5):
            point = f.center_mm + a * config.focal_long_mm * f.e_long + b * config.focal_short_mm * f.e_short
            corners_world.append(point)
            delta = point - f.center_mm
            corners_uv.append((float(np.dot(delta, f.screen_u)), float(np.dot(delta, f.screen_v))))
    return ProjectedSpot(
        long_vec, short_vec,
        float(np.linalg.norm(long_vec)), float(np.linalg.norm(short_vec)),
        covariance, np.sqrt(np.maximum(eigvals, 0.0)), eigvecs,
        np.asarray(corners_uv, dtype=float), np.asarray(corners_world, dtype=float),
    )


def sample_source_coordinates(
    config: SourceConfig, probabilities_long: Array, probabilities_short: Array,
) -> tuple[Array, Array]:
    """Map independent U(0,1) samples into finite anode coordinates."""
    xi = config.long_profile.quantile(probabilities_long, config.focal_long_mm)
    eta = config.short_profile.quantile(probabilities_short, config.focal_short_mm)
    return np.asarray(xi, dtype=float), np.asarray(eta, dtype=float)


def sample_source_points(
    config: SourceConfig,
    frame: SourceFrame,
    probabilities_long: Array,
    probabilities_short: Array,
) -> tuple[Array, Array, Array]:
    xi, eta = sample_source_coordinates(config, probabilities_long, probabilities_short)
    points = (frame.center_mm[None, :] + xi[:, None] * frame.e_long[None, :]
              + eta[:, None] * frame.e_short[None, :])
    return points, xi, eta


def angular_weight(config: SourceConfig, frame: SourceFrame, directions: Array) -> Array:
    """Relative radiance per source area and solid angle in the outward hemisphere.

    ``cosine_power`` and ``self_absorption_tau`` are optional sensitivity laws;
    neither is asserted as the measured emission law of the installed tube.
    """
    dirs = np.asarray(directions, dtype=float)
    if dirs.ndim != 2 or dirs.shape[1] != 3 or not np.isfinite(dirs).all():
        raise ValueError("Направления должны быть конечным массивом N×3")
    norms = np.linalg.norm(dirs, axis=1)
    if np.any(norms <= _EPS):
        raise ValueError("Направления лучей не могут быть нулевыми")
    unit_dirs = dirs / norms[:, None]
    cos_source = np.clip(unit_dirs @ frame.target_normal, 0.0, 1.0)
    outward = cos_source > 0.0
    if config.angular_law == "isotropic_per_sr":
        result = outward.astype(float)
    else:
        result = np.zeros_like(cos_source)
        result[outward] = np.power(cos_source[outward], float(config.angular_power))
    tau = float(config.self_absorption_tau)
    if tau > 0.0:
        result *= cos_source / np.maximum(cos_source + tau, 1.0e-15)
    return result
