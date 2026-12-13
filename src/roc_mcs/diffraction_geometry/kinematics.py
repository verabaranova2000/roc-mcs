"""Кинематическое условие дифракции и обратная задача для заданной кинематики."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np

_TOL = 1.0e-12


def _vec3(value: Iterable[float], name: str) -> np.ndarray:
    vector = np.asarray(tuple(value), dtype=np.float64)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name}: требуются три конечные компоненты")
    return vector


def _unit(value: Iterable[float], name: str) -> np.ndarray:
    vector = _vec3(value, name); norm = float(np.linalg.norm(vector))
    if norm <= _TOL: raise ValueError(f"{name}: нулевой вектор")
    return vector / norm


def _validate_hkl(hkl: Iterable[int], name: str = "HKL") -> tuple[int, int, int]:
    values = tuple(hkl)
    if len(values) != 3 or any(isinstance(v, bool) or int(v) != v for v in values):
        raise ValueError(f"{name}: нужны три целых индекса")
    result = tuple(int(v) for v in values)
    if result == (0, 0, 0): raise ValueError(f"{name}: (000) не определён")
    return result


@dataclass(frozen=True, slots=True)
class CellGeometry:
    """Геометрия ячейки; reciprocal_basis_Ainv содержит 2π·A⁻ᵀ."""
    direct_basis_A: np.ndarray
    reciprocal_basis_Ainv: np.ndarray
    cell_lengths_A: tuple[float, float, float]
    cell_angles_deg: tuple[float, float, float]

    def reciprocal_vector(self, hkl: Iterable[int]) -> np.ndarray:
        hkl_v = np.asarray(_validate_hkl(hkl), dtype=np.float64)
        return self.reciprocal_basis_Ainv @ hkl_v

    def d_spacing_A(self, hkl: Iterable[int]) -> float:
        return 2.0 * math.pi / float(np.linalg.norm(self.reciprocal_vector(hkl)))

    def plane_normal(self, hkl: Iterable[int]) -> np.ndarray:
        return _unit(self.reciprocal_vector(hkl), f"нормаль {tuple(hkl)}")

    def direct_direction(self, uvw: Iterable[int]) -> np.ndarray:
        values = tuple(uvw)
        if len(values) != 3 or any(isinstance(v, bool) or int(v) != v for v in values):
            raise ValueError("[uvw]: нужны три целых индекса")
        vector = self.direct_basis_A @ np.asarray(values, dtype=np.float64)
        return _unit(vector, f"направление {values}")


def build_cell_geometry(lengths_A: Sequence[float], angles_deg: Sequence[float]) -> CellGeometry:
    """Построить A и B=2πA⁻ᵀ для произвольной невырожденной ячейки."""
    lengths = tuple(float(v) for v in lengths_A); angles = tuple(float(v) for v in angles_deg)
    if len(lengths) != 3 or len(angles) != 3: raise ValueError("Нужны a,b,c и α,β,γ")
    if not all(math.isfinite(v) and v > 0.0 for v in lengths): raise ValueError("a,b,c должны быть конечными и положительными")
    if not all(math.isfinite(v) and 0.0 < v < 180.0 for v in angles): raise ValueError("Углы ячейки должны лежать строго между 0° и 180°")
    a, b, c = lengths; alpha, beta, gamma = np.deg2rad(angles)
    sg = math.sin(gamma)
    volume_factor_sq = 1.0 + 2.0 * math.cos(alpha) * math.cos(beta) * math.cos(gamma) - math.cos(alpha)**2 - math.cos(beta)**2 - math.cos(gamma)**2
    if abs(sg) <= _TOL or volume_factor_sq <= _TOL: raise ValueError("Кристаллическая ячейка вырождена или имеет нулевой объём")
    A = np.array([[a, b * math.cos(gamma), c * math.cos(beta)], [0.0, b * sg, c * (math.cos(alpha) - math.cos(beta) * math.cos(gamma)) / sg], [0.0, 0.0, c * math.sqrt(volume_factor_sq) / sg]], dtype=np.float64)
    det = float(np.linalg.det(A))
    if not math.isfinite(det) or det <= _TOL: raise ValueError("Ячейка должна иметь положительный конечный объём")
    B = 2.0 * math.pi * np.linalg.inv(A).T
    A.setflags(write=False); B.setflags(write=False)
    return CellGeometry(A, B, lengths, angles)


def _rodrigues(axis: np.ndarray, angle_deg: float) -> np.ndarray:
    x, y, z = _unit(axis, "ось вращения"); angle = math.radians(float(angle_deg))
    c, s, t = math.cos(angle), math.sin(angle), 1.0 - math.cos(angle)
    return np.array([[t*x*x+c, t*x*y-s*z, t*x*z+s*y], [t*x*y+s*z, t*y*y+c, t*y*z-s*x], [t*x*z-s*y, t*y*z+s*x, t*z*z+c]], dtype=np.float64)


def rotation_matrix(axis: Iterable[float], angle_deg: float) -> np.ndarray:
    angle = float(angle_deg)
    if not math.isfinite(angle): raise ValueError("Угол вращения должен быть конечным")
    return _rodrigues(_vec3(axis, "ось вращения"), angle)


def build_sample_surface_frame(
    cell: CellGeometry,
    surface_hkl: Iterable[int],
    in_plane_uvw: Iterable[int],
    in_plane_rotation_deg: float = 0.0,
    miscut_angle_deg: float = 0.0,
    miscut_azimuth_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the orthonormal sample frame in crystal Cartesian coordinates.

    The nominal cut is specified by a reciprocal-lattice plane ``(hkl)`` and
    a direct-lattice direction ``[uvw]`` contained in that plane.  The latter
    defines the unrotated sample ``+u`` edge.  Three independent operations
    are then applied, in this order:

    1. ``in_plane_rotation_deg`` (twist/azimuth) actively rotates ``u`` and
       ``v`` about the *nominal* ``+n`` surface normal; it leaves ``n`` fixed.
    2. ``miscut_angle_deg`` tilts the actual surface normal away from the
       nominal normal by the specified angle, toward an in-plane direction
       whose azimuth is ``miscut_azimuth_deg`` measured from ``+u`` toward
       ``+v`` after the twist.

    Both rotations follow the right-hand rule.  The returned ``(n, u, v)``
    satisfy ``v = n × u`` and form a right-handed orthonormal basis.  The
    miscut magnitude is restricted to ``[0, 90)`` degrees because the model
    represents a surface that remains on the nominal side of the crystal.
    """
    hkl = _validate_hkl(surface_hkl, "срез")
    uvw_values = tuple(in_plane_uvw)
    if len(uvw_values) != 3 or any(
        isinstance(value, bool) or int(value) != value for value in uvw_values
    ):
        raise ValueError("[uvw]: нужны три целых индекса")
    uvw = tuple(int(value) for value in uvw_values)
    if uvw == (0, 0, 0):
        raise ValueError("[uvw]: нулевое направление не определено")
    if sum(h * u for h, u in zip(hkl, uvw)) != 0:
        raise ValueError(
            "Направление [uvw] должно лежать в плоскости (hkl): hu+kv+lw=0"
        )

    raw_angles = (in_plane_rotation_deg, miscut_angle_deg, miscut_azimuth_deg)
    if any(isinstance(value, (bool, np.bool_)) for value in raw_angles):
        raise ValueError("Углы ориентации поверхности должны быть числовыми, не логическими")
    twist = float(in_plane_rotation_deg)
    miscut = float(miscut_angle_deg)
    miscut_azimuth = float(miscut_azimuth_deg)
    if not all(math.isfinite(value) for value in (twist, miscut, miscut_azimuth)):
        raise ValueError("Углы ориентации поверхности должны быть конечными")
    if not 0.0 <= miscut < 90.0:
        raise ValueError("Угол miscut должен лежать в диапазоне [0°, 90°)")

    n0 = cell.plane_normal(hkl)
    u0 = cell.direct_direction(uvw)
    # Project to the mathematical plane to suppress round-off in non-cubic
    # cells; the exact index condition above remains the authoritative check.
    u0 = _unit(u0 - n0 * float(np.dot(u0, n0)), "Ось u в плоскости среза")
    v0 = _unit(np.cross(n0, u0), "Ось v в плоскости среза")

    twist_rotation = rotation_matrix(n0, twist)
    u_twisted = _unit(twist_rotation @ u0, "Повернутая ось u")
    v_twisted = _unit(twist_rotation @ v0, "Повернутая ось v")

    if miscut == 0.0:
        n_actual, u_actual, v_actual = n0, u_twisted, v_twisted
    else:
        psi = math.radians(miscut_azimuth)
        tilt_direction = (
            math.cos(psi) * u_twisted + math.sin(psi) * v_twisted
        )
        tilt_axis = _unit(np.cross(n0, tilt_direction), "Ось miscut")
        miscut_rotation = rotation_matrix(tilt_axis, miscut)
        n_actual = _unit(miscut_rotation @ n0, "Фактическая нормаль поверхности")
        u_actual = _unit(miscut_rotation @ u_twisted, "Фактическая ось u")
        v_actual = _unit(miscut_rotation @ v_twisted, "Фактическая ось v")

    frame = np.column_stack((u_actual, v_actual, n_actual))
    if (
        not np.allclose(frame.T @ frame, np.eye(3), atol=1e-10)
        or np.linalg.det(frame) < 0.999999999
        or not np.allclose(np.cross(n_actual, u_actual), v_actual, atol=1e-10)
    ):
        raise RuntimeError("Не удалось построить правый ортонормированный базис образца")
    return n_actual, u_actual, v_actual


def build_surface_orientation(cell: CellGeometry, surface_hkl: Iterable[int], in_plane_uvw: Iterable[int], surface_normal_lab: Iterable[float] = (0.0, 0.0, 1.0), in_plane_azimuth_deg: float = 0.0, miscut_x_deg: float = 0.0, miscut_y_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть R₀ и базис держателя в кристаллических координатах.

    [uvw] лежит в (hkl): h*u+k*v+l*w=0. Азимут ориентирует держатель в LAB;
    miscut_x/y задают последовательные наклоны кристалла вокруг осей X/Y держателя.
    """
    hkl = _validate_hkl(surface_hkl, "срез"); uvw = tuple(in_plane_uvw)
    if len(uvw) != 3 or any(isinstance(v, bool) or int(v) != v for v in uvw): raise ValueError("[uvw]: нужны три целых индекса")
    uvw = tuple(int(v) for v in uvw)
    if uvw == (0, 0, 0) or sum(h * u for h, u in zip(hkl, uvw)) != 0: raise ValueError("Направление [uvw] должно быть ненулевым и лежать в плоскости (hkl): hu+kv+lw=0")
    n_cr = cell.plane_normal(hkl); r_cr = cell.direct_direction(uvw); r_cr = _unit(r_cr - n_cr * float(np.dot(r_cr, n_cr)), "направление в плоскости")
    n_lab = _unit(surface_normal_lab, "нормаль поверхности в лаборатории")
    # Азимут отсчитывается от проекции +X лаборатории; при вырождении берётся +Y.
    ref0 = np.array([1.0, 0.0, 0.0]); ref0 -= n_lab * float(np.dot(ref0, n_lab))
    if np.linalg.norm(ref0) <= 1e-8:
        ref0 = np.array([0.0, 1.0, 0.0]); ref0 -= n_lab * float(np.dot(ref0, n_lab))
    ref_lab = rotation_matrix(n_lab, in_plane_azimuth_deg) @ _unit(ref0, "лабораторная ось отсчёта")
    c2 = _unit(np.cross(n_cr, r_cr), "второе направление образца"); l2 = _unit(np.cross(n_lab, ref_lab), "второе лабораторное направление")
    C = np.column_stack((r_cr, c2, n_cr)); L = np.column_stack((ref_lab, l2, n_lab))
    mx, my = float(miscut_x_deg), float(miscut_y_deg)
    if not math.isfinite(mx) or not math.isfinite(my): raise ValueError("Углы закоса должны быть конечными")
    miscut = rotation_matrix((0, 1, 0), my) @ rotation_matrix((1, 0, 0), mx)
    R0 = L @ miscut @ C.T; holder_basis_crystal = C @ miscut.T
    if not np.allclose(R0.T @ R0, np.eye(3), atol=1e-10) or np.linalg.det(R0) < 0.999999: raise RuntimeError("Не удалось построить правильную матрицу ориентации")
    if not np.allclose(R0 @ holder_basis_crystal, L, atol=1e-10): raise RuntimeError("Не удалось согласовать базис держателя и лабораторную ориентацию")
    return R0, holder_basis_crystal


@dataclass(frozen=True, slots=True)
class MotorAxis:
    """Ось мотора: lab — фиксирована, stage — следует за предыдущими ступенями, sample — локальна держателю."""
    name: str
    axis: tuple[float, float, float]
    frame: str = "lab"
    minimum_deg: float = -180.0
    maximum_deg: float = 180.0
    current_deg: float = 0.0
    enabled: bool = True

    def validate(self) -> None:
        _unit(self.axis, f"ось мотора {self.name}")
        if self.frame not in {"lab", "stage", "sample"}: raise ValueError(f"Неизвестная система оси мотора {self.name}: {self.frame}")
        values = (self.minimum_deg, self.maximum_deg, self.current_deg)
        if not all(math.isfinite(float(v)) for v in values) or self.minimum_deg >= self.maximum_deg: raise ValueError(f"Некорректный диапазон мотора {self.name}")
        if not self.minimum_deg <= self.current_deg <= self.maximum_deg: raise ValueError(f"Текущий угол мотора {self.name} вне заданного диапазона")


def apply_motor_angles(initial_orientation: np.ndarray, motors: Sequence[MotorAxis], angles_deg: Sequence[float], sample_basis_crystal: np.ndarray | None = None) -> np.ndarray:
    """Применить оси: lab неподвижна, stage переносится предыдущими ступенями, sample задана в держателе."""
    R = np.asarray(initial_orientation, dtype=np.float64).copy()
    if R.shape != (3, 3) or not np.isfinite(R).all(): raise ValueError("Матрица начальной ориентации должна быть 3×3")
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-8) or np.linalg.det(R) < 0.999999: raise ValueError("Начальная матрица должна быть правильным ортогональным поворотом")
    C = np.eye(3) if sample_basis_crystal is None else np.asarray(sample_basis_crystal, dtype=np.float64)
    if C.shape != (3, 3) or not np.allclose(C.T @ C, np.eye(3), atol=1e-8) or np.linalg.det(C) < 0.999999: raise ValueError("Базис держателя должен быть правильным ортогональным поворотом 3×3")
    if len(motors) != len(angles_deg): raise ValueError("Число углов не соответствует числу осей моторов")
    stage_to_lab = np.eye(3)
    for motor, angle in zip(motors, angles_deg):
        motor.validate()
        if not motor.enabled: continue
        if motor.frame == "sample":
            R = R @ C @ rotation_matrix(motor.axis, float(angle)) @ C.T
        else:
            axis_lab = np.asarray(motor.axis, dtype=np.float64) if motor.frame == "lab" else stage_to_lab @ np.asarray(motor.axis, dtype=np.float64)
            rot_lab = rotation_matrix(axis_lab, float(angle))
            R = rot_lab @ R; stage_to_lab = rot_lab @ stage_to_lab
    return R


@dataclass(frozen=True, slots=True)
class GeometryResult:
    hkl: tuple[int, int, int]
    wavelength_A: float
    d_A: float
    theta_bragg_deg: float
    two_theta_bragg_deg: float
    two_theta_used_deg: float
    detector_azimuth_deg: float
    incident_lab: np.ndarray
    exit_lab: np.ndarray
    q_lab_Ainv: np.ndarray
    g_crystal_Ainv: np.ndarray
    q_magnitude_Ainv: float
    g_magnitude_Ainv: float
    relative_magnitude_error: float
    ewald_satisfied: bool


def calculate_geometry(cell: CellGeometry, hkl: Iterable[int], wavelength_A: float, detector_azimuth_deg: float = 0.0, two_theta_deg: float | None = None, relative_tolerance: float = 1.0e-8) -> GeometryResult:
    """Рассчитать векторы kf−ki и G. Лабораторный луч ki направлен вдоль +X."""
    reflection = _validate_hkl(hkl); wavelength = float(wavelength_A); eta = float(detector_azimuth_deg)
    if not math.isfinite(wavelength) or wavelength <= 0.0: raise ValueError("Длина волны должна быть конечной и положительной")
    if not math.isfinite(eta): raise ValueError("Азимут детектора должен быть конечным")
    if not math.isfinite(float(relative_tolerance)) or relative_tolerance < 0.0: raise ValueError("Допуск модуля должен быть конечным и неотрицательным")
    G = cell.reciprocal_vector(reflection); Gmag = float(np.linalg.norm(G)); d = 2.0 * math.pi / Gmag
    argument = wavelength / (2.0 * d)
    if argument > 1.0 + 1e-12: raise ValueError(f"Условие Брэгга не выполняется: λ/(2d)={argument:.8g} > 1")
    theta = math.asin(min(1.0, argument)); two_theta_bragg = 2.0 * math.degrees(theta)
    two_theta = two_theta_bragg if two_theta_deg is None else float(two_theta_deg)
    if not math.isfinite(two_theta) or not 0.0 < two_theta <= 180.0: raise ValueError("2θ должен быть больше 0° и не превышать 180°")
    eta_r = math.radians(eta); tt = math.radians(two_theta)
    si = np.array([1.0, 0.0, 0.0]); sf = np.array([math.cos(tt), math.sin(tt) * math.cos(eta_r), math.sin(tt) * math.sin(eta_r)])
    scale = 2.0 * math.pi / wavelength; Q = scale * (sf - si); Qmag = float(np.linalg.norm(Q)); mismatch = abs(Qmag - Gmag) / Gmag
    return GeometryResult(reflection, wavelength, d, math.degrees(theta), two_theta_bragg, two_theta, eta, si, sf, Q, G, Qmag, Gmag, mismatch, mismatch <= float(relative_tolerance))


def _angular_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a, b))), float(np.clip(np.dot(a, b), -1.0, 1.0))))


@dataclass(frozen=True, slots=True)
class MotorSolution:
    angles_deg: tuple[float, ...]
    orientation_error_deg: float
    orientation_reachable: bool
    evaluations: int
    message: str


def solve_motor_angles(initial_orientation: np.ndarray, g_crystal_Ainv: Iterable[float], q_lab_Ainv: Iterable[float], motors: Sequence[MotorAxis], angular_tolerance_deg: float = 0.01, sample_basis_crystal: np.ndarray | None = None) -> MotorSolution:
    """Найти допустимые моторные углы, минимизируя уход от исходных положений.

    Для N>2 решение обычно не единственно. Выбирается найденный допустимый
    вариант с минимальным нормированным перемещением от current_deg.
    """
    if not math.isfinite(float(angular_tolerance_deg)) or float(angular_tolerance_deg) < 0.0: raise ValueError("Допуск ориентации должен быть конечным и неотрицательным")
    g = _unit(g_crystal_Ainv, "G кристалла"); q = _unit(q_lab_Ainv, "Q лаборатории")
    active = tuple(m for m in motors if m.enabled)
    for motor in active: motor.validate()
    if not active:
        error = _angular_error_deg(np.asarray(initial_orientation) @ g, q)
        return MotorSolution((), error, error <= angular_tolerance_deg, 0, "Нет активных осей; проверена только исходная ориентация")
    try:
        from scipy.optimize import least_squares
    except ImportError as exc:
        raise RuntimeError("Для решения обратной задачи требуется SciPy") from exc
    lower = np.array([m.minimum_deg for m in active], dtype=np.float64); upper = np.array([m.maximum_deg for m in active], dtype=np.float64)
    current = np.clip(np.array([m.current_deg for m in active], dtype=np.float64), lower + 1e-10, upper - 1e-10)
    active_motors = active
    def residual(values):
        R = apply_motor_angles(initial_orientation, active_motors, values, sample_basis_crystal)
        return R @ g - q
    starts = [current]
    # Несколько детерминированных стартов уменьшают риск локального минимума.
    for i in range(len(active)):
        for fraction in (0.25, 0.75):
            seed = current.copy(); seed[i] = lower[i] + fraction * (upper[i] - lower[i]); starts.append(seed)
    best = None; total_nfev = 0
    for start in starts:
        try:
            fit = least_squares(residual, start, bounds=(lower, upper), method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=700, x_scale="jac")
        except (ValueError, FloatingPointError): continue
        total_nfev += int(fit.nfev); values = np.asarray(fit.x, dtype=np.float64); err = _angular_error_deg(apply_motor_angles(initial_orientation, active_motors, values, sample_basis_crystal) @ g, q)
        span = np.maximum(upper - lower, 1.0); travel = float(np.sum(((values - current) / span) ** 2))
        key = (0 if err <= angular_tolerance_deg else 1, err, travel)
        if best is None or key < best[0]: best = (key, values, err, str(fit.message))
    if best is None: raise RuntimeError("Оптимизатор не смог вычислить положения моторов")
    _, values, error, message = best
    return MotorSolution(tuple(float(v) for v in values), float(error), bool(error <= angular_tolerance_deg), total_nfev, message)


@dataclass(frozen=True, slots=True)
class SurfacePathResult:
    """Проверка входа/выхода луча через плоскую поверхность образца."""
    mode: str
    incident_normal_cosine: float
    exit_normal_cosine: float
    incident_enters: bool
    expected_exit_side: bool
    compatible: bool
    message: str


def assess_surface_path(incident_lab: Iterable[float], exit_lab: Iterable[float], surface_normal_lab: Iterable[float], mode: str, grazing_tolerance: float = 1.0e-8) -> SurfacePathResult:
    """Проверить сторону входа/выхода; n направлена наружу к падающему пучку.

    reflection: луч выходит через ту же полусферу (n·kf > 0);
    transmission: луч выходит через противоположную полусферу (n·kf < 0);
    auto: только определяет сторону выхода.
    Проверка относится к плоской бесконечной пластине, не к конечной апертуре.
    """
    mode = str(mode).lower()
    if mode not in {"auto", "reflection", "transmission"}: raise ValueError("mode должен быть auto, reflection или transmission")
    if not math.isfinite(float(grazing_tolerance)) or not 0.0 <= grazing_tolerance < 1.0: raise ValueError("Некорректный допуск скользящего падения")
    si = _unit(incident_lab, "падающий луч"); sf = _unit(exit_lab, "выходящий луч"); n = _unit(surface_normal_lab, "нормаль поверхности")
    ci = float(np.dot(n, si)); cf = float(np.dot(n, sf)); enters = ci < -grazing_tolerance
    if abs(ci) <= grazing_tolerance:
        return SurfacePathResult(mode, ci, cf, False, False, False, "Падающий луч почти параллелен поверхности; вход через грань не определён")
    if not enters:
        return SurfacePathResult(mode, ci, cf, False, False, False, "Нормаль направлена не к падающей стороне: разверните нормаль поверхности на 180°")
    if abs(cf) <= grazing_tolerance:
        return SurfacePathResult(mode, ci, cf, True, False, False, "Выходящий луч почти параллелен поверхности; пересечение грани неустойчиво")
    if mode == "auto":
        exits_expected = True
        description = "выход через входную сторону (отражательная геометрия)" if cf > 0.0 else "выход через противоположную сторону (проходная геометрия)"
    else:
        exits_expected = cf > grazing_tolerance if mode == "reflection" else cf < -grazing_tolerance
        description = "выход через входную сторону" if mode == "reflection" else "выход через противоположную сторону"
    message = f"Геометрия совместима: {description}" if exits_expected else f"Луч не выходит через ожидаемую сторону ({description})"
    return SurfacePathResult(mode, ci, cf, True, exits_expected, bool(exits_expected), message)
