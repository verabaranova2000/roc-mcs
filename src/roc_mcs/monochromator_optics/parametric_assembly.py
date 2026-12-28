from __future__ import annotations

"""Параметрическая механическая сборка: базы, связи, размерные цепи и контроль сеток.

Все длины заданы в мм. Геометрия хранится в локальных системах деталей;
положения сборки задаются матрицами SE(3). Контроль пересечений выполняется
по триангулированным поверхностям и поэтому зависит от точности сетки.
"""

from dataclasses import dataclass, field
from typing import Mapping, Sequence
import math
import numpy as np

_EPS = 1e-10


@dataclass(frozen=True)
class Dimension:
    name: str
    nominal_mm: float
    tolerance_plus_mm: float = 0.0
    tolerance_minus_mm: float = 0.0
    source: str = "не задано"
    status: str = "assumption"  # drawing | derived | assumption

    def __post_init__(self):
        vals = (self.nominal_mm, self.tolerance_plus_mm, self.tolerance_minus_mm)
        if not all(math.isfinite(float(v)) for v in vals):
            raise ValueError(f"{self.name}: размер должен быть конечным")
        if self.nominal_mm <= 0 or self.tolerance_plus_mm < 0 or self.tolerance_minus_mm < 0:
            raise ValueError(f"{self.name}: недопустимый номинал или допуск")
        if self.status not in {"drawing", "derived", "assumption"}:
            raise ValueError(f"{self.name}: неизвестный статус размера")

    @property
    def limits_mm(self) -> tuple[float, float]:
        return self.nominal_mm - self.tolerance_minus_mm, self.nominal_mm + self.tolerance_plus_mm


@dataclass(frozen=True)
class ChainTerm:
    dimension: str
    coefficient: int = 1

    def __post_init__(self):
        if self.coefficient not in (-1, 1):
            raise ValueError("Коэффициент размерной цепи должен быть +1 или -1")


@dataclass(frozen=True)
class DimensionChain:
    name: str
    terms: tuple[ChainTerm, ...]
    target_description: str = ""

    def evaluate(self, dimensions: Mapping[str, Dimension]) -> dict[str, float]:
        nominal = low = high = 0.0
        for term in self.terms:
            if term.dimension not in dimensions:
                raise KeyError(f"{self.name}: отсутствует размер {term.dimension}")
            d = dimensions[term.dimension]
            lo, hi = d.limits_mm
            nominal += term.coefficient * d.nominal_mm
            if term.coefficient > 0:
                low += lo; high += hi
            else:
                low -= hi; high -= lo
        return {"nominal_mm": nominal, "minimum_mm": low, "maximum_mm": high,
                "tolerance_plus_mm": high - nominal, "tolerance_minus_mm": nominal - low}


def rigid_transform(rotation=None, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    r = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    t = np.asarray(translation, dtype=float)
    if r.shape != (3, 3) or t.shape != (3,) or not np.isfinite(r).all() or not np.isfinite(t).all():
        raise ValueError("Требуется конечная матрица 3×3 и вектор 3D")
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(r), 1.0, atol=1e-8):
        raise ValueError("Матрица вращения должна принадлежать SO(3)")
    out = np.eye(4); out[:3, :3] = r; out[:3, 3] = t
    return out


def transform_points(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=float); t = np.asarray(transform, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or t.shape != (4, 4):
        raise ValueError("Ожидаются точки (N,3) и матрица 4×4")
    if not np.isfinite(p).all() or not np.isfinite(t).all() or not np.allclose(t[3], (0, 0, 0, 1), atol=1e-9):
        raise ValueError("Некорректные точки или однородная матрица")
    return p @ t[:3, :3].T + t[:3, 3]


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str
    child: str
    kind: str = "fixed"  # fixed | revolute | prismatic
    axis_parent: tuple[float, float, float] = (0.0, 0.0, 1.0)
    value: float = 0.0
    limits: tuple[float, float] | None = None

    def __post_init__(self):
        if self.kind not in {"fixed", "revolute", "prismatic"}:
            raise ValueError(f"{self.name}: неподдерживаемый тип кинематической пары")
        a = np.asarray(self.axis_parent, dtype=float)
        if a.shape != (3,) or not np.isfinite(a).all() or np.linalg.norm(a) <= _EPS:
            raise ValueError(f"{self.name}: ось должна быть ненулевым 3D-вектором")
        if self.kind == "fixed" and abs(self.value) > _EPS:
            raise ValueError("Неподвижная пара не имеет координаты")
        if self.limits is not None and (len(self.limits) != 2 or self.limits[0] > self.limits[1]):
            raise ValueError(f"{self.name}: некорректные пределы")
        if self.limits is not None and not self.limits[0] <= self.value <= self.limits[1]:
            raise ValueError(f"{self.name}: координата вне допустимых пределов")

    def motion_transform(self) -> np.ndarray:
        """Преобразование подвижной пары: угол в радианах или ход в мм."""
        axis = np.asarray(self.axis_parent, dtype=float); axis /= np.linalg.norm(axis)
        if self.kind == "fixed": return np.eye(4)
        if self.kind == "prismatic": return rigid_transform(translation=axis * self.value)
        x, y, z = axis; c, s = math.cos(self.value), math.sin(self.value); q = 1.0-c
        rotation = np.array([[c+x*x*q, x*y*q-z*s, x*z*q+y*s],
                             [y*x*q+z*s, c+y*y*q, y*z*q-x*s],
                             [z*x*q-y*s, z*y*q+x*s, c+z*z*q]])
        return rigid_transform(rotation=rotation)


@dataclass(frozen=True)
class AssemblyComponent:
    name: str
    mesh: object
    transform: np.ndarray = field(default_factory=rigid_transform)
    dimensions: Mapping[str, Dimension] = field(default_factory=dict)
    material: str = "unspecified"

    def __post_init__(self):
        t = np.asarray(self.transform, dtype=float)
        if t.shape != (4, 4) or not np.isfinite(t).all() or not np.allclose(t[3], (0, 0, 0, 1), atol=1e-9):
            raise ValueError(f"{self.name}: некорректная матрица положения")
        object.__setattr__(self, "transform", t.copy())

    @property
    def world_vertices(self) -> np.ndarray:
        return transform_points(self.mesh.vertices, self.transform)


@dataclass(frozen=True)
class Interference:
    first: str
    second: str
    status: str
    intersecting_triangle_pairs: int = 0
    detail: str = ""


@dataclass(frozen=True)
class ParametricAssembly:
    components: tuple[AssemblyComponent, ...]
    joints: tuple[Joint, ...] = ()
    chains: tuple[DimensionChain, ...] = ()

    def __post_init__(self):
        names = [c.name for c in self.components]
        if len(names) != len(set(names)):
            raise ValueError("Имена компонентов сборки должны быть уникальны")
        known = set(names)
        for joint in self.joints:
            if joint.parent not in known or joint.child not in known:
                raise ValueError(f"{joint.name}: ссылка на отсутствующий компонент")
            if joint.parent == joint.child:
                raise ValueError(f"{joint.name}: компонент не может быть соединён сам с собой")

    def dimension_report(self) -> dict[str, dict[str, float]]:
        dims: dict[str, Dimension] = {}
        for component in self.components:
            for key, value in component.dimensions.items():
                if key in dims and dims[key] != value:
                    raise ValueError(f"Конфликт определения размера {key}")
                dims[key] = value
        return {chain.name: chain.evaluate(dims) for chain in self.chains}

    def solve_poses(self, root: str, root_pose: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Решить дерево кинематических пар от заданной базовой детали."""
        names = {c.name for c in self.components}
        if root not in names: raise KeyError(f"Неизвестный корневой компонент: {root}")
        poses = {root: np.eye(4) if root_pose is None else np.asarray(root_pose, dtype=float)}
        if poses[root].shape != (4, 4) or not np.isfinite(poses[root]).all():
            raise ValueError("root_pose должна быть конечной матрицей 4×4")
        pending = list(self.joints)
        while pending:
            progressed = False
            for joint in pending[:]:
                if joint.parent in poses:
                    if joint.child in poses: raise ValueError("Кинематический граф содержит цикл или повторную связь")
                    poses[joint.child] = poses[joint.parent] @ joint.motion_transform()
                    pending.remove(joint); progressed = True
            if not progressed: break
        if pending: raise ValueError("Кинематический граф не связан с выбранной базой или содержит цикл")
        return poses

    def collision_report(self, *, broad_phase_only: bool = False) -> tuple[Interference, ...]:
        """Проверка пересечений сеток. Без FCL выполняется точный SAT для треугольников после AABB broad-phase."""
        results = []
        for i, a in enumerate(self.components):
            va = a.world_vertices; ta = np.asarray(a.mesh.triangles, dtype=int)
            amin, amax = va.min(0), va.max(0)
            for b in self.components[i + 1:]:
                vb = b.world_vertices; tb = np.asarray(b.mesh.triangles, dtype=int)
                bmin, bmax = vb.min(0), vb.max(0)
                if np.any(amax < bmin - 1e-9) or np.any(bmax < amin - 1e-9):
                    continue
                if broad_phase_only:
                    results.append(Interference(a.name, b.name, "candidate", detail="Пересекаются AABB; требуется точная проверка")); continue
                count = _mesh_surface_intersections(va, ta, vb, tb)
                contained = False
                if count == 0:
                    if _is_watertight(ta) and len(vb) and _point_inside_mesh(vb[0], va, ta): contained = True
                    elif _is_watertight(tb) and len(va) and _point_inside_mesh(va[0], vb, tb): contained = True
                if count or contained:
                    results.append(Interference(a.name, b.name, "surface_intersection" if count else "contained",
                                                count, "Пересечение поверхностей" if count else "Полное вложение замкнутой сетки в другой объём"))
        return tuple(results)


def _triangles_intersect_sat(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> bool:
    ea = (a[1]-a[0], a[2]-a[1], a[0]-a[2]); eb = (b[1]-b[0], b[2]-b[1], b[0]-b[2])
    axes = [np.cross(ea[0], ea[1]), np.cross(eb[0], eb[1])]
    axes.extend(np.cross(x, y) for x in ea for y in eb)
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm <= eps: continue
        axis = axis / norm
        pa, pb = a @ axis, b @ axis
        if pa.max() < pb.min()-eps or pb.max() < pa.min()-eps: return False
    return True


def _is_watertight(triangles: np.ndarray) -> bool:
    edges = np.sort(np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(len(counts) and np.all(counts == 2))


def _point_inside_mesh(point: np.ndarray, vertices: np.ndarray, triangles: np.ndarray) -> bool:
    """Parity ray test for a closed triangle mesh."""
    origin = np.asarray(point, dtype=float) + np.array([1.37e-8, 2.11e-8, 3.17e-8])
    direction = np.array([1.0, 0.371390676, 0.529113]); direction /= np.linalg.norm(direction)
    tri = vertices[triangles]; e1 = tri[:, 1]-tri[:, 0]; e2 = tri[:, 2]-tri[:, 0]
    h = np.cross(np.broadcast_to(direction, e2.shape), e2)
    det = np.einsum('ij,ij->i', e1, h)
    valid = np.abs(det) > 1e-12
    inv = np.zeros_like(det); inv[valid] = 1.0/det[valid]
    delta = origin-tri[:, 0]
    u = inv*np.einsum('ij,ij->i', delta, h)
    q = np.cross(delta, e1)
    v = inv*np.einsum('j,ij->i', direction, q)
    distance = inv*np.einsum('ij,ij->i', e2, q)
    hits = valid & (u >= -1e-10) & (v >= -1e-10) & (u+v <= 1.0+1e-10) & (distance > 1e-9)
    return bool(np.count_nonzero(hits) % 2)


def _mesh_surface_intersections(va: np.ndarray, ta: np.ndarray, vb: np.ndarray, tb: np.ndarray) -> int:
    """AABB-sweep candidate filtering followed by triangle SAT; returns unique pair count."""
    tri_a, tri_b = va[ta], vb[tb]
    amin, amax = tri_a.min(1), tri_a.max(1); bmin, bmax = tri_b.min(1), tri_b.max(1)
    order = np.argsort(bmin[:, 0]); bmin, bmax, tri_b = bmin[order], bmax[order], tri_b[order]
    count = 0
    for k in range(len(tri_a)):
        lo = int(np.searchsorted(bmin[:, 0], amin[k, 0]-1e-9, side="left"))
        hi = int(np.searchsorted(bmin[:, 0], amax[k, 0]+1e-9, side="right"))
        if hi <= lo: continue
        candidate_ids = np.arange(lo, hi)
        candidates = candidate_ids[(bmax[candidate_ids, 0] >= amin[k, 0]-1e-9) &
                                    (bmin[candidate_ids, 1] <= amax[k, 1]+1e-9) &
                                    (bmax[candidate_ids, 1] >= amin[k, 1]-1e-9) &
                                    (bmin[candidate_ids, 2] <= amax[k, 2]+1e-9) &
                                    (bmax[candidate_ids, 2] >= amin[k, 2]-1e-9)]
        for j in candidates:
            if _triangles_intersect_sat(tri_a[k], tri_b[j]): count += 1
    return count


__all__ = ["AssemblyComponent", "ChainTerm", "Dimension", "DimensionChain", "Interference", "Joint",
           "ParametricAssembly", "rigid_transform", "transform_points"]


def build_parametric_assembly(config, crystal_vertices: np.ndarray, reconstruction=None) -> ParametricAssembly:
    """Собрать граф компонентов из геометрического ядра монохроматора."""
    from .mechanical_geometry import build_mechanical_assembly

    from .mechanical_geometry import MechanicalReconstruction
    spec = reconstruction or MechanicalReconstruction()
    parts = build_mechanical_assembly(config, crystal_vertices, spec)
    tube_start_x = float(config.collimator_start_x_mm)
    tube_length = float(config.collimator_length_mm)
    tube_end_x = tube_start_x + tube_length
    adapter_half_depth = float(spec.partition_thickness_mm) / 2.0
    dims = {
        "housing_diameter": Dimension("housing_diameter", 103.0, source="АБШВ.301111.002", status="drawing"),
        "housing_height": Dimension("housing_height", 71.5, source="АБШВ.301111.002", status="drawing"),
        "sector_radius": Dimension("sector_radius", 95.0, source="АБШВ.301111.002, справочный размер R95*", status="drawing"),
        "port_plane_x": Dimension("port_plane_x", float(spec.screen_outer_radius_mm), source="Радиальная привязка R95* на финишном чертеже", status="drawing"),
        "adapter_width": Dimension("adapter_width", spec.collimator_outer_width_mm, source="Габарит короткого переходного адаптера на финишном чертеже", status="drawing"),
        "adapter_height": Dimension("adapter_height", spec.collimator_outer_height_mm, source="Габарит короткого переходного адаптера на финишном чертеже", status="drawing"),
        "aperture_width": Dimension("aperture_width", spec.partition_aperture_width_mm, source="Световой проём 10 мм на финишном чертеже", status="drawing"),
        "aperture_height": Dimension("aperture_height", spec.partition_aperture_height_mm, source="Полная высота капсульного проёма 27 мм на финишном чертеже", status="drawing"),
        "adapter_depth": Dimension("adapter_depth", float(spec.partition_thickness_mm), source="Не размерен отдельной линией; принята рабочая реконструкция 2 мм", status="assumption"),
        "adapter_half_depth": Dimension("adapter_half_depth", adapter_half_depth, source="Половина принятой глубины адаптера; задаёт заднюю плоскость", status="assumption"),
        "tube_start_x": Dimension("tube_start_x", tube_start_x, source="R95 + половина принятой глубины адаптера", status="derived"),
        "tube_length": Dimension("tube_length", tube_length, tolerance_plus_mm=3.0, tolerance_minus_mm=3.0,
                                 source="Масштабная реконструкция по финишному чертежу; ориентировочно ±3 мм; размер 180 мм имеет другую базу", status="derived"),
        "tube_end_x": Dimension("tube_end_x", tube_end_x, tolerance_plus_mm=3.0, tolerance_minus_mm=3.0,
                               source="Сумма X начала трубы и восстановленной длины", status="derived"),
        "tube_outer_diameter": Dimension("tube_outer_diameter", float(config.collimator_outer_diameter_mm), source="Наружный диаметр трубы Ø24 на финишном чертеже", status="drawing"),
        "tube_bore_diameter": Dimension("tube_bore_diameter", float(config.collimator_bore_diameter_mm), source="Световой диаметр круглого канала Ø18 на финишном чертеже", status="drawing"),
    }
    components = []
    for part in parts:
        name = part.name
        component_dims = {}
        if name.startswith("Корпус"):
            component_dims = {"housing_diameter": dims["housing_diameter"], "housing_height": dims["housing_height"]}
        elif name.startswith("Сегментная"):
            component_dims = {"sector_radius": dims["sector_radius"]}
        elif name.startswith("Переходный адаптер"):
            component_dims = {k: dims[k] for k in (
                "port_plane_x", "adapter_width", "adapter_height", "aperture_width",
                "aperture_height", "adapter_depth", "adapter_half_depth")}
        elif name.startswith("Коллиматор"):
            component_dims = {k: dims[k] for k in (
                "tube_start_x", "tube_length", "tube_end_x", "tube_outer_diameter", "tube_bore_diameter")}
        material = "gold_anodized_or_brass" if "Корпус" in name or "Сегментная" in name else "steel_or_unknown"
        components.append(AssemblyComponent(name, part, rigid_transform(), component_dims, material))
    names = {c.name for c in components}
    root = "Корпус · открытая цилиндрическая камера"
    joints = []
    for component in components:
        if component.name == root: continue
        joints.append(Joint(f"{root} ↔ {component.name}", root, component.name, "fixed"))
    chains = (
        DimensionChain("Габарит по высоте корпуса", (ChainTerm("housing_height"),), "Высота корпуса"),
        DimensionChain("Начало круглой трубы от оси корпуса", (ChainTerm("port_plane_x"), ChainTerm("adapter_half_depth")), "R95 + половина принятой глубины адаптера"),
        DimensionChain("Дальний торец круглой трубы от оси корпуса", (ChainTerm("port_plane_x"), ChainTerm("adapter_half_depth"), ChainTerm("tube_length")), "Положение торца по масштабной реконструкции; длина трубы ±3 мм"),
        DimensionChain("Высота окна переходного адаптера", (ChainTerm("aperture_height"),), "Полная высота капсульного отверстия"),
    )
    return ParametricAssembly(tuple(components), tuple(joints), chains)


__all__.append("build_parametric_assembly")
