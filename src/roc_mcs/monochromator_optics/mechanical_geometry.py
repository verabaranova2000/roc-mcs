from __future__ import annotations

"""Parametric mechanical reconstruction of the ROC-MCS monochromator.

The module contains no VTK/Qt imports.  It turns the drawing-derived datums and
explicitly declared reconstruction assumptions into validated triangle meshes.
All coordinates are millimetres in the optics model's LAB frame:

* +X is the outgoing beam / collimator axis;
* +Y is the transverse crystal-normal direction for the nominal setup;
* +Z is vertical and is the mechanical housing axis.

Only dimensions stated on the supplied assembly sheets are treated as drawing
values.  Unspecified wall thicknesses and holder internals are isolated in
``MechanicalReconstruction`` and documented as visual/parametric assumptions.
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np

_EPS = 1.0e-12


@dataclass(frozen=True)
class MeshPart:
    """A named, validated triangle mesh and its display material."""

    name: str
    vertices: np.ndarray
    triangles: np.ndarray
    color: tuple[float, float, float]
    opacity: float = 1.0
    metallic: bool = False
    source_status: str = "drawing"

    def __post_init__(self) -> None:
        vertices = np.asarray(self.vertices, dtype=float)
        triangles = np.asarray(self.triangles, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 4:
            raise ValueError(f"{self.name}: vertices должны иметь форму (N, 3), N >= 4")
        if triangles.ndim != 2 or triangles.shape[1] != 3 or triangles.shape[0] < 1:
            raise ValueError(f"{self.name}: triangles должны иметь форму (M, 3), M >= 1")
        if not np.isfinite(vertices).all():
            raise ValueError(f"{self.name}: координаты вершин содержат NaN/Inf")
        if triangles.min() < 0 or triangles.max() >= vertices.shape[0]:
            raise ValueError(f"{self.name}: индекс треугольника выходит за массив вершин")
        if len(self.color) != 3 or not all(0.0 <= float(c) <= 1.0 for c in self.color):
            raise ValueError(f"{self.name}: цвет должен содержать RGB в диапазоне [0, 1]")
        if not 0.0 <= float(self.opacity) <= 1.0:
            raise ValueError(f"{self.name}: прозрачность должна быть в диапазоне [0, 1]")
        vertices = np.array(vertices, dtype=float, copy=True)
        triangles = np.array(triangles, dtype=np.int64, copy=True)
        vertices.setflags(write=False)
        triangles.setflags(write=False)
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "triangles", triangles)


@dataclass(frozen=True)
class MechanicalReconstruction:
    """Non-drawing values used to make the assembly visibly complete.

    ``housing_*`` values represent a plausible wall/floor build from the
    photographs; they are not dimensioned in the supplied part drawings.
    The holder frame uses the 62 x 53 mm envelope called out in the assembly
    section, while its aperture and depth remain reconstruction assumptions.
    The screen's 95 mm radial extent and +/-45 degree sector come from starred
    reference dimensions/angles on the plan view; its sheet thickness is an
    assumption. The 27 x 63 mm collimator envelope belongs only to the short
    transition adapter; the long tube is round (Ø24/Ø18).
    """

    housing_wall_thickness_mm: float = 4.5
    housing_floor_thickness_mm: float = 4.0
    screen_outer_radius_mm: float = 95.0
    screen_half_angle_deg: float = 45.0
    screen_height_mm: float = 60.0
    screen_wall_thickness_mm: float = 2.5
    holder_outer_width_mm: float = 62.0
    holder_outer_height_mm: float = 53.0
    support_flange_thickness_mm: float = 11.0
    support_flange_outer_radius_mm: float = 34.0
    support_flange_inner_radius_mm: float = 13.0
    support_spindle_length_mm: float = 89.0
    support_spindle_top_radius_mm: float = 15.0
    support_spindle_bottom_radius_mm: float = 8.0
    # The 27×63 mm envelope belongs only to the short transition adapter;
    # it is not the profile of the long tube. The adapter depth is not called
    # out as a clear dimension and remains an explicit 2 mm reconstruction.
    collimator_outer_width_mm: float = 27.0
    collimator_outer_height_mm: float = 63.0
    partition_thickness_mm: float = 2.0
    partition_aperture_width_mm: float = 10.0
    partition_aperture_height_mm: float = 27.0

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if not np.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} должен быть положительным конечным числом")
        if self.screen_wall_thickness_mm >= self.screen_outer_radius_mm - 51.5:
            raise ValueError("Толщина стенки сегментной камеры превышает её радиальную глубину")
        if self.housing_wall_thickness_mm >= 103.0 / 2.0:
            raise ValueError("Толщина стенки корпуса перекрывает его радиус")
        if not (0 < self.partition_thickness_mm < min(self.collimator_outer_width_mm, self.collimator_outer_height_mm)):
            raise ValueError("Толщина переходного адаптера должна быть меньше его габаритов")
        if not (0 < self.partition_aperture_width_mm <= self.partition_aperture_height_mm and
                self.partition_aperture_height_mm < self.collimator_outer_height_mm and
                self.partition_aperture_width_mm < self.collimator_outer_width_mm):
            raise ValueError("Капсульное окно должно помещаться во внешний контур адаптера и иметь height >= width")


def _unit(vector: Iterable[float], name: str) -> np.ndarray:
    value = np.asarray(tuple(vector), dtype=float)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError(f"{name}: требуется конечный 3D-вектор")
    length = float(np.linalg.norm(value))
    if length <= _EPS:
        raise ValueError(f"{name}: вектор нулевой длины")
    return value / length


def _triangulate_faces(vertices: list[tuple[float, float, float]],
                       faces: Iterable[Iterable[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Fan-triangulate polygon faces and discard zero-area seam triangles.

    Sector-sheet boundaries intentionally share geometric coordinates between
    separately constructed grids.  Keeping the duplicate vertices is useful
    for independent face normals, but a few fan triangles at those joins can
    have exactly zero area.  VTK normal generation is more stable when those
    triangles are removed here, once, at the mesh-construction boundary.
    """
    points = np.asarray(vertices, dtype=float)
    triangles: list[tuple[int, int, int]] = []
    for raw_face in faces:
        face = tuple(int(index) for index in raw_face)
        if len(face) < 3:
            continue
        triangles.extend((face[0], face[index], face[index + 1])
                         for index in range(1, len(face) - 1))
    if not triangles:
        raise ValueError("Геометрическая сетка не содержит граней")
    triangle_array = np.asarray(triangles, dtype=np.int64)
    tri_points = points[triangle_array]
    cross = np.cross(tri_points[:, 1] - tri_points[:, 0],
                     tri_points[:, 2] - tri_points[:, 0])
    twice_areas = np.linalg.norm(cross, axis=1)
    scale = max(float(np.max(np.ptp(points, axis=0))), 1.0)
    area_tolerance = max(scale * scale * 1.0e-14, 1.0e-14)
    triangle_array = triangle_array[twice_areas > area_tolerance]
    if triangle_array.size == 0:
        raise ValueError("Геометрическая сетка не содержит невырожденных треугольников")
    return points, triangle_array


def _mesh_part(name: str, vertices: list[tuple[float, float, float]],
               faces: Iterable[Iterable[int]], color: tuple[float, float, float],
               opacity: float = 1.0, *, metallic: bool = False,
               source_status: str = "drawing") -> MeshPart:
    points, triangles = _triangulate_faces(vertices, faces)
    return MeshPart(name, points, triangles, color, opacity, metallic, source_status)


def _append_mesh(target_vertices: list[tuple[float, float, float]],
                 target_faces: list[tuple[int, ...]], mesh: MeshPart) -> None:
    offset = len(target_vertices)
    target_vertices.extend(tuple(map(float, p)) for p in mesh.vertices)
    target_faces.extend(tuple(int(i + offset) for i in tri) for tri in mesh.triangles)


def box_mesh(name: str, center: Iterable[float], dimensions: Iterable[float],
             axes: tuple[Iterable[float], Iterable[float], Iterable[float]] | None = None,
             *, color=(0.56, 0.59, 0.62), opacity=1.0,
             source_status="reconstruction") -> MeshPart:
    """Create an oriented rectangular prism; dimensions correspond to axes."""
    c = np.asarray(tuple(center), dtype=float)
    d = np.asarray(tuple(dimensions), dtype=float)
    if c.shape != (3,) or d.shape != (3,) or not np.isfinite(c).all() or not np.isfinite(d).all():
        raise ValueError("box_mesh: center и dimensions должны быть конечными 3D-векторами")
    if np.any(d <= 0.0):
        raise ValueError("box_mesh: все размеры должны быть положительными")
    if axes is None:
        basis = np.eye(3)
    else:
        basis = np.column_stack([_unit(axis, f"box_mesh axis {i}") for i, axis in enumerate(axes)])
        if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-8):
            raise ValueError("box_mesh: оси должны быть ортонормальными")
        if np.linalg.det(basis) < 0.0:
            basis[:, 2] *= -1.0
    signs = np.asarray(((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)), dtype=float)
    vertices = [tuple(c + basis @ (sign * d / 2.0)) for sign in signs]
    faces = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))
    return _mesh_part(name, vertices, faces, color, opacity, metallic=False,
                      source_status=source_status)


def cylindrical_cup_mesh(outer_radius: float, inner_radius: float,
                         z_bottom: float, z_top: float, floor_thickness: float,
                         *, segments: int = 160, name="Открытый цилиндрический корпус",
                         color=(0.76, 0.48, 0.15), opacity=0.30,
                         side_port_radius: float | None = None,
                         side_port_angle_deg: float = 0.0,
                         side_port_center_z: float = 0.0,
                         side_opening_half_angle_deg: float | None = None,
                         source_status="drawing + reconstruction") -> MeshPart:
    """Hollow cup with bottom, open top and optional round side port.

    The port is discretised on the cylindrical surfaces in arc-length/height
    coordinates.  Boundary quads connect the inner and outer shell grids, so
    the port is a genuine opening through the wall rather than a dark decal.
    """
    values = (outer_radius, inner_radius, z_bottom, z_top, floor_thickness,
              side_port_angle_deg, side_port_center_z)
    if side_opening_half_angle_deg is not None and not (0.0 < side_opening_half_angle_deg < 89.0):
        raise ValueError("side_opening_half_angle_deg должен быть в диапазоне (0, 89)")
    if not all(np.isfinite(float(v)) for v in values):
        raise ValueError("cylindrical_cup_mesh: все параметры должны быть конечными")
    if not (outer_radius > inner_radius > 0.0 and z_top > z_bottom and
            0.0 < floor_thickness < (z_top - z_bottom)):
        raise ValueError("cylindrical_cup_mesh: нарушены радиусы, высота или толщина днища")
    if int(segments) < 24:
        raise ValueError("cylindrical_cup_mesh: требуется не менее 24 сегментов")
    if side_port_radius is not None and (not np.isfinite(float(side_port_radius)) or side_port_radius <= 0.0):
        raise ValueError("side_port_radius должен быть положительным")

    n_theta = max(int(segments), 360 if (side_port_radius is not None or side_opening_half_angle_deg is not None) else int(segments))
    z_floor = z_bottom + floor_thickness
    n_z = max(48, int(np.ceil((z_top-z_bottom)/1.25)))
    z_values = np.unique(np.concatenate((np.linspace(z_bottom, z_top, n_z+1), (z_floor,))))
    floor_row = int(np.argmin(np.abs(z_values-z_floor)))
    theta = np.linspace(-np.pi, np.pi, n_theta, endpoint=False)
    vertices: list[tuple[float, float, float]] = []
    outer_index = np.empty((len(z_values), n_theta), dtype=int)
    inner_index = np.empty_like(outer_index)
    for iz, z in enumerate(z_values):
        for it, angle in enumerate(theta):
            outer_index[iz, it] = len(vertices)
            vertices.append((outer_radius*np.cos(angle), outer_radius*np.sin(angle), float(z)))
    for iz, z in enumerate(z_values):
        for it, angle in enumerate(theta):
            inner_index[iz, it] = len(vertices)
            vertices.append((inner_radius*np.cos(angle), inner_radius*np.sin(angle), float(z)))

    n_rows = len(z_values)-1
    removed = np.zeros((n_rows, n_theta), dtype=bool)
    if side_port_radius is not None or side_opening_half_angle_deg is not None:
        port_angle = np.deg2rad(float(side_port_angle_deg))
        mean_radius = (outer_radius + inner_radius)/2.0
        for iz in range(n_rows):
            z_mid = (float(z_values[iz]) + float(z_values[iz+1]))/2.0
            for it in range(n_theta):
                angle_mid = theta[it] + np.pi/n_theta
                delta = (angle_mid-port_angle+np.pi) % (2.0*np.pi) - np.pi
                arc = mean_radius*delta
                if side_opening_half_angle_deg is not None:
                    if abs(np.rad2deg(delta)) <= float(side_opening_half_angle_deg):
                        removed[iz, it] = True
                elif arc*arc + (z_mid-float(side_port_center_z))**2 <= float(side_port_radius)**2:
                    removed[iz, it] = True

    faces: list[tuple[int, ...]] = []
    # Outer and inner cylindrical skins, with matched cells removed for a port.
    # The inner wall starts at the *top* of the bottom plate, not at the
    # outside bottom datum; otherwise the mesh would contain an impossible
    # inner-wall extension through the floor thickness.
    for iz in range(n_rows):
        for it in range(n_theta):
            jt = (it+1) % n_theta
            if not removed[iz, it]:
                faces.append((int(outer_index[iz, it]), int(outer_index[iz, jt]),
                              int(outer_index[iz+1, jt]), int(outer_index[iz+1, it])))
                if iz >= floor_row:
                    faces.append((int(inner_index[iz, it]), int(inner_index[iz+1, it]),
                                  int(inner_index[iz+1, jt]), int(inner_index[iz, jt])))

    # Close the circular side port through the wall thickness.  Each boundary
    # edge of the removed patch joins corresponding outer/inner skin vertices.
    if side_port_radius is not None:
        for iz in range(n_rows):
            for it in range(n_theta):
                if not removed[iz, it]:
                    continue
                jt = (it+1) % n_theta
                # Lower/upper edges in z.
                if iz == 0 or not removed[iz-1, it]:
                    faces.append((int(outer_index[iz, it]), int(outer_index[iz, jt]),
                                  int(inner_index[iz, jt]), int(inner_index[iz, it])))
                if iz == n_rows-1 or not removed[iz+1, it]:
                    faces.append((int(outer_index[iz+1, jt]), int(outer_index[iz+1, it]),
                                  int(inner_index[iz+1, it]), int(inner_index[iz+1, jt])))
                # Left/right angular edges.
                prev_it = (it-1) % n_theta
                next_it = (it+1) % n_theta
                if not removed[iz, prev_it]:
                    faces.append((int(outer_index[iz+1, it]), int(outer_index[iz, it]),
                                  int(inner_index[iz, it]), int(inner_index[iz+1, it])))
                if not removed[iz, next_it]:
                    faces.append((int(outer_index[iz, jt]), int(outer_index[iz+1, jt]),
                                  int(inner_index[iz+1, jt]), int(inner_index[iz, jt])))

    # Exposed top annulus; the centre remains open.  Bottom exterior and inner
    # floor are distinct closed disks separated by the actual floor thickness.
    top_row = len(z_values)-1
    for it in range(n_theta):
        jt = (it+1) % n_theta
        faces.append((int(outer_index[top_row, it]), int(outer_index[top_row, jt]),
                      int(inner_index[top_row, jt]), int(inner_index[top_row, it])))
        # The bottom plate closes the shell between the outer datum (z_bottom)
        # and the inner floor datum (z_floor).
        faces.append((int(outer_index[0, it]), int(outer_index[0, jt]),
                      int(inner_index[floor_row, jt]), int(inner_index[floor_row, it])))
    center_floor = len(vertices)
    vertices.append((0.0, 0.0, z_floor))
    center_bottom = len(vertices)
    vertices.append((0.0, 0.0, z_bottom))
    for it in range(n_theta):
        jt = (it+1) % n_theta
        faces.append((center_floor, int(inner_index[floor_row, it]), int(inner_index[floor_row, jt])))
        faces.append((center_bottom, int(outer_index[0, jt]), int(outer_index[0, it])))
    return _mesh_part(name, vertices, faces, color, opacity, metallic=True,
                      source_status=source_status)


def annular_tube_mesh(name: str, origin: Iterable[float], axis: Iterable[float],
                      radial_u: Iterable[float], radial_v: Iterable[float],
                      axial_start: float, axial_end: float,
                      outer_radius: float, inner_radius: float, *,
                      segments: int = 96, color=(0.68, 0.46, 0.20),
                      opacity=0.8, source_status="drawing") -> MeshPart:
    """Hollow cylindrical tube/ring along an arbitrary orthonormal axis."""
    o = np.asarray(tuple(origin), dtype=float)
    a = _unit(axis, f"{name} axis")
    u = _unit(radial_u, f"{name} radial_u")
    v = _unit(radial_v, f"{name} radial_v")
    if o.shape != (3,) or not np.isfinite(o).all():
        raise ValueError(f"{name}: origin должен быть конечным 3D-вектором")
    if abs(float(np.dot(a, u))) > 1e-7 or abs(float(np.dot(a, v))) > 1e-7 or abs(float(np.dot(u, v))) > 1e-7:
        raise ValueError(f"{name}: локальные оси должны быть ортогональны")
    if axial_end <= axial_start or outer_radius <= inner_radius or inner_radius <= 0.0:
        raise ValueError(f"{name}: нарушены осевые пределы или радиусы")
    if int(segments) < 24:
        raise ValueError(f"{name}: требуется не менее 24 сегментов")
    theta = np.linspace(0.0, 2.0 * np.pi, int(segments), endpoint=False)
    vertices: list[tuple[float, float, float]] = []
    ring_specs = ((outer_radius, axial_start), (outer_radius, axial_end),
                  (inner_radius, axial_start), (inner_radius, axial_end))
    for radius, t in ring_specs:
        base = o + a * float(t)
        vertices.extend(tuple(base + radius * (np.cos(q) * u + np.sin(q) * v)) for q in theta)
    faces: list[tuple[int, ...]] = []
    n = int(segments)
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n+j, n+i))
        faces.append((2*n+i, 3*n+i, 3*n+j, 2*n+j))
        faces.append((n+i, n+j, 3*n+j, 3*n+i))
        faces.append((i, 2*n+i, 2*n+j, j))
    return _mesh_part(name, vertices, faces, color, opacity, metallic=True,
                      source_status=source_status)


def solid_tapered_cylinder_mesh(name: str, origin: Iterable[float], axis: Iterable[float],
                                radial_u: Iterable[float], radial_v: Iterable[float],
                                axial_start: float, axial_end: float,
                                radius_start: float, radius_end: float, *,
                                segments: int = 64, color=(0.62, 0.53, 0.37),
                                opacity=0.9, source_status="drawing") -> MeshPart:
    """Closed cylinder/frustum with independent start/end radii."""
    o = np.asarray(tuple(origin), dtype=float)
    a = _unit(axis, f"{name} axis")
    u = _unit(radial_u, f"{name} radial_u")
    v = _unit(radial_v, f"{name} radial_v")
    if axial_end <= axial_start or min(radius_start, radius_end) <= 0.0:
        raise ValueError(f"{name}: длина и радиусы должны быть положительными")
    theta = np.linspace(0.0, 2.0*np.pi, int(segments), endpoint=False)
    vertices: list[tuple[float, float, float]] = []
    for radius, t in ((radius_start, axial_start), (radius_end, axial_end)):
        base = o + a * float(t)
        vertices.extend(tuple(base + radius * (np.cos(q)*u + np.sin(q)*v)) for q in theta)
    faces: list[tuple[int, ...]] = []
    n = int(segments)
    c0 = len(vertices)
    vertices.append(tuple(o + a * float(axial_start)))
    c1 = len(vertices)
    vertices.append(tuple(o + a * float(axial_end)))
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, n+j, n+i))
        faces.append((c0, j, i))
        faces.append((c1, n+i, n+j))
    return _mesh_part(name, vertices, faces, color, opacity, metallic=True,
                      source_status=source_status)


def rectangular_frame_mesh(name: str, center: Iterable[float],
                           axis_u: Iterable[float], axis_v: Iterable[float], axis_n: Iterable[float],
                           outer_width: float, outer_height: float,
                           inner_width: float, inner_height: float, depth: float, *,
                           color=(0.48, 0.53, 0.58), opacity=0.55,
                           source_status="reconstruction") -> MeshPart:
    """Rectangular open frame assembled from four oriented prism members."""
    c = np.asarray(tuple(center), dtype=float)
    u = _unit(axis_u, f"{name} axis_u")
    v = _unit(axis_v, f"{name} axis_v")
    n = _unit(axis_n, f"{name} axis_n")
    if not np.allclose(np.column_stack((u, v, n)).T @ np.column_stack((u, v, n)), np.eye(3), atol=1e-7):
        raise ValueError(f"{name}: оси рамы должны быть ортонормальными")
    if not (outer_width > inner_width > 0.0 and outer_height > inner_height > 0.0 and depth > 0.0):
        raise ValueError(f"{name}: нарушены размеры рамы или окна")
    side_width = (outer_width - inner_width) / 2.0
    side_height = (outer_height - inner_height) / 2.0
    parts = (
        box_mesh(name + " · левая стойка", c - u*(outer_width + inner_width)/4.0,
                 (side_width, outer_height, depth), (u, v, n), color=color,
                 opacity=opacity, source_status=source_status),
        box_mesh(name + " · правая стойка", c + u*(outer_width + inner_width)/4.0,
                 (side_width, outer_height, depth), (u, v, n), color=color,
                 opacity=opacity, source_status=source_status),
        box_mesh(name + " · верхняя перемычка", c + v*(outer_height + inner_height)/4.0,
                 (inner_width, side_height, depth), (u, v, n), color=color,
                 opacity=opacity, source_status=source_status),
        box_mesh(name + " · нижняя перемычка", c - v*(outer_height + inner_height)/4.0,
                 (inner_width, side_height, depth), (u, v, n), color=color,
                 opacity=opacity, source_status=source_status),
    )
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, ...]] = []
    for part in parts:
        _append_mesh(vertices, faces, part)
    return _mesh_part(name, vertices, faces, color, opacity, metallic=False,
                      source_status=source_status)


def capsule_frame_mesh(name: str, center: Iterable[float],
                       axis_u: Iterable[float], axis_v: Iterable[float], axis_n: Iterable[float],
                       outer_width: float, outer_height: float,
                       aperture_width: float, aperture_height: float, depth: float, *,
                       segments: int = 256, color=(0.48, 0.53, 0.58), opacity=0.55,
                       source_status="drawing + reconstruction") -> MeshPart:
    """Extruded rectangular adapter with a true obround (capsule) opening.

    The front/back annular faces are generated by joining radial samples of the
    outer rectangle to the exact capsule boundary. The inner wall therefore has
    semicircular ends; it is not the former rectangular 10×27 cutout.
    """
    c = np.asarray(tuple(center), dtype=float)
    u = _unit(axis_u, f"{name} axis_u")
    v = _unit(axis_v, f"{name} axis_v")
    n = _unit(axis_n, f"{name} axis_n")
    basis = np.column_stack((u, v, n))
    if c.shape != (3,) or not np.isfinite(c).all() or not np.allclose(basis.T @ basis, np.eye(3), atol=1e-7):
        raise ValueError(f"{name}: требуется конечный центр и ортонормированные оси")
    vals = (outer_width, outer_height, aperture_width, aperture_height, depth)
    if not np.isfinite(vals).all() or not (outer_width > aperture_width > 0.0 and
            outer_height > aperture_height >= aperture_width and depth > 0.0):
        raise ValueError(f"{name}: некорректные размеры прямоугольного адаптера или капсульного окна")
    if 2.0 * (aperture_width / 2.0) >= min(outer_width, outer_height):
        raise ValueError(f"{name}: окно не помещается во внешний контур")
    count = max(64, int(segments))
    theta = np.linspace(0.0, 2.0*np.pi, count, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    radius = aperture_width / 2.0
    straight_half = (aperture_height - aperture_width) / 2.0
    abs_c, abs_s = np.abs(ct), np.abs(st)
    # Ray distance to the capsule boundary, split into the straight side and
    # the semicircular cap. The side is hit while |tan(theta)| <= a/r.
    side_hit = radius * abs_s <= straight_half * abs_c + 1.0e-12
    r_side = np.divide(radius, abs_c, out=np.full_like(abs_c, np.inf), where=abs_c > 1e-14)
    disc = np.maximum(radius*radius - straight_half*straight_half*ct*ct, 0.0)
    r_cap = straight_half*abs_s + np.sqrt(disc)
    r_inner = np.where(side_hit, r_side, r_cap)
    half_w, half_h = outer_width/2.0, outer_height/2.0
    r_outer = np.minimum(
        np.divide(half_w, abs_c, out=np.full_like(abs_c, np.inf), where=abs_c > 1e-14),
        np.divide(half_h, abs_s, out=np.full_like(abs_s, np.inf), where=abs_s > 1e-14),
    )
    if np.any(r_inner >= r_outer):
        raise ValueError(f"{name}: капсульное окно пересекает внешний контур")

    vertices: list[tuple[float, float, float]] = []
    # Four closed rings: outer front, inner front, outer back, inner back.
    for r_values, axial in ((r_outer, -depth/2.0), (r_inner, -depth/2.0),
                            (r_outer, depth/2.0), (r_inner, depth/2.0)):
        for r, xdir, zdir in zip(r_values, ct, st):
            point = c + u*(r*xdir) + v*(r*zdir) + n*axial
            vertices.append(tuple(point))
    faces: list[tuple[int, ...]] = []
    for i in range(count):
        j = (i+1) % count
        # Front and back annular surfaces.
        faces.append((i, j, count+j, count+i))
        faces.append((2*count+i, 3*count+i, 3*count+j, 2*count+j))
        # Outer rectangular-envelope wall and inner capsule wall.
        faces.append((i, 2*count+i, 2*count+j, j))
        faces.append((count+i, count+j, 3*count+j, 3*count+i))
    return _mesh_part(name, vertices, faces, color, opacity, metallic=False,
                      source_status=source_status)


def sector_screen_mesh(name: str, inner_radius: float, outer_radius: float,
                        half_angle_deg: float, z_bottom: float, z_top: float,
                        wall_thickness: float, *, angular_segments: int = 96,
                        radial_segments: int = 12, color=(0.77, 0.49, 0.16),
                        opacity=0.38, aperture_width_mm: float = 10.0,
                        aperture_height_mm: float = 27.0,
                        source_status="drawing + reconstruction") -> MeshPart:
    """Open segment chamber with the drawing-shaped capsule port.

    The inner radial edge is intentionally open to the cylindrical chamber.
    The outer curved wall is perforated by a vertical obround window whose
    width is measured along the circumferential arc and whose height is the
    full end-to-end Z dimension.  The wall mesh conforms to the analytic
    capsule boundary; no cell-centre raster mask is used for the cut-out.
    """
    if not (outer_radius > inner_radius > 0 and z_top > z_bottom and
            0 < wall_thickness < outer_radius-inner_radius and
            0 < half_angle_deg < 89 and
            0 < aperture_width_mm <= aperture_height_mm):
        raise ValueError("sector_screen_mesh: геометрические ограничения не выполнены")
    if int(angular_segments) < 24 or int(radial_segments) < 2:
        raise ValueError("sector_screen_mesh: требуется angular_segments >= 24 и radial_segments >= 2")
    if (outer_radius * np.deg2rad(half_angle_deg) <= aperture_width_mm / 2.0 or
            z_bottom - wall_thickness >= -aperture_height_mm / 2.0 or
            z_top <= aperture_height_mm / 2.0):
        raise ValueError("sector_screen_mesh: капсульное окно не помещается в сегментную стенку")
    angles=np.linspace(-np.deg2rad(half_angle_deg),np.deg2rad(half_angle_deg),angular_segments+1)
    radii=np.linspace(inner_radius,outer_radius,radial_segments+1)
    vertices=[]; faces=[]
    # Floor upper/lower surfaces: open at inner radial edge, no inner wall.
    floor_top=np.empty((radial_segments+1,angular_segments+1),int)
    floor_bot=np.empty_like(floor_top)
    for ir,r in enumerate(radii):
        for ia,t in enumerate(angles):
            floor_top[ir,ia]=len(vertices); vertices.append((r*np.cos(t),r*np.sin(t),z_bottom))
    for ir,r in enumerate(radii):
        for ia,t in enumerate(angles):
            floor_bot[ir,ia]=len(vertices); vertices.append((r*np.cos(t),r*np.sin(t),z_bottom-wall_thickness))
    for ir in range(radial_segments):
        for ia in range(angular_segments):
            faces.append((floor_top[ir,ia],floor_top[ir+1,ia],floor_top[ir+1,ia+1],floor_top[ir,ia+1]))
            faces.append((floor_bot[ir,ia],floor_bot[ir,ia+1],floor_bot[ir+1,ia+1],floor_bot[ir+1,ia]))
    # Build the curved wall as a conforming annular mesh around the aperture.
    # The former implementation removed rectangular grid cells according to
    # their midpoints.  That rasterized the capsule boundary and produced
    # visible 1 mm stair steps at the rounded ends.  Here the wall boundary is
    # parameterized by the exact capsule and a rectangular outer contour; the
    # two contours are joined by radial strips on both cylindrical skins.
    z_wall_bottom = float(z_bottom) - float(wall_thickness)
    z_wall_top = float(z_top)
    zvals = np.linspace(
        z_wall_bottom, z_wall_top,
        max(32, int(np.ceil((z_top - z_bottom + wall_thickness) / 1.0)) + 1),
    )
    half_s = outer_radius * np.deg2rad(half_angle_deg)

    # Counter-clockwise outer rectangle in the unwrapped (s, z) plane.
    # Its bottom/top samples use exactly the same angular grid as the floor;
    # its side samples use the same z grid as the radial side returns.
    outer_boundary: list[tuple[float, float]] = [
        (outer_radius * float(angle), z_wall_bottom) for angle in angles
    ]
    outer_boundary.extend((half_s, float(z)) for z in zvals[1:])
    outer_boundary.extend(
        (outer_radius * float(angle), z_wall_top) for angle in angles[-2::-1]
    )
    outer_boundary.extend((-half_s, float(z)) for z in zvals[-2:0:-1])
    outer_param = np.asarray(outer_boundary, dtype=float)
    outer_norm = np.linalg.norm(outer_param, axis=1)
    if np.any(outer_norm <= _EPS):
        raise ValueError("sector_screen_mesh: внешний контур пересекает центр капсульной апертуры")

    # Exact ray/capsule intersection.  The capsule has radius w/2 and the
    # straight portions have half-length (h-w)/2.  For every ray from the
    # aperture centre to the outer rectangle, find the corresponding point on
    # the analytic capsule boundary.  This makes the polygonal mesh conform to
    # the true rounded contour instead of approximating it by grid cells.
    capsule_radius = aperture_width_mm / 2.0
    capsule_straight_half = (aperture_height_mm - aperture_width_mm) / 2.0
    direction = outer_param / outer_norm[:, None]
    ct, st = direction[:, 0], direction[:, 1]
    abs_c, abs_s = np.abs(ct), np.abs(st)
    side_hit = capsule_radius * abs_s <= capsule_straight_half * abs_c + 1.0e-12
    r_side = np.divide(
        capsule_radius, abs_c, out=np.full_like(abs_c, np.inf), where=abs_c > 1.0e-14
    )
    disc = np.maximum(
        capsule_radius * capsule_radius
        - capsule_straight_half * capsule_straight_half * ct * ct,
        0.0,
    )
    r_cap = capsule_straight_half * abs_s + np.sqrt(disc)
    r_inner = np.where(side_hit, r_side, r_cap)
    inner_param = direction * r_inner[:, None]
    if np.any(r_inner >= outer_norm - 1.0e-9):
        raise ValueError("sector_screen_mesh: капсульное окно пересекает внешний контур")

    # Radial interpolation in the unwrapped plane.  Every generated point is
    # projected to the matching outer/inner cylindrical radius at the same
    # circumferential angle, so the aperture stays coaxial through the wall.
    n_boundary = len(outer_param)
    radial_fractions = np.linspace(0.0, 1.0, int(radial_segments) + 1)
    outer_wall = np.empty((len(radial_fractions), n_boundary), dtype=np.int64)
    inner_wall = np.empty_like(outer_wall)
    for ir, fraction in enumerate(radial_fractions):
        param_ring = inner_param + fraction * (outer_param - inner_param)
        theta_ring = param_ring[:, 0] / outer_radius
        z_ring = param_ring[:, 1]
        for ib, (theta, z) in enumerate(zip(theta_ring, z_ring)):
            outer_wall[ir, ib] = len(vertices)
            vertices.append((
                outer_radius * np.cos(theta), outer_radius * np.sin(theta), float(z)
            ))
            inner_wall[ir, ib] = len(vertices)
            vertices.append((
                inner_radius * np.cos(theta), inner_radius * np.sin(theta), float(z)
            ))

    # Outer and inner cylindrical skins, plus the smooth capsule reveal.
    for ir in range(len(radial_fractions) - 1):
        for ib in range(n_boundary):
            jb = (ib + 1) % n_boundary
            faces.append((
                int(outer_wall[ir, ib]), int(outer_wall[ir, jb]),
                int(outer_wall[ir + 1, jb]), int(outer_wall[ir + 1, ib]),
            ))
            faces.append((
                int(inner_wall[ir, ib]), int(inner_wall[ir + 1, ib]),
                int(inner_wall[ir + 1, jb]), int(inner_wall[ir, jb]),
            ))
    for ib in range(n_boundary):
        jb = (ib + 1) % n_boundary
        faces.append((
            int(outer_wall[0, ib]), int(outer_wall[0, jb]),
            int(inner_wall[0, jb]), int(inner_wall[0, ib]),
        ))

    # The bottom boundary is closed by the existing floor-bottom surface.
    # The two radial ends are closed by the established side-return parts below.
    # Close only the upper lip here, using the same angular samples as the wall.
    n_bottom = len(angles)
    right_end = n_bottom + len(zvals) - 2
    top_start = right_end + 1
    n_top_points = n_bottom - 1
    top_pairs = [(right_end, top_start)] + [
        (top_start + j, top_start + j + 1) for j in range(n_top_points - 1)
    ]
    for ia, ib in top_pairs:
        faces.append((
            int(outer_wall[-1, ia]), int(outer_wall[-1, ib]),
            int(inner_wall[-1, ib]), int(inner_wall[-1, ia]),
        ))
    # Наружная дуга соединяется с днищем; верх остаётся открытым.
    for ia in range(angular_segments):
        faces.append((
            floor_top[-1, ia], floor_top[-1, ia + 1],
            outer_wall[-1, ia], outer_wall[-1, ia + 1],
        ))

    # Полноценные радиальные боковые стенки на обоих торцах сектора.
    # У них есть внутренняя/наружная поверхности и замкнутые торцы по толщине.
    angular_thickness = wall_thickness / max(inner_radius, 1.0)
    z0 = z_bottom - wall_thickness
    for boundary_angle in (-np.deg2rad(half_angle_deg), np.deg2rad(half_angle_deg)):
        a0, a1 = boundary_angle-angular_thickness/2.0, boundary_angle+angular_thickness/2.0
        side_points = []
        for angle, radius, z in ((a0,inner_radius,z0),(a0,outer_radius,z0),
                                 (a0,outer_radius,z_top),(a0,inner_radius,z_top),
                                 (a1,inner_radius,z0),(a1,outer_radius,z0),
                                 (a1,outer_radius,z_top),(a1,inner_radius,z_top)):
            side_points.append((radius*np.cos(angle), radius*np.sin(angle), z))
        offset = len(vertices); vertices.extend(side_points)
        faces.extend(((offset,offset+1,offset+2,offset+3),
                      (offset+4,offset+7,offset+6,offset+5),
                      (offset,offset+4,offset+5,offset+1),
                      (offset+3,offset+2,offset+6,offset+7),
                      (offset,offset+3,offset+7,offset+4),
                      (offset+1,offset+5,offset+6,offset+2)))
    return _mesh_part(name,vertices,faces,color,opacity,metallic=True,source_status=source_status)


def rectangular_hollow_tube_mesh(name: str, x0: float, x1: float,
                                 width_y: float, height_z: float,
                                 wall: float, *, color=(0.72, 0.75, 0.78),
                                 opacity=0.28, source_status="drawing + reconstruction") -> MeshPart:
    """Generic hollow rectangular duct along +X (not used by the collimator assembly)."""
    vals = (x0, x1, width_y, height_z, wall)
    if not all(np.isfinite(float(v)) for v in vals) or x1 <= x0 or wall <= 0 or 2*wall >= min(width_y, height_z):
        raise ValueError("Некорректные размеры прямоугольного полого канала")
    def ring(x, wy, hz):
        return [(x,-wy/2,-hz/2),(x,wy/2,-hz/2),(x,wy/2,hz/2),(x,-wy/2,hz/2)]
    vertices=[]
    for x in (x0,x1): vertices.extend(ring(x,width_y,height_z))
    for x in (x0,x1): vertices.extend(ring(x,width_y-2*wall,height_z-2*wall))
    faces=[]
    # Outer four walls and inner four walls (opposite winding).
    for i in range(4):
        j=(i+1)%4
        faces.append((i,j,4+j,4+i))
        faces.append((8+i,12+i,12+j,8+j))
    # End annular rectangles, leaving both ends genuinely open.
    for base in (0,4):
        inner=base+8
        for i in range(4):
            j=(i+1)%4
            faces.append((base+i,base+j,inner+j,inner+i))
    return _mesh_part(name, vertices, faces, color, opacity, metallic=False, source_status=source_status)


def _crystal_frame_axes(crystal_vertices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    vertices = np.asarray(crystal_vertices, dtype=float)
    if vertices.shape != (8, 3) or not np.isfinite(vertices).all():
        raise ValueError("Кристалл должен быть задан восемью конечными 3D-вершинами")
    center = vertices.mean(axis=0)
    u = _unit(vertices[1] - vertices[0], "ось длины кристалла")
    v_raw = vertices[3] - vertices[0]
    v_raw = v_raw - u * float(np.dot(v_raw, u))
    v = _unit(v_raw, "ось ширины кристалла")
    n = _unit(np.cross(u, v), "нормаль к плоскости кристалла")
    # Use +Y as the nominal front side for a predictable camera-facing bezel.
    if n[1] < 0.0:
        n = -n
        v = -v
    return center, u, v, n


def build_mechanical_assembly(config, crystal_vertices: np.ndarray,
                              reconstruction: MechanicalReconstruction | None = None) -> tuple[MeshPart, ...]:
    """Build the photo-led open monochromator assembly.

    The cylindrical chamber and radial sector chamber share an open interface:
    a 45-degree half-sector of the cylindrical wall is removed and the sector
    tray has no inner closing wall. A short rectangular transition adapter
    mates to the sector's curved wall; the long collimator is a separate round
    annular tube. No decorative top rings or crystal bezel cage are generated.
    """
    spec = reconstruction or MechanicalReconstruction()
    outer_r = float(config.housing_outer_diameter_mm) / 2.0
    height = float(config.housing_height_mm)
    z_bottom, z_top = -height/2.0, height/2.0
    inner_r = outer_r - spec.housing_wall_thickness_mm
    if inner_r <= 0.0 or spec.housing_floor_thickness_mm >= height:
        raise ValueError("Некорректные габариты полого корпуса")

    parts: list[MeshPart] = []
    gold=(0.76,0.48,0.16)
    # Cylindrical shell with a broad open sector at the chamber junction.
    parts.append(cylindrical_cup_mesh(
        outer_r, inner_r, z_bottom, z_top, spec.housing_floor_thickness_mm,
        name="Корпус · открытая цилиндрическая камера", color=gold, opacity=0.30,
        side_opening_half_angle_deg=spec.screen_half_angle_deg,
        side_port_angle_deg=0.0,
        source_status="Ø103 и высота 71,5 — основной сборочный чертёж; толщины стенки/днища — оценочные"))

    # Segment chamber is a continuation of the cylinder.  Its inner arc is
    # deliberately open; the shared sector is not closed by an internal wall.
    parts.append(sector_screen_mesh(
        "Сегментная камера · продолжение корпуса", outer_r-0.8,
        spec.screen_outer_radius_mm, spec.screen_half_angle_deg,
        z_bottom+spec.housing_floor_thickness_mm, z_top, spec.screen_wall_thickness_mm,
        angular_segments=540,
        aperture_width_mm=spec.partition_aperture_width_mm,
        aperture_height_mm=spec.partition_aperture_height_mm,
        color=gold, opacity=0.34,
        source_status="R95* и ±45° — чертёж; интерфейс открыт; сквозной порт выполнен как капсула 10×27; толщина стенки оценочная"))

    # Short transition adapter at the R=95 port. Its face envelope 27×63 and
    # obround 10×27 opening follow the finish drawing. The 2 mm depth is an
    # explicit reconstruction assumption; the long pipe is a separate part.
    port_x = float(spec.screen_outer_radius_mm)
    parts.append(capsule_frame_mesh(
        "Переходный адаптер · габарит 27×63 / капсульное окно 10×27",
        (port_x, 0.0, 0.0),
        (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0),
        outer_width=spec.collimator_outer_width_mm,
        outer_height=spec.collimator_outer_height_mm,
        aperture_width=spec.partition_aperture_width_mm,
        aperture_height=spec.partition_aperture_height_mm,
        depth=spec.partition_thickness_mm,
        color=(0.48, 0.51, 0.54), opacity=0.52,
        source_status="Габарит 27×63 и сквозное капсульное окно 10×27 — финишный сборочный чертёж; глубина адаптера 2 мм — реконструкционное допущение"))

    # The actual long collimator is a circular annular tube, Ø24 outside / Ø18
    # clear bore. The approximately 255 mm length is reconstructed from the
    # drawing scale; 146 and 180 mm labels are separate reference dimensions
    # and are not added or misread as the pipe's total length.
    tube_start = float(config.collimator_start_x_mm)
    tube_end = tube_start + float(config.collimator_length_mm)
    parts.append(annular_tube_mesh(
        "Коллиматор · круглая труба Ø24 / проход Ø18",
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        tube_start, tube_end,
        outer_radius=float(config.collimator_outer_diameter_mm)/2.0,
        inner_radius=float(config.collimator_bore_diameter_mm)/2.0,
        segments=128,
        color=(0.30,0.33,0.36), opacity=0.34,
        source_status="Ø24/Ø18 — финишный чертёж; L≈255 мм — масштабная реконструкция (ориентировочно ±3 мм)"))

    # Crystal is mounted to one side face of a simple carrier plate.  There is
    # no aperture frame, no surrounding cage, and no invented bezel stack.
    crystal_center,u,v,n=_crystal_frame_axes(crystal_vertices)
    plate_center=crystal_center-n*2.0
    parts.append(box_mesh(
        "Кристаллодержатель · боковая несущая плита", plate_center,
        (spec.holder_outer_width_mm, spec.holder_outer_height_mm, 4.0),
        axes=(u,v,n), color=(0.59,0.62,0.65), opacity=0.42,
        source_status="габарит 62×53 по сборочному виду; толщина и точная база крепления требуют деталировки"))

    # Existing base datum is retained, but no decorative fasteners are invented.
    spindle_top=z_bottom-spec.support_flange_thickness_mm
    parts.append(annular_tube_mesh(
        "Основание · фланец Ø68*", (0,0,0), (0,0,1), (1,0,0), (0,1,0),
        spindle_top,z_bottom-0.8,spec.support_flange_outer_radius_mm,
        spec.support_flange_inner_radius_mm,color=(0.62,0.57,0.48),opacity=0.82,
        source_status="Ø68*, 11* — основной чертёж; внутреннее сопряжение не детализировано"))
    parts.append(solid_tapered_cylinder_mesh(
        "Основание · установочный хвостовик",(0,0,spindle_top),(0,0,-1),(1,0,0),(0,-1,0),
        0.0,spec.support_spindle_length_mm,spec.support_spindle_top_radius_mm,
        spec.support_spindle_bottom_radius_mm,color=(0.60,0.58,0.52),opacity=0.88,
        source_status="89* — сборочный габарит; профиль требует деталировки"))
    return tuple(parts)


__all__ = [
    "MeshPart",
    "MechanicalReconstruction",
    "annular_tube_mesh",
    "box_mesh",
    "capsule_frame_mesh",
    "build_mechanical_assembly",
    "cylindrical_cup_mesh",
    "rectangular_frame_mesh",
    "rectangular_hollow_tube_mesh",
    "sector_screen_mesh",
    "solid_tapered_cylinder_mesh",
]
