"""VTK result loading and coordinate-safe derived mechanical fields.

SfePy's ``ev_cauchy_strain`` storage is [11, 22, 33, 12, 13, 23] with
engineering shear components (2*epsilon_ij). Stress shear components are
physical sigma_ij. All derived quantities below are computed from the actual
symmetric tensors, not by treating the six-vector as a generic tensor.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True, slots=True)
class ResultField:
    name: str
    label: str
    unit: str
    association: str  # "point" or "cell"
    signed: bool = False
    description: str = ""


def _vtk_imports():
    try:
        from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        from vtkmodules.vtkIOLegacy import vtkDataSetReader
        from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
    except ImportError as exc:  # pragma: no cover - depends on local VTK install
        raise RuntimeError("Для чтения FEM VTK требуется пакет VTK в текущем Python.") from exc
    return numpy_to_vtk, vtk_to_numpy, vtkDataSetReader, vtkXMLUnstructuredGridReader


def read_vtk_dataset(path: str | Path):
    """Read a legacy .vtk or XML .vtu unstructured grid and detach its output."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    numpy_to_vtk, _, vtkDataSetReader, vtkXMLUnstructuredGridReader = _vtk_imports()
    suffix = source.suffix.lower()
    if suffix == ".vtk":
        reader = vtkDataSetReader()
        reader.SetFileName(str(source))
        reader.ReadAllScalarsOn()
        reader.ReadAllVectorsOn()
        reader.ReadAllTensorsOn()
        reader.ReadAllFieldsOn()
    elif suffix == ".vtu":
        reader = vtkXMLUnstructuredGridReader()
        reader.SetFileName(str(source))
    else:
        raise ValueError(f"Неподдерживаемый формат {suffix!r}; ожидается .vtk или .vtu.")
    reader.Update()
    output = reader.GetOutput()
    if output is None or output.GetNumberOfPoints() == 0:
        raise ValueError(f"Файл {source.name} не содержит точек/сетки VTK.")
    dataset = output.NewInstance()
    dataset.DeepCopy(output)
    add_mechanical_derived_fields(dataset)
    return dataset


def _array(attributes, names: Iterable[str]):
    for name in names:
        item = attributes.GetArray(name)
        if item is not None:
            return item, name
    return None, None


def _as_six(array, name: str) -> np.ndarray:
    from vtkmodules.util.numpy_support import vtk_to_numpy
    values = np.asarray(vtk_to_numpy(array), dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 6:
        if values.size % 6:
            raise ValueError(f"Массив {name!r} не содержит шесть компонент на точку/ячейку.")
        values = values.reshape(-1, 6)
    if values.ndim != 2 or values.shape[1] != 6 or not np.isfinite(values).all():
        raise ValueError(f"Массив {name!r}: ожидается конечный массив N×6, получено {values.shape}.")
    return values


def _add_scalar(attributes, name: str, values: np.ndarray) -> None:
    from vtkmodules.util.numpy_support import numpy_to_vtk
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(values).all():
        raise ValueError(f"В производном поле {name!r} появились NaN/Inf.")
    old = attributes.GetArray(name)
    if old is not None:
        attributes.RemoveArray(name)
    vtk_array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    vtk_array.SetName(name)
    attributes.AddArray(vtk_array)


def _symmetric_tensor_from_sfepy(values: np.ndarray, *, strain: bool) -> np.ndarray:
    """Map SfePy [xx, yy, zz, xy, xz, yz] to (...,3,3) physical tensors."""
    factor = 0.5 if strain else 1.0
    tensor = np.zeros((values.shape[0], 3, 3), dtype=np.float64)
    tensor[:, 0, 0] = values[:, 0]
    tensor[:, 1, 1] = values[:, 1]
    tensor[:, 2, 2] = values[:, 2]
    tensor[:, 0, 1] = tensor[:, 1, 0] = factor * values[:, 3]
    tensor[:, 0, 2] = tensor[:, 2, 0] = factor * values[:, 4]
    tensor[:, 1, 2] = tensor[:, 2, 1] = factor * values[:, 5]
    return tensor


def add_mechanical_derived_fields(dataset) -> tuple[ResultField, ...]:
    """Add physically defined scalar views to a VTK dataset in-place.

    Original SfePy arrays are retained. The function is idempotent and can be
    called repeatedly after loading or changing a result dataset.
    """
    from vtkmodules.util.numpy_support import vtk_to_numpy

    fields: list[ResultField] = []
    point_data = dataset.GetPointData()
    cell_data = dataset.GetCellData()

    strain_array, strain_name = _array(cell_data, ("cauchy_strain", "strain"))
    stress_array, stress_name = _array(cell_data, ("cauchy_stress", "stress"))

    if strain_array is not None:
        strain_v = _as_six(strain_array, strain_name)
        if len(strain_v) != dataset.GetNumberOfCells():
            raise ValueError("Число значений cauchy_strain не совпадает с числом ячеек VTK.")
        eps = _symmetric_tensor_from_sfepy(strain_v, strain=True)
        principal = np.linalg.eigvalsh(eps)  # ascending: min, middle, max
        trace = np.trace(eps, axis1=1, axis2=2)
        dev = eps - trace[:, None, None] * np.eye(3)[None, :, :] / 3.0
        dev_norm_sq = np.einsum("nij,nij->n", dev, dev)
        component_values = {
            "epsilon_xx": strain_v[:, 0], "epsilon_yy": strain_v[:, 1],
            "epsilon_zz": strain_v[:, 2], "gamma_xy": strain_v[:, 3],
            "gamma_xz": strain_v[:, 4], "gamma_yz": strain_v[:, 5],
            "principal_strain_min": principal[:, 0],
            "principal_strain_mid": principal[:, 1],
            "principal_strain_max": principal[:, 2],
            "volumetric_strain": trace,
            "equivalent_deviatoric_strain": np.sqrt(np.maximum(0.0, (2.0 / 3.0) * dev_norm_sq)),
            "maximum_engineering_shear_strain": principal[:, 2] - principal[:, 0],
        }
        labels = {
            "epsilon_xx": ("εxx", "1"), "epsilon_yy": ("εyy", "1"),
            "epsilon_zz": ("εzz", "1"), "gamma_xy": ("γxy", "1"),
            "gamma_xz": ("γxz", "1"), "gamma_yz": ("γyz", "1"),
            "principal_strain_min": ("Главная деформация ε₃", "1"),
            "principal_strain_mid": ("Главная деформация ε₂", "1"),
            "principal_strain_max": ("Главная деформация ε₁", "1"),
            "volumetric_strain": ("Объёмная деформация tr(ε)", "1"),
            "equivalent_deviatoric_strain": ("Эквивалентная девиаторная деформация", "1"),
            "maximum_engineering_shear_strain": ("Максимальная инженерная сдвиговая деформация", "1"),
        }
        for name, values in component_values.items():
            _add_scalar(cell_data, name, values)
            label, unit = labels[name]
            fields.append(ResultField(name, label, unit, "cell", signed=name not in {
                "equivalent_deviatoric_strain", "maximum_engineering_shear_strain",
            }))

    if stress_array is not None:
        stress_v = _as_six(stress_array, stress_name)
        if len(stress_v) != dataset.GetNumberOfCells():
            raise ValueError("Число значений cauchy_stress не совпадает с числом ячеек VTK.")
        sigma = _symmetric_tensor_from_sfepy(stress_v, strain=False)
        principal = np.linalg.eigvalsh(sigma)
        mean = np.trace(sigma, axis1=1, axis2=2) / 3.0
        mises = np.sqrt(np.maximum(0.0, 0.5 * (
            (stress_v[:, 0] - stress_v[:, 1]) ** 2
            + (stress_v[:, 1] - stress_v[:, 2]) ** 2
            + (stress_v[:, 2] - stress_v[:, 0]) ** 2
        ) + 3.0 * (stress_v[:, 3] ** 2 + stress_v[:, 4] ** 2 + stress_v[:, 5] ** 2)))
        component_values = {
            "sigma_xx": stress_v[:, 0], "sigma_yy": stress_v[:, 1],
            "sigma_zz": stress_v[:, 2], "tau_xy": stress_v[:, 3],
            "tau_xz": stress_v[:, 4], "tau_yz": stress_v[:, 5],
            "principal_stress_min": principal[:, 0],
            "principal_stress_mid": principal[:, 1],
            "principal_stress_max": principal[:, 2],
            "mean_normal_stress": mean,
            "hydrostatic_pressure": -mean,
            "von_mises_equivalent_stress": mises,
            "maximum_shear_stress": 0.5 * (principal[:, 2] - principal[:, 0]),
        }
        labels = {
            "sigma_xx": ("σxx", "MPa"), "sigma_yy": ("σyy", "MPa"),
            "sigma_zz": ("σzz", "MPa"), "tau_xy": ("τxy", "MPa"),
            "tau_xz": ("τxz", "MPa"), "tau_yz": ("τyz", "MPa"),
            "principal_stress_min": ("Главное напряжение σ₃", "MPa"),
            "principal_stress_mid": ("Главное напряжение σ₂", "MPa"),
            "principal_stress_max": ("Главное напряжение σ₁", "MPa"),
            "mean_normal_stress": ("Среднее нормальное напряжение", "MPa"),
            "hydrostatic_pressure": ("Гидростатическое давление −tr(σ)/3", "MPa"),
            "von_mises_equivalent_stress": ("Эквивалентное напряжение von Mises · справочно", "MPa"),
            "maximum_shear_stress": ("Максимальное касательное напряжение", "MPa"),
        }
        for name, values in component_values.items():
            _add_scalar(cell_data, name, values)
            label, unit = labels[name]
            fields.append(ResultField(name, label, unit, "cell", signed=name not in {
                "von_mises_equivalent_stress", "maximum_shear_stress",
            }, description=("Справочная скалярная мера; не критерий разрушения α-кварца." if name == "von_mises_equivalent_stress" else "")))

    if strain_array is not None and stress_array is not None:
        # Prefer the quadrature-integrated per-element energy density written
        # by our SfePy backend. For third-party VTKs containing only el_avg
        # stress/strain, retain a clearly qualified reconstruction estimate.
        energy_array = cell_data.GetArray("strain_energy_density")
        if energy_array is not None:
            energy_values = np.asarray(vtk_to_numpy(energy_array), dtype=np.float64).reshape(-1)
            if energy_values.size != dataset.GetNumberOfCells() or not np.isfinite(energy_values).all():
                raise ValueError("strain_energy_density must contain one finite value per cell")
            energy_description = (
                "Объёмное среднее по квадратурным точкам элемента, рассчитанное SfePy. "
                "W = 1/2 sigma:epsilon."
            )
        else:
            # This is exact only where stress/strain are constant per cell;
            # for non-constant fields it is an estimate based on cell averages.
            energy_values = 0.5 * np.sum(stress_v * strain_v, axis=1)
            _add_scalar(cell_data, "strain_energy_density", energy_values)
            energy_description = (
                "Оценка по средним по ячейке напряжению и деформации: "
                "W_est = 1/2 <sigma>:<epsilon>. Для непостоянных полей не равна "
                "точному среднему <1/2 sigma:epsilon>."
            )
        fields.append(ResultField(
            "strain_energy_density", "Плотность упругой энергии", "MPa (= MJ/m³)",
            "cell", False, energy_description,
        ))

    displacement, displacement_name = _array(point_data, ("u", "displacement"))
    if displacement is not None:
        u = np.asarray(vtk_to_numpy(displacement), dtype=np.float64)
        if u.ndim == 2 and u.shape[1] == 3 and u.shape[0] == dataset.GetNumberOfPoints() and np.isfinite(u).all():
            for i, suffix in enumerate(("x", "y", "z")):
                _add_scalar(point_data, f"displacement_{suffix}", u[:, i])
                fields.append(ResultField(f"displacement_{suffix}", f"Перемещение u{suffix.upper()}", "mm", "point", True))
            _add_scalar(point_data, "displacement_magnitude", np.linalg.norm(u, axis=1))
            fields.append(ResultField("displacement_magnitude", "Модуль перемещения |u|", "mm", "point", False))

    # Retain useful scalar arrays emitted by other solvers, without duplicating
    # the arrays derived above.
    known = {item.name for item in fields}
    for attributes, association in ((cell_data, "cell"), (point_data, "point")):
        for i in range(attributes.GetNumberOfArrays()):
            array = attributes.GetArray(i)
            if array is None or array.GetNumberOfComponents() != 1:
                continue
            name = array.GetName() or f"scalar_{i}"
            if name in known:
                continue
            fields.append(ResultField(name, name.replace("_", " "), "", association, False))
            known.add(name)

    if not fields:
        raise ValueError(
            "В VTK не найдены пригодные скалярные поля, cauchy_stress/cauchy_strain или displacement."
        )
    dataset.Modified()
    return tuple(fields)


def summarize_result_field(dataset, field_name: str) -> dict:
    """Return range and mean/std for one scalar field.

    Cell-associated means and standard deviations are volume-weighted using
    VTK cell volumes. Point-associated statistics are nodal arithmetic
    statistics and are explicitly marked as such.
    """
    from vtkmodules.util.numpy_support import vtk_to_numpy

    field = None
    for association, attributes in (("cell", dataset.GetCellData()), ("point", dataset.GetPointData())):
        candidate = attributes.GetArray(str(field_name))
        if candidate is not None:
            if candidate.GetNumberOfComponents() != 1:
                raise ValueError(f"Поле {field_name!r} не является скалярным.")
            field = (association, attributes, candidate)
            break
    if field is None:
        raise KeyError(f"В VTK нет скалярного поля {field_name!r}.")

    association, _, array = field
    values = np.asarray(vtk_to_numpy(array), dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError(f"Поле {field_name!r} пустое или содержит NaN/Inf.")
    result = {
        "association": association,
        "count": int(values.size),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }
    if association == "cell":
        from vtkmodules.vtkFiltersVerdict import vtkCellSizeFilter

        sizes = vtkCellSizeFilter()
        sizes.SetInputData(dataset)
        sizes.ComputeVertexCountOff()
        sizes.ComputeLengthOff()
        sizes.ComputeAreaOff()
        sizes.ComputeVolumeOn()
        sizes.Update()
        volume_array = sizes.GetOutput().GetCellData().GetArray(sizes.GetVolumeArrayName())
        volumes = np.asarray(vtk_to_numpy(volume_array), dtype=np.float64).reshape(-1)
        if volumes.size != values.size or not np.isfinite(volumes).all() or np.any(volumes <= 0.0):
            raise ValueError("Не удалось получить положительные объёмы всех FEM-ячеек.")
        weights = volumes / np.sum(volumes)
        method = "volume-weighted cell statistics"
    else:
        weights = np.full(values.size, 1.0 / values.size, dtype=np.float64)
        method = "nodal arithmetic statistics"

    mean = float(np.sum(weights * values))
    variance = float(np.sum(weights * (values - mean) ** 2))
    result.update({
        "mean": mean,
        "standard_deviation": float(np.sqrt(max(0.0, variance))),
        "statistics_method": method,
    })
    return result


__all__ = ["ResultField", "add_mechanical_derived_fields", "read_vtk_dataset", "summarize_result_field"]
