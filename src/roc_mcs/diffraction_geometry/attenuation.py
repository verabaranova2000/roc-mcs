"""Оценка ослабления рентгеновского пучка в однородном монокристалле."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

import numpy as np

_AVOGADRO = 6.02214076e23
_ANGSTROM3_TO_CM3 = 1.0e-24
_KEV_ANGSTROM = 12.398419843320026


@dataclass(frozen=True, slots=True)
class AttenuationResult:
    """Линейный коэффициент ослабления в мм⁻¹ и его исходные величины."""

    available: bool
    energy_keV: float | None = None
    mass_attenuation_cm2_g: float | None = None
    density_g_cm3: float | None = None
    linear_attenuation_mm_inv: float | None = None
    formula_cell: str | None = None
    source: str | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _composition_from_model(model: Any) -> tuple[dict[int, float], str, str] | None:
    """Вернуть число атомов каждого элемента в ячейке с учётом occupancy."""
    model_id = str(getattr(model, "model_id", ""))
    if model_id == "caf2_fluorite":
        return {20: 4.0, 9: 8.0}, "Ca4F8", "флюоритовая ячейка: 4 Ca + 8 F"

    data = getattr(model, "crystal_data", None)
    if not isinstance(data, Mapping):
        return None
    atoms = data.get("atom")
    if atoms is None:
        return None
    try:
        count = int(data.get("n_atom", len(atoms)))
        records = [atoms[index] for index in range(count)]
    except (TypeError, KeyError, IndexError):
        return None

    counts: dict[int, float] = {}
    for atom in records:
        try:
            z = int(atom["Zatom"])
            occupancy = float(atom.get("fraction", 1.0))
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        if z < 1 or not math.isfinite(occupancy) or occupancy <= 0.0:
            return None
        counts[z] = counts.get(z, 0.0) + occupancy
    if not counts:
        return None
    return counts, "", "атомные позиции записи XrayLib с учётом occupancy"


def calculate_material_attenuation(model: Any, cell_volume_A3: float, wavelength_A: float) -> AttenuationResult:
    """Рассчитать μ по смеси атомов и кристаллографической плотности.

    XrayLib CS_Total(Z, E) возвращает массовое сечение в см²/г. Для плотности
    используется масса содержимого полной ячейки из атомных позиций и объём
    переданной ячейки. Это однородная узкопучковая оценка, а не модель
    динамической дифракции или экстинкции.
    """
    try:
        volume = float(cell_volume_A3)
        wavelength = float(wavelength_A)
        if not math.isfinite(volume) or volume <= 0.0:
            raise ValueError("Объём ячейки должен быть положительным и конечным")
        if not math.isfinite(wavelength) or wavelength <= 0.0:
            raise ValueError("Длина волны должна быть положительной и конечной")
    except (TypeError, ValueError) as exc:
        return AttenuationResult(False, reason=str(exc))

    composition = _composition_from_model(model)
    if composition is None:
        return AttenuationResult(False, reason="Для модели отсутствует проверяемый атомный состав ячейки")

    try:
        import xraylib
    except ImportError:
        return AttenuationResult(False, reason="Для физического градиента требуется установленный XrayLib")

    counts, formula, source = composition
    energy_keV = _KEV_ANGSTROM / wavelength
    try:
        atomic_masses = {z: float(xraylib.AtomicWeight(z)) for z in counts}
        cell_molar_mass = sum(count * atomic_masses[z] for z, count in counts.items())
        if not math.isfinite(cell_molar_mass) or cell_molar_mass <= 0.0:
            raise ValueError("Не удалось определить массу содержимого ячейки")
        density = cell_molar_mass / (_AVOGADRO * volume * _ANGSTROM3_TO_CM3)
        mass_attenuation = sum(
            (counts[z] * atomic_masses[z] / cell_molar_mass) * float(xraylib.CS_Total(z, energy_keV))
            for z in counts
        )
        mu_mm_inv = mass_attenuation * density / 10.0
        if not all(math.isfinite(value) and value > 0.0 for value in (energy_keV, density, mass_attenuation, mu_mm_inv)):
            raise ValueError("XrayLib вернул некорректный коэффициент ослабления")
        if not formula:
            symbol_counts = []
            for z in sorted(counts):
                symbol = str(xraylib.AtomicNumberToSymbol(z))
                number = counts[z]
                number_text = f"{number:g}"
                symbol_counts.append(f"{symbol}{number_text if not math.isclose(number, 1.0) else ''}")
            formula = "".join(symbol_counts)
        return AttenuationResult(
            True, energy_keV, mass_attenuation, density, mu_mm_inv,
            formula, f"XrayLib CS_Total + кристаллографическая плотность; {source}", None,
        )
    except Exception as exc:
        return AttenuationResult(False, energy_keV=energy_keV, reason=f"Не удалось рассчитать μ по данным XrayLib: {exc}")


def centered_box_half_chord_mm(direction_lab, basis_lab, dimensions_mm) -> float:
    """Расстояние от центра параллелепипеда до грани вдоль заданного луча."""
    direction = np.asarray(direction_lab, dtype=np.float64)
    basis = np.asarray(basis_lab, dtype=np.float64)
    dimensions = np.asarray(dimensions_mm, dtype=np.float64)
    if direction.shape != (3,) or not np.isfinite(direction).all():
        raise ValueError("Направление луча должно быть конечным 3-вектором")
    if basis.shape != (3, 3) or not np.isfinite(basis).all() or abs(float(np.linalg.det(basis))) <= 1e-12:
        raise ValueError("Базис образца должен быть невырожденной матрицей 3×3")
    if dimensions.shape != (3,) or not np.isfinite(dimensions).all() or np.any(dimensions <= 0.0):
        raise ValueError("Размеры образца должны быть тремя положительными величинами")
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-14:
        raise ValueError("Направление луча не может быть нулевым")
    direction /= norm
    local_rate = np.linalg.solve(basis, direction)
    active = np.abs(local_rate) > 1e-14
    if not np.any(active):
        raise ValueError("Луч не пересекает границы образца")
    distances = 0.5 * dimensions[active] / np.abs(local_rate[active])
    result = float(np.min(distances))
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError("Не удалось определить длину пути в образце")
    return result


def beam_attenuation_factors(mu_mm_inv: float, incident_lab, exit_lab, basis_lab, dimensions_mm) -> dict[str, float]:
    """Передача для центральной точки рассеяния по входящему/выходящему пути."""
    mu = float(mu_mm_inv)
    if not math.isfinite(mu) or mu < 0.0:
        raise ValueError("μ должен быть конечным неотрицательным числом")
    incident_length = centered_box_half_chord_mm(incident_lab, basis_lab, dimensions_mm)
    exit_length = centered_box_half_chord_mm(exit_lab, basis_lab, dimensions_mm)
    incident_transmission = math.exp(-min(mu * incident_length, 745.0))
    exit_transmission = math.exp(-min(mu * exit_length, 745.0))
    combined = math.exp(-min(mu * (incident_length + exit_length), 745.0))
    return {
        "incident_path_mm": incident_length,
        "exit_path_mm": exit_length,
        "incident_transmission": incident_transmission,
        "exit_transmission": exit_transmission,
        "combined_absorption_factor": combined,
    }
