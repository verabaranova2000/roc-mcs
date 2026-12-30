from __future__ import annotations

"""Finite-source, finite-crystal and ideal dynamical-Darwin ray bundle.

This module deliberately keeps the phase-space model separate from the
central-ray geometry. It samples source position and local angular radiance
with independently scrambled Sobol sequences, intersects rays with the finite
crystal surface, applies a lossless thick-perfect-crystal two-beam Darwin
reflectivity approximation, then propagates reflected rays through the
configured slit and cylindrical exit bore.

It is not a Takagi-Taupin wave-field solver and does not predict absolute tube
photon flux.  The returned throughputs are conditional fractions within the
explicit local angular integration window.
"""

from dataclasses import dataclass
import math

import numpy as np

from roc_mcs.diffraction_geometry.beam_profiles import profile_quantile
from roc_mcs.diffraction_geometry.source_model import (
    SourceConfig, SourceFrame, angular_weight, projected_spot, sample_source_points,
)
from roc_mcs.theory.crystals import get_crystal_model
from .apertures import capsule_mask

_EPS = 1.0e-12
_CLASSICAL_ELECTRON_RADIUS_ANGSTROM = 2.8179403262e-5
_RAD_TO_ARCSEC = 180.0 / math.pi * 3600.0


def _unit(vector: np.ndarray, *, name: str) -> np.ndarray:
    value = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(value))
    if value.shape != (3,) or not math.isfinite(norm) or norm <= _EPS:
        raise ValueError(f"Не удалось построить единичный вектор {name}")
    return value / norm


def asymmetric_bragg_exit_directions(
    incident_directions: np.ndarray,
    central_incident_direction: np.ndarray,
    central_exit_direction: np.ndarray,
    surface_normal: np.ndarray,
    wavelength_angstrom: float,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Map incident directions to the outgoing external Bragg hemisphere.

    This is the kinematic angular mapping at a cut crystal surface.  The bulk
    reciprocal-lattice vector is fixed by the exact central Bragg pair,

    .. math:: \mathbf H = k(\hat{\mathbf k}_{f0}-\hat{\mathbf k}_{i0}),

    while the component parallel to the crystal surface obeys tangential
    phase matching,

    .. math:: \mathbf k_{f,\parallel}
              = [k\hat{\mathbf k}_i+\mathbf H]_{\parallel}.

    The normal component is then selected on the outgoing hemisphere and from
    the elastic dispersion sphere |k_f|=k.  Unlike reflecting every ray about
    the lattice-plane normal, this preserves surface-parallel momentum and
    gives the correct first-order asymmetric angular magnification
    d(delta_out)/d(delta_in) = -b, where
    b = sin(theta_B-alpha)/sin(theta_B+alpha) for the angle convention used
    by ``silicon_monochromator``.  The finite-crystal Darwin reflectivity is
    still an ideal lossless thick-crystal approximation; this mapping does
    not replace a full Takagi--Taupin wavefield solution or include refraction
    from the real part of the crystal susceptibility.

    Returns ``(directions, propagating_mask)``. Non-propagating samples are
    assigned the central exit direction as a finite placeholder and must be
    given zero reflectivity by the caller.
    """
    directions = np.asarray(incident_directions, dtype=float)
    if directions.ndim < 2 or directions.shape[-1] != 3:
        raise ValueError("incident_directions должен иметь форму (..., 3)")
    if not np.isfinite(directions).all():
        raise ValueError("incident_directions должны быть конечными")
    incident0 = _unit(central_incident_direction, name="центрального падающего вектора")
    exit0 = _unit(central_exit_direction, name="центрального дифрагированного вектора")
    normal = _unit(surface_normal, name="нормали поверхности кристалла")
    wavelength = float(wavelength_angstrom)
    if not math.isfinite(wavelength) or wavelength <= 0.0:
        raise ValueError("wavelength_angstrom должен быть положительным и конечным")

    norms = np.linalg.norm(directions, axis=-1, keepdims=True)
    if np.any(norms <= _EPS):
        raise ValueError("В массиве падающих направлений присутствует нулевой вектор")
    directions = directions / norms

    outgoing_side = float(np.dot(exit0, normal))
    if abs(outgoing_side) <= _EPS:
        raise ValueError("Центральный выходящий луч почти параллелен поверхности кристалла")
    wave_number = 2.0 * math.pi / wavelength
    reciprocal_vector = wave_number * (exit0 - incident0)
    projector = np.eye(3) - np.outer(normal, normal)
    parallel = np.einsum(
        "ij,...j->...i", projector,
        wave_number * directions + reciprocal_vector,
    )
    normal_squared = wave_number * wave_number - np.sum(parallel * parallel, axis=-1)
    tolerance = 2.0e-12 * wave_number * wave_number
    propagating = normal_squared >= -tolerance
    normal_component = math.copysign(1.0, outgoing_side) * np.sqrt(
        np.maximum(normal_squared, 0.0)
    )
    mapped = (parallel + normal_component[..., None] * normal) / wave_number
    mapped_norm = np.linalg.norm(mapped, axis=-1, keepdims=True)
    mapped = np.divide(
        mapped, mapped_norm,
        out=np.broadcast_to(exit0, mapped.shape).copy(),
        where=mapped_norm > _EPS,
    )
    mapped = np.where(propagating[..., None], mapped, exit0)
    return mapped, propagating


def darwin_halfwidth_rad(
    wavelength_angstrom: float,
    theta_bragg_rad: float,
    asymmetry_factor_magnitude: float,
    structure_factor_h: complex,
    structure_factor_minus_h: complex,
    *,
    polarization: str = "sigma",
    unit_cell_volume_angstrom3: float,
) -> float:
    r"""Ideal thick-crystal Darwin half-width from two-beam dynamical theory.

    .. math::
       \delta_{o,s} = \frac{|P| r_e \lambda^2}{\pi V_c
       \sqrt{|b|}\,|\sin 2\theta_B|}
       \sqrt{|F_H F_{-H}|}.

    ``F_H`` are XrayLib structure factors in electron units.  ``b`` is the
    magnitude of the asymmetric Bragg geometry factor.  The result is a
    *half-width* in radians (the full width is twice this value).
    """
    wavelength = float(wavelength_angstrom)
    theta = float(theta_bragg_rad)
    b = float(asymmetry_factor_magnitude)
    volume = float(unit_cell_volume_angstrom3)
    if not all(math.isfinite(v) for v in (wavelength, theta, b, volume)):
        raise ValueError("Параметры Darwin half-width должны быть конечными")
    if wavelength <= 0.0 or not 0.0 < theta < math.pi / 2.0 or b <= 0.0 or volume <= 0.0:
        raise ValueError("Недопустимые параметры Darwin half-width")
    key = str(polarization).strip().lower()
    if key == "sigma":
        factor = 1.0
    elif key == "pi":
        factor = abs(math.cos(2.0 * theta))
    else:
        raise ValueError("polarization должен быть 'sigma' или 'pi'")
    if factor <= 1.0e-14:
        return 0.0
    product = abs(complex(structure_factor_h) * complex(structure_factor_minus_h))
    if not math.isfinite(product) or product <= 0.0:
        raise ValueError("Структурные факторы выбранного рефлекса должны быть ненулевыми")
    gamma = (
        _CLASSICAL_ELECTRON_RADIUS_ANGSTROM * wavelength * wavelength
        / (math.pi * volume)
    )
    width = (
        factor * gamma * math.sqrt(product)
        / (math.sqrt(b) * abs(math.sin(2.0 * theta)))
    )
    if not math.isfinite(width) or width <= 0.0:
        raise ValueError("Расчётная Darwin half-width не является положительной конечной величиной")
    return float(width)


def darwin_reflectivity(deviation_over_halfwidth: np.ndarray | float) -> np.ndarray:
    r"""Lossless thick-crystal Darwin reflectivity for the Bragg case.

    .. math:: R(\eta)=1, |\eta|\leq1;\quad
       R(\eta)=(|\eta|+\sqrt{\eta^2-1})^{-2}, |\eta|>1.

    The reciprocal form is algebraically identical to
    ``(|eta|-sqrt(eta**2-1))**2`` and avoids catastrophic cancellation.
    """
    eta = np.asarray(deviation_over_halfwidth, dtype=float)
    if not np.isfinite(eta).all():
        raise ValueError("Нормированное отклонение от Брэгга должно быть конечным")
    magnitude = np.abs(eta)
    result = np.ones_like(magnitude)
    outside = magnitude > 1.0
    root = np.sqrt(np.maximum(magnitude[outside] ** 2 - 1.0, 0.0))
    result[outside] = 1.0 / np.square(magnitude[outside] + root)
    return result


def _structure_factor_pair(hkl: tuple[int, int, int], energy_kev: float,
                           lattice_parameter_angstrom: float) -> tuple[complex, complex, float]:
    """Use the project's XrayLib crystal adapter with the selected Si metric."""
    model = get_crystal_model("xraylib:Si")
    a = float(lattice_parameter_angstrom)
    model = model.with_unit_cell(
        {"a": a, "b": a, "c": a},
        {"alpha": 90.0, "beta": 90.0, "gamma": 90.0},
    )
    h, k, l = hkl
    fh = model.structure_factor((h, k, l), float(energy_kev))
    fminus = model.structure_factor((-h, -k, -l), float(energy_kev))
    volume = float(model.crystal_data["volume"])
    return complex(fh), complex(fminus), volume


def _sobol_points(power: int, replicates: int, seed: int) -> tuple[np.ndarray, ...]:
    """Independent, reproducible scrambled Sobol points in four dimensions.

    Coordinates map to source-short, source-long, meridional angle and
    sagittal angle. Each scramble is an independent randomized-QMC replicate;
    their spread provides an empirical integration-error estimate.
    """
    try:
        from scipy.stats import qmc
    except ImportError as exc:  # pragma: no cover - SciPy is a project dependency
        raise RuntimeError("Для фазово-пространственной интеграции необходим scipy.stats.qmc") from exc
    if isinstance(power, bool) or int(power) != power or not 8 <= int(power) <= 15:
        raise ValueError("phase_space_power должен быть целым числом 8…15")
    if isinstance(replicates, bool) or int(replicates) != replicates or not 2 <= int(replicates) <= 16:
        raise ValueError("phase_space_replicates должен быть целым числом 2…16")
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= int(seed) <= 2**31 - 1:
        raise ValueError("phase_space_seed должен быть целым числом 0…2³¹−1")
    return tuple(
        qmc.Sobol(d=4, scramble=True, seed=(int(seed) + replicate) % 2**32).random_base2(int(power))
        for replicate in range(int(replicates))
    )


def _solid_angle_jacobian(tan_meridional: np.ndarray, tan_sagittal: np.ndarray) -> np.ndarray:
    """dΩ/d(tan_m d tan_s) for the normalized tangent-plane chart.

    Directions are parameterized by k = (k0 + u*e_m + v*e_s)/sqrt(1+u²+v²),
    with k0, e_m and e_s orthonormal. The exact spherical area element is
    (1+u²+v²)^(-3/2) du dv.
    """
    u = np.asarray(tan_meridional, dtype=float)
    v = np.asarray(tan_sagittal, dtype=float)
    if u.shape != v.shape or not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError("Тангенциальные угловые координаты должны быть конечными массивами одинаковой формы")
    return np.power(1.0 + u * u + v * v, -1.5)


def _sample_angular_directions(
    probabilities: np.ndarray,
    central: np.ndarray,
    meridional: np.ndarray,
    sagittal: np.ndarray,
    meridional_halfwidth_rad: float,
    sagittal_halfwidth_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map unit-square Sobol points to a rectangular tangent-slope window.

    The Sobol coordinates are uniform in ``u=tan(delta_m)`` and
    ``v=tan(delta_s)``, not in the angles themselves. Therefore the exact
    solid-angle Jacobian returned here is precisely
    ``dΩ/(du dv)=(1+u²+v²)^(-3/2)`` with no missing secant factors.
    """
    q = np.asarray(probabilities, dtype=float)
    if q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all():
        raise ValueError("Угловые вероятности должны иметь конечную форму N×2")
    if np.any((q < 0.0) | (q > 1.0)):
        raise ValueError("Угловые вероятности должны лежать в [0, 1]")
    half_m = float(meridional_halfwidth_rad)
    half_s = float(sagittal_halfwidth_rad)
    if (not math.isfinite(half_m) or not math.isfinite(half_s)
            or half_m < 0.0 or half_s < 0.0
            or half_m >= 0.5 * math.pi or half_s >= 0.5 * math.pi):
        raise ValueError("Полуширины углового окна должны лежать в [0, π/2)")
    k = _unit(np.asarray(central, dtype=float), name="центрального луча")
    m = _unit(np.asarray(meridional, dtype=float), name="меридиональной оси")
    s = _unit(np.asarray(sagittal, dtype=float), name="сагиттальной оси")
    if max(abs(float(np.dot(k, m))), abs(float(np.dot(k, s))),
           abs(float(np.dot(m, s)))) > 2.0e-8:
        raise ValueError("Центральный луч и поперечные оси должны быть ортонормированы")
    u = (2.0 * q[:, 0] - 1.0) * math.tan(half_m)
    v = (2.0 * q[:, 1] - 1.0) * math.tan(half_s)
    raw = k[None, :] + u[:, None] * m[None, :] + v[:, None] * s[None, :]
    directions = raw / np.linalg.norm(raw, axis=1, keepdims=True)
    jacobian = _solid_angle_jacobian(u, v)
    return directions, jacobian, u, v


def _replicate_standard_error(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return 0.0
    return float(np.std(values, ddof=1) / math.sqrt(values.size))


@dataclass(frozen=True)
class FiniteBeamRayChunk:
    """One bounded, fully traced phase-space block for streaming consumers.

    ``importance_weights`` are deliberately *not* normalized. The exact
    per-replicate normalization constant is only known after the complete
    scrambled Sobol replicate has been consumed; consumers accumulate raw
    weighted observables and divide once in ``replicate_complete_callback``.
    Arrays are valid only for the duration of the callback and should not be
    retained by streaming consumers.
    """

    branch_index: int
    branch_name: str
    replicate_index: int
    sample_offset: int
    source_points: np.ndarray
    incident_directions: np.ndarray
    importance_weights: np.ndarray
    ray_trace: object


def _sobol_chunk_iterator(power: int, seed: int, replicate: int, chunk_size: int):
    """Yield the exact sequential Sobol stream in power-of-two chunks.

    Calling ``random(chunk_size)`` repeatedly is sequence-equivalent to one
    ``random_base2(power)`` call when each block is a power of two and the total
    count is exactly 2**power. This keeps the same digital-net points and
    scrambling while bounding peak phase-space memory.
    """
    try:
        from scipy.stats import qmc
    except ImportError as exc:  # pragma: no cover - SciPy is a project dependency
        raise RuntimeError("Для фазово-пространственной интеграции необходим scipy.stats.qmc") from exc
    if isinstance(power, bool) or int(power) != power or not 8 <= int(power) <= 15:
        raise ValueError("phase_space_power должен быть целым числом 8…15")
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= int(seed) <= 2**31 - 1:
        raise ValueError("phase_space_seed должен быть целым числом 0…2³¹−1")
    if isinstance(replicate, bool) or int(replicate) != replicate or int(replicate) < 0:
        raise ValueError("replicate must be a non-negative integer")
    if (isinstance(chunk_size, bool) or int(chunk_size) != chunk_size
            or int(chunk_size) < 256 or int(chunk_size) & (int(chunk_size) - 1)):
        raise ValueError("finite_beam_chunk_size должен быть степенью двойки не меньше 256")
    sample_count = 1 << int(power)
    size = int(chunk_size)
    if size > sample_count:
        raise ValueError("finite_beam_chunk_size не может превышать число лучей в Sobol-реплике")
    engine = qmc.Sobol(
        d=4, scramble=True,
        seed=(int(seed) + int(replicate)) % 2**32,
    )
    for offset in range(0, sample_count, size):
        yield offset, engine.random(size)


def _intersect_finite_crystal(
    source_points: np.ndarray,
    directions: np.ndarray,
    surface_center: np.ndarray,
    surface_normal: np.ndarray,
    surface_tangent: np.ndarray,
    width_axis: np.ndarray,
    crystal_length_mm: float,
    crystal_width_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    numerator = float(np.dot(surface_center, surface_normal)) - source_points @ surface_normal
    denominator = directions @ surface_normal
    valid = np.abs(denominator) > _EPS
    distance = np.full(len(directions), np.nan, dtype=float)
    distance[valid] = numerator[valid] / denominator[valid]
    valid &= np.isfinite(distance) & (distance > _EPS)
    points = np.full_like(directions, np.nan, dtype=float)
    points[valid] = source_points[valid] + distance[valid, None] * directions[valid]
    local = points - surface_center[None, :]
    along_length = local @ surface_tangent
    along_width = local @ width_axis
    valid &= (
        (np.abs(along_length) <= 0.5 * float(crystal_length_mm) + 1.0e-9)
        & (np.abs(along_width) <= 0.5 * float(crystal_width_mm) + 1.0e-9)
    )
    return points, valid


def _slit_and_bore(
    crystal_points: np.ndarray,
    exit_directions: np.ndarray,
    valid_crystal: np.ndarray,
    config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dx = exit_directions[:, 0]
    forward = valid_crystal & (dx > _EPS) & (config.slit_position_x_mm >= crystal_points[:, 0] - _EPS)
    slit_points = np.full_like(crystal_points, np.nan, dtype=float)
    scale = np.full(len(dx), np.nan, dtype=float)
    scale[forward] = (config.slit_position_x_mm - crystal_points[forward, 0]) / dx[forward]
    slit_points[forward] = crystal_points[forward] + scale[forward, None] * exit_directions[forward]
    yoff = slit_points[:, 1] - config.slit_center_y_mm
    zoff = slit_points[:, 2] - config.slit_center_z_mm
    passes_slit = forward & capsule_mask(
        yoff, zoff,
        config.slit_opening_y_mm, config.slit_opening_z_mm,
        tolerance_mm=_EPS,
    )

    tube_start = float(config.collimator_start_x_mm)
    tube_end = tube_start + float(config.collimator_length_mm)
    valid_bore = valid_crystal & (dx > _EPS) & (crystal_points[:, 0] < tube_end - _EPS)
    x0 = np.maximum(tube_start, crystal_points[:, 0])
    x1 = np.full(len(dx), tube_end, dtype=float)
    y0 = np.full(len(dx), np.nan, dtype=float)
    z0 = np.full(len(dx), np.nan, dtype=float)
    y1 = np.full(len(dx), np.nan, dtype=float)
    z1 = np.full(len(dx), np.nan, dtype=float)
    t0 = np.zeros(len(dx), dtype=float)
    t1 = np.zeros(len(dx), dtype=float)
    t0[valid_bore] = (x0[valid_bore] - crystal_points[valid_bore, 0]) / dx[valid_bore]
    t1[valid_bore] = (x1[valid_bore] - crystal_points[valid_bore, 0]) / dx[valid_bore]
    y0[valid_bore] = crystal_points[valid_bore, 1] + t0[valid_bore] * exit_directions[valid_bore, 1]
    z0[valid_bore] = crystal_points[valid_bore, 2] + t0[valid_bore] * exit_directions[valid_bore, 2]
    y1[valid_bore] = crystal_points[valid_bore, 1] + t1[valid_bore] * exit_directions[valid_bore, 1]
    z1[valid_bore] = crystal_points[valid_bore, 2] + t1[valid_bore] * exit_directions[valid_bore, 2]
    r0 = np.hypot(y0, z0)
    r1 = np.hypot(y1, z1)
    clearance = float(config.collimator_bore_diameter_mm) / 2.0 - np.maximum(r0, r1)
    passes_bore = valid_bore & (clearance >= -_EPS)
    return slit_points, passes_slit, passes_bore, clearance


@dataclass(frozen=True)
class WavelengthRayBundle:
    name: str
    wavelength_angstrom: float
    energy_kev: float
    darwin_sigma_halfwidth_arcsec: float
    darwin_pi_halfwidth_arcsec: float
    structure_factor_h: complex
    structure_factor_minus_h: complex
    source_points: np.ndarray
    incident_directions: np.ndarray
    crystal_points: np.ndarray
    exit_directions: np.ndarray
    slit_points: np.ndarray
    weights: np.ndarray
    replicate_ids: np.ndarray
    replicate_count: int
    bragg_deviation_arcsec: np.ndarray
    reflectivity_sigma: np.ndarray
    reflectivity_pi: np.ndarray
    reflectivity: np.ndarray
    hit_crystal: np.ndarray
    passes_slit: np.ndarray
    passes_collimator: np.ndarray
    passes_system: np.ndarray
    tube_clearance_mm: np.ndarray

    @property
    def ray_count(self) -> int:
        return int(self.weights.size)

    def _replicate_means(self, values: np.ndarray) -> np.ndarray:
        result = np.zeros(self.replicate_count, dtype=float)
        for index in range(self.replicate_count):
            mask = self.replicate_ids == index
            local_weights = self.weights[mask]
            total = float(np.sum(local_weights))
            if total > 0.0:
                result[index] = float(np.sum(local_weights * np.asarray(values, dtype=float)[mask]) / total)
        return result

    def _weighted_mean(self, values: np.ndarray) -> float:
        return float(np.sum(self.weights * np.asarray(values, dtype=float)))

    @property
    def crystal_interception_fraction(self) -> float:
        return self._weighted_mean(self.hit_crystal.astype(float))

    @property
    def reflected_fraction_of_local_window(self) -> float:
        return self._weighted_mean(self.reflectivity * self.hit_crystal)

    @property
    def reflected_fraction_standard_error(self) -> float:
        values = self._replicate_means(self.reflectivity * self.hit_crystal)
        return _replicate_standard_error(values)

    @property
    def mean_reflectivity_on_finite_crystal(self) -> float:
        denominator = self.crystal_interception_fraction
        return self.reflected_fraction_of_local_window / denominator if denominator > 0 else 0.0

    def _conditional_fraction(self, mask: np.ndarray) -> float:
        reflected = self.weights * self.reflectivity * self.hit_crystal
        denominator = float(np.sum(reflected))
        numerator = float(np.sum(reflected * np.asarray(mask, dtype=float)))
        return numerator / denominator if denominator > 0.0 else 0.0

    def _replicate_conditional_fractions(self, mask: np.ndarray) -> np.ndarray:
        values = np.zeros(self.replicate_count, dtype=float)
        for index in range(self.replicate_count):
            selected = self.replicate_ids == index
            reflected = self.weights[selected] * self.reflectivity[selected] * self.hit_crystal[selected]
            denominator = float(np.sum(reflected))
            if denominator > 0.0:
                values[index] = float(np.sum(reflected * np.asarray(mask, dtype=float)[selected]) / denominator)
        return values

    @property
    def fraction_of_reflected_after_slit(self) -> float:
        return self._conditional_fraction(self.passes_slit)

    @property
    def fraction_of_reflected_after_slit_standard_error(self) -> float:
        return _replicate_standard_error(self._replicate_conditional_fractions(self.passes_slit))

    @property
    def fraction_of_reflected_after_collimator(self) -> float:
        return self._conditional_fraction(self.passes_collimator)

    @property
    def fraction_of_reflected_after_system(self) -> float:
        return self._conditional_fraction(self.passes_system)

    @property
    def fraction_of_reflected_after_system_standard_error(self) -> float:
        return _replicate_standard_error(self._replicate_conditional_fractions(self.passes_system))

    @property
    def output_fraction_of_local_window(self) -> float:
        return self._weighted_mean(self.reflectivity * self.hit_crystal * self.passes_system)

    @property
    def output_fraction_standard_error(self) -> float:
        values = self._replicate_means(self.reflectivity * self.hit_crystal * self.passes_system)
        return _replicate_standard_error(values)


@dataclass(frozen=True)
class FiniteBeamResult:
    # The axes and coordinates below refer to the real rectangular anode patch,
    # except for the explicitly tagged legacy-Gaussian migration path.
    source_short_axis: np.ndarray
    source_long_axis: np.ndarray
    source_short_samples_mm: np.ndarray
    source_long_samples_mm: np.ndarray
    source_profile: str
    source_focus_azimuth_deg: float
    source_coordinates_are_anode_physical: bool
    source_screen_samples_mm: np.ndarray
    source_patch_corners_world_mm: np.ndarray
    source_projected_corners_uv_mm: np.ndarray
    source_center_mm: np.ndarray
    source_target_normal: np.ndarray
    source_angular_law: str
    source_angular_power: float
    source_self_absorption_tau: float
    source_focus_view: str
    phase_space_power: int
    phase_space_replicates: int
    phase_space_seed: int
    phase_space_sample_count_per_replicate: int
    darwin_span: float
    meridional_window_halfwidth_arcsec: float
    sagittal_window_halfwidth_arcsec: float
    polarization: str
    bundles: tuple[WavelengthRayBundle, ...]
    compute_backend: str = "numpy"


def calculate_finite_beam(
    *,
    trace,
    config,
    focal_spot_short_mm: float,
    focal_spot_long_mm: float,
    source_frame: SourceFrame | None = None,
    compute_backend: str = "auto",
    cancel_event=None,
    ray_chunk_callback=None,
    replicate_complete_callback=None,
    finite_beam_chunk_size: int = 4096,
    progress_callback=None,
) -> FiniteBeamResult | None:
    """Integrate finite focal spot, finite crystal and Darwin acceptance.

    A four-dimensional randomized Sobol sequence samples two source coordinates
    from the selected normalized intensity profile and two angular coordinates
    from a finite local angular-radiance window. The angular density is uniform
    in the tangent-slope coordinates; its exact solid-angle Jacobian is used as
    an importance weight. Independent scrambles estimate numerical uncertainty.

    The angular interval is deliberately local (``darwin_span`` times the
    computed Darwin half-width), not the full tube emission solid angle. All
    throughput values are conditional on this stated angular window.
    """
    if not config.finite_beam_enabled:
        return None

    source_config: SourceConfig = config.source_model_config()
    legacy_gaussian = (
        str(config.source_spot_profile).lower() == "gaussian"
        and float(config.source_long_profile_fwhm_mm) == 0.0
        and float(config.source_short_profile_fwhm_mm) == 0.0
    )
    profile = (
        "gaussian" if legacy_gaussian else
        f"long={source_config.long_profile.kind}, short={source_config.short_profile.kind}"
    )
    power = int(config.phase_space_power)
    replicates = int(config.phase_space_replicates)
    seed = int(config.phase_space_seed)
    span = float(config.darwin_span)
    polarization = str(config.polarization).lower()
    streaming = ray_chunk_callback is not None
    if streaming != (replicate_complete_callback is not None):
        raise ValueError("ray_chunk_callback и replicate_complete_callback должны задаваться вместе")
    if streaming:
        # Validate all Sobol/chunk arguments before entering either wavelength.
        if isinstance(replicates, bool) or int(replicates) != replicates or not 2 <= int(replicates) <= 16:
            raise ValueError("phase_space_replicates должен быть целым числом 2…16")
        if (isinstance(finite_beam_chunk_size, bool)
                or int(finite_beam_chunk_size) < 256
                or int(finite_beam_chunk_size) & (int(finite_beam_chunk_size)-1)):
            raise ValueError("finite_beam_chunk_size должен быть степенью двойки не меньше 256")
        samples_by_replicate = None
    else:
        samples_by_replicate = _sobol_points(power, replicates, seed)
    samples_per_replicate = 2 ** power
    chunk_size = min(int(finite_beam_chunk_size), samples_per_replicate) if streaming else 0

    hkl = tuple(int(v) for v in trace.hkl)
    branch_data = (
        ("Kα₁", trace.wavelength_kalpha1_angstrom, trace.energy_kalpha1_kev,
         math.radians(trace.theta_kalpha1_deg), trace.asymmetry_factor_magnitude,
         trace.incident_direction_kalpha1, trace.reflection_point_kalpha1),
        ("Kα₂", trace.wavelength_kalpha2_angstrom, trace.energy_kalpha2_kev,
         math.radians(trace.theta_kalpha2_deg), trace.asymmetry_factor_kalpha2_magnitude,
         trace.incident_direction_kalpha2, trace.reflection_point_kalpha2),
    )
    factors = [
        _structure_factor_pair(hkl, energy, trace.lattice_parameter_angstrom)
        for _, _, energy, _, _, _, _ in branch_data
    ]
    widths: list[tuple[float, float]] = []
    for (_, wavelength, _energy, theta, b, _incident, _reflection), (fh, fminus, volume) in zip(branch_data, factors):
        sigma = darwin_halfwidth_rad(
            wavelength, theta, b, fh, fminus,
            polarization="sigma", unit_cell_volume_angstrom3=volume,
        )
        pi = darwin_halfwidth_rad(
            wavelength, theta, b, fh, fminus,
            polarization="pi", unit_cell_volume_angstrom3=volume,
        )
        widths.append((sigma, pi))
    reference_width = max(max(pair) for pair in widths)
    if not math.isfinite(reference_width) or reference_width <= 0.0:
        raise RuntimeError("Невозможно построить угловую область по Darwin width")

    incident_k1 = _unit(np.asarray(trace.incident_direction_kalpha1), name="Kα₁")
    lattice_normal = _unit(
        np.asarray(trace.incident_direction_kalpha1) - np.asarray(trace.exit_direction_kalpha1),
        name="нормали дифрагирующих кристаллографических плоскостей",
    )
    meridional_source = _unit(
        lattice_normal - float(np.dot(lattice_normal, incident_k1)) * incident_k1,
        name="меридиональной оси источника",
    )
    sagittal_source = _unit(np.cross(incident_k1, meridional_source), name="сагиттальной оси источника")
    source_center = np.asarray(trace.source_point, dtype=float) + np.array((
        config.crystal_offset_x_mm, config.crystal_offset_y_mm, config.crystal_offset_z_mm,
    ), dtype=float)
    if source_frame is None:
        source_frame = source_config.build_frame_aligned(
            incident_k1, meridional_source, sagittal_source,
            center_world_mm=source_center,
            focus_azimuth_deg=float(config.source_focus_azimuth_deg),
        )
    source_projection = projected_spot(source_config, source_frame)
    if legacy_gaussian:
        # Migration-only compatibility: old JSON files sampled an unbounded
        # Gaussian in the already projected plane. New calculations must use
        # finite anode coordinates and independent, finite-support profiles.
        azimuth = math.radians(float(config.source_focus_azimuth_deg))
        short_axis = math.cos(azimuth) * meridional_source + math.sin(azimuth) * sagittal_source
        long_axis = -math.sin(azimuth) * meridional_source + math.cos(azimuth) * sagittal_source
        short_axis = _unit(short_axis, name="короткой оси legacy-профиля")
        long_axis = _unit(long_axis, name="длинной оси legacy-профиля")
    else:
        short_axis = source_frame.e_short
        long_axis = source_frame.e_long
    surface_center = np.asarray(trace.surface_center, dtype=float) + np.array((
        config.crystal_offset_x_mm, config.crystal_offset_y_mm, config.crystal_offset_z_mm,
    ), dtype=float)
    surface_normal = _unit(np.asarray(trace.surface_normal), name="нормали поверхности кристалла")
    surface_tangent = _unit(np.asarray(trace.surface_tangent), name="касательной поверхности кристалла")
    width_axis = _unit(np.cross(surface_normal, surface_tangent), name="оси ширины кристалла")
    lattice_normal = _unit(lattice_normal, name="нормали дифрагирующей плоскости")

    minimum_bragg_angle = min(item[3] for item in branch_data)
    sagittal_half = math.sqrt(
        2.0 * span * reference_width / max(math.tan(minimum_bragg_angle), 1.0e-10)
    )
    meridional_half = 2.0 * span * reference_width
    sagittal_half_arcsec = sagittal_half * _RAD_TO_ARCSEC

    source_short_by_rep: list[np.ndarray] = []
    source_long_by_rep: list[np.ndarray] = []
    source_points_by_rep: list[np.ndarray] = []
    source_screen_by_rep: list[np.ndarray] = []
    if not streaming:
        for points in samples_by_replicate:
            if legacy_gaussian:
                short_coordinates = profile_quantile(
                    points[:, 0], float(focal_spot_short_mm), "gaussian",
                )
                long_coordinates = profile_quantile(
                    points[:, 1], float(focal_spot_long_mm), "gaussian",
                )
                source_points = (
                    source_center[None, :]
                    + short_coordinates[:, None] * short_axis[None, :]
                    + long_coordinates[:, None] * long_axis[None, :]
                )
            else:
                source_points, long_coordinates, short_coordinates = sample_source_points(
                    source_config, source_frame, points[:, 1], points[:, 0],
                )
            delta = source_points - source_center[None, :]
            screen_samples = np.column_stack((
                delta @ source_frame.screen_u,
                delta @ source_frame.screen_v,
            ))
            source_short_by_rep.append(np.asarray(short_coordinates, dtype=float))
            source_long_by_rep.append(np.asarray(long_coordinates, dtype=float))
            source_points_by_rep.append(np.asarray(source_points, dtype=float))
            source_screen_by_rep.append(np.asarray(screen_samples, dtype=float))
    else:
        # Preserve a deterministic small source-preview sample without retaining
        # a full replicate; detector mode does not need ray-level diagnostics.
        preview_points = next(iter(_sobol_chunk_iterator(power, seed, 0, chunk_size)))[1]
        if legacy_gaussian:
            preview_short = profile_quantile(preview_points[:, 0], float(focal_spot_short_mm), "gaussian")
            preview_long = profile_quantile(preview_points[:, 1], float(focal_spot_long_mm), "gaussian")
            preview_source = (source_center[None, :] + preview_short[:, None] * short_axis[None, :]
                              + preview_long[:, None] * long_axis[None, :])
        else:
            preview_source, preview_long, preview_short = sample_source_points(
                source_config, source_frame, preview_points[:, 1], preview_points[:, 0],
            )
        preview_delta = preview_source - source_center[None, :]
        preview_screen = np.column_stack((
            preview_delta @ source_frame.screen_u, preview_delta @ source_frame.screen_v,
        ))
        source_short_by_rep = [np.asarray(preview_short, dtype=float)]
        source_long_by_rep = [np.asarray(preview_long, dtype=float)]
        source_screen_by_rep = [np.asarray(preview_screen, dtype=float)]
    slit_x = float(config.slit_position_x_mm)
    output: list[WavelengthRayBundle] = []
    used_backends: list[str] = []

    for index, (branch, factor, (sigma_width, pi_width)) in enumerate(zip(branch_data, factors, widths)):
        name, wavelength, energy, theta, _b, incident0, _reflection = branch
        central_incident = _unit(np.asarray(incident0), name=f"падающего луча {name}")
        meridional = _unit(
            lattice_normal - float(np.dot(lattice_normal, central_incident)) * central_incident,
            name=f"меридиональной оси для {name}",
        )
        sagittal = _unit(np.cross(central_incident, meridional), name=f"сагиттальной оси для {name}")
        if streaming:
            from .finite_beam_engine import trace_finite_beam_rays
            central_exit = _unit(
                np.asarray(trace.exit_direction_kalpha1 if index == 0 else trace.exit_direction_kalpha2),
                name=f"центрального выходящего луча {name}",
            )
            total_chunks = replicates * (samples_per_replicate // chunk_size)
            for replicate in range(replicates):
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Расчёт конечного пучка отменён: поступил более новый запрос")
                replicate_weight_sum = 0.0
                chunk_index = 0
                for sample_offset, samples in _sobol_chunk_iterator(
                    power, seed, replicate, chunk_size,
                ):
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Расчёт конечного пучка отменён: поступил более новый запрос")
                    if legacy_gaussian:
                        short_coordinates = profile_quantile(
                            samples[:, 0], float(focal_spot_short_mm), "gaussian",
                        )
                        long_coordinates = profile_quantile(
                            samples[:, 1], float(focal_spot_long_mm), "gaussian",
                        )
                        sources = (
                            source_center[None, :]
                            + short_coordinates[:, None] * short_axis[None, :]
                            + long_coordinates[:, None] * long_axis[None, :]
                        )
                    else:
                        sources, _long_coordinates, _short_coordinates = sample_source_points(
                            source_config, source_frame, samples[:, 1], samples[:, 0],
                        )
                    angular_dirs, jacobian, tan_m, tan_s = _sample_angular_directions(
                        samples[:, 2:4], central_incident, meridional, sagittal,
                        meridional_half, sagittal_half,
                    )
                    if legacy_gaussian:
                        source_radiance = np.ones_like(jacobian)
                    else:
                        source_radiance = angular_weight(source_config, source_frame, angular_dirs)
                    unnormalized_weights = jacobian * source_radiance
                    if not np.isfinite(unnormalized_weights).all() or np.any(unnormalized_weights < 0.0):
                        raise FloatingPointError("Некорректные фазово-пространственные веса в Sobol-блоке")
                    replicate_weight_sum += float(np.sum(unnormalized_weights, dtype=np.float64))
                    ray_trace = trace_finite_beam_rays(
                        sources=sources, directions=angular_dirs, base_weights=unnormalized_weights,
                        surface_center=surface_center, surface_normal=surface_normal,
                        surface_tangent=surface_tangent, width_axis=width_axis,
                        crystal_length_mm=float(config.crystal_length_mm),
                        crystal_width_mm=float(config.crystal_width_mm),
                        lattice_normal=lattice_normal, theta_bragg_rad=theta,
                        sigma_width_rad=sigma_width, pi_width_rad=pi_width,
                        polarization=polarization, central_incident=central_incident,
                        central_exit=central_exit, wavelength_angstrom=wavelength,
                        config=config, backend=compute_backend,
                    )
                    used_backends.append(ray_trace.backend)
                    ray_chunk_callback(FiniteBeamRayChunk(
                        branch_index=index, branch_name=name, replicate_index=replicate,
                        sample_offset=sample_offset, source_points=sources,
                        incident_directions=angular_dirs,
                        importance_weights=unnormalized_weights, ray_trace=ray_trace,
                    ))
                    chunk_index += 1
                    if progress_callback is not None:
                        progress_callback(
                            index * total_chunks
                            + replicate * (samples_per_replicate // chunk_size)
                            + chunk_index,
                            2 * total_chunks,
                            f"{name}: Sobol-реплика {replicate + 1}/{replicates}",
                        )
                if not math.isfinite(replicate_weight_sum) or replicate_weight_sum <= 0.0:
                    raise ValueError(
                        f"Все лучи {name} лежат вне допустимой полусферы источника; "
                        "проверьте take-off angle, профиль и ориентацию источника."
                    )
                replicate_complete_callback(index, name, replicate, replicate_weight_sum)

            empty_float = np.empty(0, dtype=np.float64)
            empty_bool = np.empty(0, dtype=bool)
            empty_int = np.empty(0, dtype=np.int16)
            output.append(WavelengthRayBundle(
                name=name, wavelength_angstrom=float(wavelength), energy_kev=float(energy),
                darwin_sigma_halfwidth_arcsec=float(sigma_width * _RAD_TO_ARCSEC),
                darwin_pi_halfwidth_arcsec=float(pi_width * _RAD_TO_ARCSEC),
                structure_factor_h=factor[0], structure_factor_minus_h=factor[1],
                source_points=np.empty((0, 3), dtype=np.float64),
                incident_directions=np.empty((0, 3), dtype=np.float64),
                crystal_points=np.empty((0, 3), dtype=np.float64),
                exit_directions=np.empty((0, 3), dtype=np.float64),
                slit_points=np.empty((0, 3), dtype=np.float64),
                weights=empty_float, replicate_ids=empty_int,
                replicate_count=replicates, bragg_deviation_arcsec=empty_float,
                reflectivity_sigma=empty_float, reflectivity_pi=empty_float,
                reflectivity=empty_float, hit_crystal=empty_bool,
                passes_slit=empty_bool, passes_collimator=empty_bool,
                passes_system=empty_bool, tube_clearance_mm=empty_float,
            ))
            continue

        rays_data: dict[str, list[np.ndarray]] = {
            key: [] for key in (
                "sources", "incidents", "crystal", "exits", "slits", "weights", "replicate_ids",
                "deviations", "rs", "rp", "r", "hit", "slit", "bore", "clearance",
            )
        }

        for replicate, samples in enumerate(samples_by_replicate):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Расчёт конечного пучка отменён: поступил более новый запрос")
            source_short = source_short_by_rep[replicate]
            source_long = source_long_by_rep[replicate]
            sources = source_points_by_rep[replicate]
            angular_dirs, jacobian, tan_m, tan_s = _sample_angular_directions(
                samples[:, 2:4], central_incident, meridional, sagittal,
                meridional_half, sagittal_half,
            )
            if legacy_gaussian:
                source_radiance = np.ones_like(jacobian)
            else:
                source_radiance = angular_weight(source_config, source_frame, angular_dirs)
            unnormalized_weights = jacobian * source_radiance
            weight_sum = float(np.sum(unnormalized_weights))
            if not math.isfinite(weight_sum) or weight_sum <= 0.0:
                raise ValueError(
                    f"Все лучи {name} лежат вне допустимой полусферы источника; "
                    "проверьте take-off angle, профиль и ориентацию источника."
                )
            local_weights = unnormalized_weights / weight_sum / replicates

            from .finite_beam_engine import trace_finite_beam_rays
            central_exit = _unit(
                np.asarray(trace.exit_direction_kalpha1 if index == 0 else trace.exit_direction_kalpha2),
                name=f"центрального выходящего луча {name}",
            )
            ray_trace = trace_finite_beam_rays(
                sources=sources, directions=angular_dirs, base_weights=local_weights,
                surface_center=surface_center, surface_normal=surface_normal,
                surface_tangent=surface_tangent, width_axis=width_axis,
                crystal_length_mm=float(config.crystal_length_mm),
                crystal_width_mm=float(config.crystal_width_mm),
                lattice_normal=lattice_normal, theta_bragg_rad=theta,
                sigma_width_rad=sigma_width, pi_width_rad=pi_width,
                polarization=polarization, central_incident=central_incident,
                central_exit=central_exit, wavelength_angstrom=wavelength,
                config=config, backend=compute_backend,
            )
            used_backends.append(ray_trace.backend)
            rows = {
                "sources": sources,
                "incidents": angular_dirs,
                "crystal": ray_trace.crystal_points,
                "exits": ray_trace.exit_directions,
                "slits": ray_trace.slit_points,
                "weights": ray_trace.weights,
                "replicate_ids": np.full(samples_per_replicate, replicate, dtype=np.int16),
                "deviations": ray_trace.deviation_rad * _RAD_TO_ARCSEC,
                "rs": ray_trace.reflectivity_sigma,
                "rp": ray_trace.reflectivity_pi,
                "r": ray_trace.reflectivity,
                "hit": ray_trace.hit_crystal,
                "slit": ray_trace.passes_slit,
                "bore": ray_trace.passes_collimator,
                "clearance": ray_trace.tube_clearance_mm,
            }
            for key, value in rows.items():
                rays_data[key].append(np.asarray(value))

        concatenate = lambda key: np.concatenate(rays_data[key], axis=0)
        hit_array = concatenate("hit").astype(bool)
        slit_array = concatenate("slit").astype(bool)
        bore_array = concatenate("bore").astype(bool)
        system_array = slit_array & bore_array & hit_array
        output.append(WavelengthRayBundle(
            name=name,
            wavelength_angstrom=float(wavelength),
            energy_kev=float(energy),
            darwin_sigma_halfwidth_arcsec=float(sigma_width * _RAD_TO_ARCSEC),
            darwin_pi_halfwidth_arcsec=float(pi_width * _RAD_TO_ARCSEC),
            structure_factor_h=factor[0],
            structure_factor_minus_h=factor[1],
            source_points=concatenate("sources"),
            incident_directions=concatenate("incidents"),
            crystal_points=concatenate("crystal"),
            exit_directions=concatenate("exits"),
            slit_points=concatenate("slits"),
            weights=concatenate("weights"),
            replicate_ids=concatenate("replicate_ids").astype(np.int16),
            replicate_count=replicates,
            bragg_deviation_arcsec=concatenate("deviations"),
            reflectivity_sigma=concatenate("rs"),
            reflectivity_pi=concatenate("rp"),
            reflectivity=concatenate("r"),
            hit_crystal=hit_array,
            passes_slit=slit_array,
            passes_collimator=bore_array,
            passes_system=system_array,
            tube_clearance_mm=concatenate("clearance"),
        ))

    return FiniteBeamResult(
        source_short_axis=short_axis,
        source_long_axis=long_axis,
        source_short_samples_mm=source_short_by_rep[0],
        source_long_samples_mm=source_long_by_rep[0],
        source_profile=profile,
        source_focus_azimuth_deg=float(config.source_focus_azimuth_deg),
        source_coordinates_are_anode_physical=not legacy_gaussian,
        source_screen_samples_mm=source_screen_by_rep[0],
        source_patch_corners_world_mm=source_projection.corners_world_mm,
        source_projected_corners_uv_mm=source_projection.corners_uv_mm,
        source_center_mm=source_frame.center_mm.copy(),
        source_target_normal=source_frame.target_normal.copy(),
        source_angular_law=source_config.angular_law,
        source_angular_power=float(source_config.angular_power),
        source_self_absorption_tau=float(source_config.self_absorption_tau),
        source_focus_view=source_config.focus_view,
        phase_space_power=power,
        phase_space_replicates=replicates,
        phase_space_seed=seed,
        phase_space_sample_count_per_replicate=samples_per_replicate,
        darwin_span=span,
        meridional_window_halfwidth_arcsec=meridional_half * _RAD_TO_ARCSEC,
        sagittal_window_halfwidth_arcsec=sagittal_half_arcsec,
        polarization=polarization,
        bundles=tuple(output),
        compute_backend=(used_backends[0] if used_backends and len(set(used_backends)) == 1 else "mixed"),
    )
