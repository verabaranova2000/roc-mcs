"""Exact central-ray relation between the instrument omega encoder and Bragg incidence angle.

The module deliberately reuses the established ROC-MCS instrument kinematics,
crystal-to-LAB transform and Si monochromator ray tracer.  It does not fit an
empirical phase or assume theta == omega.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable, Sequence

import numpy as np

from .instrument_kinematics import InstrumentGeometry, nominal_points
from .instrument_diffraction import crystal_to_lab_matrix
from .kinematics import build_cell_geometry

_ARCSEC_PER_DEG = 3600.0
_DEG_TOL = 1.0e-10


@dataclass(frozen=True, slots=True)
class IncidentBeamComponent:
    """One monochromatic central incident ray at the sample position."""

    name: str
    wavelength_A: float
    direction_lab: tuple[float, float, float]
    sample_intercept_lab_mm: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class BraggRoot:
    """Motor readout at which the unsigned plane-incidence angle meets Bragg.

    ``projection_sign`` identifies which side of the unoriented plane normal
    is met.  With the convention q = k_f - k_i = +G(hkl), the signed Ewald
    condition corresponds to projection_sign == -1; the opposite root belongs
    to the -h,-k,-l reciprocal vector.
    """

    omega_readout_deg: float
    omega_model_deg: float
    projection_sign: int
    signed_ewald_for_positive_hkl: bool


@dataclass(frozen=True, slots=True)
class BraggRootPair:
    """Corresponding Bragg roots of the first two spectral components."""

    projection_sign: int
    first_branch_name: str
    second_branch_name: str
    omega_first_readout_deg: float
    omega_second_readout_deg: float
    delta_omega_second_minus_first_arcsec: float

    @property
    def signed_ewald_for_positive_hkl(self) -> bool:
        return self.projection_sign == -1


@dataclass(frozen=True, slots=True)
class ThetaOmegaBranch:
    """Calculated theta(omega), Bragg detuning and local sensitivities for one line."""

    name: str
    wavelength_A: float
    direction_lab: tuple[float, float, float]
    projection_offset_A: float
    projection_cos_coefficient_B: float
    projection_sin_coefficient_D: float
    harmonic_amplitude_C: float
    phase_gamma_model_deg: float | None
    theta_bragg_deg: float | None
    bragg_reachable: bool  # Bragg-law angle exists (λ <= 2d); scan-range roots are listed separately.
    theta_geom_deg: np.ndarray
    signed_projection: np.ndarray
    detuning_arcsec: np.ndarray
    dtheta_domega: np.ndarray
    domega_dtheta: np.ndarray
    roots: tuple[BraggRoot, ...]
    sample_intercept_lab_mm: tuple[float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class ThetaOmegaAnalysis:
    """Immutable output for one reflection and an encoder scan interval."""

    hkl: tuple[int, int, int]
    d_spacing_A: float
    omega_readout_deg: np.ndarray
    omega_model_deg: np.ndarray
    omega_zero_readout_deg: float
    encoder_sign: int
    omega_axis_lab: tuple[float, float, float]
    normal_lab_at_model_zero: tuple[float, float, float]
    current_omega_readout_deg: float
    beams: tuple[IncidentBeamComponent, ...]
    branches: tuple[ThetaOmegaBranch, ...]
    used_monochromator_trace: bool


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).copy()
    result.setflags(write=False)
    return result


def _validated_hkl(hkl: Iterable[int]) -> tuple[int, int, int]:
    values = tuple(hkl)
    if len(values) != 3:
        raise ValueError("HKL должны состоять из трёх индексов")
    output: list[int] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or int(value) != value:
            raise ValueError("Индексы h, k, l должны быть целыми числами")
        item = int(value)
        if abs(item) > 30:
            raise ValueError("Индексы h, k, l ограничены диапазоном −30…30")
        output.append(item)
    result = tuple(output)
    if result == (0, 0, 0):
        raise ValueError("Рефлекс (000) не задаёт нормаль плоскостей")
    return result  # type: ignore[return-value]


def incident_beam_components_from_geometry(
    geometry: InstrumentGeometry,
) -> tuple[IncidentBeamComponent, ...]:
    """Return the beam(s) at the sample using the configured optical model.

    With the Si monochromator enabled, the existing ray tracer supplies both
    Kα wavelengths and both *post-monochromator* sample-incident directions.
    With it disabled, the historical fixed LAB +X beam and configured single
    diffraction wavelength are used.
    """
    if not bool(geometry.monochromator_enabled):
        return (
            IncidentBeamComponent(
                name="Монохроматический пучок",
                wavelength_A=float(geometry.diffraction_wavelength_A),
                direction_lab=(1.0, 0.0, 0.0),
            ),
        )

    from .silicon_monochromator import trace_silicon_bragg_monochromator

    trace = trace_silicon_bragg_monochromator(
        beam_point=(
            0.0,
            0.0,
            float(geometry.incident_beam_height_above_omega_surface_mm),
        ),
        hkl=geometry.monochromator_hkl,
        asymmetry_deg=geometry.monochromator_asymmetry_deg,
        roll_deg=geometry.monochromator_roll_deg,
        wavelength_source=geometry.monochromator_line_source,
        cell_source=geometry.monochromator_cell_source,
        source_to_crystal_mm=geometry.monochromator_source_distance_mm,
        crystal_to_sample_mm=geometry.monochromator_to_sample_mm,
        crystal_length_mm=geometry.monochromator_crystal_length_mm,
        crystal_thickness_mm=geometry.monochromator_crystal_thickness_mm,
        crystal_width_mm=geometry.monochromator_crystal_width_mm,
    )
    return (
        IncidentBeamComponent(
            name="Mo Kα₁",
            wavelength_A=float(trace.wavelength_kalpha1_angstrom),
            direction_lab=tuple(float(v) for v in trace.exit_direction_kalpha1),
            sample_intercept_lab_mm=tuple(float(v) for v in trace.exit_endpoint_kalpha1),
        ),
        IncidentBeamComponent(
            name="Mo Kα₂",
            wavelength_A=float(trace.wavelength_kalpha2_angstrom),
            direction_lab=tuple(float(v) for v in trace.exit_direction_kalpha2),
            sample_intercept_lab_mm=tuple(float(v) for v in trace.exit_endpoint_kalpha2),
        ),
    )


def _bragg_roots(
    *,
    A: float,
    B: float,
    D: float,
    theta_bragg_deg: float | None,
    omega_zero_readout_deg: float,
    encoder_sign: int,
    omega_model_min_deg: float,
    omega_model_max_deg: float,
) -> tuple[BraggRoot, ...]:
    if theta_bragg_deg is None:
        return ()
    amplitude = math.hypot(B, D)
    target_abs = math.sin(math.radians(theta_bragg_deg))
    if amplitude <= 1.0e-14:
        # A constant projection either meets the Bragg incidence condition at
        # every encoder position or nowhere; it has no isolated roots.
        return ()
    gamma = math.atan2(-D, B)
    roots: list[BraggRoot] = []
    for projection_sign in (-1, 1):
        target = projection_sign * target_abs
        cosine_value = (target - A) / amplitude
        if cosine_value < -1.0 - 1.0e-12 or cosine_value > 1.0 + 1.0e-12:
            continue
        alpha = math.acos(float(np.clip(cosine_value, -1.0, 1.0)))
        base_roots = (alpha - gamma, -alpha - gamma)
        for base in base_roots:
            k_min = math.floor((math.radians(omega_model_min_deg) - base) / (2.0 * math.pi)) - 1
            k_max = math.ceil((math.radians(omega_model_max_deg) - base) / (2.0 * math.pi)) + 1
            for turns in range(k_min, k_max + 1):
                model_deg = math.degrees(base + turns * 2.0 * math.pi)
                if model_deg < omega_model_min_deg - _DEG_TOL or model_deg > omega_model_max_deg + _DEG_TOL:
                    continue
                readout = omega_zero_readout_deg + model_deg / encoder_sign
                candidate = BraggRoot(
                    omega_readout_deg=float(readout),
                    omega_model_deg=float(model_deg),
                    projection_sign=projection_sign,
                    signed_ewald_for_positive_hkl=(projection_sign == -1),
                )
                if not any(
                    existing.projection_sign == candidate.projection_sign
                    and abs(existing.omega_model_deg - candidate.omega_model_deg) < 1.0e-8
                    for existing in roots
                ):
                    roots.append(candidate)
    roots.sort(key=lambda root: root.omega_readout_deg)
    return tuple(roots)


def calculate_theta_omega(
    geometry: InstrumentGeometry,
    *,
    hkl: Iterable[int] | None = None,
    omega_start_deg: float,
    omega_stop_deg: float,
    sample_count: int = 1001,
    omega_zero_readout_deg: float = 0.0,
    encoder_sign: int = 1,
    beam_components: Sequence[IncidentBeamComponent] | None = None,
) -> ThetaOmegaAnalysis:
    """Calculate the strict kinematic relation θ_geom(ω_encoder) for one HKL.

    ``theta_geom`` is the unsigned glancing/incidence angle between the
    incident ray and the selected lattice planes.  A Bragg crossing is a
    necessary orientation condition; detector-area acceptance and dynamical
    diffraction are deliberately outside this incidence-angle calculation.

    The crystal orientation at the mechanical/model omega zero is obtained
    from :func:`crystal_to_lab_matrix`; the fixed outer omega axis and rotation
    law are taken from the existing instrument kinematic model.  Encoder sign
    and zero are explicit calibration parameters, not silently inferred.
    """
    reflection = _validated_hkl(
        (geometry.diffraction_h, geometry.diffraction_k, geometry.diffraction_l)
        if hkl is None else hkl
    )
    start = float(omega_start_deg)
    stop = float(omega_stop_deg)
    zero = float(omega_zero_readout_deg)
    if not (math.isfinite(start) and math.isfinite(stop) and start < stop):
        raise ValueError("Диапазон ω должен быть конечным и удовлетворять ωнач < ωкон")
    if not math.isfinite(zero):
        raise ValueError("Ноль энкодера ω должен быть конечным углом")
    if encoder_sign not in (-1, 1):
        raise ValueError("Знак энкодера ω должен быть +1 или −1")
    if isinstance(sample_count, bool) or int(sample_count) != sample_count or not 3 <= int(sample_count) <= 100_001:
        raise ValueError("Число точек должно быть целым в диапазоне 3…100001")

    # Keep ψ, specimen yaw, crystal cut/miscut and all mounting parameters at
    # the configured values; set only the outer omega motor to model zero.
    # Validate the non-optical geometry here.  The Si ray tracer is called once
    # below to obtain the actual Kα branches; disabling it only on this
    # validation copy avoids tracing the same monochromator twice per refresh.
    reference_geometry = replace(geometry, omega_deg=0.0, monochromator_enabled=False)
    reference_geometry.validate()
    crystal_to_lab_zero = crystal_to_lab_matrix(reference_geometry)
    cell = build_cell_geometry(
        (geometry.diffraction_a_A, geometry.diffraction_b_A, geometry.diffraction_c_A),
        (geometry.diffraction_alpha_deg, geometry.diffraction_beta_deg, geometry.diffraction_gamma_deg),
    )
    normal_crystal = cell.plane_normal(reflection)
    normal_lab_zero = np.asarray(crystal_to_lab_zero @ normal_crystal, dtype=np.float64)
    normal_lab_zero /= np.linalg.norm(normal_lab_zero)

    omega_axis = np.asarray(nominal_points(reference_geometry)["omega_axis_direction"], dtype=np.float64)
    omega_axis /= np.linalg.norm(omega_axis)
    if beam_components is None:
        components = incident_beam_components_from_geometry(geometry)
    else:
        components = tuple(beam_components)
    if not components:
        raise ValueError("Нужен хотя бы один падающий спектральный компонент")

    directions: list[np.ndarray] = []
    for component in components:
        if not math.isfinite(float(component.wavelength_A)) or float(component.wavelength_A) <= 0.0:
            raise ValueError(f"{component.name}: длина волны должна быть положительной")
        direction = np.asarray(component.direction_lab, dtype=np.float64)
        if direction.shape != (3,) or not np.isfinite(direction).all():
            raise ValueError(f"{component.name}: направление должно быть конечным 3D-вектором")
        norm = float(np.linalg.norm(direction))
        if norm <= 1.0e-14:
            raise ValueError(f"{component.name}: нулевой вектор направления")
        directions.append(direction / norm)
        if component.sample_intercept_lab_mm is not None:
            intercept = np.asarray(component.sample_intercept_lab_mm, dtype=np.float64)
            if intercept.shape != (3,) or not np.isfinite(intercept).all():
                raise ValueError(f"{component.name}: точка пересечения с плоскостью образца должна быть конечной 3D-точкой")

    d_spacing = float(cell.d_spacing_A(reflection))
    readout = np.linspace(start, stop, int(sample_count), dtype=np.float64)
    omega_model = int(encoder_sign) * (readout - zero)
    omega_model_rad = np.deg2rad(omega_model)

    normal_parallel = float(np.dot(normal_lab_zero, omega_axis)) * omega_axis
    normal_perp = normal_lab_zero - normal_parallel
    cross_axis_perp = np.cross(omega_axis, normal_perp)

    branches: list[ThetaOmegaBranch] = []
    for component, direction in zip(components, directions):
        # Rodrigues rotation gives n(ω)=n_parallel+n_perp cosω+(a×n_perp) sinω.
        # Projecting on the fixed incident direction yields A+B cosω+D sinω.
        A = float(np.dot(direction, normal_parallel))
        B = float(np.dot(direction, normal_perp))
        D = float(np.dot(direction, cross_axis_perp))
        projection = A + B * np.cos(omega_model_rad) + D * np.sin(omega_model_rad)
        if np.max(np.abs(projection)) > 1.0 + 2.0e-10:
            raise ArithmeticError("Проекция двух единичных направлений вышла за физический диапазон")
        theta_geom = np.rad2deg(np.arcsin(np.clip(np.abs(projection), 0.0, 1.0)))
        sine_theta = float(component.wavelength_A) / (2.0 * d_spacing)
        if sine_theta <= 1.0 + 1.0e-12:
            theta_bragg: float | None = math.degrees(math.asin(min(1.0, sine_theta)))
            feasible = True
            detuning = (theta_geom - theta_bragg) * _ARCSEC_PER_DEG
        else:
            theta_bragg = None
            feasible = False
            detuning = np.full_like(theta_geom, np.nan)

        projection_derivative = -B * np.sin(omega_model_rad) + D * np.cos(omega_model_rad)
        denominator = np.sqrt(np.maximum(0.0, 1.0 - projection * projection))
        sensitivity_model = np.full_like(projection, np.nan)
        valid_sensitivity = (np.abs(projection) > 1.0e-14) & (denominator > 1.0e-12)
        sensitivity_model[valid_sensitivity] = (
            np.sign(projection[valid_sensitivity])
            * projection_derivative[valid_sensitivity]
            / denominator[valid_sensitivity]
        )
        sensitivity_readout = int(encoder_sign) * sensitivity_model
        inverse_sensitivity = np.full_like(sensitivity_readout, np.nan)
        valid_inverse = np.isfinite(sensitivity_readout) & (np.abs(sensitivity_readout) > 1.0e-12)
        inverse_sensitivity[valid_inverse] = 1.0 / sensitivity_readout[valid_inverse]

        amplitude = math.hypot(B, D)
        gamma = math.degrees(math.atan2(-D, B)) if amplitude > 1.0e-14 else None
        roots = _bragg_roots(
            A=A, B=B, D=D,
            theta_bragg_deg=theta_bragg,
            omega_zero_readout_deg=zero,
            encoder_sign=int(encoder_sign),
            omega_model_min_deg=min(float(omega_model.min()), float(omega_model.max())),
            omega_model_max_deg=max(float(omega_model.min()), float(omega_model.max())),
        )
        branches.append(ThetaOmegaBranch(
            name=str(component.name),
            wavelength_A=float(component.wavelength_A),
            direction_lab=tuple(float(v) for v in direction),
            projection_offset_A=A,
            projection_cos_coefficient_B=B,
            projection_sin_coefficient_D=D,
            harmonic_amplitude_C=amplitude,
            phase_gamma_model_deg=gamma,
            theta_bragg_deg=theta_bragg,
            bragg_reachable=feasible,
            theta_geom_deg=_readonly(theta_geom),
            signed_projection=_readonly(projection),
            detuning_arcsec=_readonly(detuning),
            dtheta_domega=_readonly(sensitivity_readout),
            domega_dtheta=_readonly(inverse_sensitivity),
            roots=roots,
            sample_intercept_lab_mm=(
                None if component.sample_intercept_lab_mm is None
                else tuple(float(v) for v in component.sample_intercept_lab_mm)
            ),
        ))

    current_readout = float(geometry.omega_deg)
    return ThetaOmegaAnalysis(
        hkl=reflection,
        d_spacing_A=d_spacing,
        omega_readout_deg=_readonly(readout),
        omega_model_deg=_readonly(omega_model),
        omega_zero_readout_deg=zero,
        encoder_sign=int(encoder_sign),
        omega_axis_lab=tuple(float(v) for v in omega_axis),
        normal_lab_at_model_zero=tuple(float(v) for v in normal_lab_zero),
        current_omega_readout_deg=current_readout,
        beams=tuple(components),
        branches=tuple(branches),
        used_monochromator_trace=bool(geometry.monochromator_enabled and beam_components is None),
    )


def pair_spectral_bragg_roots(analysis: ThetaOmegaAnalysis) -> tuple[BraggRootPair, ...]:
    """Pair roots of the first two spectral branches by sign and scan order.

    The pairing is intended for the Kα₁/Kα₂ branches returned by the nominal
    Si monochromator tracer.  Roots are paired only when both branches contain
    the same projection-sign family.  Within a family, scan-order pairing is
    unambiguous for the narrow omega intervals used for a rocking scan.
    """
    if len(analysis.branches) < 2:
        return ()
    first, second = analysis.branches[:2]
    paired: list[BraggRootPair] = []
    for projection_sign in (-1, 1):
        first_roots = sorted(
            (root for root in first.roots if root.projection_sign == projection_sign),
            key=lambda root: root.omega_readout_deg,
        )
        second_roots = sorted(
            (root for root in second.roots if root.projection_sign == projection_sign),
            key=lambda root: root.omega_readout_deg,
        )
        for root_first, root_second in zip(first_roots, second_roots):
            paired.append(BraggRootPair(
                projection_sign=projection_sign,
                first_branch_name=first.name,
                second_branch_name=second.name,
                omega_first_readout_deg=float(root_first.omega_readout_deg),
                omega_second_readout_deg=float(root_second.omega_readout_deg),
                delta_omega_second_minus_first_arcsec=(
                    float(root_second.omega_readout_deg - root_first.omega_readout_deg) * _ARCSEC_PER_DEG
                ),
            ))
    paired.sort(key=lambda pair: pair.omega_first_readout_deg)
    return tuple(paired)


def theta_omega_summary(analysis: ThetaOmegaAnalysis) -> str:
    """Compact plain-text numerical summary for logs/CLI diagnostics."""
    lines = [
        f"hkl={analysis.hkl}; d={analysis.d_spacing_A:.9f} Å; "
        f"omega-axis-LAB={analysis.omega_axis_lab}",
        f"omega zero={analysis.omega_zero_readout_deg:+.6f}°, sign={analysis.encoder_sign:+d}",
    ]
    for branch in analysis.branches:
        phase = "n/a" if branch.phase_gamma_model_deg is None else f"{branch.phase_gamma_model_deg:+.6f}°"
        theta_b = "недостижимо" if branch.theta_bragg_deg is None else f"{branch.theta_bragg_deg:.8f}°"
        lines.append(
            f"{branch.name}: λ={branch.wavelength_A:.9f} Å; θB={theta_b}; "
            f"A={branch.projection_offset_A:+.8g}; C={branch.harmonic_amplitude_C:.8g}; "
            f"d·C={analysis.d_spacing_A * branch.harmonic_amplitude_C:.9f} Å; "
            f"Γω={phase}; roots={len(branch.roots)}; "
            f"k̂i={branch.direction_lab}; sample_hit={branch.sample_intercept_lab_mm}"
        )
    for pair in pair_spectral_bragg_roots(analysis):
        sign_label = "+G(hkl)" if pair.signed_ewald_for_positive_hkl else "−G(hkl)"
        lines.append(
            f"Δω({pair.second_branch_name} − {pair.first_branch_name}) "
            f"для {sign_label} = {pair.delta_omega_second_minus_first_arcsec:+.4f} arcsec "
            f"({pair.omega_second_readout_deg:+.8f}° − {pair.omega_first_readout_deg:+.8f}°)"
        )
    return "\n".join(lines)
