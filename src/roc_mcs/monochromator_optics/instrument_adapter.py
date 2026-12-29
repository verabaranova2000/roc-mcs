from __future__ import annotations

"""Adapters between the authoritative instrument geometry and mono optics.

``InstrumentGeometry`` owns the persisted installation configuration.  This
module is the only supported bridge from that configuration into the reusable
monochromator optics model, so the main workbench and standalone workbench do
not drift into separate nominal parameter sets.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from .model import MonochromatorOpticsConfig

if TYPE_CHECKING:  # pragma: no cover - import cycle/type-only hint
    from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry


@dataclass(frozen=True)
class InstrumentOpticsFrame:
    """Translation from the optics model's local crystal datum into LAB."""

    origin_lab_mm: np.ndarray

    def __post_init__(self) -> None:
        origin = np.asarray(self.origin_lab_mm, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("origin_lab_mm должен быть конечным 3-вектором")
        origin = origin.copy()
        origin.setflags(write=False)
        object.__setattr__(self, "origin_lab_mm", origin)

    def to_lab(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=float)
        if values.shape[-1:] != (3,) or not np.isfinite(values).all():
            raise ValueError("Локальные точки должны быть конечными 3D-координатами")
        return values + self.origin_lab_mm

    def to_local(self, points: np.ndarray) -> np.ndarray:
        values = np.asarray(points, dtype=float)
        if values.shape[-1:] != (3,) or not np.isfinite(values).all():
            raise ValueError("LAB-точки должны быть конечными 3D-координатами")
        return values - self.origin_lab_mm


def optics_config_from_instrument(
    geometry: "InstrumentGeometry",
    *,
    finite_beam_enabled: bool | None = None,
) -> MonochromatorOpticsConfig:
    """Build the standalone optics config from the main installation model.

    All optical/mechanical values are read from ``InstrumentGeometry``.
    Tube focus dimensions are taken from the installed tube preset inside the
    source model; alpha, beta and gamma remain installation parameters.
    """
    from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry

    if not isinstance(geometry, InstrumentGeometry):
        raise TypeError("geometry должен быть InstrumentGeometry")
    geometry.validate()

    beta = float(geometry.source_focus_beta_deg) % 180.0
    if np.isclose(beta, 0.0, atol=1e-12, rtol=0.0):
        focus_view = "point"
    elif np.isclose(beta, 90.0, atol=1e-12, rtol=0.0):
        focus_view = "line"
    else:
        focus_view = "custom"

    return MonochromatorOpticsConfig(
        hkl=str(geometry.monochromator_hkl),
        asymmetry_deg=float(geometry.monochromator_asymmetry_deg),
        roll_deg=float(geometry.monochromator_roll_deg),
        source_to_crystal_mm=float(geometry.monochromator_source_distance_mm),
        crystal_to_reference_mm=float(geometry.monochromator_to_sample_mm),
        crystal_length_mm=float(geometry.monochromator_crystal_length_mm),
        crystal_thickness_mm=float(geometry.monochromator_crystal_thickness_mm),
        crystal_width_mm=float(geometry.monochromator_crystal_width_mm),
        wavelength_source=str(geometry.monochromator_line_source),
        cell_source=str(geometry.monochromator_cell_source),
        takeoff_angle_deg=float(geometry.source_anode_takeoff_angle_deg),
        finite_beam_enabled=(
            bool(geometry.monochromator_finite_beam_enabled)
            if finite_beam_enabled is None else bool(finite_beam_enabled)
        ),
        source_focus_azimuth_deg=float(geometry.monochromator_focus_azimuth_deg),
        source_focus_view=focus_view,
        source_view_azimuth_deg=beta,
        source_long_profile_kind=str(geometry.monochromator_source_long_profile_kind),
        source_short_profile_kind=str(geometry.monochromator_source_short_profile_kind),
        source_long_profile_fwhm_mm=float(geometry.monochromator_source_long_profile_fwhm_mm),
        source_short_profile_fwhm_mm=float(geometry.monochromator_source_short_profile_fwhm_mm),
        source_long_profile_exponent=float(geometry.monochromator_source_long_profile_exponent),
        source_short_profile_exponent=float(geometry.monochromator_source_short_profile_exponent),
        source_angular_law=str(geometry.monochromator_source_angular_law),
        source_angular_power=float(geometry.monochromator_source_angular_power),
        source_self_absorption_tau=float(geometry.monochromator_source_self_absorption_tau),
        phase_space_power=int(geometry.monochromator_phase_space_power),
        phase_space_replicates=int(geometry.monochromator_phase_space_replicates),
        phase_space_seed=int(geometry.monochromator_phase_space_seed),
        darwin_span=float(geometry.monochromator_darwin_span),
        polarization=str(geometry.monochromator_polarization),
        housing_outer_diameter_mm=float(geometry.monochromator_housing_outer_diameter_mm),
        housing_height_mm=float(geometry.monochromator_housing_height_mm),
        housing_cover_width_mm=float(geometry.monochromator_housing_cover_width_mm),
        collimator_start_x_mm=float(geometry.collimator_start_x_mm),
        collimator_length_mm=float(geometry.collimator_length_mm),
        collimator_bore_diameter_mm=float(geometry.collimator_bore_diameter_mm),
        collimator_outer_diameter_mm=float(geometry.collimator_outer_diameter_mm),
        slit_position_x_mm=float(geometry.collimator_slit_position_x_mm),
        slit_opening_y_mm=float(geometry.collimator_slit_opening_y_mm),
        slit_opening_z_mm=float(geometry.collimator_slit_opening_z_mm),
        slit_center_y_mm=float(geometry.collimator_slit_center_y_mm),
        slit_center_z_mm=float(geometry.collimator_slit_center_z_mm),
        crystal_offset_x_mm=float(geometry.monochromator_crystal_offset_x_mm),
        crystal_offset_y_mm=float(geometry.monochromator_crystal_offset_y_mm),
        crystal_offset_z_mm=float(geometry.monochromator_crystal_offset_z_mm),
    )


def optics_frame_from_instrument(geometry: "InstrumentGeometry") -> InstrumentOpticsFrame:
    """Return the local-optics-to-LAB translation.

    The optical workbench uses the Kα1 reflection point as its local origin.
    The main instrument frame places that same point ``L`` millimetres
    upstream of the LAB sample/omega-axis reference plane.
    """
    from roc_mcs.diffraction_geometry.instrument_kinematics import incident_beam_point

    geometry.validate()
    beam_point = np.asarray(incident_beam_point(geometry), dtype=float)
    distance = float(geometry.monochromator_to_sample_mm)
    return InstrumentOpticsFrame(beam_point - np.array((distance, 0.0, 0.0)))


__all__ = [
    "InstrumentOpticsFrame",
    "optics_config_from_instrument",
    "optics_frame_from_instrument",
]
