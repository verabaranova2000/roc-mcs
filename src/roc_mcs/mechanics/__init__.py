"""Crystal-mechanics FEM utilities (separate from diffraction geometry)."""
from .linear_elasticity import (
    BlockCompressionConfig,
    alpha_quartz_stiffness_aip2006_MPa,
    alpha_quartz_stiffness_legacy_notebook_MPa,
    body_to_crystal_from_lab,
    body_to_crystal_from_lab_load_face_normal,
    body_to_crystal_from_lab_load_normal,
    body_to_crystal_from_load_face_normal,
    body_to_crystal_from_load_normal,
    body_to_crystal_from_sample_orientation,
    config_from_dict,
    load_config_json,
    rotate_stiffness_to_body,
    sfepy_voigt_to_tensor4,
    tensor4_to_sfepy_voigt,
    validate_rotation_matrix,
    validate_stiffness_matrix,
)

__all__ = [
    "BlockCompressionConfig", "alpha_quartz_stiffness_aip2006_MPa",
    "alpha_quartz_stiffness_legacy_notebook_MPa", "body_to_crystal_from_lab",
    "body_to_crystal_from_lab_load_face_normal", "body_to_crystal_from_lab_load_normal",
    "body_to_crystal_from_load_face_normal", "body_to_crystal_from_load_normal",
    "body_to_crystal_from_sample_orientation",
    "config_from_dict", "load_config_json", "rotate_stiffness_to_body",
    "sfepy_voigt_to_tensor4", "tensor4_to_sfepy_voigt",
    "validate_rotation_matrix", "validate_stiffness_matrix",
]
