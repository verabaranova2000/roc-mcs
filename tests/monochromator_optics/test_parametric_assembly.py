import numpy as np
import pytest
from roc_mcs.monochromator_optics.parametric_assembly import (
    ChainTerm, Dimension, DimensionChain, Joint, ParametricAssembly,
    rigid_transform, transform_points, _triangles_intersect_sat,
)
from roc_mcs.monochromator_optics.mechanical_geometry import box_mesh


def test_dimension_chain_worst_case_stack():
    dims = {"A": Dimension("A", 20.0, .1, .2), "B": Dimension("B", 5.0, .05, .05)}
    result = DimensionChain("gap", (ChainTerm("A"), ChainTerm("B", -1))).evaluate(dims)
    assert result["nominal_mm"] == pytest.approx(15.0)
    assert result["minimum_mm"] == pytest.approx(14.75)
    assert result["maximum_mm"] == pytest.approx(15.15)


def test_se3_validation_and_point_transform():
    t = rigid_transform(translation=(2, 3, 4))
    assert np.allclose(transform_points(np.array([[1., 1., 1.]]), t), [[3, 4, 5]])
    with pytest.raises(ValueError):
        rigid_transform(np.diag([2., 1., 1.]))


def test_joint_references_must_exist():
    mesh = box_mesh("box", (0, 0, 0), (1, 1, 1))
    from roc_mcs.monochromator_optics.parametric_assembly import AssemblyComponent
    a = AssemblyComponent("a", mesh)
    with pytest.raises(ValueError):
        ParametricAssembly((a,), (Joint("bad", "a", "missing"),))


def test_triangle_sat_detects_crossing_and_separation():
    a = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    b = np.array([[.2, .2, -1.], [.2, .2, 1.], [.8, .2, 0.]])
    c = b + np.array([0., 0., 3.])
    assert _triangles_intersect_sat(a, b)
    assert not _triangles_intersect_sat(a, c)


def test_parametric_builder_exposes_drawing_dimensions_and_fixed_joints(monkeypatch):
    from roc_mcs.monochromator_optics.model import MonochromatorOpticsConfig, calculate_optics
    from roc_mcs.diffraction_geometry import silicon_monochromator
    def fake(hkl, wavelengths, lattice_parameter, cell_source):
        del lattice_parameter, cell_source
        a = 5.431020511
        d = a / np.sqrt(sum(x*x for x in hkl))
        t1, t2 = (np.arcsin(float(w)/(2*d)) for w in wavelengths)
        hc = 12.398419843320026
        return d, t1, t2, *(hc/float(w) for w in wavelengths), a
    monkeypatch.setattr(silicon_monochromator, "_xraylib_bragg_data", fake)
    from roc_mcs.monochromator_optics.parametric_assembly import build_parametric_assembly
    cfg = MonochromatorOpticsConfig(finite_beam_enabled=False)
    result = calculate_optics(cfg)
    assembly = build_parametric_assembly(cfg, result.bragg_trace.crystal_vertices)
    report = assembly.dimension_report()
    assert report["Длина коллиматора"]["nominal_mm"] == pytest.approx(180.0)
    assert report["Высота окна переходника"]["nominal_mm"] == pytest.approx(27.0)
    assert len(assembly.joints) == len(assembly.components)-1
    assert any(c.name.startswith("Перегородка") for c in assembly.components)


def test_joint_motion_coordinates_are_applied_in_local_axis():
    rev = Joint("rotation", "a", "b", "revolute", (0, 0, 1), np.pi/2)
    p = transform_points(np.array([[1., 0., 0.]]), rev.motion_transform())
    assert np.allclose(p, [[0., 1., 0.]], atol=1e-8)
    slide = Joint("slide", "a", "b", "prismatic", (1, 0, 0), 12.0)
    assert np.allclose(slide.motion_transform()[:3, 3], [12, 0, 0])


def test_forward_kinematics_solves_connected_joint_tree():
    from roc_mcs.monochromator_optics.parametric_assembly import AssemblyComponent
    mesh = box_mesh("box", (0, 0, 0), (1, 1, 1))
    a, b = AssemblyComponent("base", mesh), AssemblyComponent("slide", mesh)
    assembly = ParametricAssembly((a, b), (Joint("linear", "base", "slide", "prismatic", (0, 0, 1), 8.0),))
    poses = assembly.solve_poses("base")
    assert np.allclose(poses["slide"][:3, 3], [0, 0, 8])
