from __future__ import annotations

import math

import pytest

from roc_mcs.diffraction_geometry import silicon_monochromator
from roc_mcs.monochromator_optics.model import MonochromatorOpticsConfig, calculate_optics


def _fake_xraylib_bragg_data(hkl, wavelengths, lattice_parameter, cell_source):
    del lattice_parameter, cell_source
    import math
    a = 5.431020511
    d = a / math.sqrt(sum(x * x for x in hkl))
    t1, t2 = (math.asin(float(w) / (2 * d)) for w in wavelengths)
    hc = 12.398419843320026
    return d, t1, t2, *(hc / float(w) for w in wavelengths), a


@pytest.fixture(autouse=True)
def _stub_xraylib(monkeypatch):
    monkeypatch.setattr(silicon_monochromator, "_xraylib_bragg_data", _fake_xraylib_bragg_data)


def test_vtk_scene_builds_assembly_and_ray_actors():
    vtk_core = pytest.importorskip("vtkmodules.vtkRenderingCore")
    vtk_window = vtk_core.vtkRenderWindow()
    vtk_window.SetOffScreenRendering(1)
    from roc_mcs.gui.monochromator_optics.vtk_scene import MonochromatorVTKScene

    scene = MonochromatorVTKScene(vtk_window)
    # The sandbox has no display server; suppress the final Render() call while
    # still exercising the real VTK actor/geometry pipeline.
    scene.set_isometric_view = lambda: None
    try:
        scene.set_result(calculate_optics(MonochromatorOpticsConfig()))
        assert scene.renderer.GetActors().GetNumberOfItems() >= 15
        bounds = scene.renderer.ComputeVisiblePropBounds()
        assert bounds[1] >= 350.0  # distal end of the reconstructed 255 mm round tube
        pipe = next(c.mesh for c in scene._assembly.components if c.name.startswith("Коллиматор · круглая труба"))
        assert pipe.vertices[:, 0].min() == pytest.approx(96.0)
        assert pipe.vertices[:, 0].max() == pytest.approx(351.0)
        radii = (pipe.vertices[:, 1]**2 + pipe.vertices[:, 2]**2) ** 0.5
        assert all(abs(float(r) - 12.0) < 1e-8 or abs(float(r) - 9.0) < 1e-8 for r in radii)
        assert bounds[4] <= -135.0  # 89 mm support spindle is present below the flange
    finally:
        scene.close()
        vtk_window.Finalize()
