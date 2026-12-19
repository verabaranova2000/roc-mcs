"""Regression tests for VTK modules used by the crystal-mechanics viewer."""
from __future__ import annotations

import ast
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_scene_imports_outline_filter_from_modeling_module():
    scene_path = (
        _project_root()
        / "src"
        / "roc_mcs"
        / "gui"
        / "crystal_mechanics"
        / "vtk_scene.py"
    )
    tree = ast.parse(scene_path.read_text(encoding="utf-8"))
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and any(alias.name == "vtkOutlineFilter" for alias in node.names)
    ]
    assert len(imports) == 1
    assert imports[0].module == "vtkmodules.vtkFiltersModeling"


def test_vtk_outline_filter_import_and_pipeline_smoke():
    """The exact VTK import and minimal outline pipeline must work."""
    from vtkmodules.vtkFiltersModeling import vtkOutlineFilter
    from vtkmodules.vtkFiltersSources import vtkCubeSource

    cube = vtkCubeSource()
    cube.Update()

    outline = vtkOutlineFilter()
    outline.SetInputConnection(cube.GetOutputPort())
    outline.Update()

    output = outline.GetOutput()
    assert output.GetNumberOfPoints() == 8
    assert output.GetNumberOfCells() == 12


def test_all_vtk_scene_runtime_imports_are_available():
    """Smoke-test all VTK modules/classes imported by vtk_scene.py."""
    from vtkmodules.vtkRenderingCore import vtkRenderer, vtkDataSetMapper, vtkActor, vtkPolyDataMapper
    from vtkmodules.vtkInteractionWidgets import vtkOrientationMarkerWidget
    from vtkmodules.vtkRenderingAnnotation import vtkAxesActor, vtkScalarBarActor
    from vtkmodules.vtkFiltersGeneral import vtkWarpVector
    from vtkmodules.vtkCommonDataModel import vtkDataObject, vtkPlane
    from vtkmodules.vtkFiltersCore import vtkCutter
    from vtkmodules.vtkCommonCore import vtkLookupTable
    from vtkmodules.vtkFiltersModeling import vtkOutlineFilter

    assert all(
        cls is not None
        for cls in (
            vtkRenderer,
            vtkDataSetMapper,
            vtkActor,
            vtkPolyDataMapper,
            vtkOrientationMarkerWidget,
            vtkAxesActor,
            vtkScalarBarActor,
            vtkWarpVector,
            vtkDataObject,
            vtkPlane,
            vtkCutter,
            vtkLookupTable,
            vtkOutlineFilter,
        )
    )
