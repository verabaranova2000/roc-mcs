from __future__ import annotations

import numpy as np

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry, state
from roc_mcs.diffraction_geometry.instrument_diffraction import reflection_plane_sections
from roc_mcs.gui.instrument_kinematics.vtk_scene import build_instrument_scene_data


def test_interactive_vtk_scene_receives_exact_reflection_sections_in_lab_frame():
    geometry = InstrumentGeometry(
        diffraction_enabled=True, omega_deg=17.0, psi_deg=-11.0,
        psi_bearing_deg=23.0, specimen_position_radius_mm=3.5,
        specimen_position_azimuth_deg=37.0,
    )
    expected = reflection_plane_sections(geometry)
    scene = build_instrument_scene_data(geometry, "light")

    assert scene.diffraction_enabled is True
    assert len(scene.translucent["diffraction_plane"]) == expected.displayed_plane_count
    assert len(scene.lines["diffraction_plane"]) + len(
        scene.lines["diffraction_plane_primary"]
    ) == expected.displayed_plane_count
    for actual, reference in zip(
        scene.translucent["diffraction_plane"], expected.polygons_lab_mm, strict=True
    ):
        assert np.allclose(actual, reference, rtol=0.0, atol=1.0e-10)
    assert len(scene.lines["sample_outline"]) == 12
    assert "Отражающие плоскости" in scene.caption
    assert "d=" in scene.caption


def test_vtk_detail_view_uses_same_planes_in_sample_local_coordinates():
    geometry = InstrumentGeometry(
        diffraction_enabled=True, omega_deg=-19.0, psi_deg=28.0,
        psi_bearing_deg=-14.0, specimen_position_radius_mm=4.2,
        specimen_position_azimuth_deg=61.0,
    )
    expected = reflection_plane_sections(geometry)
    sample_state = state(geometry)
    rotation = np.asarray(sample_state.sample_rotation, dtype=float)
    center = np.asarray(sample_state.sample_center, dtype=float)
    scene = build_instrument_scene_data(geometry, "dark")

    assert scene.detail_bounds is not None
    assert len(scene.detail_solids["sample"]) == 6
    actual_planes = scene.detail_translucent["diffraction_plane"]
    assert len(actual_planes) == expected.displayed_plane_count
    half = 0.5 * np.asarray(
        (geometry.specimen_x_mm, geometry.specimen_y_mm, geometry.specimen_z_mm)
    )
    for actual, reference in zip(actual_planes, expected.polygons_lab_mm, strict=True):
        expected_local = (reference - center) @ rotation
        assert np.allclose(actual, expected_local, rtol=0.0, atol=1.0e-9)
        assert np.all(np.abs(actual) <= half + 1.0e-8)
    assert len(scene.detail_lines["sample_outline"]) == 12
    assert (len(scene.detail_lines["diffraction_plane"])
            + len(scene.detail_lines["diffraction_plane_primary"])
            == expected.displayed_plane_count)
    assert "ОБРАЗЕЦ" in scene.detail_caption
    assert "шаг" in scene.detail_caption


def test_vtk_scene_has_no_diffraction_artists_when_overlay_is_disabled():
    scene = build_instrument_scene_data(InstrumentGeometry(diffraction_enabled=False))
    assert scene.diffraction_enabled is False
    assert scene.translucent["diffraction_plane"] == ()
    assert scene.lines["diffraction_plane"] == ()
    assert scene.lines["diffraction_plane_primary"] == ()
    assert scene.detail_bounds is None
    assert scene.detail_solids["sample"] == ()
    assert scene.detail_translucent["diffraction_plane"] == ()


def test_invalid_cut_is_reported_without_discarding_the_main_instrument_scene():
    geometry = InstrumentGeometry(
        diffraction_enabled=True, diffraction_uvw_u=1,
        diffraction_uvw_v=0, diffraction_uvw_w=1,
    )
    scene = build_instrument_scene_data(geometry)
    assert scene.solids["sample"]
    assert scene.diffraction_enabled is False
    assert scene.detail_bounds is None
    assert "Плоскости не построены" in scene.caption


def test_vtk_actor_preparation_fades_sample_and_builds_detail_actors():
    from vtkmodules.vtkRenderingOpenGL2 import vtkOpenGLRenderWindow  # noqa: F401
    from vtkmodules.vtkRenderingCore import vtkRenderer
    from roc_mcs.gui.instrument_kinematics.vtk_scene import (
        InstrumentKinematicsVTKScene, _vtk_modules,
    )

    scene = object.__new__(InstrumentKinematicsVTKScene)
    scene._vtk = _vtk_modules()
    scene._theme = "light"
    scene._renderer = vtkRenderer()

    enabled = scene.prepare(InstrumentGeometry(diffraction_enabled=True), "light")
    assert enabled["detail_active"] is True
    assert len(enabled["detail_actors"]) == 6
    # Resolve the sample actor from the current non-empty solid-material order.
    # The mechanical reconstruction adds several support solids before the
    # specimen, so a positional actor index is not a stable material contract.
    enabled_solid_order = [
        key for key, polygons in enabled["data"].solids.items() if polygons
    ]
    sample_actor_index = enabled_solid_order.index("sample")
    sample_actor = enabled["actors"][sample_actor_index]
    assert np.isclose(sample_actor.GetProperty().GetOpacity(), 0.18)

    disabled = scene.prepare(InstrumentGeometry(diffraction_enabled=False), "light")
    assert disabled["detail_active"] is False
    assert disabled["detail_actors"] == []
    disabled_solid_order = [
        key for key, polygons in disabled["data"].solids.items() if polygons
    ]
    sample_actor_disabled = disabled["actors"][disabled_solid_order.index("sample")]
    assert np.isclose(sample_actor_disabled.GetProperty().GetOpacity(), 1.0)


def test_vtk_live_overlay_refresh_is_transactional_and_does_not_accumulate_props():
    import pytest
    try:
        import vtkmodules.vtkRenderingOpenGL2  # noqa: F401
        from vtkmodules.vtkRenderingCore import vtkRenderWindow, vtkRenderWindowInteractor
        from roc_mcs.gui.instrument_kinematics.vtk_scene import InstrumentKinematicsVTKScene
    except Exception as exc:  # pragma: no cover - optional runtime backend
        pytest.skip(f"VTK off-screen runtime is unavailable: {exc}")

    render_window = vtkRenderWindow()
    render_window.SetOffScreenRendering(1)
    render_window.SetSize(640, 480)
    render_window.SetAlphaBitPlanes(1)
    render_window.SetMultiSamples(0)
    interactor = vtkRenderWindowInteractor()
    interactor.SetRenderWindow(render_window)
    scene = None
    try:
        try:
            scene = InstrumentKinematicsVTKScene(
                render_window, interactor,
                InstrumentGeometry(diffraction_enabled=True), theme="light",
            )
        except Exception as exc:  # pragma: no cover - graphics driver dependent
            pytest.skip(f"VTK off-screen OpenGL context is unavailable: {exc}")

        assert scene._detail_renderer.GetDraw() == 1
        assert scene._detail_renderer.GetViewProps().GetNumberOfItems() == 6
        initial_main_count = len(scene._actors)
        for step in range(3):
            scene.update_geometry(InstrumentGeometry(
                diffraction_enabled=True, omega_deg=step * 4.0, psi_deg=-step * 3.0,
            ))
            assert len(scene._actors) == initial_main_count
            assert len(scene._detail_actors) == 6
            assert scene._detail_renderer.GetViewProps().GetNumberOfItems() == 6

        scene.apply_theme("dark")
        assert scene._detail_renderer.GetDraw() == 1
        scene.update_geometry(InstrumentGeometry(diffraction_enabled=False))
        assert scene._detail_renderer.GetDraw() == 0
        assert scene._detail_renderer.GetViewProps().GetNumberOfItems() == 0
        scene.update_geometry(InstrumentGeometry(diffraction_enabled=True))
        assert scene._detail_renderer.GetDraw() == 1
        assert scene._detail_renderer.GetViewProps().GetNumberOfItems() == 6
    finally:
        if scene is not None:
            scene.finalize()
        render_window.Finalize()
