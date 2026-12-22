from __future__ import annotations

import ast
from pathlib import Path

from roc_mcs.diffraction_geometry.instrument_kinematics import InstrumentGeometry

ROOT = Path(__file__).resolve().parents[3]
PLOTTING = ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "plotting.py"
SETTINGS = ROOT / "src" / "roc_mcs" / "gui" / "components" / "settings_dialog.py"
RING_PREVIEW = ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "ring_profile_preview.py"
SUPPORT_PREVIEW = ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics" / "support_plan_preview.py"


def test_exact_optical_context_is_shared_and_invalidated_by_any_model_change(monkeypatch, request):
    from roc_mcs.gui.instrument_kinematics import plotting

    plotting._clear_optical_render_cache()
    request.addfinalizer(plotting._clear_optical_render_cache)
    geometry = InstrumentGeometry(monochromator_enabled=True)
    # The cache contract is under test here, not the optional external xraylib
    # integration; bypass model validation and provide deterministic stand-ins.
    monkeypatch.setattr(geometry, "validate", lambda: None)
    calls = {"trace": 0, "envelope": 0}
    trace = object()
    envelope = object()

    def build_trace(_geometry):
        calls["trace"] += 1
        return trace

    def build_envelope(_geometry, received_trace):
        assert received_trace is trace
        calls["envelope"] += 1
        return envelope

    monkeypatch.setattr(plotting, "_silicon_monochromator_trace", build_trace)
    monkeypatch.setattr(plotting, "_beam_envelope_for", build_envelope)

    first = plotting._optical_render_context(geometry)
    second = plotting._optical_render_context(geometry)
    assert first is second
    assert first == (trace, envelope)
    assert calls == {"trace": 1, "envelope": 1}

    # A geometry edit changes the complete value signature: no stale optical
    # construction can be reused after source/crystal/beam/mechanical edits.
    geometry.monochromator_asymmetry_deg += 0.125
    third = plotting._optical_render_context(geometry)
    assert third == (trace, envelope)
    assert calls == {"trace": 2, "envelope": 2}


def test_settings_wheel_path_is_dependency_scoped_and_uses_queued_qt_updates():
    settings_source = SETTINGS.read_text(encoding="utf-8")
    ring_source = RING_PREVIEW.read_text(encoding="utf-8")
    support_source = SUPPORT_PREVIEW.read_text(encoding="utf-8")
    tree = ast.parse(settings_source)
    refresh = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_refresh_page_previews"
    )
    refresh_source = ast.get_source_segment(settings_source, refresh) or ""

    assert "changed_key: str | None = None" in refresh_source
    assert "changed_key not in dependencies" in refresh_source
    assert "editor.value()" in refresh_source
    assert "self.values()" in refresh_source  # fallback only for undeclared legacy previews
    assert "editor.setKeyboardTracking(False)" in settings_source
    assert "editor.setAccelerated(True)" in settings_source

    # Preview setters cache their last values/derived dimensions and schedule
    # paint via QWidget.update(), never synchronous QWidget.repaint().
    for preview_source in (ring_source, support_source):
        assert "parameter_dependencies = frozenset" in preview_source
        assert "def set_parameters(self, values" in preview_source
        assert "self.update()" in preview_source
        assert "self.repaint(" not in preview_source


def test_exact_geometry_caches_are_value_keyed_and_bounded():
    source = PLOTTING.read_text(encoding="utf-8")
    assert "_OPTICAL_CONTEXT_CACHE_MAXSIZE = 8" in source
    assert "OrderedDict" in source
    assert "_geometry_render_signature(g)" in source
    assert "while len(_OPTICAL_CONTEXT_CACHE) > _OPTICAL_CONTEXT_CACHE_MAXSIZE" in source
    assert "time.time" not in source
    assert "perf_counter" not in source


def test_diffraction_display_results_are_shared_per_full_signature_and_occluder_source(monkeypatch, request):
    from roc_mcs.gui.instrument_kinematics import plotting

    plotting._clear_optical_render_cache()
    request.addfinalizer(plotting._clear_optical_render_cache)
    geometry = InstrumentGeometry(diffraction_enabled=True)
    monkeypatch.setattr(geometry, "validate", lambda: None)
    calls = []
    domain_result = object()
    vtk_result = object()
    sections_result = object()

    def build_diffraction(_g, _trace, _envelope, occluders):
        calls.append("vtk" if occluders is not None else "domain")
        return vtk_result if occluders is not None else domain_result

    def build_sections(_g):
        calls.append("sections")
        return sections_result

    monkeypatch.setattr(plotting, "_build_current_diffracted_beam", build_diffraction)
    monkeypatch.setattr(plotting, "reflection_plane_sections", build_sections)
    opaque_mesh = (object(),)

    assert plotting._current_diffracted_beam(geometry) is domain_result
    assert plotting._current_diffracted_beam(geometry) is domain_result
    assert plotting._current_diffracted_beam(geometry, occluder_polygons=opaque_mesh) is vtk_result
    assert plotting._current_diffracted_beam(geometry, occluder_polygons=opaque_mesh) is vtk_result
    assert plotting._current_diffraction_sections(geometry) is sections_result
    assert plotting._current_diffraction_sections(geometry) is sections_result
    assert calls == ["domain", "vtk", "sections"]

    geometry.diffraction_wavelength_A += 0.001
    assert plotting._current_diffracted_beam(geometry) is domain_result
    assert plotting._current_diffraction_sections(geometry) is sections_result
    assert calls[-2:] == ["domain", "sections"]


def test_si_trace_is_reused_for_mechanical_edits_but_invalidated_by_optical_edits(monkeypatch, request):
    from roc_mcs.gui.instrument_kinematics import plotting

    plotting._clear_optical_render_cache()
    request.addfinalizer(plotting._clear_optical_render_cache)
    geometry = InstrumentGeometry(monochromator_enabled=True)
    monkeypatch.setattr(geometry, "validate", lambda: None)
    calls = {"trace": 0, "envelope": 0}

    def build_trace(_geometry):
        calls["trace"] += 1
        return object()

    def build_envelope(_geometry, trace):
        calls["envelope"] += 1
        return ("envelope", calls["envelope"], trace)

    monkeypatch.setattr(plotting, "_silicon_monochromator_trace", build_trace)
    monkeypatch.setattr(plotting, "_beam_envelope_for", build_envelope)

    first_trace, first_envelope = plotting._optical_render_context(geometry)
    geometry.omega_deg = 17.0
    second_trace, second_envelope = plotting._optical_render_context(geometry)

    # The current mechanical pose changes the finite envelope, but it does not
    # change the source/Si ray trace and therefore must not repeat Bragg work.
    assert second_trace is first_trace
    assert second_envelope != first_envelope
    assert calls == {"trace": 1, "envelope": 2}

    geometry.monochromator_asymmetry_deg += 0.125
    third_trace, _third_envelope = plotting._optical_render_context(geometry)
    assert third_trace is not first_trace
    assert calls == {"trace": 2, "envelope": 3}


def test_render_geometry_signature_includes_concrete_scalar_types(monkeypatch):
    from roc_mcs.gui.instrument_kinematics import plotting

    geometry = InstrumentGeometry()
    monkeypatch.setattr(geometry, "validate", lambda: None)
    geometry.omega_deg = 1.0
    numeric_signature = plotting._geometry_render_signature(geometry)
    geometry.omega_deg = True
    boolean_signature = plotting._geometry_render_signature(geometry)
    assert numeric_signature != boolean_signature
