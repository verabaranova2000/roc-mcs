from __future__ import annotations

from pathlib import Path
import re


def _overlay_root() -> Path:
    return Path(__file__).resolve().parents[2]


def test_standalone_launcher_calls_only_the_new_entrypoint():
    root = _overlay_root()
    bat = (root / "launch_self_aligning_platen_gui.bat").read_text(encoding="utf-8")
    normalized = bat.lower().replace("/", "\\")

    assert r"tools\launch_self_aligning_platen_gui.py" in normalized
    assert "launch_crystal_mechanics_gui" not in normalized
    assert "crystal_mechanics" not in normalized


def test_standalone_entrypoint_does_not_open_or_patch_the_original_application():
    root = _overlay_root()
    entry = (root / "tools" / "launch_self_aligning_platen_gui.py").read_text(encoding="utf-8")
    window = (root / "src" / "roc_mcs" / "gui" / "self_aligning_platen" / "window.py").read_text(encoding="utf-8")

    assert "roc_mcs.gui.self_aligning_platen.window" in entry
    assert "roc_mcs.gui.crystal_mechanics" not in window
    assert "launch_crystal_mechanics_gui" not in entry
    assert "launch_crystal_mechanics_gui" not in window


def test_mdi_layout_has_an_independent_persisted_settings_scope():
    root = _overlay_root()
    workspace = (root / "src" / "roc_mcs" / "gui" / "self_aligning_platen" / "workspace.py").read_text(encoding="utf-8")
    match = re.search(r"InstrumentMdiArea\(self,\s*settings_scope=\"([^\"]+)\"\)", workspace)

    assert match is not None
    assert match.group(1) == "self_aligning_platen_mdi_v1"


def test_existing_crystal_mechanics_launcher_is_not_modified_for_this_app():
    root = _overlay_root()
    old_launcher = root / "launch_crystal_mechanics_gui.bat"
    if old_launcher.exists():
        content = old_launcher.read_text(encoding="utf-8").lower()
        assert "self_aligning_platen" not in content
        assert "launch_self_aligning_platen_gui" not in content

    old_entry = root / "tools" / "launch_crystal_mechanics_gui.py"
    if old_entry.exists():
        content = old_entry.read_text(encoding="utf-8").lower()
        assert "self_aligning_platen" not in content


def test_window_loads_dataclass_defaults_into_spinboxes_before_first_calculation():
    root = _overlay_root()
    source = (root / "src" / "roc_mcs" / "gui" / "self_aligning_platen" / "window.py").read_text(encoding="utf-8")
    defaults = source.index("self._write_parameters(default_parameters())")
    first_calculation = source.index("self._calculate_now()", defaults)
    assert defaults < first_calculation


def test_window_reports_invalid_bearing_dimensions_in_russian_with_actual_values():
    root = _overlay_root()
    source = (root / "src" / "roc_mcs" / "gui" / "self_aligning_platen" / "window.py").read_text(encoding="utf-8")
    assert "Наружный диаметр D" in source
    assert "bearing_bore_mm" in source
    assert "bearing_outer_diameter_mm" in source

