from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src" / "roc_mcs" / "gui" / "instrument_kinematics"
ICONS = ROOT / "src" / "roc_mcs" / "gui" / "resources" / "icons"


def _source(relative: str) -> str:
    return (SRC / relative).read_text(encoding="utf-8")


def test_scans_capture_is_wired_to_the_3d_tools_and_workspace():
    tools = _source("tools_widget.py")
    workspace = _source("workspace.py")
    window = _source("window.py")

    assert "scan_capture_requested = pyqtSignal()" in tools
    assert '"scan_capture.svg"' in tools
    assert "capture_scan_button.clicked.connect(self.scan_capture_requested.emit)" in tools
    assert "scan_capture_requested = pyqtSignal()" in workspace
    assert "tools.scan_capture_requested.connect(self.scan_capture_requested.emit)" in workspace
    assert "self.workspace.scan_capture_requested.connect(self._capture_detector_scan)" in window
    assert "capture_detector_snapshot(" in window
    assert "self.scan_session.add(snapshot)" in window


def test_scans_panel_is_bottom_splitter_not_a_fifth_mdi_window():
    workspace = _source("workspace.py")
    assert "QSplitter(Qt.Orientation.Vertical" in workspace
    assert "ScanFilmstripWidget" in workspace
    assert "self.content_splitter.addWidget(self.mdi_area)" in workspace
    assert "self.content_splitter.addWidget(self.scans_panel)" in workspace
    # Detector is a fifth MDI view; the Scans filmstrip remains a separate splitter child.
    assert 'PANEL_ORDER = ("a", "b", "c", "d", "e")' in workspace


def test_session_restore_uses_existing_transactional_model_setter():
    window = _source("window.py")
    method = window.split("def _restore_detector_scan", 1)[1].split("def _settings_dialog_value_keys", 1)[0]
    assert "geometry_from_mapping(snapshot.configuration)" in method
    assert "self._set_model(candidate)" in method
    assert "Текущая геометрия оставлена без изменений" in method


def test_manager_and_z_alignment_controls_are_present_and_scientifically_labelled():
    widgets = _source("scan_widgets.py")
    session = (SRC / "scan_session.py").read_text(encoding="utf-8")
    assert "class ScanManagerDialog" in widgets
    assert "Сохранить…" in widgets and "Импорт…" in widgets
    assert "Восстановить конфигурацию" in widgets
    assert "class _ZAlignedView" in widgets
    assert "snapshot.detector_z_max_mm" in widgets
    assert "повтор" in widgets.lower() or "поряд" in widgets.lower()
    assert "detector_z_min_mm" in session and "detector_z_max_mm" in session
    assert "геометрическую карту" in widgets
    assert "не измеренная RCI-топограмма" in widgets


def test_all_scan_icons_are_packaged():
    for name in (
        "scan_capture.svg", "scan_manager.svg", "scan_filmstrip.svg", "scan_z_align.svg",
    ):
        icon = ICONS / name
        assert icon.is_file(), name
        assert "<svg" in icon.read_text(encoding="utf-8")



def test_filmstrip_cards_append_left_to_right_without_stretch_or_reversal():
    widgets = _source("scan_widgets.py")
    assert "self.cards_layout.addWidget(card)" in widgets
    assert "self.cards_layout.insertWidget(max(0, self.cards_layout.count()-1)" not in widgets
    assert "self.cards_layout.addStretch(1)" not in widgets
    assert "self.cards_layout.setAlignment(Qt.AlignmentFlag.AlignLeft" in widgets
    assert "SCAN_FILMSTRIP_CARD_GAP_PX = 2" in widgets


def test_scan_cards_fill_image_width_and_use_beam_side_orientation():
    widgets = _source("scan_widgets.py")
    session = (SRC / "scan_session.py").read_text(encoding="utf-8")
    assert "SCAN_CARD_WIDTH_PX = 146" in widgets
    assert "SCAN_CARD_PREVIEW_PX = 140" in widgets
    assert "layout.setContentsMargins(2, 2, 2, 2)" in widgets
    assert "orient_detector_mask_for_beam_side_view(snapshot.image)" in widgets
    assert "np.fliplr(values)" in session
    assert '"detector_view_orientation": "mirror_columns_viewed_from_incident_beam_side"' in session
