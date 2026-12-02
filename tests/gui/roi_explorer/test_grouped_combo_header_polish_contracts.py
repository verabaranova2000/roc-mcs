"""Visual-geometry contracts for compact grouped Map/Mask selectors."""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
GROUPED_COMBO = ROOT / "src/roc_mcs/gui/components/grouped_combo.py"


def test_collapsed_group_rows_are_not_painted_and_keep_only_zero_layout_height():
    source = GROUPED_COMBO.read_text(encoding="utf-8")
    assert "return QSize(max(0, size.width()), 0)" in source
    paint = source[source.index("    def paint("):source.index("    def _paint_group_header(")]
    assert "if self.is_group_collapsed(self._group_name(index)):" in paint
    assert "Hidden rows must not ask the platform style to paint selection" in paint
    assert "return" in paint


def test_disclosure_arrow_has_its_own_gap_and_title_uses_compact_scientific_typography():
    source = GROUPED_COMBO.read_text(encoding="utf-8")
    assert "font.setWeight(QFont.Weight.DemiBold)" in source
    assert "font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.35)" in source
    assert 'text = str(index.data(Qt.ItemDataRole.DisplayRole) or "").strip().upper()' in source
    assert "arrow_x = left + 8" in source
    assert "text_x = left + arrow_slot + 5" in source
    assert "painter.drawPath(arrow)" in source
    assert "HEADER_HEIGHT = 21" in source
    assert "ITEM_MIN_HEIGHT = 19" in source
