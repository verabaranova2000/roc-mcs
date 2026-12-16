from decimal import Decimal

import pytest

from roc_mcs.gui.components.numeric_input import (
    normalize_unit, parse_pasted_decimal, parse_pasted_integer, pasted_unit, round_decimal,
)


@pytest.mark.parametrize(("source", "expected"), [
    ("0.000", Decimal("0.000")),
    ("0,000", Decimal("0.000")),
    ("-1.23e-4", Decimal("-0.000123")),
    ("12,5 mm", Decimal("12.5")),
    ("−0,125°", Decimal("-0.125")),
    ("1,234.56", Decimal("1234.56")),
    ("1.234,56", Decimal("1234.56")),
    ("1,234,567", Decimal("1234567")),
])
def test_parse_decimal_comma_point_exponent_units_and_grouping(source, expected):
    assert parse_pasted_decimal(source) == expected


@pytest.mark.parametrize("source", ["", "abc", "1,2,3", "1.234.56", "NaN", "inf", "1e", "12 mm 34"])
def test_parse_decimal_rejects_ambiguous_or_nonfinite_input(source):
    with pytest.raises(ValueError):
        parse_pasted_decimal(source)


def test_integer_parser_rejects_fractional_values_instead_of_silently_rounding():
    assert parse_pasted_integer("003") == 3
    assert parse_pasted_integer("2,0") == 2
    with pytest.raises(ValueError, match="целое"):
        parse_pasted_integer("1.2")


def test_decimal_rounding_is_half_up_and_normalizes_negative_zero():
    assert round_decimal(Decimal("1.2345"), 3) == Decimal("1.235")
    assert round_decimal(Decimal("-1.2345"), 3) == Decimal("-1.235")
    assert round_decimal(Decimal("-0.0004"), 3) == Decimal("0.000")


def test_trailing_units_are_recognized_for_strict_target_field_matching():
    assert pasted_unit("12,5 мм") == "мм"
    assert normalize_unit("мм") == normalize_unit("mm")
    assert normalize_unit("°") == normalize_unit("deg")
    assert normalize_unit("мрад") == normalize_unit("mrad")
    assert pasted_unit("12.5") is None


def test_russian_milliradian_suffix_matches_instrument_spinbox_units():
    assert pasted_unit("0,125 мрад") == "мрад"
    assert normalize_unit(pasted_unit("0.125 мрад")) == normalize_unit("mrad")
