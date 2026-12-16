"""Locale-independent parsing and deterministic rounding for pasted numerics.

This module intentionally has no Qt dependency so parsing rules can be tested
in headless environments and reused by other scientific editors.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import re

_NUMBER_PREFIX = re.compile(
    r"^\s*([+\-\u2212]?(?:\d[\d.,]*|[.,]\d+)(?:[eE][+\-]?\d+)?)"
    r"\s*([^\d+\-.,].*)?\s*$"
)


def pasted_unit(text: str) -> str | None:
    """Return a recognized trailing unit token, or ``None`` for a bare number."""
    if not isinstance(text, str):
        return None
    value = text.strip().replace("\u2212", "-").replace("\u00a0", " ").replace("\u202f", " ")
    match = _NUMBER_PREFIX.fullmatch(value)
    if match is None:
        return None
    suffix = (match.group(2) or "").strip().casefold()
    return suffix or None


def normalize_unit(value: str) -> str:
    """Normalize common English/Russian unit labels for strict paste matching."""
    unit = str(value).strip().casefold()
    aliases = {
        "mm": "length-mm", "мм": "length-mm",
        "cm": "length-cm", "m": "length-m",
        "um": "length-um", "µm": "length-um", "μm": "length-um",
        "nm": "length-nm",
        "å": "wavelength-a", "angstrom": "wavelength-a", "angstroms": "wavelength-a",
        "°": "angle-deg", "deg": "angle-deg",
        "rad": "angle-rad", "mrad": "angle-mrad", "мрад": "angle-mrad",
        "px": "pixel", "kev": "energy-kev", "ev": "energy-ev", "%": "percent",
    }
    if unit not in aliases:
        raise ValueError(f"Неизвестный суффикс или лишний текст: {unit!r}")
    return aliases[unit]


def parse_pasted_decimal(text: str) -> Decimal:
    """Parse a pasted scalar using either decimal comma or decimal point.

    A single trailing unit token is tolerated (for example ``0,125 mm`` or
    ``−2.5°``). Thousands grouping is accepted only when unambiguous.
    Ambiguous/malformed text raises ``ValueError`` instead of guessing.
    """
    if not isinstance(text, str):
        raise ValueError("Ожидалась текстовая запись числа")
    value = text.strip().replace("\u2212", "-").replace("\u00a0", " ").replace("\u202f", " ")
    match = _NUMBER_PREFIX.fullmatch(value)
    if match is None:
        raise ValueError("В буфере обмена нет однозначного числового значения")
    token = match.group(1).replace(" ", "")
    suffix = (match.group(2) or "").strip().casefold()
    if suffix:
        normalize_unit(suffix)
    # Exponent belongs to the numeric token and must be retained verbatim.
    if "e" in token.lower():
        mantissa, exponent = re.split("[eE]", token, maxsplit=1)
        exponent = "e" + exponent
    else:
        mantissa, exponent = token, ""

    if "," in mantissa and "." in mantissa:
        decimal_separator = "," if mantissa.rfind(",") > mantissa.rfind(".") else "."
        grouping_separator = "." if decimal_separator == "," else ","
        integer_part, fractional_part = mantissa.rsplit(decimal_separator, 1)
        groups = integer_part.split(grouping_separator)
        if (not fractional_part.isdigit()
                or not groups[0].lstrip("+-").isdigit()
                or not 1 <= len(groups[0].lstrip("+-")) <= 3
                or any(len(group) != 3 or not group.isdigit() for group in groups[1:])):
            raise ValueError("Разделители тысяч и дробной части записаны неоднозначно")
        normalized = "".join(groups) + "." + fractional_part
    elif "," in mantissa or "." in mantissa:
        separator = "," if "," in mantissa else "."
        if mantissa.count(separator) > 1:
            groups = mantissa.split(separator)
            if (1 <= len(groups[0].lstrip("+-")) <= 3
                    and all(len(group) == 3 and group.isdigit() for group in groups[1:])):
                normalized = "".join(groups)
            else:
                raise ValueError("Число содержит несколько десятичных разделителей")
        else:
            normalized = mantissa.replace(separator, ".")
    else:
        normalized = mantissa

    try:
        parsed = Decimal(normalized + exponent)
    except InvalidOperation as exc:
        raise ValueError("Не удалось разобрать числовое значение") from exc
    if not parsed.is_finite():
        raise ValueError("Число должно быть конечным")
    return parsed


def parse_pasted_integer(text: str) -> int:
    """Parse an integer; reject fractional values rather than rounding them."""
    value = parse_pasted_decimal(text)
    if value != value.to_integral_value():
        raise ValueError("Для целочисленного поля требуется целое число")
    return int(value)


def round_decimal(value: Decimal | float | int, decimals: int) -> Decimal:
    """Round half away from zero to a fixed number of decimal places."""
    places = int(decimals)
    if places < 0 or places > 15:
        raise ValueError("Число знаков после запятой должно быть от 0 до 15")
    number = value if isinstance(value, Decimal) else Decimal(str(value))
    quantum = Decimal(1).scaleb(-places)
    rounded = number.quantize(quantum, rounding=ROUND_HALF_UP)
    return abs(rounded) if rounded == 0 else rounded
