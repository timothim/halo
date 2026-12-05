"""Reference module ``base_ordinals``: Base positional notation, digit sums, English ordinals, and pandigital checks.
Drafted by deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from types import MappingProxyType
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""Base positional notation, digit sums, English ordinals, and pandigital checks.

This module represents integers in positional notation for bases 2 through 36.
The 36 glyphs are the ASCII digits "0" through "9" with values 0 through 9, and
the ASCII letters "a" through "z" (case-insensitive) with values 10 through 35.
Every function that expects a base accepts only an int in that range and raises
ValueError otherwise. No prefix or suffix is ever added or accepted.
"""

_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def _check_base(base):
    """Raise TypeError or ValueError if base is not a usable integer base."""
    if not isinstance(base, int):
        raise TypeError(f"base must be an int, got {type(base).__name__}")
    if base < 2 or base > 36:
        raise ValueError(f"base must be between 2 and 36, got {base}")
    return base


def _check_number(number):
    """Raise TypeError if number is not an int."""
    if not isinstance(number, int):
        raise TypeError(f"number must be an int, got {type(number).__name__}")
    return number


def _digit_value(char):
    """Return the value of one case-insensitive digit glyph."""
    glyph = char.lower()
    if glyph not in _DIGITS:
        raise ValueError(f"invalid digit character {char!r}")
    return _DIGITS.index(glyph)


def _parse_digits(text, base):
    """Validate text and base, returning a list of the digit values in text."""
    _check_base(base)
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not text:
        raise ValueError("an empty text does not contain any digits")
    values = []
    for char in text:
        value = _digit_value(char)
        if value >= base:
            raise ValueError(
                f"digit {char!r} has value {value}, which is too large for base {base}"
            )
        values.append(value)
    return values


def to_base(number, base):
    """Return the positional notation of number in base.

    number must be a non-negative int and base an int from 2 through 36.
    The result uses the lowercase digit glyphs from _DIGITS. Zero gives "0";
    numbers larger than zero have no leading zeros.
    Raises TypeError if number or base is not an int, ValueError if base is
    outside 2..36, and ValueError if number is negative.
    """
    _check_base(base)
    _check_number(number)
    if number < 0:
        raise ValueError(f"number cannot be negative: {number}")
    if number == 0:
        return "0"
    parts = []
    while number:
        number, remainder = divmod(number, base)
        parts.append(_DIGITS[remainder])
    return "".join(reversed(parts))


def from_base(text, base):
    """Return the integer denoted by text in base.

    text must be a str and base an int from 2 through 36. Letters in text are
    case-insensitive. Leading zeros are allowed. Whitespace, signs, and prefixes
    are not allowed, and an empty text is invalid.
    Raises TypeError if text is not a str or base is not an int, and ValueError
    if base is outside 2..36 or text contains a character outside the 36 glyphs
    or a digit whose value is at least base.
    """
    values = _parse_digits(text, base)
    total = 0
    for value in values:
        total = total * base + value
    return total


def digit_sum(text, base):
    """Return the sum of the digit values in text written in base.

    text must be a str and base an int from 2 through 36. Letters in text are
    case-insensitive. Leading zeros are counted as 0 and therefore do not change
    the sum. The same text validity rules as from_base apply.
    Raises TypeError or ValueError exactly as from_base does for an invalid
    type, base outside 2..36, empty text, invalid character, or digit too large.
    """
    values = _parse_digits(text, base)
    return sum(values)


def ordinal(number):
    """Return the English ordinal form of an integer.

    The result is the decimal representation of number followed by the suffix
    determined by the decimal digits of its absolute value. The suffixes are:
    "st" for a last digit 1, "nd" for 2, "rd" for 3, and "th" for all other
    digits, except that numbers whose last two digits are 11, 12, or 13 always
    take "th". Negative numbers keep their minus sign before the digits.
    Examples: 0 -> "0th", 1 -> "1st", 2 -> "2nd", 3 -> "3rd", 11 -> "11th",
    21 -> "21st", 112 -> "112th", -1 -> "-1st".
    Raises TypeError if number is not an int.
    """
    _check_number(number)
    magnitude = abs(number)
    last_two = magnitude % 100
    if last_two in (11, 12, 13):
        suffix = "th"
    elif magnitude % 10 == 1:
        suffix = "st"
    elif magnitude % 10 == 2:
        suffix = "nd"
    elif magnitude % 10 == 3:
        suffix = "rd"
    else:
        suffix = "th"
    return f"{number}{suffix}"


def is_pandigital(text, base):
    """Return True if text is valid base notation and contains each digit from
    0 through base-1 at least once.

    The check is over the written text, so leading zeros count as 0 digits.
    Letters are case-insensitive. Digits may repeat. text must be a str and base
    an int from 2 through 36.
    Raises TypeError or ValueError for the same invalid inputs as from_base:
    wrong types, base outside 2..36, empty text, invalid characters, or a digit
    whose value is at least base.
    """
    values = _parse_digits(text, base)
    seen = [False] * base
    for value in values:
        seen[value] = True
    return all(seen)
'''


_DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


_BASES = tuple(range(2, 37))


_INVALID_BASES = (0, 1, 37, -1, -36)


def _base(rng: random.Random, bad: bool) -> int:
    if bad and rng.random() < 0.5:
        return rng.choice(_INVALID_BASES)
    return rng.choice(_BASES)


def _random_number(rng: random.Random, base: int) -> int:
    if rng.random() < 0.12:
        return 0
    boundaries = (1, base - 1, base, base + 1, base * base - 1, base * base)
    if rng.random() < 0.35:
        return rng.choice(boundaries)
    digits = rng.randint(1, 5)
    return rng.randrange(0, base**digits + 1)


def _valid_text(rng: random.Random, base: int) -> str:
    length = rng.randint(1, 8)
    chars = []
    for _ in range(length):
        value = rng.randrange(base)
        glyph = _DIGITS[value]
        if value >= 10 and rng.random() < 0.35:
            glyph = glyph.upper()
        chars.append(glyph)
    if length > 1 and rng.random() < 0.4:
        chars[0] = "0"
    return "".join(chars)


def _bad_text(rng: random.Random, base: int) -> str:
    roll = rng.random()
    if roll < 0.2:
        return ""
    if roll < 0.4:
        return rng.choice((" ", "\t", "+", "-", "!")) + _valid_text(rng, base)
    text = _valid_text(rng, base)
    if base <= 35:
        return text + _DIGITS[base]
    return text + rng.choice(("!", " ", ":", "@"))


def _text_and_base(rng: random.Random, bad: bool) -> tuple:
    base = _base(rng, bad)
    if base not in _BASES:
        return (rng.choice(("", "0", "a", "!")), base)
    if bad:
        return (_bad_text(rng, base), base)
    return (_valid_text(rng, base), base)


def _draw_to_base(rng: random.Random, bad: bool) -> tuple:
    if bad:
        if rng.random() < 0.55:
            base = rng.choice(_INVALID_BASES)
            number = rng.randint(0, 100)
        else:
            base = rng.choice(_BASES)
            number = rng.choice((-1, -base, -100, -1000))
        return (number, base)
    base = rng.choice(_BASES)
    return (_random_number(rng, base), base)


def _draw_text_base(rng: random.Random, bad: bool) -> tuple:
    return _text_and_base(rng, bad)


def _draw_is_pandigital(rng: random.Random, bad: bool) -> tuple:
    if bad:
        return _text_and_base(rng, True)
    if rng.random() < 0.45:
        base = rng.choice(_BASES)
        chars = []
        for value in range(base):
            glyph = _DIGITS[value]
            if value >= 10 and rng.random() < 0.3:
                glyph = glyph.upper()
            chars.append(glyph)
        for _ in range(rng.randint(0, 7)):
            value = rng.randrange(base)
            glyph = _DIGITS[value]
            if value >= 10 and rng.random() < 0.3:
                glyph = glyph.upper()
            chars.append(glyph)
        rng.shuffle(chars)
        return ("".join(chars), base)
    return _text_and_base(rng, False)


def _draw_ordinal(rng: random.Random, bad: bool) -> tuple:
    choices = (
        0,
        1,
        2,
        3,
        4,
        11,
        12,
        13,
        21,
        22,
        23,
        101,
        111,
        112,
        113,
        121,
        -1,
        -2,
        -3,
        -11,
        -12,
        -13,
        -21,
        -101,
        -111,
    )
    number = rng.randint(-200, 200) if rng.random() < 0.35 else rng.choice(choices)
    return (number,)


_DRAWERS = MappingProxyType(
    {
        "to_base": _draw_to_base,
        "from_base": _draw_text_base,
        "digit_sum": _draw_text_base,
        "ordinal": _draw_ordinal,
        "is_pandigital": _draw_is_pandigital,
    }
)


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    bad = rng.random() < 0.13
    return (function, _DRAWERS[function](rng, bad))


MODULE = ReferenceModule(
    name="base_ordinals",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("to_base", (0, 10)),
        ("to_base", (255, 16)),
        ("to_base", (-1, 10)),
        ("from_base", ("FF", 16)),
        ("from_base", ("2", 2)),
        ("digit_sum", ("ff", 16)),
        ("digit_sum", ("0011", 2)),
        ("ordinal", (11,)),
        ("ordinal", (21,)),
        ("ordinal", (-1,)),
        ("is_pandigital", ("102", 3)),
        ("is_pandigital", ("12", 3)),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
