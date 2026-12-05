"""Reference module ``factorial_base``: Factorial-base codes for non-negative integers. Drafted by
deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""Factorial-base codes for non-negative integers.

A factorial code represents an integer n >= 0 as digits d_k ... d_1, most significant digit
first, separated by colons, where n = d_1*1! + d_2*2! + ... + d_k*k! and 0 <= d_i <= i.  Thus
the rightmost digit is 0 or 1, the next is 0 to 2, and so on.  A code is valid when it contains
only ASCII digits and colons, has no empty group, and each digit group is within the limit for
its position from the right.  Leading zeros inside a group and leading all-zero groups are
allowed in input; encode_factorial writes the canonical form with neither.
"""

import math


def _check_code_text(code):
    """Return a list of digit values, least significant first, or raise ValueError."""
    if not isinstance(code, str) or code == "":
        raise ValueError("a factorial code must be a non-empty string")
    if any(char not in "0123456789:" for char in code):
        raise ValueError(f"invalid factorial code {code!r}: only ASCII digits and ':' are allowed")
    groups = code.split(":")
    if any(group == "" for group in groups):
        raise ValueError(f"invalid factorial code {code!r}: empty digit group")
    values = []
    for index_from_right, group in enumerate(reversed(groups)):
        value = int(group)
        if value > index_from_right + 1:
            raise ValueError(
                f"invalid factorial code {code!r}: digit {value} at position "
                f"{index_from_right + 1} exceeds its maximum {index_from_right + 1}"
            )
        values.append(value)
    return values


def encode_factorial(n):
    """Return the canonical factorial code for the non-negative integer n.

    The canonical form has no leading all-zero groups and no leading zeros inside a group.
    For example:
      encode_factorial(0)  -> "0"
      encode_factorial(1)  -> "1"
      encode_factorial(2)  -> "1:0"
      encode_factorial(4)  -> "2:0"
      encode_factorial(6)  -> "1:0:0"
      encode_factorial(23) -> "3:2:1"
    Raises ValueError when n is negative.
    """
    if n < 0:
        raise ValueError(f"cannot encode a negative integer: {n}")
    if n == 0:
        return "0"
    digits = []
    divisor = 2
    while n > 0:
        n, digit = divmod(n, divisor)
        digits.append(str(digit))
        divisor += 1
    return ":".join(reversed(digits))


def decode_factorial(code):
    """Return the integer represented by the factorial code text.

    Groups are separated by single colons.  A group may contain leading zeros; its value is its
    ordinary decimal value.  The group at distance i from the right (so i=0 for the rightmost
    group) must be between 0 and i+1 inclusive.  Its place value is (i+1)!.
    Raises ValueError when the text is not a valid factorial code.
    """
    values = _check_code_text(code)
    total = 0
    for index, value in enumerate(values):
        total += value * math.factorial(index + 1)
    return total


def is_valid_factorial(code):
    """Return True when code is a valid factorial code, and False otherwise.

    The validity rules are exactly those under which decode_factorial succeeds.  A non-string
    code also gives False.  This function raises no exceptions.
    """
    try:
        _check_code_text(code)
        return True
    except ValueError:
        return False


def add_factorial_codes(first, second):
    """Return the canonical factorial code for the sum of two factorial-code texts.

    Both texts are decoded with decode_factorial.  The sum of two non-negative integers is
    non-negative, so there is always a canonical result.
    Raises ValueError when either text is malformed.
    """
    return encode_factorial(decode_factorial(first) + decode_factorial(second))


def offset_factorial_code(code, delta):
    """Return the canonical factorial code for the value of code plus delta.

    delta is an int and may be negative.  The shifted value must be non-negative; if it is
    negative, ValueError is raised.
    Raises ValueError when code is malformed, and when the shifted value would be negative.
    """
    shifted = decode_factorial(code) + delta
    if shifted < 0:
        raise ValueError(f"an offset of {delta} would give a negative integer")
    return encode_factorial(shifted)
'''


_SMALL_N = (0, 1, 2, 3, 4, 5, 6, 11, 23, 24, 25, 119, 120, 121, 719, 720, 721, 5039, 5040, 5041)


def _canonical_for(n: int) -> str:
    """Independent helper to build a canonical factorial code for a non-negative n."""
    if n == 0:
        return "0"
    digits = []
    divisor = 2
    while n > 0:
        n, digit = divmod(n, divisor)
        digits.append(str(digit))
        divisor += 1
    return ":".join(reversed(digits))


def _valid_code_value(rng: random.Random):
    """Return (valid code, decoded value) with occasional leading zero groups."""
    n = rng.choice(_SMALL_N + (rng.randint(0, 20000),))
    code = _canonical_for(n)
    if rng.random() < 0.25:
        code = "0:" * rng.randint(1, 3) + code
    return code, n


def _invalid_code(rng: random.Random) -> str:
    """Return a string that is not a valid factorial code."""
    return rng.choice(
        (
            "",
            ":",
            "::",
            "1:2:",
            ":1",
            "1::2",
            " 1:2",
            "1:2 ",
            "1a:2",
            "1:2.0",
            "1:-2",
            "2",
            "3",
            "3:0",
            "4:0:0",
            "0:3:0",
        )
    )


def _draw_encode(rng: random.Random, bad: bool) -> tuple:
    if bad:
        return (rng.choice((-1, -2, -10)),)
    n = rng.choice(_SMALL_N) if rng.random() < 0.45 else rng.randint(0, 50000)
    return (n,)


def _draw_decode(rng: random.Random, bad: bool) -> tuple:
    return (_invalid_code(rng) if bad else _valid_code_value(rng)[0],)


def _draw_is_valid(rng: random.Random, bad: bool) -> tuple:
    return (_invalid_code(rng) if bad else _valid_code_value(rng)[0],)


def _draw_add(rng: random.Random, bad: bool) -> tuple:
    if bad:
        if rng.random() < 0.5:
            return (_invalid_code(rng), _valid_code_value(rng)[0])
        return (_valid_code_value(rng)[0], _invalid_code(rng))
    return (_valid_code_value(rng)[0], _valid_code_value(rng)[0])


def _draw_offset(rng: random.Random, bad: bool) -> tuple:
    if bad:
        if rng.random() < 0.3:
            return (_invalid_code(rng), rng.randint(-5, 5))
        n = rng.choice((0, 1, 2))
        code = _canonical_for(n)
        if rng.random() < 0.25:
            code = "0:" * rng.randint(1, 2) + code
        delta = -n - rng.randint(1, 5)
        return (code, delta)
    code, n = _valid_code_value(rng)
    delta = rng.randint(-n, 20 + rng.randint(0, 20))
    return (code, delta)


_DRAWERS = {
    "encode_factorial": _draw_encode,
    "decode_factorial": _draw_decode,
    "is_valid_factorial": _draw_is_valid,
    "add_factorial_codes": _draw_add,
    "offset_factorial_code": _draw_offset,
}


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    return (function, _DRAWERS[function](rng, rng.random() < 0.14))


MODULE = ReferenceModule(
    name="factorial_base",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("encode_factorial", (0,)),
        ("encode_factorial", (23,)),
        ("encode_factorial", (6,)),
        ("decode_factorial", ("1:0",)),
        ("decode_factorial", ("0:1",)),
        ("decode_factorial", ("2",)),
        ("decode_factorial", ("3:0",)),
        ("is_valid_factorial", ("0:1",)),
        ("add_factorial_codes", ("1", "1")),
        ("offset_factorial_code", ("3:2:1", 1)),
        ("offset_factorial_code", ("1", -1)),
        ("offset_factorial_code", ("0", -1)),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
