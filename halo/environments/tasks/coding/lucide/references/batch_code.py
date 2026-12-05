"""Reference module ``batch_code``: laboratory sample batch codes of a site prefix, a serial number, a year and a
check character. Drafted by deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""Laboratory sample batch codes: a short code that identifies a sample by site
prefix, serial number, year, and a computed check character.

A batch code is exactly the groups PP-NNNN-YY-C separated by hyphens, where PP
is two letters A-Z, NNNN is a four-digit serial number 0000 through 9999, YY
is a two-digit year 00 through 99, and C is one check character from the
characters 0-9 and A-Z.  The check character is computed from the eight body
characters, PP + NNNN + YY, by the rule described in check_character.

Readers that take a complete code accept upper- and lower-case letters and
normalise them to upper case internally.  The canonical written form, produced
by format_code and next_code, uses upper case everywhere.
"""

import string as _string

_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _check_prefix(prefix):
    """Return prefix upper-cased, or raise ValueError."""
    if not isinstance(prefix, str):
        raise ValueError(f"prefix must be a string, got {type(prefix).__name__}")
    if len(prefix) != 2 or any(char not in _string.ascii_letters for char in prefix):
        raise ValueError(f"prefix must be exactly two ASCII letters, got {prefix!r}")
    return prefix.upper()


def _check_int(value, low, high, name):
    """Return value as an int, or raise ValueError."""
    if isinstance(value, bool) or not isinstance(value, int) or value < low or value > high:
        raise ValueError(f"{name} must be an int from {low} to {high}, got {value!r}")
    return value


def _body_check(prefix, serial, year):
    """Return the check character for an already validated body.

    The body is the eight characters prefix + serial (4 digits, zero padded)
    + year (2 digits, zero padded).
    """
    body = prefix + f"{serial:04d}" + f"{year:02d}"
    total = 0
    for index, char in enumerate(body):
        if "0" <= char <= "9":
            value = ord(char) - 48
        else:
            value = ord(char) - 65 + 10
        total += value * (index + 1)
    return _ALPHABET[total % 36]


def check_character(prefix, serial, year):
    """Return the check character for a batch body.

    prefix must be exactly two ASCII letters A-Z or a-z; case is ignored and the
    result is always upper case.  serial must be an int from 0 to 9999
    inclusive.  year must be an int from 0 to 99 inclusive.  Boolean values are
    not accepted as serial or year.

    The eight body characters are the upper-case prefix, the serial written as
    exactly four decimal digits with leading zeros, and the year written as
    exactly two decimal digits with a leading zero.  Each body character is
    given a value: "0" -> 0, "1" -> 1, ..., "9" -> 9, "A" -> 10, "B" -> 11,
    ..., "Z" -> 35.  With body characters c0 c1 ... c7 from left to right, the
    checksum is the sum over each c_i of value(c_i) * (i + 1).  The returned
    character is checksum modulo 36, in the table 0-9 then A-Z.

    Raises ValueError when prefix, serial, or year does not satisfy the rules
    above, including when an argument has the wrong type.
    """
    prefix = _check_prefix(prefix)
    serial = _check_int(serial, 0, 9999, "serial")
    year = _check_int(year, 0, 99, "year")
    return _body_check(prefix, serial, year)


def is_valid_code(text):
    """Return True when text is a valid batch code, and False otherwise.

    text is valid exactly when all of these hold:
      - it is a str, never any other type;
      - it has length 12;
      - positions 2, 7, and 10 are hyphens, and there are no other hyphens;
      - characters 0-1 are two ASCII letters A-Z or a-z;
      - characters 3-6 are four decimal digits, so "1" is not accepted as
        the serial even when its numeric value is 1;
      - characters 8-9 are two decimal digits;
      - character 11 is one of 0-9, A-Z, or a-z;
      - after case folding, character 11 equals check_character(prefix, serial,
        year), where prefix, serial, and year are the parsed groups.

    The check character is case-insensitive; lower-case letters are folded to
    upper case before comparison.  Any other input returns False, including
    non-string input; this function does not raise.
    """
    if not isinstance(text, str):
        return False
    if len(text) != 12:
        return False
    if text[2] != "-" or text[7] != "-" or text[10] != "-":
        return False

    prefix = text[0:2]
    serial_text = text[3:7]
    year_text = text[8:10]
    check_text = text[11]

    if any(char not in _string.ascii_letters for char in prefix):
        return False
    if any(char not in "0123456789" for char in serial_text):
        return False
    if any(char not in "0123456789" for char in year_text):
        return False

    folded_check = check_text.upper() if check_text.isalpha() else check_text
    if folded_check not in _ALPHABET:
        return False

    try:
        expected = check_character(prefix, int(serial_text), int(year_text))
    except ValueError:
        return False
    return folded_check == expected


def parse_code(text):
    """Return the groups of a valid batch code as a dict.

    text is read exactly as in is_valid_code: case is ignored for letters,
    widths are exact, and the check character must match the body.  When text
    is valid, the returned dict has four keys:
      "prefix": the two-letter prefix, upper case, as a str;
      "serial": the serial number as an int;
      "year": the year as an int;
      "check": the check character, upper case, as a str.

    Raises ValueError when text is not a valid batch code, including when text
    is not a str.
    """
    if not is_valid_code(text):
        raise ValueError(f"invalid batch code: {text!r}")
    return {
        "prefix": text[0:2].upper(),
        "serial": int(text[3:7]),
        "year": int(text[8:10]),
        "check": text[11].upper(),
    }


def format_code(prefix, serial, year):
    """Return the canonical batch code for the supplied body.

    The body arguments are those accepted by check_character, and this function
    raises ValueError under exactly the same conditions.  The returned string
    has the form PP-NNNN-YY-C: the upper-case prefix, the serial as four digits
    with leading zeros, the year as two digits with a leading zero, and the
    computed check character.  For example, format_code("ab", 1, 23) returns
    "AB-0001-23-4".
    """
    prefix = _check_prefix(prefix)
    serial = _check_int(serial, 0, 9999, "serial")
    year = _check_int(year, 0, 99, "year")
    check = _body_check(prefix, serial, year)
    return f"{prefix}-{serial:04d}-{year:02d}-{check}"


def next_code(text):
    """Return the canonical code immediately after text in serial order.

    text is accepted in the same way as in is_valid_code.  The prefix and year
    stay unchanged.  The serial number is incremented by 1, wrapping from 9999
    to 0.  The check character is recomputed for the new serial, and the
    canonical upper-case form is returned.

    Raises ValueError when text is not a valid batch code.  Example:
    next_code("AB-9999-23-G") returns "AB-0000-23-Y".
    """
    if not is_valid_code(text):
        raise ValueError(f"invalid batch code: {text!r}")
    prefix = text[0:2].upper()
    serial = int(text[3:7])
    year = int(text[8:10])
    new_serial = (serial + 1) % 10000
    return format_code(prefix, new_serial, year)
'''


_GEN_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


_SERIAL_BOUNDARIES = (0, 1, 9, 10, 999, 1000, 9998, 9999)


_YEAR_BOUNDARIES = (0, 1, 9, 10, 99)


_PREFIX_CHOICES = ("AA", "AZ", "ZZ", "ab", "aB", "zy")


def _rand_prefix(rng: random.Random) -> str:
    if rng.random() < 0.3:
        return rng.choice(_PREFIX_CHOICES)
    prefix = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(2))
    if rng.random() < 0.25:
        prefix = prefix.lower()
    return prefix


def _rand_serial(rng: random.Random) -> int:
    if rng.random() < 0.5:
        return rng.choice(_SERIAL_BOUNDARIES)
    return rng.randint(0, 9999)


def _rand_year(rng: random.Random) -> int:
    if rng.random() < 0.5:
        return rng.choice(_YEAR_BOUNDARIES)
    return rng.randint(0, 99)


def _gen_check_char(prefix: str, serial: int, year: int) -> str:
    body = prefix.upper() + f"{serial:04d}" + f"{year:02d}"
    total = 0
    for index, char in enumerate(body):
        value = ord(char) - 48 if "0" <= char <= "9" else ord(char) - 65 + 10
        total += value * (index + 1)
    return _GEN_ALPHABET[total % 36]


def _good_body(rng: random.Random) -> tuple:
    return (_rand_prefix(rng), _rand_serial(rng), _rand_year(rng))


def _good_text(rng: random.Random) -> str:
    prefix, serial, year = _good_body(rng)
    check = _gen_check_char(prefix, serial, year)
    if rng.random() < 0.25:
        check = check.lower()
    return f"{prefix}-{serial:04d}-{year:02d}-{check}"


def _bad_body(rng: random.Random) -> tuple:
    prefix, serial, year = _good_body(rng)
    kind = rng.randrange(3)
    if kind == 0:
        prefix = rng.choice(["A", "ABC", "1A", "Z-", "", None])
    elif kind == 1:
        serial = rng.choice([-1, 10000, "1", True, None])
    else:
        year = rng.choice([-1, 100, "5", None])
    return (prefix, serial, year)


def _bad_text(rng: random.Random) -> str:
    roll = rng.randrange(4)
    if roll == 0:
        return rng.choice(["AB-0001-23", "AB-0001-23-44", "AB-0001-23-", "AB-0001-234-A"])
    if roll == 1:
        return rng.choice(["AB:0001:23:A", "AB=0001=23=A", "AB-000123-C", "AB-0001/23/A"])
    if roll == 2:
        return rng.choice(["A1-0001-23-A", "AB-00a1-23-A", "AB-0001-2A-A", "AB-0001-23-?"])
    prefix, serial, year = _good_body(rng)
    good = _gen_check_char(prefix, serial, year)
    bad = "0" if good != "0" else "1"
    if rng.random() < 0.5:
        bad = bad.lower()
    return f"{prefix.upper()}-{serial:04d}-{year:02d}-{bad}"


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(["check_character", "is_valid_code", "parse_code", "format_code", "next_code"])
    bad = rng.random() < 0.16
    if function in ("check_character", "format_code"):
        args = _bad_body(rng) if bad else _good_body(rng)
    else:
        args = (_bad_text(rng) if bad else _good_text(rng),)
    return (function, args)


MODULE = ReferenceModule(
    name="batch_code",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("check_character", ("ab", 1, 23)),
        ("check_character", ("zz", 9999, 99)),
        ("is_valid_code", ("AB-0001-23-4",)),
        ("is_valid_code", ("ab-0001-23-4",)),
        ("is_valid_code", ("AB-0001-23-5",)),
        ("parse_code", ("zz-0000-00-x",)),
        ("format_code", ("ab", 0, 0)),
        ("next_code", ("AB-9999-23-G",)),
        ("next_code", ("AB-0001-23-4",)),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
