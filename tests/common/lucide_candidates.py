"""Trusted stand-ins for model-written Lucide reference files: a module whose docstrings specify it fully, its case
generator, an independent rewrite of it, and the file a drafting model would reply with."""

from typing import Any

ISBN_SOURCE = '''
"""ISBN book numbers: check characters, validation, conversion between ISBN-10 and ISBN-13, and hyphenation.

An ISBN-10 is nine digits followed by a check character, a digit or "X" (worth 10). An ISBN-13 is thirteen digits
whose first three are "978" or "979". A text form of either may hold hyphens and spaces anywhere.
"""

DIGITS = "0123456789"
PREFIXES = ("978", "979")


def _all_digits(text):
    return all(char in DIGITS for char in text)


def normalize(text):
    """Return text with every hyphen "-" and space " " removed and every lowercase "x" made an uppercase "X".

    Raises ValueError when nothing remains or when what remains holds a character other than the digits 0 to 9
    and "X". The length is not checked.
    """
    code = text.replace("-", "").replace(" ", "").replace("x", "X")
    if not code:
        raise ValueError("an ISBN cannot be empty")
    for char in code:
        if char not in DIGITS and char != "X":
            raise ValueError(f"unexpected character {char!r}")
    return code


def isbn10_check(first_nine):
    """Return the ISBN-10 check character of first_nine, a string of exactly nine digits 0 to 9.

    Each digit is multiplied by its weight, 10 for the leftmost digit down to 2 for the ninth, and the products
    are summed. The check value is (11 - total % 11) % 11: its single digit as a string, or "X" when it is 10.
    Raises ValueError when first_nine is not nine digits.
    """
    if len(first_nine) != 9 or not _all_digits(first_nine):
        raise ValueError("an ISBN-10 check needs nine digits")
    total = 0
    for index, char in enumerate(first_nine):
        total += (10 - index) * int(char)
    value = (11 - total % 11) % 11
    if value == 10:
        return "X"
    return str(value)


def isbn13_check(first_twelve):
    """Return the ISBN-13 check digit of first_twelve, a string of exactly twelve digits 0 to 9, as a string.

    The digits are weighted 1, 3, 1, 3, ... from the leftmost, which has weight 1, and the products are summed;
    the check digit is (10 - total % 10) % 10. Raises ValueError when first_twelve is not twelve digits.
    """
    if len(first_twelve) != 12 or not _all_digits(first_twelve):
        raise ValueError("an ISBN-13 check needs twelve digits")
    total = 0
    for index, char in enumerate(first_twelve):
        weight = 3 if index % 2 == 1 else 1
        total += weight * int(char)
    return str((10 - total % 10) % 10)


def is_valid(text):
    """Return whether normalize(text) is a valid ISBN-10 or ISBN-13; never raises.

    A valid ISBN-10 is ten characters: nine digits, then the character isbn10_check gives for them. A valid
    ISBN-13 is thirteen digits that start with "978" or "979" and end with the digit isbn13_check gives for the
    first twelve. Any other text, one that normalize refuses included, is not valid.
    """
    try:
        code = normalize(text)
    except ValueError:
        return False
    if len(code) == 10 and _all_digits(code[:9]):
        return isbn10_check(code[:9]) == code[9]
    if len(code) == 13 and _all_digits(code) and code[:3] in PREFIXES:
        return isbn13_check(code[:12]) == code[12]
    return False


def to_isbn13(text):
    """Return the ISBN-13 of a valid ISBN text, in normal form.

    A valid ISBN-13 gives normalize(text). A valid ISBN-10 gives "978", its first nine digits, and the
    isbn13_check digit of those twelve digits. Raises ValueError when is_valid(text) is False.
    """
    if not is_valid(text):
        raise ValueError("not a valid ISBN")
    code = normalize(text)
    if len(code) == 13:
        return code
    body = "978" + code[:9]
    return body + isbn13_check(body)


def to_isbn10(text):
    """Return the ISBN-10 of a valid ISBN text, in normal form.

    A valid ISBN-10 gives normalize(text). A valid ISBN-13 that starts with "978" gives its fourth to twelfth
    digits followed by their isbn10_check character. Raises ValueError when is_valid(text) is False, and when the
    ISBN-13 starts with "979", which has no ISBN-10.
    """
    if not is_valid(text):
        raise ValueError("not a valid ISBN")
    code = normalize(text)
    if len(code) == 10:
        return code
    if code[:3] != "978":
        raise ValueError("a 979 ISBN has no ISBN-10")
    body = code[3:12]
    return body + isbn10_check(body)


def hyphenate(text, groups):
    """Return normalize(text) of a valid ISBN text split into groups joined by single hyphens.

    groups is a list of group lengths, each an int of at least 1: the first group takes that many leading
    characters, the next one the characters after them, and so on; whatever remains after them is one last group.
    Raises ValueError when is_valid(text) is False, when a length is below 1, or when the lengths add up to the
    code's length or more, which would leave the last group empty.
    """
    if not is_valid(text):
        raise ValueError("not a valid ISBN")
    code = normalize(text)
    parts = []
    start = 0
    for size in groups:
        if size < 1:
            raise ValueError("a group length must be at least 1")
        parts.append(code[start : start + size])
        start += size
    if start >= len(code):
        raise ValueError("the groups leave no last group")
    parts.append(code[start:])
    return "-".join(parts)
'''

ISBN_GENERATOR = """
_DIGITS = "0123456789"
_FUNCTIONS = ("normalize", "isbn10_check", "isbn13_check", "is_valid", "to_isbn13", "to_isbn10", "hyphenate")


def _digits(rng, count):
    return "".join(rng.choice(_DIGITS) for _ in range(count))


def _check10(nine):
    value = -sum((10 - index) * int(char) for index, char in enumerate(nine)) % 11
    return "X" if value == 10 else str(value)


def _check13(twelve):
    return str(-sum((3 if index % 2 else 1) * int(char) for index, char in enumerate(twelve)) % 10)


def _isbn(rng):
    roll = rng.random()
    if roll < 0.35:
        nine = _digits(rng, 9)
        code = nine + _check10(nine)
    elif roll < 0.7:
        twelve = rng.choice(("978", "979")) + _digits(rng, 9)
        code = twelve + _check13(twelve)
    else:
        code = _digits(rng, rng.choice((9, 10, 12, 13)))
    if rng.random() < 0.25:
        position = rng.randrange(len(code))
        code = code[:position] + rng.choice(_DIGITS + "X") + code[position + 1 :]
    if rng.random() < 0.4:
        cut = rng.randrange(1, len(code))
        code = code[:cut] + rng.choice("- ") + code[cut:]
    if rng.random() < 0.03:
        code = rng.choice(("", "--", "12a4"))
    return code.lower() if rng.random() < 0.1 else code


def _draw_case(rng):
    function = rng.choice(_FUNCTIONS)
    if function == "isbn10_check":
        return (function, (_digits(rng, rng.choice((9, 9, 9, 8))),))
    if function == "isbn13_check":
        return (function, (_digits(rng, rng.choice((12, 12, 12, 11))),))
    if function == "hyphenate":
        return (function, (_isbn(rng), [rng.randint(0, 4) for _ in range(rng.randint(1, 3))]))
    return (function, (_isbn(rng),))
"""

ISBN_EDGE_CASES: tuple[Any, ...] = (
    ("isbn10_check", ("030640615",)),
    ("is_valid", ("123456789x",)),
    ("to_isbn13", ("0-306-40615-2",)),
    ("to_isbn10", ("9780306406157",)),
    ("hyphenate", ("9780306406157", [3, 1, 4, 4])),
    ("isbn10_check", ("12345678X",)),
    ("normalize", ("  ",)),
)

# The same module written apart from the reference: another reading of each docstring that must agree on every case.
ISBN_REWRITE = """
from itertools import accumulate


def normalize(text):
    kept = []
    for char in text:
        if char in "- ":
            continue
        char = "X" if char == "x" else char
        if char not in "0123456789X":
            raise ValueError(char)
        kept.append(char)
    if not kept:
        raise ValueError("empty")
    return "".join(kept)


def _nine_or_twelve(digits, count):
    if len(digits) != count or any(char not in "0123456789" for char in digits):
        raise ValueError(digits)


def isbn10_check(first_nine):
    _nine_or_twelve(first_nine, 9)
    value = -sum(weight * int(char) for weight, char in zip(range(10, 1, -1), first_nine)) % 11
    return "X" if value == 10 else str(value)


def isbn13_check(first_twelve):
    _nine_or_twelve(first_twelve, 12)
    return str(-sum((1, 3)[index % 2] * int(char) for index, char in enumerate(first_twelve)) % 10)


def is_valid(text):
    try:
        code = normalize(text)
    except ValueError:
        return False
    if len(code) == 10 and "X" not in code[:9]:
        return isbn10_check(code[:9]) == code[9]
    return (
        len(code) == 13 and "X" not in code and code.startswith(("978", "979")) and isbn13_check(code[:12]) == code[12]
    )


def to_isbn13(text):
    if not is_valid(text):
        raise ValueError(text)
    code = normalize(text)
    return code if len(code) == 13 else "978" + code[:9] + isbn13_check("978" + code[:9])


def to_isbn10(text):
    if not is_valid(text):
        raise ValueError(text)
    code = normalize(text)
    if len(code) == 10:
        return code
    if not code.startswith("978"):
        raise ValueError(text)
    return code[3:12] + isbn10_check(code[3:12])


def hyphenate(text, groups):
    if not is_valid(text):
        raise ValueError(text)
    code = normalize(text)
    if any(size < 1 for size in groups) or sum(groups) >= len(code):
        raise ValueError(groups)
    bounds = [0, *accumulate(groups), len(code)]
    return "-".join(code[start:end] for start, end in zip(bounds, bounds[1:]))
"""

# A module whose drawn cases never leave its first branch: every bug either fails every case or none.
BAND_SOURCE = '''
"""Bands of a score."""


def band(score):
    """Return "low" for a score below 1000; above, the band of score // 1000: "mid" for 1, "high" for 2, else "top"."""
    if score < 1000:
        return "low"
    level = score // 1000
    if level == 1:
        return "mid"
    if level == 2:
        return "high"
    return "top"
'''
BAND_GENERATOR = """
def _draw_case(rng):
    return ("band", (rng.randint(0, 998),))
"""


def drafted_file(
    source: str = ISBN_SOURCE,
    generator: str = ISBN_GENERATOR,
    edge_cases: tuple[Any, ...] = ISBN_EDGE_CASES,
    name: str = "isbn_codes",
    extra: str = "",
) -> str:
    """The file a drafting model replies with, in the library's layout; ``extra`` adds keyword arguments."""
    return (
        '"""Reference module ``isbn_codes``."""\n\n'
        "from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule\n\n"
        f"_SOURCE = '''{source}'''\n\n{generator}\n\n"
        f"MODULE = ReferenceModule(\n    name={name!r},\n    source=_SOURCE,\n    draw_case=_draw_case,\n"
        f"    edge_cases={edge_cases!r},{extra}\n)\n"
    )
