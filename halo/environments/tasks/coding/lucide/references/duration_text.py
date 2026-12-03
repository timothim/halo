"""Reference module ``duration_text``: durations in integer seconds, parsed from and written as text."""

import random
from types import MappingProxyType
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = '''
"""Durations held as a whole number of seconds, read from and written as text.

The units are the day (d, 86400 seconds), the hour (h, 3600), the minute (m, 60) and the second (s, 1), in
that order from the largest. A duration is an int >= 0; every function that takes a number of seconds raises
ValueError when it is negative. Text forms are read by parse_duration and written by format_duration and
humanize.
"""

UNITS = (("d", "day", 86400), ("h", "hour", 3600), ("m", "minute", 60), ("s", "second", 1))
UNIT_SIZES = {letter: size for letter, _, size in UNITS}
UNIT_RANKS = {letter: rank for rank, (letter, _, _) in enumerate(UNITS)}
DIGITS = "0123456789"


def _is_number(text):
    return text != "" and all(char in DIGITS for char in text)


def _check_seconds(seconds):
    if seconds < 0:
        raise ValueError(f"a duration cannot be negative: {seconds}")


def _parse_clock(text):
    groups = text.split(":")
    if len(groups) not in (2, 3):
        raise ValueError(f"{text!r}: a clock reading is M:SS or H:MM:SS")
    if not _is_number(groups[0]):
        raise ValueError(f"{text!r}: the first group must be a number")
    total = int(groups[0])
    for group in groups[1:]:
        if len(group) != 2 or not _is_number(group) or int(group) > 59:
            raise ValueError(f"{text!r}: {group!r} must be two digits from 00 to 59")
        total = total * 60 + int(group)
    return total


def _parse_units(text):
    total = 0
    last_rank = -1
    digits = ""
    for char in text.lower():
        if char in DIGITS:
            digits += char
        elif char == " ":
            if digits:
                raise ValueError(f"{text!r}: a number must be followed directly by its unit")
        elif char in UNIT_SIZES:
            if not digits:
                raise ValueError(f"{text!r}: unit {char!r} has no number")
            if UNIT_RANKS[char] <= last_rank:
                raise ValueError(f"{text!r}: units must appear at most once each, largest first")
            last_rank = UNIT_RANKS[char]
            total += int(digits) * UNIT_SIZES[char]
            digits = ""
        else:
            raise ValueError(f"{text!r}: unexpected character {char!r}")
    if digits:
        raise ValueError(f"{text!r}: the last number has no unit")
    return total


def parse_duration(text):
    """Return the number of seconds that text describes.

    Spaces (the character " " only) before and after the text are ignored. What remains must take one of
    three forms:
      - a plain number: one or more ASCII digits, read as seconds ("45" is 45, "007" is 7);
      - a clock reading, which holds a colon: "M:SS" or "H:MM:SS". The first group is one or more digits
        of any value; each later group is exactly two digits from 00 to 59. "1:02:03" is 3723, "2:05" is
        125 and "75:00" is 4500;
      - units: one or more components, each a number written directly before a unit letter d, h, m or s,
        upper or lower case ("1h30m", "2D 4h", "90s"). The units appear in the order d, h, m, s, each at most
        once, and any of them may be left out. Components may be separated by any number of spaces, or none,
        but no space may come between a number and its unit. A number of any size is allowed ("90m" is
        5400) and so is zero ("0h5m" is 300).
    Raises ValueError on an empty text (or one of spaces only) and on any text that is none of these forms,
    for example "1h30" (a number without a unit), "h" (a unit without a number), "30m1h" or "1h1h" (units out
    of order or repeated), "1 h", "1.5h", "-5", "1:2:03", "1:60", "1:02:03:04" or a tab anywhere.
    """
    stripped = text.strip(" ")
    if not stripped:
        raise ValueError("a duration text cannot be empty")
    if _is_number(stripped):
        return int(stripped)
    if ":" in stripped:
        return _parse_clock(stripped)
    return _parse_units(stripped)


def format_duration(seconds):
    """Return the canonical text of a duration: each non-zero unit as a number and its letter, largest first.

    The units are written without spaces, and a unit whose count is zero is left out: 93784 gives
    "1d2h3m4s", 3600 gives "1h" and 3605 gives "1h5s". A count is never larger than its unit allows
    (90 gives "1m30s", never "90s"). Zero gives "0s". Raises ValueError on a negative number of seconds.
    """
    _check_seconds(seconds)
    parts = []
    for letter, _, size in UNITS:
        count, seconds = divmod(seconds, size)
        if count > 0:
            parts.append(f"{count}{letter}")
    return "".join(parts) if parts else "0s"


def add_durations(first, second):
    """Return format_duration of the sum of two duration texts, each read by parse_duration.

    Raises ValueError when either text is malformed.
    """
    return format_duration(parse_duration(first) + parse_duration(second))


def subtract_durations(first, second):
    """Return format_duration of the first duration text minus the second, floored at zero.

    Both texts are read by parse_duration. When the second is longer than the first the result is "0s".
    Raises ValueError when either text is malformed.
    """
    return format_duration(max(0, parse_duration(first) - parse_duration(second)))


def round_duration(seconds, unit):
    """Return seconds rounded to the nearest whole multiple of a unit, as a number of seconds.

    unit is one of the lowercase letters "d", "h", "m" and "s". A duration exactly halfway between two
    multiples rounds up: round_duration(90, "m") gives 120, round_duration(89, "m") gives 60 and
    round_duration(43200, "d") gives 86400. Rounding to "s" returns seconds unchanged. Raises ValueError on
    a negative number of seconds or any other unit (an uppercase letter included).
    """
    _check_seconds(seconds)
    if unit not in UNIT_SIZES:
        raise ValueError(f"unknown unit {unit!r}; expected one of d, h, m, s")
    size = UNIT_SIZES[unit]
    count, rest = divmod(seconds, size)
    if 2 * rest >= size:
        count += 1
    return count * size


def _counted(count, name):
    return f"{count} {name}" if count == 1 else f"{count} {name}s"


def humanize(seconds):
    """Return a duration in words, with at most two units.

    The first part is the count of the largest unit that fits at least once in the duration. The second part
    is the count of the next smaller unit in what remains, and it is left out when that count is zero; any
    smaller remainder is dropped, not rounded. Each part is the count, a space and the unit name, which takes
    a final "s" unless the count is 1; the two parts are joined by one space. 90061 gives "1 day 1 hour",
    3725 gives "1 hour 2 minutes", 3605 gives "1 hour" (the 5 seconds are two units down), 120 gives
    "2 minutes", 1 gives "1 second" and 0 gives "0 seconds". Raises ValueError on a negative number of
    seconds.
    """
    _check_seconds(seconds)
    if seconds == 0:
        return "0 seconds"
    for index, (_, name, size) in enumerate(UNITS):
        if seconds >= size:
            break
    parts = [_counted(seconds // size, name)]
    if index + 1 < len(UNITS):
        _, smaller_name, smaller_size = UNITS[index + 1]
        smaller = seconds % size // smaller_size
        if smaller > 0:
            parts.append(_counted(smaller, smaller_name))
    return " ".join(parts)
'''

_SIZES = MappingProxyType({"d": 86400, "h": 3600, "m": 60, "s": 1})
# Malformed texts grouped by the rule they break: empty, clock shape, clock groups, a space before a unit, a unit
# without a number, units out of order or repeated, a stray character, a number without a unit. A bad draw picks
# the rule first, so each raise is reached.
_MALFORMED = (
    ("", "   "),
    ("1:02:03:04", "12:00:00:00"),
    (":30", "1h:30"),
    ("1:2:03", "1:60", "1:"),
    ("1 h", "2d 4 h"),
    ("h", "1hm"),
    ("30m1h", "1h1h", "2d4d", "1m 1s 1m"),
    ("1.5h", "-5", "1h\t30m", "5x"),
    ("1h30", "1h 30"),
)
# Durations on the boundaries of the unit sizes and of the two-unit humanized form.
_BOUNDARY_SECONDS = (0, 1, 2, 59, 60, 61, 119, 120, 3599, 3600, 3601, 3660, 7199, 86399, 86400, 86460, 90061, 172800)


def _letter(rng: random.Random, letter: str) -> str:
    return letter.upper() if rng.random() < 0.2 else letter


def _unit_text(rng: random.Random) -> str:
    letters = [letter for letter in "dhms" if rng.random() < 0.45] or [rng.choice("dhms")]
    text = ""
    for letter in letters:
        value = rng.randint(0, 3) if letter == "d" else rng.choice((0, 1, 2, 30, 59, 60, 90, rng.randint(0, 99)))
        text += rng.choice(("", "", " ", "  ")) if text else ""
        text += f"{value}{_letter(rng, letter)}"
    return text


def _clock_text(rng: random.Random) -> str:
    groups = [rng.choice((0, 0, 30, 59, rng.randint(0, 59))) for _ in range(rng.choice((1, 2)))]
    lead = rng.choice((0, 1, 2, 12, 75, rng.randint(0, 30)))
    return ":".join([str(lead), *(f"{group:02d}" for group in groups)])


def _text(rng: random.Random, bad: bool) -> str:
    if bad:
        return rng.choice(rng.choice(_MALFORMED))
    roll = rng.random()
    if roll < 0.15:
        text = str(rng.choice((0, 45, 90, 3600, rng.randint(0, 9999))))
    elif roll < 0.35:
        text = _clock_text(rng)
    else:
        text = _unit_text(rng)
    return rng.choice(("", " ")) + text + rng.choice(("", "", " "))


def _seconds(rng: random.Random, bad: bool) -> int:
    if bad:
        return rng.choice((-1, -60, -3600))
    if rng.random() < 0.08:
        return 0
    if rng.random() < 0.4:
        return rng.choice(_BOUNDARY_SECONDS)
    parts = (rng.choice((0, 0, 1, 2)), rng.choice((0, 0, 1, 23)), rng.choice((0, 1, 59, rng.randint(0, 59))))
    return parts[0] * 86400 + parts[1] * 3600 + parts[2] * 60 + rng.choice((0, 0, 1, 30, 59, rng.randint(0, 59)))


def _draw_two_texts(rng: random.Random, bad: bool) -> tuple:
    which = rng.randrange(2) if bad else -1
    return (_text(rng, which == 0), _text(rng, which == 1))


def _draw_round(rng: random.Random, bad: bool) -> tuple:
    unit = rng.choice(tuple(_SIZES))
    if bad and rng.random() < 0.4:
        return (rng.choice((60, 90, 3600)), rng.choice(("M", "w", "", "ms", "minute")))
    size = _SIZES[unit]
    offset = rng.choice((0, size // 2 - 1, size // 2, size // 2, size // 2 + 1, rng.randrange(size)))
    seconds = rng.choice((-30, -1)) if bad else max(0, size * rng.randint(0, 3) + offset)
    return (seconds, unit)


def _draw_text(rng: random.Random, bad: bool) -> tuple:
    return (_text(rng, bad),)


def _draw_seconds(rng: random.Random, bad: bool) -> tuple:
    return (_seconds(rng, bad),)


_DRAWERS = MappingProxyType(
    {
        "parse_duration": _draw_text,
        "format_duration": _draw_seconds,
        "add_durations": _draw_two_texts,
        "subtract_durations": _draw_two_texts,
        "round_duration": _draw_round,
        "humanize": _draw_seconds,
    }
)


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    return (function, _DRAWERS[function](rng, rng.random() < 0.16))


MODULE = ReferenceModule(
    name="duration_text",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("parse_duration", (" 2D 4h",)),
        ("parse_duration", ("1:02:03",)),
        ("parse_duration", ("1h 30",)),
        ("parse_duration", ("12:00:00:00",)),
        ("format_duration", (93784,)),
        ("format_duration", (0,)),
        ("subtract_durations", ("90s", "2m")),
        ("add_durations", ("59:59", "1s")),
        ("round_duration", (90, "m")),
        ("round_duration", (43199, "d")),
        ("humanize", (3605,)),
        ("parse_duration", (":30",)),
    ),
    split="train",
)
