"""Reference module ``cron_fields``: a weekly cron-like schedule of minute, hour and weekday fields."""

import random
from types import MappingProxyType
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = '''
"""A weekly schedule written as three cron-like fields: minute, hour and weekday.

A time of the week is a triple (weekday, hour, minute) of ints with 0 <= weekday <= 6, 0 <= hour <= 23 and
0 <= minute <= 59. Times are ordered by weekday, then hour, then minute, and the week wraps around: the time
after (6, 23, 59) is (0, 0, 0). An expression is three field specs in the order minute, hour, weekday,
separated by whitespace, for example "*/15 9-17 1-5" (every quarter hour from 09:00 to 17:45 on weekdays 1 to
5). A time matches an expression when its minute, its hour and its weekday are each in the value list of
their field. Functions that return a time return it as a tuple (weekday, hour, minute).
"""

FIELD_BOUNDS = {"minute": (0, 59), "hour": (0, 23), "weekday": (0, 6)}
FIELD_ORDER = ("minute", "hour", "weekday")
DIGITS = "0123456789"
WEEK_MINUTES = 7 * 24 * 60


def _number(text):
    if not text or any(char not in DIGITS for char in text):
        raise ValueError(f"{text!r} is not a number")
    return int(text)


def parse_field(spec, field):
    """Return the sorted list of distinct values that a field spec selects.

    field is "minute" (values 0 to 59), "hour" (0 to 23) or "weekday" (0 to 6). spec is a comma-separated
    list of one or more items, and each item has one of these five forms:
      "*"      every value of the field, from its low bound to its high bound;
      "*/S"    low, low + S, low + 2S, and so on, up to the high bound, where low is the low bound;
      "N"      the single value N;
      "A-B"    every value from A to B, both included;
      "A-B/S"  A, A + S, A + 2S, and so on, up to B included.
    N, A, B and S are written as one or more ASCII digits, leading zeros allowed ("07" is 7). N, A and B must
    lie within the field's bounds, A must not exceed B (a range never wraps around), and S must be at least
    1; S may exceed the range, which then selects its first value alone. The values of all items are
    combined, duplicates removed, and returned in ascending order: parse_field("50-59/5,*/20", "minute")
    gives [0, 20, 40, 50, 55].

    Raises ValueError when field is not one of the three names, and when spec breaks the rules above: an
    empty spec or an empty item (as in "1,,2" or "5,"), a value outside the bounds, A > B, S = 0, a space or
    any other character, or any other form (as in "5/2", "1-", "-3", "*/", "1-2-3" or "*-5").
    """
    if field not in FIELD_BOUNDS:
        raise ValueError(f"unknown field {field!r}")
    low, high = FIELD_BOUNDS[field]
    values = set()
    for item in spec.split(","):
        body, slash, step_text = item.partition("/")
        step = _number(step_text) if slash else 1
        if step < 1:
            raise ValueError(f"step of {item!r} must be at least 1")
        if body == "*":
            first, last = low, high
        elif "-" in body:
            first_text, _, last_text = body.partition("-")
            first, last = _number(first_text), _number(last_text)
        elif slash:
            raise ValueError(f"{item!r}: a step follows '*' or a range")
        else:
            first = last = _number(body)
        if first < low or last > high:
            raise ValueError(f"{item!r} leaves the {field} bounds {low}-{high}")
        if first > last:
            raise ValueError(f"{item!r} runs backwards")
        values.update(range(first, last + 1, step))
    return sorted(values)


def parse_expression(expr):
    """Return [minutes, hours, weekdays]: the value lists of the three fields of expr, each as parse_field
    gives it.

    The fields are separated by runs of whitespace, and whitespace before the first or after the last is
    ignored (the split of str.split() without arguments). Raises ValueError when expr does not hold exactly
    three fields, or when a field is malformed.
    """
    specs = expr.split()
    if len(specs) != 3:
        raise ValueError(f"{expr!r} must hold three fields: minute hour weekday")
    return [parse_field(spec, field) for spec, field in zip(specs, FIELD_ORDER, strict=True)]


def _check_time(weekday, hour, minute):
    for field, value in (("weekday", weekday), ("hour", hour), ("minute", minute)):
        low, high = FIELD_BOUNDS[field]
        if value < low or value > high:
            raise ValueError(f"{field} {value} lies outside {low}-{high}")


def matches(expr, weekday, hour, minute):
    """Return True when the time (weekday, hour, minute) matches expr, and False otherwise.

    Raises ValueError on a malformed expr or on a time whose weekday, hour or minute is out of range.
    """
    minutes, hours, weekdays = parse_expression(expr)
    _check_time(weekday, hour, minute)
    return weekday in weekdays and hour in hours and minute in minutes


def _first_after(values, current):
    for value in values:
        if value > current:
            return value
    return None


def _last_before(values, current):
    for value in reversed(values):
        if value < current:
            return value
    return None


def next_match(expr, weekday, hour, minute):
    """Return the first time strictly after (weekday, hour, minute) that matches expr.

    The search wraps from the end of the week to its start, so a match always exists; when the given time is
    the only match of the week, the result is that same time, a full week later. next_match("0 9 1",
    1, 9, 0) gives (1, 9, 0), and next_match("*/30 * *", 6, 23, 45) gives (0, 0, 0). Raises ValueError on a
    malformed expr or a time out of range.
    """
    minutes, hours, weekdays = parse_expression(expr)
    _check_time(weekday, hour, minute)
    if weekday in weekdays:
        if hour in hours:
            later_minute = _first_after(minutes, minute)
            if later_minute is not None:
                return (weekday, hour, later_minute)
        later_hour = _first_after(hours, hour)
        if later_hour is not None:
            return (weekday, later_hour, minutes[0])
    later_day = _first_after(weekdays, weekday)
    if later_day is None:
        later_day = weekdays[0]
    return (later_day, hours[0], minutes[0])


def previous_match(expr, weekday, hour, minute):
    """Return the last time strictly before (weekday, hour, minute) that matches expr.

    The mirror of next_match: the search wraps from the start of the week back to its end, and when the
    given time is the only match of the week, the result is that same time, a full week earlier.
    previous_match("*/30 * *", 0, 0, 0) gives (6, 23, 30). Raises ValueError on a malformed expr or a time
    out of range.
    """
    minutes, hours, weekdays = parse_expression(expr)
    _check_time(weekday, hour, minute)
    if weekday in weekdays:
        if hour in hours:
            earlier_minute = _last_before(minutes, minute)
            if earlier_minute is not None:
                return (weekday, hour, earlier_minute)
        earlier_hour = _last_before(hours, hour)
        if earlier_hour is not None:
            return (weekday, earlier_hour, minutes[-1])
    earlier_day = _last_before(weekdays, weekday)
    if earlier_day is None:
        earlier_day = weekdays[-1]
    return (earlier_day, hours[-1], minutes[-1])


def _week_minute(weekday, hour, minute):
    return (weekday * 24 + hour) * 60 + minute


def minutes_until(expr, weekday, hour, minute):
    """Return how many minutes pass from (weekday, hour, minute) to next_match of the same arguments.

    The count runs forward through the end of the week when the next match lies in the next week, so it is
    always between 1 and 10080 (7 * 24 * 60); a time that is the only match of its week gives 10080.
    minutes_until("0 0 0", 6, 23, 59) gives 1. Raises ValueError on a malformed expr or a time out of range.
    """
    later = next_match(expr, weekday, hour, minute)
    gap = _week_minute(*later) - _week_minute(weekday, hour, minute)
    if gap <= 0:
        gap += WEEK_MINUTES
    return gap
'''

_BOUNDS = MappingProxyType({"minute": (0, 59), "hour": (0, 23), "weekday": (0, 6)})
# Hand-written specs per field, many touching a bound, beside the composed ones.
_SPECS = MappingProxyType(
    {
        "minute": ("*", "*/15", "*/5", "0", "30", "59", "0,30", "15,45", "10-20", "0-30/10", "5-50/15", "*/7", "07"),
        "hour": ("*", "9-17", "*/6", "0", "23", "8,12,18", "9-17/2", "12", "6-8", "*/3", "22-23", "0-3,20"),
        "weekday": ("*", "1-5", "0,6", "0", "6", "3", "1-5/2", "5-6", "*/2", "0-6/3"),
    }
)
# Malformed specs grouped by the rule they break: not a number where one is due, a zero step, a step after a single
# value, a range that runs backwards. A bad draw picks the rule first, so each raise is reached.
_MALFORMED_SPECS = (
    ("1,,2", "5,", "1-", "-3", "*/", "1-2-3", "*-5", "a", "", " 5"),
    ("*/0", "2-9/0"),
    ("5/2", "7/15"),
    ("3-1", "5-2/2", "6-0"),
)
_OUT_OF_BOUNDS = MappingProxyType(
    {"minute": ("60", "0-60", "*/5,60"), "hour": ("24", "20-24"), "weekday": ("7", "0-7")}
)


def _value(rng: random.Random, field: str) -> int:
    """A value of ``field``, at one of its bounds a third of the time."""
    low, high = _BOUNDS[field]
    return rng.choice((low, high, rng.randint(low, high)))


def _composed_spec(rng: random.Random, field: str) -> str:
    items = []
    for _ in range(rng.choice((1, 1, 2, 3))):
        first, last = sorted((_value(rng, field), _value(rng, field)))
        form = rng.choice(("single", "range", "range", "step"))
        if form == "single":
            items.append(str(first))
        elif form == "range":
            items.append(f"{first}-{last}")
        else:
            items.append(f"{first}-{last}/{rng.randint(1, 4)}" if rng.random() < 0.5 else f"*/{rng.randint(2, 25)}")
    return ",".join(items)


def _spec(rng: random.Random, field: str) -> str:
    return rng.choice(_SPECS[field]) if rng.random() < 0.6 else _composed_spec(rng, field)


def _bad_spec(rng: random.Random, field: str) -> str:
    return rng.choice(rng.choice(_MALFORMED_SPECS)) if rng.random() < 0.7 else rng.choice(_OUT_OF_BOUNDS[field])


def _expression(rng: random.Random, bad: bool) -> str:
    specs = [_spec(rng, field) for field in ("minute", "hour", "weekday")]
    if bad and rng.random() < 0.3:
        return " ".join(specs[:2] if rng.random() < 0.5 else [*specs, "*"])
    if bad:
        index = rng.randrange(3)
        specs[index] = _bad_spec(rng, ("minute", "hour", "weekday")[index])
    return rng.choice((" ", " ", "  ")).join(specs)


def _time(rng: random.Random, bad: bool) -> tuple[int, int, int]:
    weekday, hour, minute = _value(rng, "weekday"), _value(rng, "hour"), rng.choice((0, 15, 30, 45, 59, 7, 20))
    if bad:
        weekday, hour, minute = rng.choice(((7, hour, minute), (weekday, 24, minute), (weekday, hour, 60)))
    return (weekday, hour, minute)


def _draw_time_query(rng: random.Random, bad: bool) -> tuple:
    bad_time = bad and rng.random() < 0.3
    return (_expression(rng, bad and not bad_time), *_time(rng, bad_time))


def _draw_parse_field(rng: random.Random, bad: bool) -> tuple:
    field = rng.choice(("minute", "hour", "weekday"))
    if bad and rng.random() < 0.15:
        return (_spec(rng, field), rng.choice(("second", "day", "Minute")))
    return (_bad_spec(rng, field) if bad else _spec(rng, field), field)


def _draw_parse_expression(rng: random.Random, bad: bool) -> tuple:
    expr = _expression(rng, bad)
    return (rng.choice(("", " ", "\t")) + expr + rng.choice(("", "", " ")),)


_DRAWERS = MappingProxyType(
    {
        "parse_field": _draw_parse_field,
        "parse_expression": _draw_parse_expression,
        "matches": _draw_time_query,
        "next_match": _draw_time_query,
        "previous_match": _draw_time_query,
        "minutes_until": _draw_time_query,
    }
)


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    return (function, _DRAWERS[function](rng, rng.random() < 0.11))


MODULE = ReferenceModule(
    name="cron_fields",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("parse_field", ("50-59/5,*/20", "minute")),
        ("parse_field", ("0-6/7", "weekday")),
        ("parse_field", ("5/2", "minute")),
        ("parse_expression", ("  0  9-17\t1-5 ",)),
        ("matches", ("*/15 9-17 1-5", 5, 17, 45)),
        ("next_match", ("0 9 1", 1, 9, 0)),
        ("next_match", ("*/30 * *", 6, 23, 45)),
        ("next_match", ("15,45 9-10 2", 2, 10, 45)),
        ("previous_match", ("*/30 * *", 0, 0, 0)),
        ("previous_match", ("0 9-17 1-5", 3, 9, 0)),
        ("minutes_until", ("0 0 0", 6, 23, 59)),
        ("minutes_until", ("0 9 1", 1, 9, 0)),
    ),
    split="train",
)
