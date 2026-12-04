"""Reference module ``calendar_slots``: meeting-slot arithmetic on one day measured in integer minutes."""

import random
from types import MappingProxyType
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = '''
"""Meeting slots on one day, measured in integer minutes after midnight.

The day runs from minute 0 to minute 1440. An interval is a list or tuple [start, end] of two ints that stands
for the half-open range of minutes [start, end): it contains start and excludes end, so [540, 600] is 09:00 to
10:00 and lasts end - start = 60 minutes. An interval is valid when 0 <= start < end <= 1440. Every function
raises ValueError when an interval it is given (a busy interval, a window, a slot or a meeting) is not valid or
does not hold exactly two items.

Two intervals overlap when they share at least one minute. They touch when one ends exactly where the other
starts, as [540, 600] and [600, 660] do; touching intervals do not overlap. A busy list is a list of intervals
in any order, which may overlap or touch each other. A window is the interval of working hours a search is
limited to. No function modifies its arguments, and every interval a function returns is a new list
[start, end].
"""

DAY_MINUTES = 1440


def _checked(interval):
    start, end = interval
    if start < 0 or end > DAY_MINUTES:
        raise ValueError(f"{interval} does not lie within the day")
    if end <= start:
        raise ValueError(f"{interval} does not end after it starts")
    return [start, end]


def normalize(busy):
    """Return the busy list sorted by start, with overlapping and touching intervals merged.

    The result covers exactly the minutes the busy list covers, with as few intervals as possible: they are
    sorted by start and no two of them overlap or touch. normalize([[600, 660], [540, 600], [700, 720]])
    gives [[540, 660], [700, 720]]. An empty busy list gives []. Raises ValueError on an invalid interval.
    """
    merged = []
    for start, end in sorted(_checked(interval) for interval in busy):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def free_slots(busy, window, min_length=1):
    """Return the free intervals inside the window that last at least min_length minutes, sorted by start.

    A minute is free when it lies inside the window and inside no busy interval. Busy intervals may reach
    past the window; only their part inside it counts. The candidates are the maximal runs of free minutes,
    so no two of them touch; those shorter than min_length minutes are dropped. With nothing busy inside the
    window, the window itself is the only candidate. For example free_slots([[600, 660]], [540, 720], 30)
    gives [[540, 600], [660, 720]], and with min_length 61 it gives []. Raises ValueError on an invalid
    interval or window, or when min_length < 1.
    """
    day_start, day_end = _checked(window)
    if min_length < 1:
        raise ValueError("min_length must be at least 1")
    slots = []
    cursor = day_start
    for start, end in normalize(busy):
        if end <= cursor:
            continue
        if start >= day_end:
            break
        if start > cursor:
            slots.append([cursor, start])
        cursor = end
    if cursor < day_end:
        slots.append([cursor, day_end])
    return [slot for slot in slots if slot[1] - slot[0] >= min_length]


def busy_minutes(busy, window):
    """Return how many minutes of the window lie inside at least one busy interval.

    A minute covered by several busy intervals counts once; minutes outside the window never count. An
    empty busy list gives 0. Raises ValueError on an invalid interval or window.
    """
    day_start, day_end = _checked(window)
    total = 0
    for start, end in normalize(busy):
        overlap = min(end, day_end) - max(start, day_start)
        if overlap > 0:
            total += overlap
    return total


def book_meeting(busy, meeting):
    """Add a meeting to a busy list when it fits.

    Returns normalize(busy + [meeting]) when the meeting overlaps no busy interval (touching one is allowed,
    and the touching intervals are then merged), and None when it overlaps at least one. Raises ValueError
    on an invalid interval or meeting.
    """
    start, end = _checked(meeting)
    merged = normalize(busy)
    for busy_start, busy_end in merged:
        if busy_start < end and start < busy_end:
            return None
    return normalize(merged + [[start, end]])


def _everyone(calendars):
    return [interval for busy in calendars for interval in busy]


def longest_free_slot(calendars, window):
    """Return the longest interval inside the window in which every calendar is free, or None.

    calendars is a list of busy lists, one per person; an empty list of calendars means nobody is busy. The
    candidates are the free slots of all the calendars' busy intervals taken together (free_slots with
    min_length 1). Of several candidates of the same greatest length, the one with the smallest start is
    returned. Returns None when no minute of the window is free for everyone. Raises ValueError on an
    invalid interval or window.
    """
    best = None
    for start, end in free_slots(_everyone(calendars), window):
        if best is None or end - start > best[1] - best[0]:
            best = [start, end]
    return best


def earliest_meeting(calendars, window, duration, granularity=1):
    """Return the earliest meeting [start, start + duration] that every calendar has room for, or None.

    calendars is a list of busy lists, one per person; an empty list of calendars means nobody is busy. The
    meeting lasts duration minutes, lies inside the window, overlaps no busy interval of any calendar
    (touching one is allowed) and starts on a multiple of granularity minutes after midnight: granularity
    15 allows the starts 0, 15, 30, and so on, and granularity 1 allows every minute. Of all such meetings,
    the one with the smallest start is returned; None when there is none. Raises ValueError on an invalid
    interval or window, when duration < 1, or when granularity < 1.
    """
    if duration < 1 or granularity < 1:
        raise ValueError("duration and granularity must be at least 1")
    for start, end in free_slots(_everyone(calendars), window, duration):
        first = (start + granularity - 1) // granularity * granularity
        if first + duration <= end:
            return [first, first + duration]
    return None


def split_slot(slot, step):
    """Cut a slot at every multiple of step minutes after midnight that lies strictly inside it.

    Returns the pieces in order: each piece starts where the previous one ends, and together they cover the
    slot exactly. The first and the last piece may be shorter than step. split_slot([10, 50], 15) gives
    [[10, 15], [15, 30], [30, 45], [45, 50]], split_slot([0, 30], 15) gives [[0, 15], [15, 30]], and a slot
    with no multiple of step strictly inside it gives a list holding a copy of the slot alone. Raises
    ValueError on an invalid slot or when step < 1.
    """
    begin, end = _checked(slot)
    if step < 1:
        raise ValueError("step must be at least 1")
    pieces = []
    for cut in range((begin // step + 1) * step, end, step):
        pieces.append([begin, cut])
        begin = cut
    pieces.append([begin, end])
    return pieces
'''

# Invalid intervals, each next to the boundary it breaks: outside the day by one minute, empty, or reversed.
_INVALID_INTERVALS = ([-1, 30], [-30, 60], [1410, 1441], [1440, 1500], [600, 600], [660, 600], [0, 0])


def _invalid(rng: random.Random) -> list[int]:
    return list(rng.choice(_INVALID_INTERVALS))


def _interval(rng: random.Random) -> list[int]:
    """A valid interval, on a coarse grid most of the time so that intervals often touch, and sometimes at an end
    of the day."""
    roll = rng.random()
    if roll < 0.06:
        return [0, rng.choice((30, 60, 480))]
    if roll < 0.12:
        return [rng.choice((1200, 1380, 1410)), 1440]
    start = rng.randrange(420, 1141, rng.choice((30, 30, 30, 15, 60, 5, 1)))
    return [start, min(1440, start + rng.choice((15, 30, 30, 60, 60, 90, 120, 180)))]


def _busy(rng: random.Random, most: int = 5) -> list[list[int]]:
    return [_interval(rng) for _ in range(rng.randint(0, most))]


def _window(rng: random.Random) -> list[int]:
    if rng.random() < 0.1:
        return [0, 1440]
    return [rng.choice((480, 510, 540, 600)), rng.choice((960, 1020, 1050, 1080))]


def _spoil(rng: random.Random, intervals: list[list[int]]) -> list[list[int]]:
    """``intervals`` with one invalid interval put in at a random place."""
    spoiled = list(intervals)
    spoiled.insert(rng.randint(0, len(spoiled)), _invalid(rng))
    return spoiled


def _touching_meeting(rng: random.Random, busy: list[list[int]]) -> list[int]:
    """Mostly a meeting that ends where a busy interval starts or starts where one ends."""
    if not busy or rng.random() < 0.3:
        return _interval(rng)
    start, end = rng.choice(busy)
    length = rng.choice((15, 30, 60))
    if start - length >= 0 and (end == 1440 or rng.random() < 0.5):
        return [start - length, start]
    return [end, min(1440, end + length)]


def _draw_normalize(rng: random.Random, bad: bool) -> tuple:
    busy = _busy(rng, 6)
    return (_spoil(rng, busy) if bad else busy,)


def _draw_free_slots(rng: random.Random, bad: bool) -> tuple:
    busy, window, min_length = _busy(rng), _window(rng), rng.choice((1, 1, 15, 30, 30, 60, 90))
    spoiled = rng.choice(("busy", "window", "min_length")) if bad else None
    if spoiled == "busy":
        busy = _spoil(rng, busy)
    elif spoiled == "window":
        window = _invalid(rng)
    elif spoiled == "min_length":
        min_length = rng.choice((0, -15))
    if min_length == 1 and rng.random() < 0.5:
        return (busy, window)
    return (busy, window, min_length)


def _draw_busy_minutes(rng: random.Random, bad: bool) -> tuple:
    busy, window = _busy(rng), _window(rng)
    if bad and rng.random() < 0.5:
        return (busy, _invalid(rng))
    return (_spoil(rng, busy) if bad else busy, window)


def _draw_book_meeting(rng: random.Random, bad: bool) -> tuple:
    busy = _busy(rng, 4)
    return (busy, _invalid(rng) if bad else _touching_meeting(rng, busy))


def _calendars(rng: random.Random) -> list[list[list[int]]]:
    return [_busy(rng, 3) for _ in range(rng.randint(0, 3))]


def _draw_longest_free_slot(rng: random.Random, bad: bool) -> tuple:
    calendars, window = _calendars(rng), _window(rng)
    if bad and calendars and rng.random() < 0.6:
        calendars[-1] = _spoil(rng, calendars[-1])
    elif bad:
        window = _invalid(rng)
    return (calendars, window)


def _draw_earliest_meeting(rng: random.Random, bad: bool) -> tuple:
    calendars = _calendars(rng)
    window, duration = _window(rng), rng.choice((15, 30, 30, 45, 60, 90, 120))
    granularity = rng.choice((1, 1, 15, 30, 60, 25, 45))
    if bad:
        duration, granularity = rng.choice(((0, granularity), (duration, 0), (-30, granularity), (duration, -1)))
    if granularity == 1 and rng.random() < 0.5:
        return (calendars, window, duration)
    return (calendars, window, duration, granularity)


def _draw_split_slot(rng: random.Random, bad: bool) -> tuple:
    slot = _interval(rng)
    if slot[1] - slot[0] > 10 and rng.random() < 0.3:
        slot[0] += rng.randint(1, 9)
    step = rng.choice((15, 15, 30, 60, 7, 45, 100))
    if bad and rng.random() < 0.5:
        slot = _invalid(rng)
    elif bad:
        step = rng.choice((0, -15))
    return (slot, step)


_DRAWERS = MappingProxyType(
    {
        "normalize": _draw_normalize,
        "free_slots": _draw_free_slots,
        "busy_minutes": _draw_busy_minutes,
        "book_meeting": _draw_book_meeting,
        "longest_free_slot": _draw_longest_free_slot,
        "earliest_meeting": _draw_earliest_meeting,
        "split_slot": _draw_split_slot,
    }
)


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    return (function, _DRAWERS[function](rng, rng.random() < 0.11))


MODULE = ReferenceModule(
    name="calendar_slots",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("normalize", ([[600, 660], [540, 600], [700, 720]],)),
        ("longest_free_slot", ([[[600, 660]], []], [540, 720])),
        ("free_slots", ([[480, 540], [1020, 1100]], [540, 1020])),
        ("free_slots", ([[600, 660]], [540, 720], 61)),
        ("busy_minutes", ([[500, 560], [550, 600]], [540, 1020])),
        ("book_meeting", ([[540, 600]], [600, 630])),
        ("book_meeting", ([[540, 600]], [599, 630])),
        ("earliest_meeting", ([[[540, 600]], [[610, 700]]], [540, 1020], 10, 15)),
        ("earliest_meeting", ([], [540, 560], 30)),
        ("split_slot", ([10, 50], 15)),
        ("split_slot", ([0, 30], 15)),
        ("free_slots", ([], [600, 600])),
    ),
    # normalize is the merge rule of the held-out intervals.merge_intervals, free_slots that of range_set.gaps.
    split=None,
)
