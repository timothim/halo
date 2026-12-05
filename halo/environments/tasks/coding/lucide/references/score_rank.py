"""Reference module ``score_rank``: Rank contest records with explicit tie-breaks. Drafted by
deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""Rank contest records with explicit tie-breaks.

A record is a tuple of exactly five values:
    (name, base, bonus, attempts, start)
- name is a non-empty str; within one call records must have distinct names.
- base and bonus are ints (bool is not accepted).
- attempts is a positive int.
- start is a non-negative int.
The score of a record is base + bonus.

Ranking order: score descending, then attempts ascending, then start ascending,
then name by Python string order (code point order) ascending. Tied ranks use
standard competition ranking: records whose score, attempts and start are equal
share one rank, and the next rank skips by the number tied. Name does not break a
rank tie; it only orders records within a tie.
"""


def _is_int(value):
    return type(value) is int


def _validate_record(record):
    if not isinstance(record, tuple) or len(record) != 5:
        raise ValueError(f"a record must be a 5-tuple: {record!r}")
    name, base, bonus, attempts, start = record
    if type(name) is not str or name == "":
        raise ValueError(f"name must be a non-empty str: {name!r}")
    if not _is_int(base):
        raise ValueError(f"base must be an int: {base!r}")
    if not _is_int(bonus):
        raise ValueError(f"bonus must be an int: {bonus!r}")
    if not _is_int(attempts) or attempts <= 0:
        raise ValueError(f"attempts must be a positive int: {attempts!r}")
    if not _is_int(start) or start < 0:
        raise ValueError(f"start must be a non-negative int: {start!r}")


def _validate_records(records):
    if type(records) is not list:
        raise ValueError(f"records must be a list: {records!r}")
    seen = set()
    for record in records:
        _validate_record(record)
        name = record[0]
        if name in seen:
            raise ValueError(f"duplicate name: {name!r}")
        seen.add(name)


def record_score(record):
    """Return the score of a record: its base plus its bonus.

    record must be a tuple (name, base, bonus, attempts, start) whose fields follow
    the rules in the module docstring. Raises ValueError if record is not a tuple of
    length 5; name is not a non-empty str; base or bonus is not an int (bool is not
    accepted); attempts is not a positive int; or start is not a non-negative int.
    """
    _validate_record(record)
    return record[1] + record[2]


def _sort_key(record):
    return (-record_score(record), record[3], record[4], record[0])


def sort_records(records):
    """Return a new list with records in ranking order.

    Ranking order is score descending, attempts ascending, start ascending, then
    name in ascending Python string order. The input list is not changed. An empty
    list returns an empty list. Raises ValueError if records is not a list, any
    record fails the record rules, or two records have the same name.
    """
    _validate_records(records)
    return sorted(records, key=_sort_key)


def rank_records(records):
    """Return one dictionary per record in ranking order, adding its competition rank.

    Ties are decided by equal score, attempts, and start: tied records share one rank,
    and the rank after a tie skips the number tied. Within a tie records stay in name
    order. Each returned dictionary has keys "name", "score", "attempts", "start",
    and "rank"; score, attempts, start, and rank are ints. An empty list returns an
    empty list. Raises the same ValueErrors as sort_records.
    """
    ordered = sort_records(records)
    result = []
    i = 0
    n = len(ordered)
    while i < n:
        record = ordered[i]
        tie_key = (record_score(record), record[3], record[4])
        j = i + 1
        while j < n:
            later = ordered[j]
            if (record_score(later), later[3], later[4]) != tie_key:
                break
            j += 1
        rank = i + 1
        for index in range(i, j):
            item = ordered[index]
            result.append(
                {
                    "name": item[0],
                    "score": record_score(item),
                    "attempts": item[3],
                    "start": item[4],
                    "rank": rank,
                }
            )
        i = j
    return result


def qualified_names(records, min_score, max_attempts):
    """Return the names of records that meet min_score and max_attempts, in ranking order.

    A record qualifies when its score is at least min_score and its attempts count is at
    most max_attempts. min_score must be an int (bool is not accepted); max_attempts must
    be a positive int. Returns a list of strings, empty when none qualify or records is
    empty. Raises ValueError for invalid records, duplicate names, or invalid min_score
    or max_attempts.
    """
    _validate_records(records)
    if not _is_int(min_score):
        raise ValueError(f"min_score must be an int: {min_score!r}")
    if not _is_int(max_attempts) or max_attempts <= 0:
        raise ValueError(f"max_attempts must be a positive int: {max_attempts!r}")
    return [
        record[0]
        for record in sort_records(records)
        if record_score(record) >= min_score and record[3] <= max_attempts
    ]


def top_records(records, n):
    """Return the first n records in ranking order.

    n must be an int, 0 or larger (bool is not accepted). When n is greater than the
    number of records, all records are returned; n == 0 returns an empty list. Raises
    ValueError for invalid n or the same record errors as sort_records.
    """
    _validate_records(records)
    if not _is_int(n) or n < 0:
        raise ValueError(f"n must be a non-negative int: {n!r}")
    return sort_records(records)[:n]
'''


_NAMES = ("ann", "bo", "cid", "dee", "eve", "fay", "gus")


def _valid_record(rng: random.Random, name: str) -> tuple:
    return (
        name,
        rng.randint(-5, 15),
        rng.randint(-5, 15),
        rng.randint(1, 5),
        rng.randint(0, 50),
    )


def _bad_record(rng: random.Random) -> Any:
    kind = rng.randrange(8)
    if kind == 0:
        return None
    if kind == 1:
        return ("", 1, 2, 3, 4)
    if kind == 2:
        return ("a", True, 2, 3, 4)
    if kind == 3:
        return ("a", 1, 2, 0, 4)
    if kind == 4:
        return ("a", 1, 2, 3, -1)
    if kind == 5:
        return ("a", 1, 2, 3)
    if kind == 6:
        return ["a", 1, 2, 3, 4]
    return ("a", 1, 2, 3, True)


def _draw_records(rng: random.Random, bad: bool, allow_empty: bool) -> Any:
    if bad:
        if rng.random() < 0.2:
            return (1, 2, 3)  # records must be a list
        names = list(_NAMES)
        records = []
        count = rng.randint(1, 4)
        for i in range(count):
            if i > 0 and rng.random() < 0.35:
                if records and isinstance(records[0], tuple) and len(records[0]) == 5:
                    records.append(_valid_record(rng, records[0][0]))  # duplicate name
                else:
                    records.append(_bad_record(rng))
            elif not names:
                records.append(_bad_record(rng))
            else:
                records.append(_valid_record(rng, names.pop(rng.randrange(len(names)))))
        return records

    if allow_empty and rng.random() < 0.15:
        return []
    count = rng.randint(1, min(5, len(_NAMES)))
    return [_valid_record(rng, name) for name in rng.sample(_NAMES, count)]


def _draw_record(rng: random.Random, bad: bool) -> Any:
    if bad:
        return _bad_record(rng)
    return _valid_record(rng, rng.choice(_NAMES))


def _draw_qualified_args(rng: random.Random, bad: bool) -> tuple:
    records_bad = bad and rng.random() < 0.7
    records = _draw_records(rng, records_bad, allow_empty=True)

    if bad and rng.random() < 0.3:
        min_score = rng.choice(("5", True, 5.0))
    elif isinstance(records, list) and records:
        chosen = rng.choice(records)
        min_score = chosen[1] + chosen[2] if isinstance(chosen, tuple) and len(chosen) == 5 else 0
    else:
        min_score = rng.randint(-5, 10)

    if bad and rng.random() < 0.3:
        max_attempts = rng.choice((0, -1, True, "3"))
    elif isinstance(records, list) and records:
        values = [rec[3] for rec in records if isinstance(rec, tuple) and len(rec) == 5]
        max_attempts = rng.choice(values + [1, 3]) if values else rng.randint(1, 5)
    else:
        max_attempts = rng.randint(1, 5)

    return (records, min_score, max_attempts)


def _draw_top_args(rng: random.Random, bad: bool) -> tuple:
    records_bad = bad and rng.random() < 0.5
    records = _draw_records(rng, records_bad, allow_empty=True)

    if bad and rng.random() < 0.5:
        n = rng.choice((-1, True, "2"))
    else:
        length = len(records) if isinstance(records, list) else 0
        n = rng.randint(0, length + 2)
    return (records, n)


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(("record_score", "sort_records", "rank_records", "qualified_names", "top_records"))
    bad = rng.random() < 0.10

    if function == "record_score":
        args = (_draw_record(rng, bad),)
    elif function == "sort_records" or function == "rank_records":
        args = (_draw_records(rng, bad, allow_empty=True),)
    elif function == "qualified_names":
        args = _draw_qualified_args(rng, bad)
    else:
        args = _draw_top_args(rng, bad)
    return (function, args)


MODULE = ReferenceModule(
    name="score_rank",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("record_score", (("ann", 10, -2, 3, 7),)),
        ("record_score", (("ann", 1, 2, 3, True),)),
        ("sort_records", ([("b", 5, 0, 2, 10), ("a", 5, 0, 1, 10), ("c", 4, 0, 1, 0)],)),
        ("sort_records", ([("a", 1, 2, 3, 4), ("b", 1, 2, 3, 4)],)),
        ("rank_records", ([("b", 5, 0, 1, 9), ("a", 5, 0, 1, 9), ("c", 4, 0, 1, 9)],)),
        ("qualified_names", ([("x", 3, -1, 1, 0), ("y", 2, 0, 2, 1)], 3, 1)),
        ("qualified_names", ([], 0, 1)),
        ("top_records", ([("a", 0, 0, 1, 0), ("b", 1, 0, 1, 1)], 0)),
        ("top_records", ([("a", 0, 0, 1, 0)], 5)),
        ("sort_records", ((1, 2, 3),)),
        ("sort_records", ([("a", 1, 2, 3, 4), ("a", 1, 2, 3, 4)],)),
        ("rank_records", ([("a", 1, 2, 3, 4), ("a", 1, 2, 3, 4)],)),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
