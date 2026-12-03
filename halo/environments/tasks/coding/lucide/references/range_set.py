"""Reference module ``range_set``: a set of integers held as sorted, disjoint, non-adjacent closed ranges."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = '''
"""A set of integers stored as a list of closed ranges.

A range is a pair [low, high] of ints standing for every integer x with low <= x <= high, both ends
included, so [3, 5] holds 3, 4 and 5 and [4, 4] holds 4 alone. A range is valid when low <= high; every
method that takes a range raises ValueError when high < low. Two ranges are adjacent when one ends just
before the other starts, as [1, 3] and [4, 6] are.
"""


def _checked(low, high):
    if high < low:
        raise ValueError(f"range [{low}, {high}] ends before it starts")
    return [low, high]


class RangeSet:
    """A set of integers, kept as sorted, disjoint, non-adjacent closed ranges.

    The spans are the shortest list of ranges that holds exactly the integers of the set: sorted by low,
    no two of them share an integer and no two are adjacent (adding [4, 6] to a set holding [1, 3] leaves
    the single span [1, 6]). An empty set has no spans. Every method that returns ranges returns new lists
    [low, high] in this canonical form, sorted by low, and no method changes the lists it is given.
    """

    def __init__(self, ranges=()):
        """Build the set holding every integer of the given ranges, added in order as add does.

        ranges is a list of [low, high] pairs in any order, which may overlap or be adjacent. Raises
        ValueError on a range with high < low.
        """
        self._spans = []
        for low, high in ranges:
            self.add(low, high)

    def add(self, low, high):
        """Add every integer from low to high to the set; return None. Raises ValueError when high < low."""
        low, high = _checked(low, high)
        spans = []
        placed = False
        for start, end in self._spans:
            if end + 1 < low:
                spans.append([start, end])
            elif high + 1 < start:
                if not placed:
                    spans.append([low, high])
                    placed = True
                spans.append([start, end])
            else:
                low, high = min(low, start), max(high, end)
        if not placed:
            spans.append([low, high])
        self._spans = spans

    def remove(self, low, high):
        """Remove every integer from low to high from the set; return None.

        Integers of the range that are not in the set are ignored, and a span that the range cuts through is
        split in two: removing [4, 6] from a set holding [1, 10] leaves the spans [[1, 3], [7, 10]]. Raises
        ValueError when high < low.
        """
        low, high = _checked(low, high)
        spans = []
        for start, end in self._spans:
            if end < low or start > high:
                spans.append([start, end])
                continue
            if start < low:
                spans.append([start, low - 1])
            if end > high:
                spans.append([high + 1, end])
        self._spans = spans

    def contains(self, value):
        """Return True when the integer value is in the set, and False otherwise."""
        for start, end in self._spans:
            if value < start:
                return False
            if value <= end:
                return True
        return False

    def count(self):
        """Return how many integers the set holds (0 for an empty set)."""
        return sum(end - start + 1 for start, end in self._spans)

    def spans(self):
        """Return the spans of the set: a new list of [low, high] lists, sorted by low ([] when empty)."""
        return [[start, end] for start, end in self._spans]

    def intersection(self, ranges):
        """Return the spans of the integers that are both in the set and in at least one of the given ranges.

        ranges is a list of [low, high] pairs in any order, which may overlap; an empty list gives []. The set
        itself is left unchanged. With spans [[0, 4], [10, 14]], intersection([[3, 11], [13, 20]]) gives
        [[3, 4], [10, 11], [13, 14]]. Raises ValueError on a range with high < low.
        """
        other = RangeSet(ranges).spans()
        result = []
        for start, end in self._spans:
            for other_start, other_end in other:
                if other_start > end:
                    break
                low, high = max(start, other_start), min(end, other_end)
                if low <= high:
                    result.append([low, high])
        return result

    def union(self, ranges):
        """Return the spans of the integers that are in the set or in at least one of the given ranges.

        ranges is a list of [low, high] pairs in any order, which may overlap. The set itself is left
        unchanged. Raises ValueError on a range with high < low.
        """
        combined = RangeSet(self._spans)
        for low, high in ranges:
            combined.add(low, high)
        return combined.spans()

    def gaps(self, low, high):
        """Return the ranges of integers from low to high (both included) that are not in the set.

        The result lists the maximal runs of such integers, sorted, so no two of them are adjacent: it is []
        when the set holds every integer from low to high, and [[low, high]] when it holds none of them. With
        spans [[2, 4], [8, 9]], gaps(0, 10) gives [[0, 1], [5, 7], [10, 10]] and gaps(5, 7) gives [[5, 7]].
        Raises ValueError when high < low.
        """
        low, high = _checked(low, high)
        result = []
        cursor = low
        for start, end in self._spans:
            if end < cursor:
                continue
            if start > high:
                break
            if start > cursor:
                result.append([cursor, start - 1])
            cursor = end + 1
        if cursor <= high:
            result.append([cursor, high])
        return result

    def first_missing(self, value):
        """Return the smallest integer that is at least value and not in the set.

        That is value itself when the set does not hold it. With spans [[2, 4], [6, 6]], first_missing(2)
        gives 5, first_missing(6) gives 7 and first_missing(0) gives 0.
        """
        for start, end in self._spans:
            if start > value:
                return value
            if end >= value:
                return end + 1
        return value
'''

_RUN_SOURCE = """
import copy
def run(mod, case):
    initial, operations = case
    ranges = mod.RangeSet(copy.deepcopy(initial))
    results = []
    for operation in operations:
        name, arguments = operation[0], copy.deepcopy(list(operation[1:]))
        try:
            results.append(getattr(ranges, name)(*arguments))
        except Exception as error:
            results.append("!" + type(error).__name__)
    return results
"""

_OPERATIONS = ("add", "remove", "contains", "count", "spans", "intersection", "union", "gaps", "first_missing")


def _range(rng: random.Random, bad: bool = False) -> list[int]:
    low = rng.randint(0, 24)
    if bad:
        return [low, low - rng.choice((1, 1, 3))]
    return [low, low + rng.choice((0, 0, 1, 2, 3, 5, 8))]


def _ranges(rng: random.Random, most: int, bad: bool = False) -> list[list[int]]:
    ranges = [_range(rng) for _ in range(rng.randint(0, most))]
    if bad:
        ranges.insert(rng.randint(0, len(ranges)), _range(rng, bad=True))
    return ranges


def _operation(rng: random.Random) -> tuple:
    name = rng.choice(_OPERATIONS)
    bad = rng.random() < 0.035
    if name in ("add", "remove", "gaps"):
        return (name, *_range(rng, bad))
    if name in ("intersection", "union"):
        return (name, _ranges(rng, 3, bad))
    if name in ("contains", "first_missing"):
        return (name, rng.randint(-2, 34))
    return (name,)


def _draw_case(rng: random.Random) -> Any:
    return (_ranges(rng, 3), [_operation(rng) for _ in range(rng.randint(2, 7))])


def _describe_case(case: Any) -> str:
    initial, operations = case
    calls = [f"{operation[0]}({', '.join(repr(argument) for argument in operation[1:])})" for operation in operations]
    return f"RangeSet({initial!r}) then {', '.join(calls)}"


MODULE = ReferenceModule(
    name="range_set",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ([[1, 3]], [("add", 4, 6), ("spans",), ("add", 8, 9), ("spans",), ("count",)]),
        ([[1, 10]], [("remove", 4, 6), ("spans",), ("remove", 1, 1), ("remove", 10, 12), ("spans",)]),
        ([[5, 5], [1, 2], [8, 9]], [("add", 3, 7), ("spans",), ("add", 2, 1), ("contains", 9), ("contains", 10)]),
        ([[0, 4], [10, 14]], [("intersection", [[3, 11], [13, 20]]), ("union", [[5, 9]]), ("spans",)]),
        ([[2, 4], [8, 9]], [("gaps", 0, 10), ("gaps", 2, 4), ("gaps", 5, 7), ("gaps", 3, 2)]),
        ([[2, 4], [6, 6]], [("first_missing", 2), ("first_missing", 5), ("first_missing", 6), ("first_missing", 0)]),
        ([], [("count",), ("spans",), ("gaps", 1, 3), ("intersection", []), ("first_missing", -4)]),
        ([[1, 3]], [("intersection", [[0, 1], [3, 3]]), ("union", [[5, 6], [4, 4]]), ("count",)]),
    ),
    run_source=_RUN_SOURCE,
    describe_case=_describe_case,
    kind="class",
    split="eval",
)
