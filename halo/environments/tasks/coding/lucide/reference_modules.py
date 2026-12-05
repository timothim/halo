"""The library of reference modules Lucide's bug-fix tasks mutate: stdlib-only sources whose docstrings are the spec.

Each module carries a seeded case generator, hand-picked edge cases and the source of the ``run(mod, case)`` that
executes one case against it, and serves the train split, the held-out eval split or neither. Cases and outputs are
built from literals, so they survive ``repr`` -> ``ast.literal_eval``. A model-written module names its origin.
"""

import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from halo.environments.tasks.coding.lucide.task_rows import TaskSplit

FUNCTION_RUN_SOURCE = """
import copy
def run(mod, case):
    fname, args = case
    return getattr(mod, fname)(*copy.deepcopy(list(args)))
"""
# A class module's case ``(class_name, constructor_args, [(method, args), ...])``: the methods' results, in order.
METHOD_CALLS_RUN_SOURCE = """
import copy
def run(mod, case):
    class_name, arguments, calls = case
    instance = getattr(mod, class_name)(*copy.deepcopy(list(arguments)))
    return [getattr(instance, method)(*copy.deepcopy(list(operands))) for method, operands in calls]
"""


def _describe_call(case: Any) -> str:
    function_name, args = case
    return f"{function_name}({', '.join(repr(arg) for arg in args)})"


def describe_method_calls(case: Any) -> str:
    """A case of :data:`METHOD_CALLS_RUN_SOURCE` as the calls it makes: ``Queue(2) then push(1), pop()``."""
    class_name, arguments, calls = case
    built = _describe_call((class_name, arguments))
    return f"{built} then {', '.join(_describe_call(call) for call in calls)}" if calls else built


@dataclass(frozen=True)
class ModuleOrigin:
    """Who wrote a model-written reference module: the service and model that drafted it, and the model whose blind
    rewrite from the docstrings alone agreed with it on every validation case."""

    service: str
    model: str
    rewrite_model: str


@dataclass(frozen=True)
class ReferenceModule:
    """One reference module: its source, how to draw and run a case, and which split it serves. ``split`` is
    ``None`` for a module in neither split: it shares a rule with a held-out module, and stays in the library only so
    the rows already generated from it still grade. ``origin`` is ``None`` for a hand-written module; a model-written
    one serves the train split only. ``sandboxed_outputs``, set only on a model-written candidate under validation,
    computes each case's reference result in a sandbox, so the candidate's source never runs in this process."""

    name: str
    source: str
    draw_case: Callable[[random.Random], Any]
    edge_cases: tuple[Any, ...] = ()
    run_source: str = FUNCTION_RUN_SOURCE
    describe_case: Callable[[Any], str] = _describe_call
    kind: Literal["functions", "class"] = "functions"
    split: TaskSplit | None = "train"
    origin: ModuleOrigin | None = None
    sandboxed_outputs: Callable[[Sequence[Any]], list[Any]] | None = None

    def __post_init__(self) -> None:
        if self.origin is not None and self.split != "train":
            raise ValueError(
                f"reference module {self.name!r} was written by {self.origin.model}, and a model-written module serves "
                f"the train split only, never {self.split!r}: an evaluation source must be one no model drafted"
            )

    @property
    def filename(self) -> str:
        return f"{self.name}.py"


def reference_member(source: str, name: str) -> Any:
    """The function or class ``name`` of a reference source, so a case generator builds its inputs from the reference
    itself."""
    namespace: dict[str, Any] = {}
    exec(compile(source, f"<reference {name}>", "exec"), namespace)
    return namespace[name]


_INTERVALS_SOURCE = '''
def merge_intervals(intervals):
    """Merge overlapping or touching closed intervals.

    intervals: list of [start, end] pairs of ints with start <= end, in any order.
    Returns a new list of [start, end] pairs sorted by start, where intervals that overlap
    or touch (next start <= current end) are merged into one. The input is not modified.
    """
    if not intervals:
        return []
    ordered = sorted([list(iv) for iv in intervals], key=lambda iv: iv[0])
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start <= last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return merged
'''


def _draw_intervals_case(rng: random.Random) -> Any:
    intervals = []
    for _ in range(rng.randint(0, 7)):
        start = rng.randint(0, 25)
        intervals.append([start, start + rng.randint(0, 6)])
    return ("merge_intervals", (intervals,))


_ROMAN_SOURCE = '''
def to_roman(n):
    """Convert an int 1 <= n <= 3999 to a Roman numeral with subtractive notation (IV, IX, XL, XC, CD, CM)."""
    values = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
              (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = []
    for value, symbol in values:
        while n >= value:
            out.append(symbol)
            n -= value
    return "".join(out)


def from_roman(s):
    """Convert a valid Roman numeral (as produced by to_roman) back to an int."""
    vals = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    for i, ch in enumerate(s):
        v = vals[ch]
        if i + 1 < len(s) and vals[s[i + 1]] > v:
            total -= v
        else:
            total += v
    return total
'''
_TO_ROMAN = reference_member(_ROMAN_SOURCE, "to_roman")


def _draw_roman_case(rng: random.Random) -> Any:
    n = rng.choice([rng.randint(1, 50), rng.randint(1, 3999), rng.choice([4, 9, 14, 40, 90, 400, 900, 1994, 3999])])
    if rng.random() < 0.5:
        return ("to_roman", (n,))
    return ("from_roman", (_TO_ROMAN(n),))


_SEMVER_SOURCE = '''
def compare_versions(a, b):
    """Compare two versions 'MAJOR.MINOR.PATCH' with an optional '-PRERELEASE' suffix.

    Numeric parts compare as integers. A version with a pre-release suffix is lower than the
    same version without one; two pre-release suffixes compare as plain strings.
    Returns -1 if a < b, 0 if they are equal, 1 if a > b.
    """
    def parse(v):
        core, _, pre = v.partition("-")
        major, minor, patch = (int(x) for x in core.split("."))
        return (major, minor, patch), pre

    (ca, pa), (cb, pb) = parse(a), parse(b)
    if ca != cb:
        return -1 if ca < cb else 1
    if pa == pb:
        return 0
    if not pa:
        return 1
    if not pb:
        return -1
    return -1 if pa < pb else 1
'''


def _draw_version(rng: random.Random) -> str:
    core = ".".join(str(rng.choice([0, 1, 2, 9, 10, 11])) for _ in range(3))
    pre = rng.choice(["", "", "alpha", "beta", "rc1", "rc2"])
    return core + (f"-{pre}" if pre else "")


def _draw_semver_case(rng: random.Random) -> Any:
    a = _draw_version(rng)
    r = rng.random()
    if r < 0.25:
        b = a
    elif r < 0.5:
        b = a.split("-")[0] + rng.choice(["", "-alpha", "-rc1"])
    else:
        b = _draw_version(rng)
    return ("compare_versions", (a, b))


_LRU_SOURCE = '''
class LRUCache:
    """Least-recently-used cache with a fixed capacity >= 1.

    get(key) returns the stored value, or -1 if the key is absent, and marks the key as most
    recently used. put(key, value) inserts or updates the key and marks it most recently used;
    if the cache then holds more than `capacity` keys, the least recently used key is evicted.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.data = {}
        self.order = []

    def get(self, key):
        if key not in self.data:
            return -1
        self.order.remove(key)
        self.order.append(key)
        return self.data[key]

    def put(self, key, value):
        if key in self.data:
            self.order.remove(key)
        self.data[key] = value
        self.order.append(key)
        if len(self.order) > self.capacity:
            oldest = self.order.pop(0)
            del self.data[oldest]
'''

_LRU_RUN_SOURCE = """
def run(mod, case):
    capacity, ops = case
    cache = mod.LRUCache(capacity)
    out = []
    for op in ops:
        if op[0] == "put":
            cache.put(op[1], op[2])
        else:
            out.append(cache.get(op[1]))
    return out
"""


def _draw_lru_case(rng: random.Random) -> Any:
    capacity = rng.randint(1, 3)
    ops = []
    for _ in range(rng.randint(3, 12)):
        key = rng.randint(0, 4)
        if rng.random() < 0.55:
            ops.append(("put", key, rng.randint(1, 99)))
        else:
            ops.append(("get", key))
    return (capacity, ops)


def _describe_lru_case(case: Any) -> str:
    capacity, ops = case
    calls = [f"put({op[1]}, {op[2]})" if op[0] == "put" else f"get({op[1]})" for op in ops]
    return f"LRUCache({capacity}) then {', '.join(calls)}"


_WRAP_SOURCE = '''
def wrap(text, width):
    """Greedy word wrap.

    Words in `text` are separated by single spaces. Returns a list of lines; each line joins
    words with single spaces and is at most `width` characters long, except that a single word
    longer than `width` goes alone on its own line. Each line takes as many words as fit.
    An empty text returns [].
    """
    words = text.split(" ") if text else []
    lines, current = [], ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines
'''


def _draw_wrap_case(rng: random.Random) -> Any:
    words = ["".join(rng.choice("abcdefgh") for _ in range(rng.randint(1, 9))) for _ in range(rng.randint(0, 9))]
    return ("wrap", (" ".join(words), rng.randint(3, 14)))


_STATS_SOURCE = '''
def median(xs):
    """Median of a non-empty list of numbers (the mean of the two middle values for an even length)."""
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2


def mode(xs):
    """Most frequent value of a non-empty list; ties go to the smallest value."""
    counts = {}
    for x in xs:
        counts[x] = counts.get(x, 0) + 1
    best = max(counts.values())
    return min(x for x, c in counts.items() if c == best)
'''


def _draw_stats_case(rng: random.Random) -> Any:
    xs = [rng.randint(-5, 9) for _ in range(rng.randint(1, 8))]
    return (rng.choice(["median", "mode"]), (xs,))


_LEDGER_SOURCE = '''
def apply_transactions(balance, transactions, overdraft_limit=0):
    """Apply transactions in order to a starting balance (int cents).

    Each transaction is ("deposit", amount) or ("withdraw", amount) with amount > 0.
    A withdrawal is rejected (skipped) if it would make the balance go below -overdraft_limit.
    Returns (final_balance, number_of_rejected_withdrawals).
    """
    rejected = 0
    for kind, amount in transactions:
        if kind == "deposit":
            balance += amount
        elif balance - amount >= -overdraft_limit:
            balance -= amount
        else:
            rejected += 1
    return balance, rejected
'''


def _draw_ledger_case(rng: random.Random) -> Any:
    balance = rng.randint(0, 60)
    limit = rng.choice([0, 0, 10, 25])
    running = balance
    transactions = []
    for _ in range(rng.randint(1, 8)):
        if rng.random() < 0.4:
            amount = rng.randint(1, 40)
            transactions.append(("deposit", amount))
            running += amount
        else:
            # Some withdrawals take the balance to exactly -limit, the boundary the spec names.
            amount = running + limit if rng.random() < 0.3 and running + limit > 0 else rng.randint(1, 70)
            transactions.append(("withdraw", amount))
            if running - amount >= -limit:
                running -= amount
    if limit == 0 and rng.random() < 0.5:
        return ("apply_transactions", (balance, transactions))
    return ("apply_transactions", (balance, transactions, limit))


_RATELIMIT_SOURCE = '''
class TokenBucket:
    """Token bucket rate limiter.

    The bucket holds at most `capacity` tokens and starts full. Tokens refill continuously at
    `rate` tokens per second. allow(t) is called with non-decreasing timestamps t in seconds;
    it first refills for the time elapsed since the previous call (or since t = 0 for the
    first call), then consumes one token and returns True if at least one token is available,
    and otherwise returns False.
    """

    def __init__(self, capacity, rate):
        self.capacity = capacity
        self.rate = rate
        self.tokens = float(capacity)
        self.last = 0.0

    def allow(self, t):
        self.tokens = min(self.capacity, self.tokens + (t - self.last) * self.rate)
        self.last = t
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False
'''

_RATELIMIT_RUN_SOURCE = """
def run(mod, case):
    capacity, rate, times = case
    bucket = mod.TokenBucket(capacity, rate)
    return [bucket.allow(t) for t in times]
"""


def _draw_ratelimit_case(rng: random.Random) -> Any:
    capacity = rng.randint(1, 4)
    rate = rng.choice([0.5, 1, 2, 4])
    t, times = 0.0, []
    # Quarter-second steps keep every token count exact in binary floating point.
    for _ in range(rng.randint(2, 10)):
        t += rng.choice([0, 0, 0.25, 0.5, 1, 2])
        times.append(t)
    return (capacity, rate, times)


def _describe_ratelimit_case(case: Any) -> str:
    capacity, rate, times = case
    return f"TokenBucket({capacity}, {rate}) then allow(t) for t in {times}"


_RLE_SOURCE = '''
def encode(s):
    """Run-length encode a string of letters: "aaabcc" -> "a3b1c2". An empty string gives ""."""
    if not s:
        return ""
    out = []
    current, count = s[0], 1
    for ch in s[1:]:
        if ch == current:
            count += 1
        else:
            out.append(f"{current}{count}")
            current, count = ch, 1
    out.append(f"{current}{count}")
    return "".join(out)


def decode(s):
    """Inverse of encode: "a3b1c2" -> "aaabcc". Counts may have several digits."""
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        j = i + 1
        while j < len(s) and s[j].isdigit():
            j += 1
        out.append(ch * int(s[i + 1:j]))
        i = j
    return "".join(out)
'''
_RLE_ENCODE = reference_member(_RLE_SOURCE, "encode")


def _draw_rle_case(rng: random.Random) -> Any:
    s = "".join(rng.choice("abc") * rng.choice([1, 1, 2, 3, 11]) for _ in range(rng.randint(0, 6)))
    if rng.random() < 0.5:
        return ("encode", (s,))
    return ("decode", (_RLE_ENCODE(s),))


_SEARCH_SOURCE = '''
def find_first(xs, target):
    """Index of the first occurrence of target in the sorted (non-decreasing) list xs, or -1 if absent."""
    lo, hi = 0, len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(xs) and xs[lo] == target:
        return lo
    return -1
'''


def _draw_search_case(rng: random.Random) -> Any:
    xs = sorted(rng.randint(0, 9) for _ in range(rng.randint(0, 10)))
    target = rng.choice(xs) if xs and rng.random() < 0.7 else rng.randint(-1, 10)
    return ("find_first", (xs, target))


_TOTALS_SOURCE = '''
def group_totals(rows, key, value):
    """Sum row[value] for each distinct row[key].

    rows is a list of dicts. Rows missing the key field or the value field are ignored.
    Returns a list of (key_value, total) tuples sorted by total descending, and by key_value
    ascending when totals are equal.
    """
    totals = {}
    for row in rows:
        if key not in row or value not in row:
            continue
        totals[row[key]] = totals.get(row[key], 0) + row[value]
    return sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
'''


def _draw_totals_case(rng: random.Random) -> Any:
    rows = []
    for _ in range(rng.randint(0, 8)):
        row = {}
        if rng.random() < 0.9:
            row["region"] = rng.choice(["north", "south", "east", "west"])
        if rng.random() < 0.9:
            row["amount"] = rng.randint(0, 20)
        rows.append(row)
    return ("group_totals", (rows, "region", "amount"))


SHORT_MODULES: tuple[ReferenceModule, ...] = (
    ReferenceModule(
        "intervals",
        _INTERVALS_SOURCE,
        _draw_intervals_case,
        edge_cases=(
            ("merge_intervals", ([[1, 3], [3, 5]],)),
            ("merge_intervals", ([[5, 8], [1, 2], [2, 4]],)),
            ("merge_intervals", ([],)),
            ("merge_intervals", ([[1, 10], [2, 3]],)),
        ),
        split="eval",
    ),
    ReferenceModule(
        "roman",
        _ROMAN_SOURCE,
        _draw_roman_case,
        edge_cases=(
            ("to_roman", (4,)),
            ("to_roman", (9,)),
            ("to_roman", (1994,)),
            ("from_roman", ("XIV",)),
            ("from_roman", ("MCMXCIV",)),
            ("to_roman", (3999,)),
        ),
    ),
    ReferenceModule(
        "semver",
        _SEMVER_SOURCE,
        _draw_semver_case,
        edge_cases=(
            ("compare_versions", ("1.2.3", "1.2.3")),
            ("compare_versions", ("1.10.0", "1.9.0")),
            ("compare_versions", ("1.0.0-rc1", "1.0.0")),
            ("compare_versions", ("2.0.0-alpha", "2.0.0-beta")),
        ),
        split="eval",
    ),
    ReferenceModule(
        "lru",
        _LRU_SOURCE,
        _draw_lru_case,
        edge_cases=(
            (2, [("put", 1, 1), ("put", 2, 2), ("get", 1), ("put", 3, 3), ("get", 2), ("get", 1)]),
            (1, [("put", 1, 5), ("put", 1, 6), ("get", 1)]),
        ),
        run_source=_LRU_RUN_SOURCE,
        describe_case=_describe_lru_case,
        kind="class",
        split="eval",
    ),
    ReferenceModule(
        "wrap",
        _WRAP_SOURCE,
        _draw_wrap_case,
        edge_cases=(
            ("wrap", ("aaa bb cc", 6)),
            ("wrap", ("", 5)),
            ("wrap", ("abcdefgh ab", 4)),
            ("wrap", ("ab cd", 5)),
        ),
        split="eval",
    ),
    ReferenceModule(
        "stats",
        _STATS_SOURCE,
        _draw_stats_case,
        edge_cases=(
            ("median", ([3, 1, 2],)),
            ("median", ([4, 1, 3, 2],)),
            ("mode", ([2, 2, 1, 1],)),
            ("mode", ([5],)),
        ),
    ),
    ReferenceModule(
        "ledger",
        _LEDGER_SOURCE,
        _draw_ledger_case,
        edge_cases=(
            ("apply_transactions", (10, [("withdraw", 10)])),
            ("apply_transactions", (5, [("withdraw", 15)], 10)),
            ("apply_transactions", (0, [("deposit", 5), ("withdraw", 6)])),
        ),
    ),
    ReferenceModule(
        "ratelimit",
        _RATELIMIT_SOURCE,
        _draw_ratelimit_case,
        edge_cases=((1, 1, [0, 0, 1]), (2, 2, [0, 0, 0, 0.5, 0.5]), (3, 1, [5, 5, 5, 5])),
        run_source=_RATELIMIT_RUN_SOURCE,
        describe_case=_describe_ratelimit_case,
        kind="class",
        split="eval",
    ),
    ReferenceModule(
        "rle",
        _RLE_SOURCE,
        _draw_rle_case,
        edge_cases=(("encode", ("aaabcc",)), ("decode", ("a12b1",)), ("encode", ("",)), ("decode", ("c3",))),
    ),
    ReferenceModule(
        "search",
        _SEARCH_SOURCE,
        _draw_search_case,
        edge_cases=(
            ("find_first", ([1, 2, 2, 2, 3], 2)),
            ("find_first", ([], 1)),
            ("find_first", ([1, 3], 4)),
            ("find_first", ([5, 5], 5)),
        ),
    ),
    ReferenceModule(
        "totals",
        _TOTALS_SOURCE,
        _draw_totals_case,
        edge_cases=(
            (
                "group_totals",
                ([{"region": "a", "amount": 2}, {"region": "b", "amount": 2}], "region", "amount"),
            ),
            ("group_totals", ([{"region": "a"}, {"amount": 3}], "region", "amount")),
        ),
    ),
)
