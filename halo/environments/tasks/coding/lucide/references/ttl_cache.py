"""The ``ttl_cache`` reference module: a capacity- and time-bounded cache driven by an explicit integer clock."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = '''
"""A cache with a capacity and a time to live, driven by an explicit integer clock.

Every method except stats and the constructor takes the current time `now`, an int. The clock starts at 0 and
never goes back: a call whose `now` is below the latest `now` the cache accepted (0 before the first call) raises
ValueError. A call that raises changes nothing, the clock included.

The cache stores entries, each a key, a value and an expiry time. An entry stored at time t with time to live d
expires at t + d: it is live at every time below t + d and expired at t + d and at every later time. An expired
entry stays stored until a method removes it; get, put, delete, purge and resize remove expired entries as each of
them states, and every expired entry removed that way adds 1 to the expirations counter. The number of entries the
cache stores counts expired entries until they are removed.

The stored keys are kept in recency order, from least to most recently used. Storing a key with put, and a get that
finds its entry live, make that key the most recently used one; nothing else changes the order. Evicting means
removing the least recently used entry; every entry evicted adds 1 to the evictions counter.

When several checks of a method fail, the first one in the order the method lists decides the exception.
"""


class TTLCache:
    """An empty cache holding at most `capacity` entries, whose entries live `default_ttl` time units by default.

    Checks, in order: capacity below 1 raises ValueError; default_ttl below 1 raises ValueError.
    """

    def __init__(self, capacity, default_ttl):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        if default_ttl < 1:
            raise ValueError("default_ttl must be at least 1")
        self.capacity = capacity
        self.default_ttl = default_ttl
        self._entries = {}
        self._recency = []
        self._clock = 0
        self._counters = {"hits": 0, "misses": 0, "evictions": 0, "expirations": 0}

    def get(self, key, now):
        """The value of `key`, or None when it has no live entry.

        Checks: the clock. A live entry counts a hit, becomes the most recently used and keeps its expiry time. An
        expired entry of `key` is removed (an expiration), then the call counts a miss and returns None, as it does
        when `key` is not stored.
        """
        self._advance(now)
        if key in self._entries and self._is_expired(key, now):
            self._expire(key)
        if key not in self._entries:
            self._counters["misses"] += 1
            return None
        self._counters["hits"] += 1
        self._touch(key)
        return self._entries[key][0]

    def put(self, key, value, now, ttl=None):
        """Store `value` under `key`, to expire at now + ttl, or at now + default_ttl when ttl is None.

        Checks, in order: a ttl below 1 raises ValueError; then the clock. When `key` is stored, live or expired,
        its value and expiry time are replaced, and nothing is removed or counted. Otherwise, when the cache stores
        `capacity` entries, every expired entry is removed first; if it still stores `capacity` entries, the least
        recently used one is evicted. Either way `key` becomes the most recently used key.
        Returns the list of evicted keys, [] or [the evicted key]; expired entries removed are not listed.
        """
        if ttl is None:
            ttl = self.default_ttl
        elif ttl < 1:
            raise ValueError("ttl must be at least 1")
        self._advance(now)
        evicted = [] if key in self._entries else self._make_room(now, self.capacity - 1)
        self._entries[key] = [value, now + ttl]
        self._touch(key)
        return evicted

    def delete(self, key, now):
        """Remove the entry of `key`.

        Checks: the clock. Returns True when the entry was live. An expired entry is removed too, as an
        expiration, and the call returns False, as it does when `key` is not stored.
        """
        self._advance(now)
        if key not in self._entries:
            return False
        if self._is_expired(key, now):
            self._expire(key)
            return False
        self._remove(key)
        return True

    def purge(self, now):
        """Remove every expired entry. Checks: the clock.

        Returns the removed keys from least to most recently used ([] when none was expired).
        """
        self._advance(now)
        return self._drop_expired(now)

    def resize(self, capacity, now):
        """Change the capacity to `capacity`.

        Checks, in order: capacity below 1 raises ValueError; then the clock. When the cache then stores more than
        `capacity` entries, every expired entry is removed first; while it still stores more than `capacity`
        entries, the least recently used one is evicted.
        Returns the list of evicted keys in the order they were evicted ([] when none was); expired entries removed
        are not listed.
        """
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self._advance(now)
        self.capacity = capacity
        return self._make_room(now, capacity)

    def keys(self, now):
        """The keys of the live entries from least to most recently used. Checks: the clock.

        Removes, counts and reorders nothing.
        """
        self._advance(now)
        return [key for key in self._recency if not self._is_expired(key, now)]

    def remaining(self, key, now):
        """The time the entry of `key` has left to live, its expiry time minus now, which is at least 1.

        Checks: the clock. Returns None when `key` is not stored or its entry is expired. Removes, counts and
        reorders nothing.
        """
        self._advance(now)
        if key not in self._entries or self._is_expired(key, now):
            return None
        return self._entries[key][1] - now

    def stats(self):
        """The counters as a dict with the keys "hits", "misses", "evictions" and "expirations", all 0 at first.

        Takes no time and checks no clock.
        """
        return dict(self._counters)

    def _advance(self, now):
        if now < self._clock:
            raise ValueError(f"the clock went back from {self._clock} to {now}")
        self._clock = now

    def _is_expired(self, key, now):
        return now >= self._entries[key][1]

    def _touch(self, key):
        if key in self._recency:
            self._recency.remove(key)
        self._recency.append(key)

    def _remove(self, key):
        del self._entries[key]
        self._recency.remove(key)

    def _expire(self, key):
        self._remove(key)
        self._counters["expirations"] += 1

    def _drop_expired(self, now):
        expired = [key for key in self._recency if self._is_expired(key, now)]
        for key in expired:
            self._expire(key)
        return expired

    def _make_room(self, now, limit):
        if len(self._entries) <= limit:
            return []
        self._drop_expired(now)
        evicted = []
        while len(self._entries) > limit:
            key = self._recency[0]
            self._remove(key)
            self._counters["evictions"] += 1
            evicted.append(key)
        return evicted
'''

_RUN_SOURCE = """
import copy


def run(mod, case):
    arguments, operations = case
    cache = mod.TTLCache(*arguments)
    results = []
    for name, *operands in operations:
        try:
            results.append(copy.deepcopy(getattr(cache, name)(*copy.deepcopy(operands))))
        except Exception as error:
            results.append("!" + type(error).__name__)
    return results
"""

_KEYS = ("a", "b", "c", "d", "e")
_OPERATIONS = ("put", "get", "delete", "purge", "resize", "keys", "remaining", "stats")
_OPERATION_WEIGHTS = (8, 6, 2, 2, 2, 2, 2, 2)
_STEPS = (0, 0, 1, 1, 1, 2, 3)
# Shares of draws with a bad constructor argument, and with one operation made to raise.
_BAD_CONSTRUCTOR_SHARE = 0.04
_ERROR_SHARE = 0.1
_SHORT_SHARE = 0.6


def _draw_operation(rng: random.Random, now: int, faulty: bool) -> tuple:
    """One operation at time ``now``; a ``faulty`` one sends the clock back, or gives a ttl or capacity below 1."""
    name = rng.choice(("put", "resize", "get")) if faulty else rng.choices(_OPERATIONS, weights=_OPERATION_WEIGHTS)[0]
    key = rng.choice(_KEYS[:3]) if rng.random() < 0.7 else rng.choice(_KEYS)
    if faulty and (name == "get" or rng.random() < 0.5):
        now = rng.choice((now - 1, -1))
    if name == "put":
        ttl = 0 if faulty else rng.choice((None, None, 1, 2, 3))
        return ("put", key, rng.randint(1, 99), now) + (() if ttl is None else (ttl,))
    if name == "resize":
        return ("resize", 0 if faulty else rng.randint(1, 4), now)
    if name in ("get", "delete", "remaining"):
        return (name, key, now)
    if name == "stats":
        return ("stats",)
    return (name, now)


def _draw_case(rng: random.Random) -> Any:
    capacity, default_ttl = rng.randint(1, 4), rng.randint(1, 5)
    if rng.random() < _BAD_CONSTRUCTOR_SHARE:
        capacity, default_ttl = rng.choice(((0, default_ttl), (capacity, 0), (-1, -1)))
    length = rng.randint(1, 5) if rng.random() < _SHORT_SHARE else rng.randint(6, 14)
    error_at = rng.randrange(length) if rng.random() < _ERROR_SHARE else None
    now = 0
    operations = []
    for index in range(length):
        now += rng.choice(_STEPS)
        operation = _draw_operation(rng, now, index == error_at)
        operations.append(operation)
    return ((capacity, default_ttl), operations)


def _describe_case(case: Any) -> str:
    arguments, operations = case
    calls = [f"{name}({', '.join(repr(operand) for operand in operands)})" for name, *operands in operations]
    return f"TTLCache({', '.join(repr(argument) for argument in arguments)}) then {', '.join(calls)}"


MODULE = ReferenceModule(
    name="ttl_cache",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ((1, 2), [("put", "a", 1, 0), ("get", "a", 1), ("get", "a", 2), ("stats",)]),
        ((2, 5), [("put", "a", 1, 0), ("put", "b", 2, 0), ("get", "a", 1), ("put", "c", 3, 1), ("keys", 1)]),
        ((2, 5), [("put", "a", 1, 0, 1), ("put", "b", 2, 0), ("put", "c", 3, 1), ("stats",)]),
        ((2, 3), [("put", "a", 1, 2), ("remaining", "a", 4), ("remaining", "a", 5), ("get", "a", 1)]),
        ((3, 2), [("put", "a", 1, 0), ("put", "a", 2, 1, 0), ("delete", "a", 3), ("delete", "a", 3)]),
        ((3, 4), [("put", "a", 1, 0), ("put", "b", 2, 0, 1), ("put", "c", 3, 0), ("resize", 1, 1), ("stats",)]),
        ((2, 1), [("put", "a", 1, 0), ("put", "b", 2, 0), ("purge", 1), ("purge", 1), ("stats",)]),
        ((0, 1), [("get", "a", 0)]),
        ((1, 0), [("stats",)]),
        ((1, 3), [("put", "a", 1, 0), ("get", "a", 2), ("put", "a", 5, 2), ("get", "a", 4), ("resize", 0, 4)]),
    ),
    run_source=_RUN_SOURCE,
    describe_case=_describe_case,
    kind="class",
    split="eval",
)
