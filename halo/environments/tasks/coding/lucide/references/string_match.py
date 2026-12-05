"""Reference module ``string_match``: Exact and edit-based helpers for comparing strings. Drafted by
deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
import string
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = r'''
"""Exact and edit-based helpers for comparing strings.

The functions in this module work with ordinary Python strings. A "character" is one Python string
element, so indexing follows Python's usual behaviour.
"""


def longest_common_prefix(left, right):
    """Return the longest string that is a prefix of both left and right.

    The prefix is formed by taking characters from the start of the two strings while they are equal.
    When the strings do not start with the same character, or when either is empty, the result is "".
    No case folding or other normalization is applied.
    """
    shared = 0
    while shared < len(left) and shared < len(right) and left[shared] == right[shared]:
        shared += 1
    return left[:shared]


def longest_common_suffix(left, right):
    """Return the longest string that is a suffix of both left and right.

    The suffix is formed by taking characters from the end of the two strings while they are equal.
    When the strings do not end with the same character, or when either is empty, the result is "".
    No case folding or other normalization is applied.
    """
    limit = min(len(left), len(right))
    shared = 0
    while shared < limit and left[len(left) - 1 - shared] == right[len(right) - 1 - shared]:
        shared += 1
    return left[len(left) - shared:] if shared else ""


def _substitution_cost(first, second):
    """Return the cost of replacing first by second in edit_distance."""
    if first == second:
        return 0
    if first.lower() == second.lower():
        return 1
    return 2


def edit_distance(source, target):
    """Return the minimum integer cost to transform source into target.

    Three operations are allowed:
      - insert one character: cost 1;
      - delete one character: cost 1;
      - substitute one character for one character: cost 0 if the two characters are equal,
        cost 1 if they are different but their lowercased forms compare equal
        (using Python's str.lower() on each single-character string), and cost 2 otherwise.

    Any sequence of these operations may be used, and the cheapest total is returned.
    """
    previous = list(range(len(target) + 1))
    for i, source_char in enumerate(source, start=1):
        current = [i] * (len(target) + 1)
        for j, target_char in enumerate(target, start=1):
            inserted = current[j - 1] + 1
            deleted = previous[j] + 1
            substituted = previous[j - 1] + _substitution_cost(source_char, target_char)
            current[j] = min(inserted, deleted, substituted)
        previous = current
    return previous[len(target)]


def _parse_pattern(pattern):
    """Parse a wildcard pattern into tokens, or raise ValueError on a bad escape.

    A backslash must be followed by '*', '?' or another backslash; it escapes that following
    character so that it is treated as a literal.
    """
    tokens = []
    i = 0
    while i < len(pattern):
        character = pattern[i]
        if character == "\\":
            if i + 1 == len(pattern):
                raise ValueError("a backslash at the end of a pattern has no escaped character")
            following = pattern[i + 1]
            if following not in ("*", "?", "\\"):
                raise ValueError(
                    f"a backslash before {following!r} is not allowed; only \\\\, \\* and \\? are"
                )
            tokens.append(("literal", following))
            i += 2
        elif character == "*":
            tokens.append(("star", None))
            i += 1
        elif character == "?":
            tokens.append(("any", None))
            i += 1
        else:
            tokens.append(("literal", character))
            i += 1
    return tokens


def wildcard_match(pattern, text):
    """Return True when text matches pattern.

    Pattern syntax:
      - a literal character matches that character exactly;
      - '?' matches exactly one character of text;
      - '*' matches any sequence of characters, including the empty sequence;
      - a backslash escapes the next character: '\\*' matches a literal '*',
        '\\?' matches a literal '?', and '\\\\' matches a literal '\\'.
        A backslash before any other character, or at the end of the pattern, is invalid.

    An empty pattern matches exactly the empty text. Raises ValueError on an invalid escape.
    """
    tokens = _parse_pattern(pattern)
    token_count = len(tokens)
    text_length = len(text)
    dp = [[False] * (text_length + 1) for _ in range(token_count + 1)]
    dp[token_count][text_length] = True

    for i in range(token_count - 1, -1, -1):
        kind, value = tokens[i]
        if kind == "star":
            dp[i][text_length] = dp[i + 1][text_length]
            for j in range(text_length - 1, -1, -1):
                dp[i][j] = dp[i + 1][j] or dp[i][j + 1]
        elif kind == "any":
            for j in range(text_length):
                dp[i][j] = dp[i + 1][j + 1]
        else:
            for j in range(text_length):
                dp[i][j] = text[j] == value and dp[i + 1][j + 1]

    return dp[0][0]


def best_match(text, candidates):
    """Return the candidate with the smallest edit_distance from text.

    candidates is an iterable of strings. Its items are considered in iteration order; on a tie the
    first item with the smallest distance is returned. Raises ValueError when candidates yields no
    strings.
    """
    best = None
    best_distance = None
    for candidate in candidates:
        distance = edit_distance(text, candidate)
        if best_distance is None or distance < best_distance:
            best = candidate
            best_distance = distance
    if best_distance is None:
        raise ValueError("candidates must not be empty")
    return best
'''


_CHARS = string.ascii_letters + string.digits + " -_"


_PATTERN_CHARS = "abcXYZ019 -_"


_ESCAPABLE = "*?\\"


_FUNCTIONS = (
    "longest_common_prefix",
    "longest_common_suffix",
    "wildcard_match",
    "edit_distance",
    "best_match",
)


def _rand_str(rng: random.Random, alphabet: str, min_length: int, max_length: int) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(min_length, max_length)))


def _text(rng: random.Random) -> str:
    if rng.random() < 0.15:
        return ""
    return _rand_str(rng, _CHARS, 0, 10)


def _valid_pattern(rng: random.Random) -> str:
    if rng.random() < 0.12:
        return ""
    parts = []
    for _ in range(rng.randint(1, 6)):
        roll = rng.random()
        if roll < 0.30:
            parts.append("*")
        elif roll < 0.45:
            parts.append("?")
        elif roll < 0.60:
            parts.append("\\" + rng.choice(_ESCAPABLE))
        else:
            parts.append(rng.choice(_PATTERN_CHARS))
    return "".join(parts)


def _invalid_pattern(rng: random.Random) -> str:
    return rng.choice(("abc\\", "\\", "a?\\", "\\x", "a\\b"))


def _common_pair(rng: random.Random) -> tuple:
    if rng.random() < 0.6:
        prefix = _rand_str(rng, _CHARS, 0, 4)
        suffix = _rand_str(rng, _CHARS, 0, 4)
        return (prefix + "L" + suffix, prefix + "R" + suffix)
    return (_text(rng), _text(rng))


def _edit_pair(rng: random.Random) -> tuple:
    if rng.random() < 0.5:
        base = _rand_str(rng, string.ascii_letters, 0, 6)
        other = "".join(ch.swapcase() if rng.random() < 0.4 and ch.isalpha() else ch for ch in base)
        return (
            _rand_str(rng, _CHARS, 0, 3) + base,
            _rand_str(rng, _CHARS, 0, 3) + other,
        )
    return (_text(rng), _text(rng))


def _candidates(rng: random.Random) -> list:
    if rng.random() < 0.15:
        return []
    return [_text(rng) for _ in range(rng.randint(1, 4))]


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(_FUNCTIONS)
    bad = rng.random() < 0.24

    if function == "wildcard_match":
        pattern = _invalid_pattern(rng) if bad else _valid_pattern(rng)
        return (function, (pattern, _text(rng)))

    if function == "best_match":
        candidates = [] if bad else _candidates(rng)
        return (function, (_text(rng), candidates))

    if function in ("longest_common_prefix", "longest_common_suffix"):
        return (function, _common_pair(rng))

    return (function, _edit_pair(rng))


MODULE = ReferenceModule(
    name="string_match",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("wildcard_match", ("\\*", "*")),
        ("wildcard_match", ("\\a", "a")),
        ("wildcard_match", ("", "")),
        ("edit_distance", ("a", "A")),
        ("edit_distance", ("a", "b")),
        ("edit_distance", ("", "abc")),
        ("best_match", ("bat", ["bAt", "baT"])),
        ("best_match", ("x", [])),
        ("longest_common_prefix", ("abc", "ab")),
        ("longest_common_suffix", ("abc", "xyzbc")),
        ("wildcard_match", ("a*c", "ac")),
        ("longest_common_suffix", ("abc", "xyz")),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
