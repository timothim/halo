"""Reference module ``version_ranges``: semantic versions, their precedence, and range expressions over them."""

import random
from types import MappingProxyType
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = '''
"""Semantic versions, their order of precedence, and range expressions that select versions.

A version is written MAJOR.MINOR.PATCH, optionally followed by a hyphen and a pre-release: "1.2.3",
"1.0.0-alpha.1". MAJOR, MINOR and PATCH are numbers: one or more ASCII digits without a leading zero ("0"
is allowed, "01" is not). The pre-release is one or more identifiers separated by dots; each identifier is a
non-empty run of ASCII letters and digits. An identifier made of digits only is numeric, may not have a
leading zero ("0" is allowed, "01" is not) and stands for its int value; any other identifier is
alphanumeric and stands for its text. Nothing else is allowed: no "v" prefix, no "+build" suffix, no spaces,
no hyphen inside the pre-release. Every function raises ValueError on a malformed version or expression.
"""

import functools

DIGITS = "0123456789"
LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
OPERATORS = (">=", "<=", ">", "<", "=", "^", "~")


def _identifier(text):
    if not text or any(char not in DIGITS and char not in LETTERS for char in text):
        raise ValueError(f"{text!r} is not an identifier")
    if any(char in LETTERS for char in text):
        return text
    if len(text) > 1 and text[0] == "0":
        raise ValueError(f"numeric identifier {text!r} has a leading zero")
    return int(text)


def parse_version(text):
    """Return (major, minor, patch, prerelease) for a version text.

    major, minor and patch are ints. prerelease is a list holding each pre-release identifier in order, an
    int for a numeric one and a str for an alphanumeric one, and [] when there is no pre-release:
    parse_version("1.0.0-rc.1") gives (1, 0, 0, ["rc", 1]). The first hyphen separates the core from the
    pre-release. Raises ValueError on a malformed version, for example "1.2", "1.2.3.4", "01.2.3", "1.2.x",
    "1.2.3-", "1.2.3-alpha..1", "1.2.3-01", "1.2.3-a-b", "v1.2.3" or "1.2.3+build".
    """
    core, hyphen, prerelease = text.partition("-")
    parts = core.split(".")
    if len(parts) != 3:
        raise ValueError(f"{text!r}: the core is MAJOR.MINOR.PATCH")
    numbers = [_identifier(part) for part in parts]
    if any(isinstance(number, str) for number in numbers):
        raise ValueError(f"{text!r}: MAJOR, MINOR and PATCH are numbers")
    identifiers = [_identifier(item) for item in prerelease.split(".")] if hyphen else []
    return (numbers[0], numbers[1], numbers[2], identifiers)


def _sign(left, right):
    return -1 if left < right else 1


def _compare_prerelease(left, right):
    for mine, theirs in zip(left, right):
        if mine == theirs:
            continue
        mine_numeric, theirs_numeric = isinstance(mine, int), isinstance(theirs, int)
        if mine_numeric and theirs_numeric:
            return _sign(mine, theirs)
        if mine_numeric:
            return -1
        if theirs_numeric:
            return 1
        return _sign(mine, theirs)
    if len(left) == len(right):
        return 0
    return _sign(len(left), len(right))


def _compare(left, right):
    if left[:3] != right[:3]:
        return _sign(left[:3], right[:3])
    if not left[3] and not right[3]:
        return 0
    if not left[3]:
        return 1
    if not right[3]:
        return -1
    return _compare_prerelease(left[3], right[3])


def compare_versions(first, second):
    """Return -1 when version first has lower precedence than second, 0 when equal, and 1 when higher.

    Precedence compares MAJOR, then MINOR, then PATCH, as numbers. When those are equal, a version with a
    pre-release is lower than the same version without one (1.0.0-rc.1 < 1.0.0). Two pre-releases compare
    identifier by identifier from the left, and the first pair that differs decides: two numeric identifiers
    compare as numbers (2 < 11), two alphanumeric ones compare as text by ASCII code ("Beta" < "alpha" <
    "beta"), and a numeric identifier is lower than an alphanumeric one. When one list of identifiers is
    a prefix of the other, the shorter list is lower (1.0.0-alpha < 1.0.0-alpha.1). Raises ValueError on a
    malformed version.
    """
    return _compare(parse_version(first), parse_version(second))


def sort_versions(versions):
    """Return a new list of the version texts sorted from lowest to highest precedence.

    Versions of equal precedence are identical texts, so the order is fully decided. Raises ValueError when
    any of the versions is malformed.
    """
    keyed = [(parse_version(text), text) for text in versions]
    keyed.sort(key=functools.cmp_to_key(lambda first, second: _compare(first[0], second[0])))
    return [text for _, text in keyed]


def _comparator(text):
    for operator in OPERATORS:
        if text.startswith(operator):
            return operator, parse_version(text[len(operator):])
    raise ValueError(f"comparator {text!r} has no operator")


def _upper_bound(operator, bound):
    major, minor, patch = bound[:3]
    if operator == "~":
        return (major, minor + 1, 0, [])
    if major > 0:
        return (major + 1, 0, 0, [])
    if minor > 0:
        return (0, minor + 1, 0, [])
    return (0, 0, patch + 1, [])


def _allows(operator, bound, key):
    order = _compare(key, bound)
    if operator == ">=":
        return order >= 0
    if operator == "<=":
        return order <= 0
    if operator == ">":
        return order > 0
    if operator == "<":
        return order < 0
    if operator == "=":
        return order == 0
    return order >= 0 and _compare(key, _upper_bound(operator, bound)) < 0


def _parse_expression(expression):
    alternatives = []
    for alternative in expression.split("||"):
        comparators = alternative.split()
        if not comparators:
            raise ValueError(f"{expression!r} has an empty alternative")
        alternatives.append([_comparator(text) for text in comparators])
    return alternatives


def _satisfied(key, alternatives):
    return any(all(_allows(operator, bound, key) for operator, bound in comparators) for comparators in alternatives)


def satisfies(version, expression):
    """Return True when the version satisfies the range expression, and False otherwise.

    An expression is one or more alternatives separated by "||"; a version satisfies it when it satisfies
    at least one alternative. An alternative is one or more comparators separated by whitespace; a version
    satisfies it when it satisfies every comparator. Whitespace around "||" is ignored. A comparator is an
    operator written directly before a version, without a space:
      ">=V", "<=V", ">V", "<V", "=V"  compare the version with V by precedence (see compare_versions);
      "~V"   means >=V and below MAJOR.(MINOR + 1).0 of V: ~1.2.3 allows 1.2.3 up to, not including, 1.3.0;
      "^V"   means >=V and below the next version that changes the leftmost non-zero part of V's core:
             ^1.2.3 is below 2.0.0, ^0.2.3 is below 0.3.0 and ^0.0.3 is below 0.0.4.
    The upper bounds of "~" and "^" carry no pre-release and compare by precedence like any other, so
    2.0.0-alpha satisfies ^1.2.3, being lower than 2.0.0; a pre-release version is judged by precedence alone
    everywhere. Raises ValueError on a malformed version, an empty expression or alternative (as in "",
    ">=1.0.0 ||" or "|| <2.0.0"), a comparator without an operator ("1.2.3") or with a space after it
    (">= 1.2.3"), and any malformed version in a comparator; the whole expression is checked, even when an
    earlier alternative is already satisfied.
    """
    key = parse_version(version)
    return _satisfied(key, _parse_expression(expression))


def max_satisfying(versions, expression):
    """Return the version text of highest precedence among those that satisfy the expression, or None.

    versions is a list of version texts; None when it is empty or when none of them satisfies the
    expression (see satisfies). Raises ValueError on a malformed expression or when any version of the list
    is malformed, even one that comes after the answer.
    """
    alternatives = _parse_expression(expression)
    best, best_key = None, None
    for text in versions:
        key = parse_version(text)
        if _satisfied(key, alternatives) and (best_key is None or _compare(key, best_key) > 0):
            best, best_key = text, key
    return best
'''

_PRERELEASES = ("alpha", "alpha.1", "alpha.beta", "beta", "beta.2", "beta.11", "rc.1", "1", "0.3", "Beta", "rc1")
_MALFORMED_VERSIONS = (
    "1.2",
    "1.2.3.4",
    "01.2.3",
    "1.2.x",
    "1.2.3-",
    "1.2.3-alpha..1",
    "1.2.3-01",
    "1.2.3-a-b",
    "v1.2.3",
    "1.2.3+build",
    "",
    "1..3",
)
_MALFORMED_EXPRESSIONS = ("", ">=1.0.0 ||", "|| <2.0.0", "1.2.3", ">= 1.2.3", ">=1.2", "^1.0.0 | ~1.2.0", "=>1.0.0")


def _version(rng: random.Random) -> str:
    core = f"{rng.choice((0, 0, 1, 1, 2, 10))}.{rng.choice((0, 0, 1, 2, 10))}.{rng.choice((0, 0, 1, 3))}"
    return f"{core}-{rng.choice(_PRERELEASES)}" if rng.random() < 0.3 else core


def _neighbour(rng: random.Random, version: str) -> str:
    """A version equal to ``version`` or one step away from it, so comparisons often land on a bound."""
    core, _, prerelease = version.partition("-")
    numbers = [int(part) for part in core.split(".")]
    if rng.random() < 0.6:
        numbers[rng.randrange(3)] += rng.choice((-1, 1))
    core = ".".join(str(max(0, number)) for number in numbers)
    roll = rng.random()
    if roll < 0.35:
        return core
    if roll < 0.6:
        return f"{core}-{rng.choice(_PRERELEASES)}"
    return f"{core}-{prerelease}" if prerelease else core


def _expression(rng: random.Random) -> str:
    alternatives = []
    for _ in range(rng.choice((1, 1, 2))):
        operators = rng.sample((">=", "<=", ">", "<", "=", "^", "~", "^", "~"), rng.choice((1, 1, 2)))
        alternatives.append(" ".join(f"{operator}{_version(rng)}" for operator in operators))
    return rng.choice((" || ", "||", " ||  ")).join(alternatives)


def _bound_of(expression: str) -> str:
    """The version of the first comparator of ``expression``."""
    return expression.split("||")[0].split()[0].lstrip("<>=^~")


def _draw_parse(rng: random.Random, bad: bool) -> tuple:
    return (rng.choice(_MALFORMED_VERSIONS) if bad else _version(rng),)


def _draw_compare(rng: random.Random, bad: bool) -> tuple:
    first = _version(rng)
    second = _neighbour(rng, first) if rng.random() < 0.7 else _version(rng)
    if bad:
        return (first, rng.choice(_MALFORMED_VERSIONS))
    return (first, second) if rng.random() < 0.5 else (second, first)


def _draw_sort(rng: random.Random, bad: bool) -> tuple:
    seed = _version(rng)
    versions = list(dict.fromkeys(_neighbour(rng, seed) for _ in range(rng.randint(0, 5))))
    if bad:
        versions.insert(rng.randint(0, len(versions)), rng.choice(_MALFORMED_VERSIONS))
    return (versions,)


def _draw_satisfies(rng: random.Random, bad: bool) -> tuple:
    expression = _expression(rng)
    version = _neighbour(rng, _bound_of(expression)) if rng.random() < 0.8 else _version(rng)
    if bad:
        return (version, rng.choice(_MALFORMED_EXPRESSIONS)) if rng.random() < 0.6 else ("1.2", expression)
    return (version, expression)


def _draw_max_satisfying(rng: random.Random, bad: bool) -> tuple:
    expression = _expression(rng)
    bound = _bound_of(expression)
    versions = list(dict.fromkeys(_neighbour(rng, bound) for _ in range(rng.randint(0, 5))))
    if bad and rng.random() < 0.5:
        return (versions, rng.choice(_MALFORMED_EXPRESSIONS))
    if bad:
        versions.append(rng.choice(_MALFORMED_VERSIONS))
    return (versions, expression)


_DRAWERS = MappingProxyType(
    {
        "parse_version": _draw_parse,
        "compare_versions": _draw_compare,
        "sort_versions": _draw_sort,
        "satisfies": _draw_satisfies,
        "max_satisfying": _draw_max_satisfying,
    }
)


def _draw_case(rng: random.Random) -> Any:
    function = rng.choice(tuple(_DRAWERS))
    return (function, _DRAWERS[function](rng, rng.random() < 0.11))


MODULE = ReferenceModule(
    name="version_ranges",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("parse_version", ("1.0.0-rc.1",)),
        ("parse_version", ("1.2.3-01",)),
        ("compare_versions", ("1.0.0-alpha", "1.0.0-alpha.1")),
        ("compare_versions", ("1.0.0-beta.2", "1.0.0-beta.11")),
        ("compare_versions", ("1.0.0-1", "1.0.0-alpha")),
        ("sort_versions", (["1.0.0", "1.0.0-rc.1", "0.9.10", "0.9.9", "1.0.0-Beta"],)),
        ("satisfies", ("2.0.0-alpha", "^1.2.3")),
        ("satisfies", ("0.3.0", "^0.2.3")),
        ("satisfies", ("0.0.4", "^0.0.3 || ~0.0.4")),
        ("satisfies", ("1.5.0", ">=1.0.0 <1.5.0 || =2.0.0")),
        ("max_satisfying", (["1.2.3", "1.3.0", "1.2.10", "2.0.0"], "~1.2.0")),
        ("max_satisfying", (["1.0.0"], ">=1.0.0 ||")),
    ),
    split="eval",
)
