"""Reference module ``pathnorm``: Normalize slash-separated paths held as plain strings. Drafted by
deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from types import MappingProxyType
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_SOURCE = '''
"""Normalize slash-separated paths held as plain strings.

A path is a string. The slash character "/" separates path components. A path
that begins with "/" is absolute; any other path is relative. Path components
may be empty (caused by consecutive or leading/trailing slashes), "." or
".."; all other non-empty strings are normal components.

Every function in this module raises TypeError when an argument named path,
left, right, target or base is not a str.
"""


def _check_path(path):
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, not {type(path).__name__}")


def _parts(path):
    """Return (absolute, components) for path after resolving . and .. segments.

    Consecutive slashes and empty components are ignored. A "." component is
    ignored. A ".." component removes the previous normal component if there is
    one; otherwise it is skipped in an absolute path and kept in a relative
    path. The returned components list contains no empty strings, "." or
    resolved ".." entries.
    """
    _check_path(path)
    absolute = path.startswith("/")
    stack = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if stack and stack[-1] != "..":
                stack.pop()
            elif not absolute:
                stack.append("..")
        else:
            stack.append(part)
    return absolute, stack


def _render(absolute, components):
    """Return the path text for absolute flag and component list."""
    if not components:
        return "/" if absolute else "."
    body = "/".join(components)
    return "/" + body if absolute else body


def normalize(path):
    """Return the normalized form of path.

    The path is split on "/". Empty components and "." components are ignored.
    Each ".." component removes the previous normal component if there is one;
    when there is no previous normal component, ".." is skipped in an absolute
    path and kept in a relative path.

    The result never ends with "/" except the absolute root "/" itself. When
    the path has no normal components after these rules, the result is "."
    for a relative path and "/" for an absolute path.

    Examples: "a/./b/../c" -> "a/c", "/a//b/../c" -> "/a/c",
    "a/../../b" -> "../b", "/.." -> "/".

    Raises TypeError if path is not str.
    """
    return _render(*_parts(path))


def join_path(left, right):
    """Return the normalized result of joining left and right with a slash.

    The join is performed textually as normalize(left + "/" + right), except
    when both left and right are the empty string, in which case the result is
    "." (the relative current directory). The two paths are not required to
    have matching absoluteness.

    Examples: join_path("a", "b") -> "a/b";
    join_path("a/", "/b") -> "a/b"; join_path("/a", "b") -> "/a/b".

    Raises TypeError if left or right is not str.
    """
    _check_path(left)
    _check_path(right)
    if left == "" and right == "":
        return "."
    return normalize(left + "/" + right)


def parent(path):
    """Return the normalized parent directory of path.

    The parent is computed from the normalized form of path. The normalized
    root "/" and the relative current directory "." return themselves. For an
    absolute normalized path with exactly one component, the parent is the
    root "/". For the relative normalized path "..", the parent is "../..".
    In all other cases the last component is removed from the normalized path,
    and an empty remainder is rendered as "/" for absolute paths and "." for
    relative paths.

    Examples: parent("/a/b") -> "/a"; parent("a/b") -> "a";
    parent("a") -> "."; parent("/") -> "/"; parent("..") -> "../..".

    Raises TypeError if path is not str.
    """
    absolute, components = _parts(path)
    if not components:
        return "/" if absolute else "."
    if absolute and len(components) == 1:
        return "/"
    if not absolute and len(components) == 1 and components[0] == "..":
        return "../.."
    components.pop()
    return _render(absolute, components)


def depth(path):
    """Return the number of components in the normalized form of path.

    The root "/" and the relative current directory "." have depth 0. For an
    absolute path the leading root is not counted: "/a/b" has depth 2. For a
    relative path every component in the normalized result counts, including
    leading ".." components: "../a/b" has depth 3.

    Examples: depth("a/./b/../c") -> 2; depth("/a/b/c") -> 3;
    depth("..") -> 1.

    Raises TypeError if path is not str.
    """
    _, components = _parts(path)
    return len(components)


def relative_path(target, base):
    """Return the relative path from the directory base to target.

    Both arguments are normalized first. If one normalized path is absolute
    and the other is relative, raise ValueError. Otherwise, find the longest
    common prefix of their components. The result starts with one ".." for
    each component of base after that common prefix, followed by the remaining
    components of target. When target and base normalize to the same path, the
    result is ".". The returned path is always relative and never starts with
    "/".

    Examples: relative_path("/a/b", "/a/c") -> "../b";
    relative_path("/a", "/a/b") -> "..";
    relative_path("/a/b", "/a") -> "b".

    Raises ValueError when one normalized argument is absolute and the other
    is relative. Raises TypeError if either target or base is not str.
    """
    target_abs, target_parts = _parts(target)
    base_abs, base_parts = _parts(base)
    if target_abs != base_abs:
        raise ValueError("cannot make a relative path between an absolute and a relative path")
    common = 0
    limit = min(len(target_parts), len(base_parts))
    while common < limit and target_parts[common] == base_parts[common]:
        common += 1
    up = len(base_parts) - common
    down = target_parts[common:]
    result_parts = [".."] * up + down
    if not result_parts:
        return "."
    return "/".join(result_parts)
'''


_NAMES = ("a", "b", "c", "x", "dir", "file.txt", "one two")


def _draw_path(rng: random.Random, absolute=None) -> str:
    if absolute is None:
        absolute = rng.choice((True, False))
    count = rng.randint(0, 5)
    parts = []
    for _ in range(count):
        roll = rng.random()
        if roll < 0.06:
            parts.append("")
        elif roll < 0.12:
            parts.append(".")
        elif roll < 0.20:
            parts.append("..")
        else:
            parts.append(rng.choice(_NAMES))
    body = "/".join(parts)
    if absolute:
        if not body.startswith("/"):
            body = "/" + body
        return body
    while body.startswith("/"):
        body = body[1:]
    return body


def _draw_relative(rng: random.Random, mismatch: bool) -> tuple:
    if mismatch:
        if rng.random() < 0.5:
            return (_draw_path(rng, True), _draw_path(rng, False))
        return (_draw_path(rng, False), _draw_path(rng, True))
    absolute = rng.choice((True, False))
    return (_draw_path(rng, absolute), _draw_path(rng, absolute))


_DRAWERS = MappingProxyType(
    {
        "normalize": lambda rng: (_draw_path(rng),),
        "join_path": lambda rng: (_draw_path(rng), _draw_path(rng)),
        "parent": lambda rng: (_draw_path(rng),),
        "depth": lambda rng: (_draw_path(rng),),
        "relative_path": lambda rng: _draw_relative(rng, False),
    }
)


def _draw_case(rng: random.Random) -> Any:
    if rng.random() < 0.10:
        return ("relative_path", _draw_relative(rng, True))
    function = rng.choice(tuple(_DRAWERS))
    return (function, _DRAWERS[function](rng))


MODULE = ReferenceModule(
    name="pathnorm",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("normalize", ("a/../../b",)),
        ("normalize", ("//a/./b/../c",)),
        ("normalize", ("/..",)),
        ("join_path", ("", "")),
        ("join_path", ("a/", "/b")),
        ("parent", ("/a/b",)),
        ("parent", ("..",)),
        ("parent", ("//a",)),
        ("depth", ("/a/b/../c",)),
        ("relative_path", ("/a/b", "/a/c")),
        ("relative_path", ("/a", "/a/b")),
        ("relative_path", ("/a", "b")),
    ),
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
