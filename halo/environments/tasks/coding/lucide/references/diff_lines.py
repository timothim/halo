"""The ``diff_lines`` reference module: line diffs from a longest common subsequence, edit scripts and hunks."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule, reference_member

_SOURCE = '''
"""Line diffs between two lists of strings: the old lines and the new lines.

An edit script turns the old lines into the new ones. It is a list of (operation, line) tuples, where operation is
"keep" (the next old line stays), "delete" (the next old line goes) or "insert" (the line is added). Read in order,
"keep" and "delete" consume the old lines one by one and must name them exactly, "insert" consumes none, and the new
lines are the kept and inserted lines in script order. Any operation other than these three is invalid, and every
function that takes a script raises ValueError when the script holds one.

A hunk is a part of a script around its changes (its "delete" and "insert" operations), as returned by hunks().
"""

PREFIXES = {"keep": " ", "delete": "-", "insert": "+"}


def lcs(a, b):
    """The longest common subsequence of the lists `a` and `b`, as a list of index pairs (i, j) with a[i] == b[j].

    The pairs increase in both i and j, and there are as many as possible. Among the longest common subsequences
    this one is chosen: let L(i, j) be the length of a longest common subsequence of a[i:] and b[j:]; starting with
    i = j = 0, and while i < len(a) and j < len(b), when a[i] == b[j] the pair (i, j) is taken and both i and j
    advance by 1; otherwise i advances by 1 when L(i + 1, j) >= L(i, j + 1), and j advances by 1 when it is not.
    Returns [] when either list is empty or no line is shared.
    """
    rows, columns = len(a), len(b)
    length = [[0] * (columns + 1) for _ in range(rows + 1)]
    for i in range(rows - 1, -1, -1):
        for j in range(columns - 1, -1, -1):
            if a[i] == b[j]:
                length[i][j] = length[i + 1][j + 1] + 1
            else:
                length[i][j] = max(length[i + 1][j], length[i][j + 1])
    pairs = []
    i = j = 0
    while i < rows and j < columns:
        if a[i] == b[j]:
            pairs.append((i, j))
            i += 1
            j += 1
        elif length[i + 1][j] >= length[i][j + 1]:
            i += 1
        else:
            j += 1
    return pairs


def edit_script(a, b):
    """The edit script from the old lines `a` to the new lines `b` that keeps exactly the pairs of lcs(a, b).

    Each pair (i, j) of lcs(a, b) gives ("keep", a[i]). Before it come, first, a ("delete", line) for each old line
    after the previous kept one (or from the start) and before a[i], in order, then an ("insert", line) for each new
    line after the previous kept one and before b[j], in order. After the last pair come the deletions of the
    remaining old lines, then the insertions of the remaining new lines. Two empty lists give [].
    """
    script = []
    i = j = 0
    for kept_old, kept_new in lcs(a, b):
        script.extend(("delete", line) for line in a[i:kept_old])
        script.extend(("insert", line) for line in b[j:kept_new])
        script.append(("keep", a[kept_old]))
        i, j = kept_old + 1, kept_new + 1
    script.extend(("delete", line) for line in a[i:])
    script.extend(("insert", line) for line in b[j:])
    return script


def apply_script(old, script):
    """The new lines that `script` makes from the list `old`, which is not modified.

    Raises ValueError when an operation is invalid, when a "keep" or "delete" comes after every old line is
    consumed or names a line other than the next old line, or when old lines remain unconsumed at the end. The
    first operation in script order that fails decides; unconsumed lines are checked last.
    """
    new = []
    position = 0
    for operation, line in script:
        if operation == "insert":
            new.append(line)
            continue
        if operation not in ("keep", "delete"):
            raise ValueError(f"unknown operation {operation!r}")
        if position >= len(old) or old[position] != line:
            raise ValueError(f"{operation} {line!r} does not match old line {position}")
        if operation == "keep":
            new.append(line)
        position += 1
    if position < len(old):
        raise ValueError(f"{len(old) - position} old lines are left unconsumed")
    return new


def hunks(script, context):
    """Group the changes of `script` into hunks, each with up to `context` unchanged lines around it.

    Two consecutive changes belong to the same hunk when at most 2 * context "keep" operations separate them. A
    hunk spans from `context` operations before its first change to `context` operations after its last change,
    cut at the start and the end of the script. Each hunk is a tuple
    (old_start, old_count, new_start, new_count, operations): old_start and new_start count the old and the new
    lines that come before the hunk (both from 0), old_count is the number of its "keep" and "delete" operations,
    new_count the number of its "keep" and "insert" operations, and operations is the list of its (operation,
    line) tuples in script order. Returns the hunks in script order; [] when the script holds no change.
    Checks, in order: context below 0 raises ValueError; an invalid operation raises ValueError.
    """
    if context < 0:
        raise ValueError("context must be at least 0")
    changes = []
    for index, (operation, _) in enumerate(script):
        if operation not in PREFIXES:
            raise ValueError(f"unknown operation {operation!r}")
        if operation != "keep":
            changes.append(index)
    groups = []
    for index in changes:
        if groups and index - groups[-1][1] - 1 <= 2 * context:
            groups[-1][1] = index
        else:
            groups.append([index, index])
    result = []
    for first, last in groups:
        start = max(0, first - context)
        stop = min(len(script), last + context + 1)
        before = [operation for operation, _ in script[:start]]
        inside = [(operation, line) for operation, line in script[start:stop]]
        old_start = len(before) - before.count("insert")
        new_start = len(before) - before.count("delete")
        old_count = sum(1 for operation, _ in inside if operation != "insert")
        new_count = sum(1 for operation, _ in inside if operation != "delete")
        result.append((old_start, old_count, new_start, new_count, inside))
    return result


def format_hunks(hunk_list):
    """The lines of the body of a unified diff for `hunk_list`, a list of hunks as hunks() returns them.

    Each hunk gives a header line "@@ -A,B +C,D @@", then one line per operation, in order: the operation's
    PREFIXES character followed by its line (" " for "keep", "-" for "delete", "+" for "insert"). B is old_count
    and D is new_count. A is old_start + 1, except when old_count is 0, where it is old_start; C is new_start + 1,
    except when new_count is 0, where it is new_start. Returns [] for an empty list. An invalid operation raises
    ValueError.
    """
    lines = []
    for old_start, old_count, new_start, new_count, operations in hunk_list:
        old_first = old_start + 1 if old_count > 0 else old_start
        new_first = new_start + 1 if new_count > 0 else new_start
        lines.append(f"@@ -{old_first},{old_count} +{new_first},{new_count} @@")
        for operation, line in operations:
            if operation not in PREFIXES:
                raise ValueError(f"unknown operation {operation!r}")
            lines.append(PREFIXES[operation] + line)
    return lines


def count_changes(script):
    """The tuple (insertions, deletions): how many "insert" and how many "delete" operations `script` holds.

    An invalid operation raises ValueError.
    """
    insertions = deletions = 0
    for operation, _ in script:
        if operation == "insert":
            insertions += 1
        elif operation == "delete":
            deletions += 1
        elif operation != "keep":
            raise ValueError(f"unknown operation {operation!r}")
    return (insertions, deletions)
'''

_ALPHABET = "abcde"
_FUNCTION_WEIGHTS = (
    ("lcs", 2),
    ("edit_script", 2),
    ("apply_script", 3),
    ("hunks", 3),
    ("format_hunks", 2),
    ("count_changes", 2),
)
# The share of draws given a script that does not fit, an unknown operation or a negative context.
_MISFIT_SHARE = 0.18
_UNKNOWN_OPERATION_SHARE = 0.12
_NEGATIVE_CONTEXT_SHARE = 0.08


# A draw builds its scripts from the reference itself.
_EDIT_SCRIPT = reference_member(_SOURCE, "edit_script")
_HUNKS = reference_member(_SOURCE, "hunks")


def _draw_lines(rng: random.Random, longest: int) -> list[str]:
    return [rng.choice(_ALPHABET) for _ in range(rng.randint(0, longest))]


def _draw_edit(rng: random.Random, old: list[str]) -> list[str]:
    """New lines close to ``old``: each line kept, dropped or replaced, with lines inserted between them."""
    new = []
    for line in old:
        if rng.random() < 0.15:
            new.append(rng.choice(_ALPHABET))
        choice = rng.random()
        if choice < 0.65:
            new.append(line)
        elif choice < 0.85:
            new.append(rng.choice(_ALPHABET))
    return new


def _draw_pair(rng: random.Random, longest: int) -> tuple[list[str], list[str]]:
    old = _draw_lines(rng, longest)
    return old, _draw_lines(rng, longest) if rng.random() < 0.3 else _draw_edit(rng, old)


def _draw_any_script(rng: random.Random, old: list[str]) -> list[tuple[str, str]]:
    """A script that fits ``old`` without being the one edit_script gives: each old line kept or deleted in turn,
    with insertions anywhere."""
    script = []
    for line in old:
        if rng.random() < 0.3:
            script.append(("insert", rng.choice(_ALPHABET)))
        script.append((rng.choice(("keep", "keep", "delete")), line))
    if rng.random() < 0.3:
        script.append(("insert", rng.choice(_ALPHABET)))
    return script


def _spoil(rng: random.Random, script: list[tuple[str, str]], old: list[str]) -> list[tuple[str, str]]:
    """``script`` with one defect apply_script refuses: a wrong line, a dropped operation, an extra deletion or an
    unknown operation."""
    spoiled = list(script)
    consuming = [index for index, (operation, _) in enumerate(spoiled) if operation != "insert"]
    defect = rng.choice(("wrong", "drop", "extra", "unknown")) if consuming else rng.choice(("extra", "unknown"))
    if defect == "wrong":
        index = rng.choice(consuming)
        spoiled[index] = (spoiled[index][0], "z")
    elif defect == "drop":
        del spoiled[rng.choice(consuming)]
    elif defect == "extra":
        spoiled.append(("delete", rng.choice(old) if old else "a"))
    else:
        spoiled.insert(rng.randint(0, len(spoiled)), ("replace", rng.choice(_ALPHABET)))
    return spoiled


def _draw_case(rng: random.Random) -> Any:
    names, weights = zip(*_FUNCTION_WEIGHTS, strict=True)
    name = rng.choices(names, weights=weights)[0]
    if name in ("lcs", "edit_script"):
        return (name, _draw_pair(rng, 7))
    if name == "apply_script":
        old, new = _draw_pair(rng, 6)
        script = _EDIT_SCRIPT(old, new) if rng.random() < 0.6 else _draw_any_script(rng, old)
        return (name, (old, _spoil(rng, script, old) if rng.random() < _MISFIT_SHARE else script))
    script = _EDIT_SCRIPT(*_draw_pair(rng, 6 if name == "count_changes" else 12))
    if name == "format_hunks":
        hunk_list = _HUNKS(script, rng.choice((0, 1, 2)))
        if hunk_list and rng.random() < _UNKNOWN_OPERATION_SHARE:
            rng.choice(hunk_list)[4].append(("change", rng.choice(_ALPHABET)))
        return (name, (hunk_list,))
    if rng.random() < _UNKNOWN_OPERATION_SHARE:
        script.insert(rng.randint(0, len(script)), ("change", rng.choice(_ALPHABET)))
    if name == "count_changes":
        return (name, (script,))
    context = -1 if rng.random() < _NEGATIVE_CONTEXT_SHARE else rng.choice((0, 1, 1, 2, 3))
    return (name, (script, context))


MODULE = ReferenceModule(
    name="diff_lines",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("lcs", (["a", "b"], ["b", "a"])),
        ("lcs", (["a", "b", "a"], ["a", "a", "b"])),
        ("edit_script", (["a", "b", "c"], ["a", "x", "c"])),
        ("edit_script", (["a", "b"], ["b", "a"])),
        ("apply_script", (["a"], [("keep", "a"), ("delete", "a")])),
        ("apply_script", (["a", "b"], [("keep", "a")])),
        ("apply_script", (["a"], [("insert", "x"), ("keep", "a"), ("insert", "y")])),
        ("hunks", ([("keep", "a"), ("delete", "b"), ("keep", "c"), ("keep", "d"), ("insert", "e")], 1)),
        ("hunks", ([("keep", "a"), ("delete", "b"), ("keep", "c"), ("keep", "d"), ("keep", "e"), ("insert", "f")], 1)),
        ("hunks", ([("keep", "a")], -1)),
        ("count_changes", ([("insert", "a"), ("keep", "b"), ("delete", "c"), ("delete", "d")],)),
        ("format_hunks", ([(0, 0, 0, 1, [("insert", "a")]), (3, 2, 4, 1, [("keep", "b"), ("delete", "c")])],)),
    ),
    split="train",
)
