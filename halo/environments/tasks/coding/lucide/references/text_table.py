"""Lucide reference module ``text_table``: rows of strings rendered as an aligned text table, and read back."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

_SOURCE = r'''
"""Aligned plain-text tables: column widths, rendering, and reading rendered lines back into cells.

A table is a list of rows, each a list of cells. The first row is the header; its number of cells is the number of
columns, and a header with no cells raises ValueError. Then the rows are checked in order, the header included, the
first problem raising: for each row, a row with more cells than the header raises ValueError; then for each of its
cells in order, a cell that is not a str raises TypeError and a cell holding "|" or a newline raises ValueError. A
row with fewer cells than the header is completed with empty cells.

Column limits. ``max_widths`` is None (no limit) or a list with one entry per column, each None (no limit for that
column) or an int; a list of another length, or an int below 1, raises ValueError. These are checked after the rows.
A cell longer than its column's limit is cut to its first (limit - 1) characters followed by "~", so that it is
exactly limit characters long (a limit of 1 leaves just "~"); header cells are cut too.

Column width: the length of the longest cell of the column once cut, 0 when all of its cells are empty.

Rendering. A row is one line: "|", then for each column a space, the cell padded with spaces to the column's width,
a space and "|". Alignment "l" pads on the right, "r" on the left, and "c" splits the padding with the smaller half
(rounded down) on the left. Below the header line comes a separator line: "|", then for each column (width + 2)
dashes and "|". The table [["name", "qty"], ["apple", "3"]] with alignments "lr" renders as these three lines:
    | name  | qty |
    |-------|-----|
    | apple |   3 |
"""

_ALIGNMENTS = "lrc"
_CUT_MARK = "~"


def _check_rows(rows):
    columns = len(rows[0])
    if columns < 1:
        raise ValueError("the header has no cells")
    for row in rows:
        if len(row) > columns:
            raise ValueError(f"a row has {len(row)} cells for {columns} columns")
        for cell in row:
            if not isinstance(cell, str):
                raise TypeError(f"cell {cell!r} is not a str")
            if "|" in cell or "\n" in cell:
                raise ValueError(f"cell {cell!r} holds a '|' or a newline")
    return columns


def _check_limits(max_widths, columns):
    if max_widths is None:
        return [None] * columns
    if len(max_widths) != columns:
        raise ValueError(f"{len(max_widths)} maximum widths for {columns} columns")
    for limit in max_widths:
        if limit is not None and limit < 1:
            raise ValueError(f"maximum width {limit} is below 1")
    return list(max_widths)


def _cut(cell, limit):
    if limit is None or len(cell) <= limit:
        return cell
    return cell[: limit - 1] + _CUT_MARK


def _layout(rows, max_widths):
    """The rows completed to the column count with every cell cut to its limit, and the column widths."""
    columns = _check_rows(rows)
    limits = _check_limits(max_widths, columns)
    cut = [[_cut(row[i] if i < len(row) else "", limits[i]) for i in range(columns)] for row in rows]
    widths = [max(len(row[i]) for row in cut) for i in range(columns)]
    return cut, widths


def column_widths(rows, max_widths=None):
    """The width of each column of the table ``rows``, as a list of ints.

    An empty table gives [] whatever ``max_widths`` is. Raises as the module docstring says for a bad row, cell or
    limit.
    """
    if not rows:
        return []
    return _layout(rows, max_widths)[1]


def _pad(cell, width, alignment):
    extra = width - len(cell)
    if alignment == "r":
        return " " * extra + cell
    if alignment == "c":
        left = extra // 2
        return " " * left + cell + " " * (extra - left)
    return cell + " " * extra


def _line(cells, widths, alignments):
    padded = [_pad(cell, width, alignment) for cell, width, alignment in zip(cells, widths, alignments)]
    return "| " + " | ".join(padded) + " |"


def render_table(rows, alignments=None, max_widths=None):
    """The lines of the table ``rows``: the header line, the separator line, then one line per later row.

    ``alignments`` is a string with one of "l", "r" and "c" per column, and applies to the header too; None aligns
    every column left. An empty table gives [] whatever the other arguments are. Checks the rows, then the limits
    (raising as the module docstring says), then the alignments: a string of another length, or holding another
    character, raises ValueError.
    """
    if not rows:
        return []
    cut, widths = _layout(rows, max_widths)
    if alignments is None:
        alignments = "l" * len(widths)
    if len(alignments) != len(widths):
        raise ValueError(f"{len(alignments)} alignments for {len(widths)} columns")
    for alignment in alignments:
        if alignment not in _ALIGNMENTS:
            raise ValueError(f"unknown alignment {alignment!r}")
    lines = [_line(cut[0], widths, alignments)]
    lines.append("|" + "|".join("-" * (width + 2) for width in widths) + "|")
    for row in cut[1:]:
        lines.append(_line(row, widths, alignments))
    return lines


def split_row(line):
    """The cells of one rendered line, as a list of strings.

    ``line`` must be at least 2 characters long and start and end with "|", or ValueError is raised; nothing is
    stripped first. The text between the first and the last character is split at every "|", and each piece loses
    its leading and trailing spaces (spaces only). A separator line, one in which every piece so stripped is one or
    more "-" and nothing else, gives []. "||" gives [""] and "|  a | |" gives ["a", ""].
    """
    if len(line) < 2 or not line.startswith("|") or not line.endswith("|"):
        raise ValueError(f"{line!r} is not a rendered table line")
    cells = [piece.strip(" ") for piece in line[1:-1].split("|")]
    if all(cell and not cell.strip("-") for cell in cells):
        return []
    return cells


def parse_table(lines):
    """The rows of a rendered table, each a list of cells as split_row gives them; [] for no lines.

    The first line is the header and the second must be a separator line; every later line is a row and must not
    be a separator. Raises ValueError for a line split_row refuses, a table of one line, a second line that is not a
    separator, a separator after the second line, or a row whose number of cells differs from the header's.
    Lines are checked in order and the first problem raises.
    """
    if not lines:
        return []
    header = split_row(lines[0])
    if len(lines) < 2 or split_row(lines[1]):
        raise ValueError("the second line of a table must be its separator")
    rows = [header]
    for line in lines[2:]:
        cells = split_row(line)
        if not cells:
            raise ValueError("a separator line after the header's")
        if len(cells) != len(header):
            raise ValueError(f"a row has {len(cells)} cells for {len(header)} columns")
        rows.append(cells)
    return rows
'''

_WORDS = ("a", "id", "name", "qty", "apple", "kiwi", "3", "12", "-", "x y", "", "", " pad", "long word here", "-.-")


def _draw_cell(rng: random.Random) -> Any:
    if rng.random() < 0.015:
        return rng.choice([7, None, "a|b", "two\nlines"])
    return rng.choice(_WORDS)


def _draw_rows(rng: random.Random) -> list[list[Any]]:
    if rng.random() < 0.04:
        return rng.choice([[], [[]], [[], ["a"]]])
    columns = rng.randint(1, 4)
    rows = [[_draw_cell(rng) for _ in range(columns)] for _ in range(rng.randint(1, 4))]
    for row in rows[1:]:
        if rng.random() < 0.2:
            del row[rng.randint(0, len(row) - 1) :]
        elif rng.random() < 0.03:
            row.append("extra")
    return rows


def _draw_max_widths(rng: random.Random, columns: int) -> list[int | None] | None:
    if rng.random() < 0.35:
        return None
    if rng.random() < 0.05:
        return rng.choice([[3] * (columns + 1), [0] * columns])
    return [rng.choice([None, 1, 2, 3, 4, 5, 8]) for _ in range(columns)]


def _draw_alignments(rng: random.Random, columns: int) -> str | None:
    if rng.random() < 0.25:
        return None
    if rng.random() < 0.05:
        return rng.choice(["l" * (columns + 1), "x" * columns, "L" * columns])
    return "".join(rng.choice("lrc") for _ in range(columns))


def _draw_line(rng: random.Random, cells: list[str], separator: bool) -> str:
    if separator:
        pieces = [" " * rng.randint(0, 1) + "-" * rng.randint(1, 4) + " " * rng.randint(0, 1) for _ in cells]
    else:
        pieces = [" " * rng.randint(0, 2) + cell + " " * rng.randint(0, 2) for cell in cells]
    return "|" + "|".join(pieces) + "|"


def _draw_lines(rng: random.Random) -> list[str]:
    columns = rng.randint(1, 3)
    lines = [_draw_line(rng, [rng.choice(_WORDS) for _ in range(columns)], separator=False)]
    if rng.random() < 0.93:
        lines.append(_draw_line(rng, ["-"] * columns, separator=True))
    for _ in range(rng.randint(0, 3)):
        roll = rng.random()
        width = columns + (rng.choice([-1, 1]) if roll < 0.04 else 0)
        lines.append(_draw_line(rng, [rng.choice(_WORDS) for _ in range(max(width, 1))], separator=roll > 0.97))
    return lines


def _draw_case(rng: random.Random) -> Any:
    roll = rng.random()
    if roll < 0.2:
        rows = _draw_rows(rng)
        if rng.random() < 0.5:
            return ("column_widths", (rows,))
        return ("column_widths", (rows, _draw_max_widths(rng, len(rows[0]) if rows else 1)))
    if roll < 0.6:
        rows = _draw_rows(rng)
        columns = len(rows[0]) if rows else 1
        return ("render_table", (rows, _draw_alignments(rng, columns), _draw_max_widths(rng, columns)))
    if roll < 0.82:
        if rng.random() < 0.08:
            return ("split_row", (rng.choice(["", "|", "a |", "| a", " | a |", "|a| "]),))
        lines = _draw_lines(rng)
        return ("split_row", (rng.choice(lines),))
    return ("parse_table", (_draw_lines(rng) if rng.random() < 0.95 else rng.choice([[], ["| a |"], ["|---|"]]),))


MODULE = ReferenceModule(
    name="text_table",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("render_table", ([["name", "qty"], ["apple", "3"]], "lr", None)),
        ("render_table", ([["ab", "c"], ["abcdef"]], "cc", [4, None])),
        ("render_table", ([["", "x"], []], None, [1, 1])),
        ("render_table", ([], "zz", [0])),
        ("render_table", ([["a"], ["b", "c"]], None, None)),
        ("column_widths", ([["abc", ""], ["a", ""]], [2, None])),
        ("column_widths", ([["a", 1]],)),
        ("split_row", ("|  a | |",)),
        ("split_row", ("| -- |---|",)),
        ("split_row", ("|a",)),
        ("parse_table", (["| a | b |", "|---|---|", "| 1 |   |"],)),
        ("parse_table", (["| a |", "| b |"],)),
    ),
    split="train",
)
