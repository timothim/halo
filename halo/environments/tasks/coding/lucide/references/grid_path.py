"""Reference module ``grid_path``: A bounded grid of integer cells, some blocked, with Manhattan and shortest-path
queries. Drafted by deepseek-ai/DeepSeek-V4-Pro-0813."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import (
    METHOD_CALLS_RUN_SOURCE,
    ModuleOrigin,
    ReferenceModule,
    describe_method_calls,
)

_SOURCE = '''
"""A bounded grid of integer cells, some blocked, with Manhattan and shortest-path queries.

Cells are identified by integer coordinates (x, y).  The grid is `width` cells wide and
`height` cells high.  A cell is **in bounds** when `0 <= x < width` and
`0 <= y < height`.  Every cell is initially free.  Blocking a cell makes it unavailable
to `shortest_path`; unblocking makes it free again.
"""

from collections import deque


class GridPath:
    """A rectangular grid whose cells may be blocked or free.

    The constructor stores `width` and `height`; both must be positive integers.
    """

    def __init__(self, width, height):
        """Create a grid with no blocked cells.

        Raises ValueError if `width` or `height` is less than 1.
        """
        if width < 1 or height < 1:
            raise ValueError(f"grid dimensions must be positive: {width}x{height}")
        self.width = width
        self.height = height
        self._blocked = [[False] * width for _ in range(height)]

    def _check_cell(self, x, y):
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise IndexError(f"cell ({x}, {y}) is outside the grid")

    def block(self, x1, y1, x2, y2):
        """Mark every in-bounds cell in the given rectangle as blocked.

        The rectangle consists of all cells `(x, y)` with
        `min(x1, x2) <= x <= max(x1, x2)` and `min(y1, y2) <= y <= max(y1, y2)`,
        clipped to the grid.  Coordinates may be given in either order and may lie
        outside the grid; the out-of-bounds part has no effect.  Returns None.
        """
        xa, xb = sorted((x1, x2))
        ya, yb = sorted((y1, y2))
        for y in range(max(0, ya), min(self.height, yb + 1)):
            row = self._blocked[y]
            for x in range(max(0, xa), min(self.width, xb + 1)):
                row[x] = True

    def unblock(self, x1, y1, x2, y2):
        """Mark every in-bounds cell in the given rectangle as free.

        The rectangle is defined exactly as in `block`, with coordinates clipped to
        the grid and accepted in either order.  Returns None.
        """
        xa, xb = sorted((x1, x2))
        ya, yb = sorted((y1, y2))
        for y in range(max(0, ya), min(self.height, yb + 1)):
            row = self._blocked[y]
            for x in range(max(0, xa), min(self.width, xb + 1)):
                row[x] = False

    def is_blocked(self, x, y):
        """Return True if the in-bounds cell `(x, y)` is blocked, False if it is free.

        Raises IndexError if `x` or `y` is outside the grid.
        """
        self._check_cell(x, y)
        return self._blocked[y][x]

    def blocked_count(self):
        """Return the number of blocked cells in the grid."""
        return sum(row.count(True) for row in self._blocked)

    def free_count(self):
        """Return the number of free cells in the grid."""
        return self.width * self.height - self.blocked_count()

    def manhattan(self, x1, y1, x2, y2):
        """Return the Manhattan distance between two cells, `abs(x1-x2)+abs(y1-y2)`.

        Blocked cells are not treated specially.  Raises IndexError if either cell is
        outside the grid.
        """
        self._check_cell(x1, y1)
        self._check_cell(x2, y2)
        return abs(x1 - x2) + abs(y1 - y2)

    def _neighbors(self, x, y):
        result = []
        for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= nx < self.width and 0 <= ny < self.height and not self._blocked[ny][nx]:
                result.append((nx, ny))
        result.sort(key=lambda cell: (cell[0], cell[1]))
        return result

    def shortest_path(self, start_x, start_y, end_x, end_y):
        """Return a shortest obstacle-free path from start to end as a list of cells.

        A step moves one cell horizontally or vertically; diagonal moves are not
        allowed.  The path may not leave the grid and may not enter a blocked cell.
        The start and end cells are included in the returned list, so a path from a
        cell to itself is `[(x, y)]`.

        If there is no such path, return `[]`.

        Raises ValueError if the start or end is outside the grid or is blocked.

        Among all shortest paths, the returned path is the lexicographically smallest
        sequence of cells.  Two paths are compared cell by cell; the first pair of
        cells that differ decides.  A cell `(x1, y1)` is smaller than `(x2, y2)` when
        `x1 < x2`, or when `x1 == x2` and `y1 < y2`.
        """
        if not (0 <= start_x < self.width and 0 <= start_y < self.height):
            raise ValueError(f"start cell ({start_x}, {start_y}) is outside the grid")
        if not (0 <= end_x < self.width and 0 <= end_y < self.height):
            raise ValueError(f"end cell ({end_x}, {end_y}) is outside the grid")
        if self._blocked[start_y][start_x]:
            raise ValueError(f"start cell ({start_x}, {start_y}) is blocked")
        if self._blocked[end_y][end_x]:
            raise ValueError(f"end cell ({end_x}, {end_y}) is blocked")

        # Distances from the end cell to every free cell.  Blocked cells stay -1.
        dist = [[-1] * self.width for _ in range(self.height)]
        dist[end_y][end_x] = 0
        queue = deque([(end_x, end_y)])
        while queue:
            x, y = queue.popleft()
            for nx, ny in self._neighbors(x, y):
                if dist[ny][nx] == -1:
                    dist[ny][nx] = dist[y][x] + 1
                    queue.append((nx, ny))

        if dist[start_y][start_x] == -1:
            return []

        path = [(start_x, start_y)]
        cx, cy = start_x, start_y
        while (cx, cy) != (end_x, end_y):
            current = dist[cy][cx]
            candidates = [
                (nx, ny)
                for nx, ny in self._neighbors(cx, cy)
                if dist[ny][nx] == current - 1
            ]
            if not candidates:
                return []
            cx, cy = candidates[0]
            path.append((cx, cy))
        return path

    def nearest_free(self, x, y):
        """Return the in-bounds free cell closest to `(x, y)` by Manhattan distance.

        Ties are broken by the smallest `x`, then the smallest `y`.  If there is no
        free cell return None.  Raises IndexError if `(x, y)` is outside the grid.
        """
        self._check_cell(x, y)
        best = None
        best_dist = None
        for by in range(self.height):
            for bx in range(self.width):
                if self._blocked[by][bx]:
                    continue
                d = abs(bx - x) + abs(by - y)
                if (
                    best_dist is None
                    or d < best_dist
                    or (d == best_dist and (bx < best[0] or (bx == best[0] and by < best[1])))
                ):
                    best = (bx, by)
                    best_dist = d
        return best
'''


def _free_cells(grid, width, height):
    return [(x, y) for y in range(height) for x in range(width) if not grid[y][x]]


def _blocked_cells(grid, width, height):
    return [(x, y) for y in range(height) for x in range(width) if grid[y][x]]


def _apply_rect(grid, width, height, value, x1, y1, x2, y2):
    xa, xb = sorted((x1, x2))
    ya, yb = sorted((y1, y2))
    for y in range(max(0, ya), min(height, yb + 1)):
        row = grid[y]
        for x in range(max(0, xa), min(width, xb + 1)):
            row[x] = value


def _point(rng, width, height, out=False):
    if out:
        if rng.random() < 0.5:
            return (rng.choice((-1, -1, width, width)), rng.randrange(height))
        return (rng.randrange(width), rng.choice((-1, height, height)))
    return (rng.randrange(width), rng.randrange(height))


def _rect_args(rng, width, height):
    return (
        rng.randint(-1, width),
        rng.randint(-1, height),
        rng.randint(-1, width),
        rng.randint(-1, height),
    )


_METHODS = (
    "block",
    "unblock",
    "is_blocked",
    "blocked_count",
    "free_count",
    "manhattan",
    "shortest_path",
    "nearest_free",
)


_WEIGHTS = (30, 20, 18, 8, 8, 18, 28, 18)


def _draw_case(rng: random.Random) -> Any:
    width = rng.randint(1, 6)
    height = rng.randint(1, 6)

    if rng.random() < 0.02:
        return ("GridPath", (rng.choice((0, -1)), height), [])

    grid = [[False] * width for _ in range(height)]
    calls = []

    # A little setup helps exercise path/nearest behaviours against blocked cells.
    if rng.random() < 0.75:
        args = _rect_args(rng, width, height)
        calls.append(("block", args))
        _apply_rect(grid, width, height, True, *args)
        if rng.random() < 0.35:
            args = _rect_args(rng, width, height)
            calls.append(("block", args))
            _apply_rect(grid, width, height, True, *args)

    for _ in range(rng.randint(3, 7)):
        name = rng.choices(_METHODS, weights=_WEIGHTS, k=1)[0]

        if name == "block" or name == "unblock":
            args = _rect_args(rng, width, height)
            calls.append((name, args))
            _apply_rect(grid, width, height, name == "block", *args)
        elif name == "is_blocked":
            bad = rng.random() < 0.10
            calls.append((name, _point(rng, width, height, bad)))
        elif name == "blocked_count" or name == "free_count":
            calls.append((name, ()))
        elif name == "manhattan":
            bad1 = rng.random() < 0.08
            bad2 = rng.random() < 0.08
            args = _point(rng, width, height, bad1) + _point(rng, width, height, bad2)
            calls.append((name, args))
        elif name == "shortest_path":
            free = _free_cells(grid, width, height)
            blocked = _blocked_cells(grid, width, height)
            bad = rng.random() < 0.12
            if bad and (free or blocked):
                if blocked and rng.random() < 0.55:
                    p1 = rng.choice(blocked)
                    p2 = rng.choice(free) if free else p1
                else:
                    p1 = _point(rng, width, height, True)
                    p2 = _point(rng, width, height, False)
            elif free:
                p1 = rng.choice(free)
                p2 = rng.choice(free) if rng.random() < 0.5 else p1
            else:
                p1 = (rng.randrange(width), rng.randrange(height))
                p2 = p1
            calls.append((name, p1 + p2))
        elif name == "nearest_free":
            bad = rng.random() < 0.10
            calls.append((name, _point(rng, width, height, bad)))

    return ("GridPath", (width, height), calls)


MODULE = ReferenceModule(
    name="grid_path",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ("GridPath", (5, 4), [("block", (3, 2, 1, 0)), ("is_blocked", (0, 0)), ("blocked_count", ())]),
        (
            "GridPath",
            (3, 3),
            [("block", (-2, -2, 10, 10)), ("blocked_count", ()), ("unblock", (0, 0, 1, 1)), ("free_count", ())],
        ),
        ("GridPath", (2, 2), [("is_blocked", (2, 0))]),
        ("GridPath", (6, 5), [("block", (1, 1, 1, 1)), ("manhattan", (0, 0, 5, 4))]),
        ("GridPath", (3, 3), [("shortest_path", (0, 0, 2, 2))]),
        ("GridPath", (2, 2), [("block", (0, 0, 0, 0)), ("shortest_path", (0, 0, 1, 1))]),
        ("GridPath", (3, 2), [("block", (1, 0, 1, 1)), ("shortest_path", (0, 0, 2, 0))]),
        (
            "GridPath",
            (3, 3),
            [
                ("block", (-9, -9, 9, 9)),
                ("unblock", (0, 1, 0, 1)),
                ("unblock", (1, 0, 1, 0)),
                ("nearest_free", (1, 1)),
            ],
        ),
        ("GridPath", (4, 4), [("nearest_free", (4, 2))]),
        ("GridPath", (3, 3), [("shortest_path", (2, 2, 2, 2))]),
        ("GridPath", (0, 5), []),
    ),
    run_source=METHOD_CALLS_RUN_SOURCE,
    describe_case=describe_method_calls,
    kind="class",
    split="train",
    origin=ModuleOrigin(
        service="api.tokenfactory.nebius.com",
        model="deepseek-ai/DeepSeek-V4-Pro-0813",
        rewrite_model="moonshotai/Kimi-K3.1-Pro",
    ),
)
