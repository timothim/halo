"""The ``task_graph`` reference module: prioritized tasks with dependencies, readiness and an execution order."""

import random
from typing import Any

from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule, reference_member

_SOURCE = '''
"""Tasks with integer priorities and dependencies between them.

A task has a unique string name, an int priority of at least 0 and a done flag, which starts false. "a depends on
p" means that p is a prerequisite of a: p must be done before a can be done. The dependencies never form a cycle,
and a task that is done never gains a prerequisite, so every prerequisite of a done task is done.

A task is ready when it is not done and every one of its prerequisites is done. Tasks listed "in rank order" come
by priority descending, and tasks of equal priority by name ascending (Python string order).

The tasks that depend on a task t through other tasks are its dependents: the tasks that depend on t directly, the
tasks that depend on those, and so on. The prerequisites of t through other tasks are defined the same way.

A method that raises leaves the graph unchanged. When several checks of a method fail, the first one in the order
the method lists decides the exception.
"""


class TaskGraph:
    """A graph with no task."""

    def __init__(self):
        self._priority = {}
        self._prerequisites = {}
        self._dependents = {}
        self._done = set()

    def add_task(self, name, priority):
        """Add a task that is not done and has no prerequisite. Returns None.

        Checks, in order: a name already in the graph (done or not) raises ValueError; priority below 0 raises
        ValueError.
        """
        if name in self._priority:
            raise ValueError(f"task {name!r} already exists")
        if priority < 0:
            raise ValueError("priority must be at least 0")
        self._priority[name] = priority
        self._prerequisites[name] = []
        self._dependents[name] = []

    def add_dependency(self, task, prerequisite):
        """Make `task` depend on `prerequisite`.

        Checks, in order: a task or prerequisite that is not in the graph raises KeyError; task equal to
        prerequisite, or a prerequisite that already depends on task directly or through other tasks (the new
        dependency would close a cycle), raises ValueError; a task that is done raises ValueError.
        Returns True when the dependency is new, and False when task already depended directly on prerequisite,
        in which case nothing changes.
        """
        self._require_task(task)
        self._require_task(prerequisite)
        if task == prerequisite or prerequisite in self._reach(task):
            raise ValueError(f"{task!r} depending on {prerequisite!r} would close a cycle")
        if task in self._done:
            raise ValueError(f"task {task!r} is done")
        if prerequisite in self._prerequisites[task]:
            return False
        self._prerequisites[task].append(prerequisite)
        self._dependents[prerequisite].append(task)
        return True

    def complete(self, name):
        """Mark task `name` done.

        Checks, in order: a name not in the graph raises KeyError; a task already done raises ValueError; a task
        with a prerequisite that is not done raises ValueError.
        Returns, in rank order, the tasks this call makes ready: those that depend directly on `name` and whose
        prerequisites are now all done ([] when there is none).
        """
        self._require_task(name)
        if name in self._done:
            raise ValueError(f"task {name!r} is already done")
        if not self._is_ready(name):
            raise ValueError(f"task {name!r} has a prerequisite that is not done")
        self._done.add(name)
        return self._ranked([dependent for dependent in self._dependents[name] if self._is_ready(dependent)])

    def ready(self):
        """The ready tasks in rank order ([] when there is none)."""
        return self._ranked([name for name in self._priority if self._is_ready(name)])

    def order(self):
        """An order in which every task that is not done can be done, as a list of names; [] when all are done.

        It is built step by step: each step takes the first task in rank order among the tasks that would be ready
        if the tasks taken so far were done. Nothing changes.
        """
        waiting = {}
        for name, prerequisites in self._prerequisites.items():
            if name not in self._done:
                waiting[name] = sum(1 for prerequisite in prerequisites if prerequisite not in self._done)
        candidates = [name for name, count in waiting.items() if count == 0]
        taken = []
        while candidates:
            name = min(candidates, key=self._rank_key)
            candidates.remove(name)
            taken.append(name)
            for dependent in self._dependents[name]:
                waiting[dependent] -= 1
                if waiting[dependent] == 0:
                    candidates.append(dependent)
        return taken

    def dependents(self, name):
        """The dependents of task `name` (done ones included), sorted by name ascending; [] when there is none.

        A name not in the graph raises KeyError.
        """
        self._require_task(name)
        return sorted(self._reach(name))

    def depth(self, name):
        """The number of pending tasks on the longest chain of prerequisites that ends at task `name`, `name` excluded.

        A task is pending when it is not done. The depth is 0 when no direct prerequisite of `name` is pending (so
        a done task has depth 0), and otherwise 1 plus the largest depth among the pending direct prerequisites of
        `name`. A name not in the graph raises KeyError.
        """
        self._require_task(name)
        pending = [prerequisite for prerequisite in self._prerequisites[name] if prerequisite not in self._done]
        return max((self.depth(prerequisite) + 1 for prerequisite in pending), default=0)

    def set_priority(self, name, priority):
        """Give task `name` a new priority; a done task may change priority too.

        Checks, in order: a name not in the graph raises KeyError; priority below 0 raises ValueError.
        Returns the previous priority.
        """
        self._require_task(name)
        if priority < 0:
            raise ValueError("priority must be at least 0")
        previous = self._priority[name]
        self._priority[name] = priority
        return previous

    def _require_task(self, name):
        if name not in self._priority:
            raise KeyError(name)

    def _is_ready(self, name):
        if name in self._done:
            return False
        return all(prerequisite in self._done for prerequisite in self._prerequisites[name])

    def _rank_key(self, name):
        return (-self._priority[name], name)

    def _ranked(self, names):
        return sorted(names, key=self._rank_key)

    def _reach(self, name):
        found = set()
        stack = [name]
        while stack:
            for dependent in self._dependents[stack.pop()]:
                if dependent not in found:
                    found.add(dependent)
                    stack.append(dependent)
        return found
'''

_RUN_SOURCE = """
import copy


def run(mod, case):
    arguments, operations = case
    graph = mod.TaskGraph(*arguments)
    results = []
    for name, *operands in operations:
        try:
            results.append(copy.deepcopy(getattr(graph, name)(*copy.deepcopy(operands))))
        except Exception as error:
            results.append("!" + type(error).__name__)
    return results
"""

_NAMES = ("a", "b", "c", "d", "e")
_OPERATIONS = ("add_task", "add_dependency", "complete", "ready", "order", "dependents", "depth", "set_priority")
_OPERATION_WEIGHTS = (1, 4, 4, 3, 3, 3, 3, 3)
# Operations that can raise, the only ones a draw that wants an error picks.
_FALLIBLE = ("add_task", "add_dependency", "complete", "dependents", "depth", "set_priority")
# Draws in which one operation is made to raise, and the share of short operation lists.
_ERROR_SHARE = 0.15
_SHORT_SHARE = 0.55


# A draw reads the state its operations reach from the reference itself.
_TASK_GRAPH = reference_member(_SOURCE, "TaskGraph")


def _draw_operation(rng: random.Random, graph: Any, names: list[str], faulty: bool) -> tuple:
    """One operation on the tasks ``names`` added so far; a ``faulty`` one names a task that is not in the graph,
    repeats one, closes a cycle, completes a task that cannot be completed or gives a negative priority."""
    name = rng.choice(_FALLIBLE) if faulty else rng.choices(_OPERATIONS, weights=_OPERATION_WEIGHTS)[0]
    known, other = rng.choice(names), rng.choice(names)
    if faulty and rng.random() < 0.3:
        known = "z"
    if name == "add_task":
        if faulty:
            return (name, *rng.choice(((rng.choice(names), 1), (rng.choice(_NAMES), -1))))
        return (name, rng.choice(_NAMES), rng.randint(0, 3))
    if name == "add_dependency":
        if faulty and graph.dependents(other) and known != "z":
            return (name, other, rng.choice(graph.dependents(other)))
        return (name, known, other)
    if name == "complete":
        ready = graph.ready()
        return (name, rng.choice(ready) if ready and not faulty and rng.random() < 0.85 else known)
    if name in ("dependents", "depth"):
        return (name, known)
    if name == "set_priority":
        return (name, known, -1 if faulty and known != "z" else rng.randint(0, 3))
    return (name,)


def _raises(graph: Any, operation: tuple) -> bool:
    try:
        getattr(graph, operation[0])(*operation[1:])
    except (KeyError, ValueError):
        return True
    return False


def _draw_case(rng: random.Random) -> Any:
    """Tasks added first, then operations played on the reference as they are drawn: one that raises is kept only
    where the draw wants an error, which leaves the state unchanged, since a raising method changes nothing."""
    names = rng.sample(_NAMES, rng.randint(2, 3) if rng.random() < _SHORT_SHARE else rng.randint(3, 5))
    operations: list[tuple] = [("add_task", name, rng.randint(0, 3)) for name in names]
    length = len(operations) + (rng.randint(1, 3) if len(names) < 3 or rng.random() < 0.3 else rng.randint(4, 10))
    error_at = rng.randrange(len(operations), length) if rng.random() < _ERROR_SHARE else None
    graph = _TASK_GRAPH()
    for operation in operations:
        graph.add_task(*operation[1:])
    while len(operations) < length:
        faulty = error_at is not None and len(operations) >= error_at
        operation = _draw_operation(rng, graph, names, faulty)
        raised = _raises(graph, operation)
        if raised and not faulty:
            continue
        operations.append(operation)
        if raised:
            error_at = None
        elif operation[0] == "add_task":
            names.append(operation[1])
    return ((), operations)


def _describe_case(case: Any) -> str:
    arguments, operations = case
    calls = [f"{name}({', '.join(repr(operand) for operand in operands)})" for name, *operands in operations]
    return f"TaskGraph({', '.join(repr(argument) for argument in arguments)}) then {', '.join(calls)}"


MODULE = ReferenceModule(
    name="task_graph",
    source=_SOURCE,
    draw_case=_draw_case,
    edge_cases=(
        ((), [("add_task", "b", 1), ("add_task", "a", 1), ("add_task", "c", 2), ("ready",), ("order",)]),
        ((), [("add_task", "a", 0), ("add_task", "b", 3), ("add_dependency", "b", "a"), ("order",), ("ready",)]),
        ((), [("add_task", "a", 1), ("add_task", "b", 1), ("add_dependency", "a", "b"), ("add_dependency", "b", "a")]),
        ((), [("add_task", "a", 1), ("add_dependency", "a", "a"), ("add_task", "a", 2), ("add_task", "b", -1)]),
        ((), [("add_task", "a", 1), ("add_task", "b", 2), ("add_dependency", "b", "a"), ("complete", "b")]),
        (
            (),
            [
                ("add_task", "a", 0),
                ("add_task", "b", 2),
                ("add_task", "c", 1),
                ("add_dependency", "b", "a"),
                ("add_dependency", "c", "a"),
                ("complete", "a"),
                ("complete", "a"),
            ],
        ),
        (
            (),
            [
                ("add_task", "a", 0),
                ("add_task", "b", 0),
                ("add_task", "c", 0),
                ("add_dependency", "b", "a"),
                ("add_dependency", "c", "b"),
                ("depth", "c"),
                ("dependents", "a"),
                ("complete", "a"),
                ("depth", "c"),
            ],
        ),
        ((), [("add_task", "a", 0), ("add_task", "b", 0), ("complete", "a"), ("add_dependency", "a", "b")]),
        ((), [("add_task", "a", 2), ("add_dependency", "a", "q"), ("set_priority", "a", 0), ("dependents", "q")]),
    ),
    run_source=_RUN_SOURCE,
    describe_case=_describe_case,
    kind="class",
    split="train",
)
