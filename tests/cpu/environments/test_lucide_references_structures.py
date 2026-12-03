"""Lucide's stateful-structure and document-edit reference modules: names, sizes and splits; generators that reach every
line, stay seeded, vary their outputs and mix their operations; hand-worked reference behaviour; and enough single
mutations the hidden tests detect."""

import ast
import copy
import random
import sys
from functools import cache

import pytest

from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule
from halo.environments.tasks.coding.lucide.references import diff_lines, inventory, json_patch, task_graph, ttl_cache
from halo.environments.tasks.coding.lucide.task_generation import list_detectable_bugs
from tests.common.lucide_references import run_reference, unexecuted_lines

_MODULES = {
    module.name: module
    for module in (inventory.MODULE, task_graph.MODULE, diff_lines.MODULE, json_patch.MODULE, ttl_cache.MODULE)
}
_SPLITS = {
    "inventory": "train",
    "task_graph": "train",
    "diff_lines": "train",
    "json_patch": "eval",
    "ttl_cache": "eval",
}
_DRAWS = 400
_SHORT_DESCRIPTION = 160
_MIN_OPERATION_SHARE = 0.05
_RAISING_SHARE_BOUNDS = (0.05, 0.25)
_MIN_DISTINCT_OUTPUTS = 40
_MIN_DETECTABLE_BUGS = 12
_MIN_HAND_WORKED_CASES = 8


def _draw(module: ReferenceModule, seed: int) -> list:
    rng = random.Random(seed)
    return [module.draw_case(rng) for _ in range(_DRAWS)]


@cache
def _cases(name: str) -> tuple:
    """The module's edge cases, then its draws from seed 0."""
    module = _MODULES[name]
    return (*module.edge_cases, *_draw(module, 0))


@cache
def _outputs(name: str) -> tuple:
    return tuple(run_reference(_MODULES[name], copy.deepcopy(list(_cases(name)))))


def _raised(module: ReferenceModule, output) -> bool:
    """A case raises when ``run`` raised, or, for a class, when one of its operations recorded an exception."""
    if isinstance(output, Exception):
        return True
    return module.kind == "class" and any(isinstance(slot, str) and slot.startswith("!") for slot in output)


def _operations(module: ReferenceModule, case) -> list[str]:
    if module.kind == "functions":
        return [case[0]]
    return [operation[0] for operation in case[1]]


def _defined_operations(module: ReferenceModule) -> set[str]:
    """The functions of a functions module, or the public methods of a class module's class."""
    tree = ast.parse(module.source)
    if module.kind == "functions":
        return {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    (owner,) = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    return {node.name for node in owner.body if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")}


def _round_trips(value) -> bool:
    return repr(ast.literal_eval(repr(value))) == repr(value)


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox(backend="local")
    yield executor
    executor.close()


def test_each_reference_has_a_fair_name_size_and_split(subtests):
    assert set(_MODULES) == set(_SPLITS)
    for name, module in _MODULES.items():
        with subtests.test(name):
            compile(module.source, module.filename, "exec")
            assert name.isidentifier() and name not in sys.stdlib_module_names and name != "main"
            assert 150 <= len(module.source.splitlines()) <= 300
            assert module.split == _SPLITS[name]
            assert 6 <= len(module.edge_cases) <= 12


def test_the_cases_execute_every_line_of_the_reference(subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            assert unexecuted_lines(module, copy.deepcopy(list(_cases(name)))) == []


def test_cases_and_outputs_survive_a_literal_round_trip(subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            for case, output in zip(_cases(name), _outputs(name), strict=True):
                assert _round_trips(case), case
                assert isinstance(output, Exception) or _round_trips(output), (case, output)


def test_running_a_case_leaves_it_unchanged(subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            cases = [*module.edge_cases, *_draw(module, 1)]
            given = copy.deepcopy(cases)
            run_reference(module, cases)
            assert repr(cases) == repr(given)


def test_the_generators_are_seeded(subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            assert repr(_draw(module, 3)) == repr(_draw(module, 3))
            assert repr(_draw(module, 3)) != repr(_draw(module, 4))


def test_the_outputs_vary(subtests):
    assert _MODULES
    for name in _MODULES:
        with subtests.test(name):
            outputs = _outputs(name)[len(_MODULES[name].edge_cases) :]
            distinct = {f"raises {type(o).__name__}" if isinstance(o, Exception) else repr(o) for o in outputs}
            assert len(distinct) >= _MIN_DISTINCT_OUTPUTS


def test_most_descriptions_are_short(subtests):
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            lengths = [len(module.describe_case(case)) for case in _cases(name)]
            assert sum(length < _SHORT_DESCRIPTION for length in lengths) >= len(lengths) / 2


def test_every_operation_takes_a_fair_share_of_the_draws(subtests):
    """A function or method the draws rarely call hides most bugs injected into it from the hidden tests."""
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            drawn = [operation for case in _draw(module, 0) for operation in _operations(module, case)]
            assert set(drawn) == _defined_operations(module)
            for operation in set(drawn):
                assert drawn.count(operation) >= _MIN_OPERATION_SHARE * len(drawn), operation


def test_a_fair_share_of_the_cases_raise(subtests):
    low, high = _RAISING_SHARE_BOUNDS
    assert _MODULES
    for name, module in _MODULES.items():
        with subtests.test(name):
            raising = sum(_raised(module, output) for output in _outputs(name))
            assert low * len(_outputs(name)) <= raising <= high * len(_outputs(name))


_COUNTERS = ("hits", "misses", "evictions", "expirations")


def _counters(*values: int) -> dict[str, int]:
    return dict(zip(_COUNTERS, values, strict=True))


# Worked out from the docstrings; an exception class stands for the case or slot raising it.
_HAND_WORKED = (
    (
        "inventory",
        ((), [("receive", "A", 2, 100), ("receive", "A", 3, 100), ("receive", "A", 1, 150), ("lots", "A")]),
        [2, 5, 6, [(5, 100), (1, 150)]],
    ),
    (
        "inventory",
        ((), [("receive", "A", 3, 100), ("receive", "A", 3, 150), ("write_off", "A", 4), ("lots", "A")]),
        [3, 6, 450, [(2, 150)]],
    ),
    (
        "inventory",
        ((), [("receive", "A", 2, 100), ("receive", "A", 2, 150), ("reserve", "o1", "A", 1), ("ship", "o1", "A", 3)]),
        [2, 4, 1, 350],
    ),
    (
        "inventory",
        ((), [("receive", "A", 2, 100), ("reserve", "o1", "A", 2), ("ship", "o1", "A", 3)]),
        [2, 2, ValueError],
    ),
    (
        "inventory",
        ((), [("receive", "B", 5, 120), ("reserve", "o1", "B", 3), ("release", "o1", "B", 3), ("order", "o1")]),
        [5, 3, 0, KeyError],
    ),
    (
        "inventory",
        ((), [("receive", "B", 4, 120), ("reserve", "o1", "B", 3), ("write_off", "B", 2), ("status", "B")]),
        [4, 3, ValueError, (4, 3, 1)],
    ),
    (
        "inventory",
        (
            (),
            [
                ("receive", "A", 5, 100),
                ("reserve", "o1", "A", 3),
                ("ship", "o1", "A", 2),
                ("order", "o1"),
                ("status", "A"),
            ],
        ),
        [5, 3, 200, [("A", 1)], (3, 1, 2)],
    ),
    (
        "inventory",
        (
            (),
            [
                ("receive", "B", 2, 10),
                ("receive", "A", 2, 20),
                ("reserve", "o1", "B", 1),
                ("reserve", "o1", "A", 2),
                ("order", "o1"),
                ("value",),
            ],
        ),
        [2, 2, 1, 2, [("A", 2), ("B", 1)], 60],
    ),
    (
        "inventory",
        (
            (),
            [
                ("receive", "A", 1, 100),
                ("receive", "A", 1, 150),
                ("receive", "A", 1, 100),
                ("lots", "A"),
                ("write_off", "A", 2),
                ("receive", "A", 1, 100),
                ("lots", "A"),
            ],
        ),
        [1, 2, 3, [(1, 100), (1, 150), (1, 100)], 250, 2, [(2, 100)]],
    ),
    (
        "inventory",
        (
            (),
            [
                ("receive", "A", 0, -5),
                ("reserve", "o1", "Z", 0),
                ("release", "o1", "A", 0),
                ("ship", "o9", "A", 0),
                ("value", "Z"),
                ("lots", "Z"),
                ("value",),
            ],
        ),
        [ValueError, ValueError, ValueError, ValueError, KeyError, KeyError, 0],
    ),
    (
        "inventory",
        (
            (),
            [
                ("receive", "A", 3, 1),
                ("reserve", "o1", "A", 2),
                ("release", "o1", "A", 3),
                ("release", "o1", "A", 1),
                ("status", "A"),
            ],
        ),
        [3, 2, ValueError, 1, (3, 1, 2)],
    ),
    (
        "inventory",
        (
            (),
            [
                ("receive", "A", 4, 10),
                ("reserve", "o1", "A", 1),
                ("reserve", "o2", "A", 1),
                ("ship", "o1", "A", 3),
                ("status", "A"),
                ("order", "o1"),
            ],
        ),
        [4, 1, 1, 30, (1, 1, 0), KeyError],
    ),
    (
        "task_graph",
        ((), [("add_task", "b", 1), ("add_task", "a", 1), ("add_task", "c", 2), ("ready",), ("order",)]),
        [None, None, None, ["c", "a", "b"], ["c", "a", "b"]],
    ),
    (
        "task_graph",
        ((), [("add_task", "a", 0), ("add_task", "b", 3), ("add_dependency", "b", "a"), ("order",), ("ready",)]),
        [None, None, True, ["a", "b"], ["a"]],
    ),
    (
        "task_graph",
        ((), [("add_task", "a", 1), ("add_task", "b", 1), ("add_dependency", "a", "b"), ("add_dependency", "b", "a")]),
        [None, None, True, ValueError],
    ),
    (
        "task_graph",
        ((), [("add_task", "a", 1), ("add_dependency", "a", "a"), ("add_task", "a", 2), ("add_task", "b", -1)]),
        [None, ValueError, ValueError, ValueError],
    ),
    (
        "task_graph",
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
        [None, None, None, True, True, ["b", "c"], ValueError],
    ),
    (
        "task_graph",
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
        [None, None, None, True, True, 2, ["b", "c"], ["b"], 1],
    ),
    (
        "task_graph",
        ((), [("add_task", "a", 0), ("add_task", "b", 0), ("complete", "a"), ("add_dependency", "a", "b")]),
        [None, None, [], ValueError],
    ),
    (
        "task_graph",
        ((), [("add_task", "a", 2), ("add_dependency", "a", "q"), ("set_priority", "a", 0), ("dependents", "q")]),
        [None, KeyError, 2, KeyError],
    ),
    (
        "task_graph",
        (
            (),
            [
                ("add_task", "a", 1),
                ("add_task", "b", 1),
                ("add_dependency", "b", "a"),
                ("add_dependency", "b", "a"),
                ("dependents", "a"),
            ],
        ),
        [None, None, True, False, ["b"]],
    ),
    (
        "task_graph",
        (
            (),
            [
                ("add_task", "a", 1),
                ("add_task", "b", 1),
                ("add_task", "c", 5),
                ("add_task", "d", 0),
                ("add_dependency", "c", "a"),
                ("set_priority", "d", 9),
                ("order",),
                ("ready",),
            ],
        ),
        [None, None, None, None, True, 0, ["d", "a", "c", "b"], ["d", "a", "b"]],
    ),
    (
        "task_graph",
        (
            (),
            [
                ("add_task", "a", 0),
                ("add_task", "b", 0),
                ("add_task", "c", 0),
                ("add_dependency", "b", "a"),
                ("add_dependency", "c", "b"),
                ("add_dependency", "a", "c"),
                ("depth", "a"),
            ],
        ),
        [None, None, None, True, True, ValueError, 0],
    ),
    ("diff_lines", ("lcs", (["a", "b"], ["b", "a"])), [(1, 0)]),
    ("diff_lines", ("lcs", (["a", "b", "a"], ["a", "a", "b"])), [(0, 0), (2, 1)]),
    ("diff_lines", ("lcs", ([], ["a"])), []),
    (
        "diff_lines",
        ("edit_script", (["a", "b", "c"], ["a", "x", "c"])),
        [("keep", "a"), ("delete", "b"), ("insert", "x"), ("keep", "c")],
    ),
    ("diff_lines", ("edit_script", (["a", "b"], ["b", "a"])), [("delete", "a"), ("keep", "b"), ("insert", "a")]),
    ("diff_lines", ("apply_script", (["a"], [("keep", "a"), ("delete", "a")])), ValueError),
    ("diff_lines", ("apply_script", (["a", "b"], [("keep", "a")])), ValueError),
    ("diff_lines", ("apply_script", (["a"], [("insert", "x"), ("keep", "a"), ("insert", "y")])), ["x", "a", "y"]),
    (
        "diff_lines",
        ("hunks", ([("keep", "a"), ("delete", "b"), ("keep", "c"), ("keep", "d"), ("insert", "e")], 1)),
        [(0, 4, 0, 4, [("keep", "a"), ("delete", "b"), ("keep", "c"), ("keep", "d"), ("insert", "e")])],
    ),
    (
        "diff_lines",
        ("hunks", ([("keep", "a"), ("delete", "b"), ("keep", "c"), ("keep", "d"), ("keep", "e"), ("insert", "f")], 1)),
        [
            (0, 3, 0, 2, [("keep", "a"), ("delete", "b"), ("keep", "c")]),
            (4, 1, 3, 2, [("keep", "e"), ("insert", "f")]),
        ],
    ),
    (
        "diff_lines",
        ("hunks", ([("delete", "a"), ("insert", "b"), ("keep", "c"), ("delete", "d")], 0)),
        [(0, 1, 0, 1, [("delete", "a"), ("insert", "b")]), (2, 1, 2, 0, [("delete", "d")])],
    ),
    ("diff_lines", ("hunks", ([("keep", "a")], -1)), ValueError),
    ("diff_lines", ("count_changes", ([("insert", "a"), ("keep", "b"), ("delete", "c"), ("delete", "d")],)), (1, 2)),
    ("diff_lines", ("count_changes", ([("keep", "a"), ("swap", "b")],)), ValueError),
    (
        "diff_lines",
        ("format_hunks", ([(0, 0, 0, 1, [("insert", "a")]), (3, 2, 4, 1, [("keep", "b"), ("delete", "c")])],)),
        ["@@ -0,0 +1,1 @@", "+a", "@@ -4,2 +5,1 @@", " b", "-c"],
    ),
    ("json_patch", ("parse_path", ("/a~01b/~1/",)), ["a~1b", "/", ""]),
    ("json_patch", ("apply_patch", ({"a": [1]}, [{"op": "test", "path": "/a", "value": [1.0]}])), {"a": [1]}),
    ("json_patch", ("apply_patch", ({"a": [1]}, [{"op": "test", "path": "/a/0", "value": 2}])), ValueError),
    ("json_patch", ("parse_path", ("a/b",)), ValueError),
    ("json_patch", ("parse_path", ("/a~",)), ValueError),
    ("json_patch", ("parse_index", ("07",)), ValueError),
    ("json_patch", ("parse_index", ("10",)), 10),
    ("json_patch", ("resolve", ({"l": [1, 2]}, "/l/2")), IndexError),
    ("json_patch", ("resolve", ({"l": [1, 2]}, "/l/-")), IndexError),
    ("json_patch", ("resolve", ({"x/y": {"m~n": [5]}}, "/x~1y/m~0n/0")), 5),
    ("json_patch", ("resolve", ({"a": 3}, "/a/b")), TypeError),
    ("json_patch", ("resolve", ({"0": "x"}, "/0")), "x"),
    ("json_patch", ("add_value", ({"l": [1, 2]}, "/l/2", 9)), {"l": [1, 2, 9]}),
    ("json_patch", ("add_value", ({"l": [1, 2]}, "/l/3", 9)), IndexError),
    ("json_patch", ("add_value", ([1], "/-", [2])), [1, [2]]),
    ("json_patch", ("remove_value", ({"a": 1}, "")), ValueError),
    (
        "json_patch",
        ("apply_patch", ({"a": [1, 2, 3]}, [{"op": "move", "from": "/a/0", "path": "/a/2"}])),
        {"a": [2, 3, 1]},
    ),
    ("json_patch", ("apply_patch", ({"a": {"b": 1}}, [{"op": "move", "from": "/a", "path": "/a/b"}])), ValueError),
    ("json_patch", ("apply_patch", ({"l": [1, 2]}, [{"op": "move", "from": "/l/0", "path": "/l/0"}])), {"l": [1, 2]}),
    (
        "json_patch",
        (
            "apply_patch",
            ({"a": 1}, [{"op": "test", "path": "/a", "value": 1}, {"op": "copy", "from": "", "path": "/c"}]),
        ),
        {"a": 1, "c": {"a": 1}},
    ),
    ("json_patch", ("apply_patch", ({"a": 1}, [{"op": "replace", "path": "/b", "value": 2}])), KeyError),
    ("json_patch", ("apply_patch", ({"a": [1]}, [{"op": "add", "path": "/a/01", "value": 2}])), ValueError),
    ("json_patch", ("apply_patch", ({}, [{"op": "test", "path": "", "value": {}}])), {}),
    ("json_patch", ("apply_patch", ({"a": 1}, [{"op": "add", "path": "/b"}])), ValueError),
    (
        "ttl_cache",
        ((1, 2), [("put", "a", 1, 0), ("get", "a", 1), ("get", "a", 2), ("stats",)]),
        [[], 1, None, _counters(1, 1, 0, 1)],
    ),
    (
        "ttl_cache",
        ((2, 5), [("put", "a", 1, 0), ("put", "b", 2, 0), ("get", "a", 1), ("put", "c", 3, 1), ("keys", 1)]),
        [[], [], 1, ["b"], ["a", "c"]],
    ),
    (
        "ttl_cache",
        ((2, 5), [("put", "a", 1, 0, 1), ("put", "b", 2, 0), ("put", "c", 3, 1), ("stats",)]),
        [[], [], [], _counters(0, 0, 0, 1)],
    ),
    (
        "ttl_cache",
        ((2, 3), [("put", "a", 1, 2), ("remaining", "a", 4), ("remaining", "a", 5), ("get", "a", 1)]),
        [[], 1, None, ValueError],
    ),
    (
        "ttl_cache",
        ((3, 2), [("put", "a", 1, 0), ("put", "a", 2, 1, 0), ("delete", "a", 3), ("delete", "a", 3)]),
        [[], ValueError, False, False],
    ),
    (
        "ttl_cache",
        ((3, 4), [("put", "a", 1, 0), ("put", "b", 2, 0, 1), ("put", "c", 3, 0), ("resize", 1, 1), ("stats",)]),
        [[], [], [], ["a"], _counters(0, 0, 1, 1)],
    ),
    (
        "ttl_cache",
        ((2, 1), [("put", "a", 1, 0), ("put", "b", 2, 0), ("purge", 1), ("purge", 1), ("stats",)]),
        [[], [], ["a", "b"], [], _counters(0, 0, 0, 2)],
    ),
    ("ttl_cache", ((0, 1), [("get", "a", 0)]), ValueError),
    ("ttl_cache", ((1, 0), [("stats",)]), ValueError),
    (
        "ttl_cache",
        ((1, 3), [("put", "a", 1, 0), ("get", "a", 2), ("put", "a", 5, 2), ("get", "a", 4), ("resize", 0, 4)]),
        [[], 1, [], 5, ValueError],
    ),
    (
        "ttl_cache",
        (
            (2, 3),
            [("put", "a", 1, 0), ("put", "b", 2, 1), ("get", "a", 2), ("put", "c", 3, 3), ("keys", 3), ("stats",)],
        ),
        [[], [], 1, [], ["b", "c"], _counters(1, 0, 0, 1)],
    ),
    (
        "ttl_cache",
        ((1, 1), [("put", "a", 1, 0), ("put", "a", 2, 5), ("get", "a", 5), ("stats",)]),
        [[], [], 2, _counters(1, 0, 0, 0)],
    ),
    (
        "ttl_cache",
        ((1, 2), [("put", "a", 1, 3), ("put", "b", 1, 1, 0), ("put", "b", 1, 1), ("keys", 3)]),
        [[], ValueError, ValueError, ["a"]],
    ),
    (
        "ttl_cache",
        (
            (2, 9),
            [("put", "a", 1, 0), ("put", "b", 2, 0), ("get", "a", 0), ("put", "c", 3, 0), ("get", "b", 0), ("stats",)],
        ),
        [[], [], 1, ["b"], None, _counters(1, 1, 1, 0)],
    ),
)


def _is_exception_class(value) -> bool:
    return isinstance(value, type) and issubclass(value, Exception)


def _matches(expected, output) -> bool:
    """``output`` of ``run_reference`` against a hand-worked value whose exception classes stand for raised slots."""
    if _is_exception_class(expected):
        return type(output) is expected
    if isinstance(expected, list) and isinstance(output, list) and len(expected) == len(output):
        return all(
            slot == f"!{want.__name__}" if _is_exception_class(want) else slot == want and type(slot) is type(want)
            for want, slot in zip(expected, output, strict=True)
        )
    return output == expected and type(output) is type(expected)


def test_reference_behaviour_on_hand_worked_cases(subtests):
    assert {name for name, _, _ in _HAND_WORKED} == set(_MODULES)
    for name in _MODULES:
        assert sum(row_name == name for row_name, _, _ in _HAND_WORKED) >= _MIN_HAND_WORKED_CASES, name
    for name, case, expected in _HAND_WORKED:
        module = _MODULES[name]
        with subtests.test(module.describe_case(case)):
            (output,) = run_reference(module, [case])
            assert _matches(expected, output), output


def test_each_module_offers_enough_detectable_bugs(sandbox, subtests):
    """Each kept bug is one mutation that fails between 2% and 75% of a probe draw, so tasks have enough variety."""
    assert _MODULES
    with sandbox.open_session() as session:
        for name, module in _MODULES.items():
            with subtests.test(name):
                assert len(list_detectable_bugs(session, module, random.Random(0))) >= _MIN_DETECTABLE_BUGS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
