"""Lucide's reference library: the module roster and its held-out split, sources that run their own cases, cases
and outputs that survive ``repr`` -> ``ast.literal_eval``, seeded generators, and reference behaviour on known calls."""

import ast
import copy
import random
import sys
import types

import pytest

from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES as LIBRARY
from halo.environments.tasks.coding.lucide.reference_modules import (
    FUNCTION_RUN_SOURCE,
    SHORT_MODULES,
    ReferenceModule,
)

_RANDOM_CASES = 200
# The short modules, which this file sweeps; each longer one has its own test file.
REFERENCE_MODULES = {module.name: module for module in SHORT_MODULES}
_HELD_OUT = {
    "intervals",
    "semver",
    "lru",
    "wrap",
    "ratelimit",
    "markdown_inline",
    "range_set",
    "version_ranges",
    "json_patch",
    "ttl_cache",
}
# Training never draws a module that shares a rule with a held-out one, and the held-out split never takes it in.
_IN_NEITHER_SPLIT = {"calendar_slots"}


def _reference_runner(module: ReferenceModule):
    """The reference as a module object and its ``run``, executed in-process: it is trusted repository code."""
    reference = types.ModuleType(module.name)
    exec(compile(module.source, module.filename, "exec"), reference.__dict__)
    namespace = {}
    exec(compile(module.run_source, f"<run {module.name}>", "exec"), namespace)
    return reference, namespace["run"]


def _cases(module: ReferenceModule, seed: int = 0) -> list:
    rng = random.Random(seed)
    return [*module.edge_cases, *(module.draw_case(rng) for _ in range(_RANDOM_CASES))]


def _round_trips(value) -> bool:
    return repr(ast.literal_eval(repr(value))) == repr(value)


def test_the_library_holds_the_roster_and_its_eval_split():
    assert list(REFERENCE_MODULES) == [
        "intervals",
        "roman",
        "semver",
        "lru",
        "wrap",
        "stats",
        "ledger",
        "ratelimit",
        "rle",
        "search",
        "totals",
    ]
    assert {name for name, module in REFERENCE_MODULES.items() if module.split == "eval"} == {
        "intervals",
        "semver",
        "lru",
        "wrap",
        "ratelimit",
    }
    assert {module.split for module in REFERENCE_MODULES.values()} == {"train", "eval"}
    assert all(module.name == name for name, module in REFERENCE_MODULES.items())


def test_the_whole_library_keeps_every_module_under_its_own_name_and_split():
    """A module registered twice under one name would silently replace the first. The 16 model-written modules have
    their own test file."""
    assert len(LIBRARY) == len(SHORT_MODULES) + 15 + 16 == 42
    assert sum(module.origin is not None for module in LIBRARY.values()) == 16
    assert all(module.name == name for name, module in LIBRARY.items())
    assert {name for name, module in LIBRARY.items() if module.split == "eval"} == _HELD_OUT
    assert {name for name, module in LIBRARY.items() if module.split is None} == _IN_NEITHER_SPLIT
    assert not {name for name in LIBRARY if name in sys.stdlib_module_names or name == "main"}
    with pytest.raises(TypeError):
        LIBRARY["extra"] = LIBRARY["roman"]


def test_modules_that_share_a_function_or_a_rule_sit_on_one_side_of_the_split(subtests):
    """A held-out module must not share its specification with a training one: ``semver`` and ``version_ranges``
    both define ``compare_versions``, and the two caches and the two interval modules share their core rule."""
    pairs = [("semver", "version_ranges"), ("lru", "ttl_cache"), ("intervals", "range_set")]
    for short, long in pairs:
        with subtests.test(f"{short}/{long}"):
            assert LIBRARY[short].split == LIBRARY[long].split == "eval"
    with subtests.test("calendar_slots"):
        # normalize merges as intervals.merge_intervals does, and free_slots sweeps as range_set.gaps does.
        assert LIBRARY["calendar_slots"].split is None


def test_no_module_shadows_a_stdlib_module_or_the_run_code_entry():
    for module in REFERENCE_MODULES.values():
        assert module.name.isidentifier(), module.name
        assert module.name not in sys.stdlib_module_names, f"{module.filename} would shadow the standard library"
        assert module.name != "main", "run_code writes main.py into the workspace"
        assert module.filename == f"{module.name}.py"


def test_every_module_runs_its_own_cases(subtests):
    assert REFERENCE_MODULES
    for module in REFERENCE_MODULES.values():
        with subtests.test(module.name):
            assert (module.kind == "functions") == (module.run_source == FUNCTION_RUN_SOURCE)
            reference, run = _reference_runner(module)
            cases = _cases(module)
            assert len(cases) == len(module.edge_cases) + _RANDOM_CASES
            for case in cases:
                assert _round_trips(case), case
                given = copy.deepcopy(case)
                output = run(reference, case)
                assert repr(case) == repr(given), f"run mutated its case {given!r}"
                assert _round_trips(output), (case, output)
                description = module.describe_case(case)
                assert isinstance(description, str) and description, case


def test_function_run_keeps_the_case_from_code_that_mutates_its_arguments():
    code_under_test = types.ModuleType("agent_code")
    exec("def grow(xs):\n    xs.append(1)\n    return len(xs)\n", code_under_test.__dict__)
    namespace = {}
    exec(FUNCTION_RUN_SOURCE, namespace)
    case = ("grow", ([0],))
    assert namespace["run"](code_under_test, case) == 2
    assert namespace["run"](code_under_test, case) == 2
    assert case == ("grow", ([0],))


def test_every_function_module_exercises_each_of_its_functions(subtests):
    """A function no random case calls hides every bug injected into it from the hidden tests."""
    function_modules = [module for module in REFERENCE_MODULES.values() if module.kind == "functions"]
    assert function_modules
    for module in function_modules:
        with subtests.test(module.name):
            defined = {node.name for node in ast.parse(module.source).body if isinstance(node, ast.FunctionDef)}
            rng = random.Random(0)
            called = {module.draw_case(rng)[0] for _ in range(_RANDOM_CASES)}
            assert called == defined


def test_draws_are_seeded(subtests):
    assert REFERENCE_MODULES
    for module in REFERENCE_MODULES.values():
        with subtests.test(module.name):
            assert repr(_cases(module, seed=3)) == repr(_cases(module, seed=3))
            assert repr(_cases(module, seed=3)) != repr(_cases(module, seed=4))


def test_reference_behaviour_on_known_calls(subtests):
    rows = [
        ("intervals", ("merge_intervals", ([[1, 3], [3, 5]],)), [[1, 5]]),
        ("intervals", ("merge_intervals", ([[5, 8], [1, 2], [2, 4]],)), [[1, 4], [5, 8]]),
        ("roman", ("to_roman", (1994,)), "MCMXCIV"),
        ("roman", ("from_roman", ("XIV",)), 14),
        ("semver", ("compare_versions", ("1.10.0", "1.9.0")), 1),
        ("semver", ("compare_versions", ("1.0.0-rc1", "1.0.0")), -1),
        ("lru", (2, [("put", 1, 1), ("put", 2, 2), ("get", 1), ("put", 3, 3), ("get", 2), ("get", 1)]), [1, -1, 1]),
        ("wrap", ("wrap", ("aaa bb cc", 6)), ["aaa bb", "cc"]),
        ("wrap", ("wrap", ("abcdefgh ab", 4)), ["abcdefgh", "ab"]),
        ("stats", ("median", ([4, 1, 3, 2],)), 2.5),
        ("stats", ("mode", ([2, 2, 1, 1],)), 1),
        ("ledger", ("apply_transactions", (5, [("withdraw", 15)], 10)), (-10, 0)),
        ("ledger", ("apply_transactions", (0, [("deposit", 5), ("withdraw", 6)])), (5, 1)),
        ("ratelimit", (1, 1, [0, 0, 1]), [True, False, True]),
        ("rle", ("encode", ("aaabcc",)), "a3b1c2"),
        ("rle", ("decode", ("a12b1",)), "a" * 12 + "b"),
        ("search", ("find_first", ([1, 2, 2, 2, 3], 2)), 1),
        ("search", ("find_first", ([1, 3], 4)), -1),
        (
            "totals",
            ("group_totals", ([{"region": "b", "amount": 2}, {"region": "a", "amount": 2}], "region", "amount")),
            [("a", 2), ("b", 2)],
        ),
    ]
    assert {name for name, _, _ in rows} == set(REFERENCE_MODULES)
    for name, case, expected in rows:
        module = REFERENCE_MODULES[name]
        with subtests.test(module.describe_case(case)):
            reference, run = _reference_runner(module)
            assert run(reference, case) == expected


def test_describe_case_reads_as_the_call():
    assert (
        REFERENCE_MODULES["intervals"].describe_case(("merge_intervals", ([[1, 3]],))) == "merge_intervals([[1, 3]])"
    )
    assert (
        REFERENCE_MODULES["lru"].describe_case((1, [("put", 1, 5), ("get", 1)]))
        == "LRUCache(1) then put(1, 5), get(1)"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
