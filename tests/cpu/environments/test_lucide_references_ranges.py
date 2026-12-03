"""Lucide's time, schedule and range reference modules: sources of the right size whose every line the cases reach,
seeded generators with varied, short, literal cases, reference behaviour on hand-worked calls, and enough single
mutations that the hidden tests detect."""

import ast
import copy
import random
import sys
from collections import Counter

import pytest

from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule
from halo.environments.tasks.coding.lucide.references.calendar_slots import MODULE as CALENDAR_SLOTS
from halo.environments.tasks.coding.lucide.references.cron_fields import MODULE as CRON_FIELDS
from halo.environments.tasks.coding.lucide.references.duration_text import MODULE as DURATION_TEXT
from halo.environments.tasks.coding.lucide.references.range_set import MODULE as RANGE_SET
from halo.environments.tasks.coding.lucide.references.version_ranges import MODULE as VERSION_RANGES
from halo.environments.tasks.coding.lucide.task_generation import list_detectable_bugs
from tests.common.lucide_references import run_reference, unexecuted_lines

_MODULES = (CALENDAR_SLOTS, CRON_FIELDS, DURATION_TEXT, RANGE_SET, VERSION_RANGES)
_DRAWS = 400


def _cases(module: ReferenceModule, seed: int = 0) -> list:
    rng = random.Random(seed)
    return [*module.edge_cases, *(module.draw_case(rng) for _ in range(_DRAWS))]


def _draws(module: ReferenceModule) -> list:
    rng = random.Random(0)
    return [module.draw_case(rng) for _ in range(_DRAWS)]


def _round_trips(value) -> bool:
    return repr(ast.literal_eval(repr(value))) == repr(value)


def _raised(output) -> bool:
    """A case raised: the whole run did, or, in a class module, one of its operations did."""
    if isinstance(output, Exception):
        return True
    return isinstance(output, list) and any(isinstance(slot, str) and slot.startswith("!") for slot in output)


def _operations(module: ReferenceModule, case) -> list[str]:
    if module.kind == "functions":
        return [case[0]]
    return [operation[0] for operation in case[1]]


def _public_names(module: ReferenceModule) -> set[str]:
    """The functions a functions module defines, or the methods of a class module's classes."""
    tree = ast.parse(module.source)
    if module.kind == "functions":
        definitions = tree.body
    else:
        definitions = [node for cls in tree.body if isinstance(cls, ast.ClassDef) for node in cls.body]
    return {node.name for node in definitions if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")}


def _expected(value) -> str:
    return f"raises {value.__name__}" if isinstance(value, type) else repr(value)


def _observed(value) -> str:
    return f"raises {type(value).__name__}" if isinstance(value, Exception) else repr(value)


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox(backend="local")
    yield executor
    executor.close()


def test_each_source_compiles_has_a_safe_name_and_a_bounded_size(subtests):
    assert _MODULES
    for module in _MODULES:
        with subtests.test(module.name):
            compile(module.source, module.filename, "exec")
            assert module.name not in sys.stdlib_module_names and module.name != "main"
            assert 150 <= len(module.source.strip("\n").splitlines()) <= 300
            assert 6 <= len(module.edge_cases) <= 12


def test_the_cases_reach_every_line_of_each_reference(subtests):
    assert _MODULES
    for module in _MODULES:
        with subtests.test(module.name):
            assert unexecuted_lines(module, _cases(module)) == []


def test_cases_and_outputs_are_literals_and_runs_leave_cases_unchanged(subtests):
    assert _MODULES
    for module in _MODULES:
        with subtests.test(module.name):
            cases = _cases(module)
            given = copy.deepcopy(cases)
            outputs = run_reference(module, cases)
            assert repr(cases) == repr(given), "a run changed its case"
            assert all(_round_trips(case) for case in cases)
            assert all(_round_trips(output) for output in outputs if not isinstance(output, Exception))


def test_generators_are_seeded_and_their_draws_varied_short_and_mixed(subtests):
    assert _MODULES
    for module in _MODULES:
        with subtests.test(module.name):
            assert repr(_cases(module)) == repr(_cases(module))
            assert repr(_cases(module, seed=1)) != repr(_cases(module))
            draws = _draws(module)
            outputs = run_reference(module, draws)
            assert len({_observed(output) for output in outputs}) >= 40
            short = sum(len(module.describe_case(case)) < 160 for case in draws)
            assert short >= len(draws) / 2, f"{short} of {len(draws)} descriptions are short"
            calls = Counter(name for case in draws for name in _operations(module, case))
            assert set(calls) == _public_names(module)
            assert min(calls.values()) >= 0.05 * sum(calls.values()), calls
            raising = sum(_raised(output) for output in run_reference(module, _cases(module)))
            assert 0.05 <= raising / len(_cases(module)) <= 0.25, f"{raising} raising cases"


_SPOT_CHECKS = {
    "calendar_slots": [
        (("normalize", ([[600, 660], [540, 600], [700, 720]],)), [[540, 660], [700, 720]]),
        (("normalize", ([[540, 600], [550, 570], [599, 610]],)), [[540, 610]]),
        (("normalize", ([[0, 1440], [700, 700]],)), ValueError),
        (("free_slots", ([[600, 660]], [540, 720], 61)), []),
        (("free_slots", ([[480, 560], [1000, 1100]], [540, 1020])), [[560, 1000]]),
        (("free_slots", ([], [540, 600], 0)), ValueError),
        (("busy_minutes", ([[500, 560], [550, 600], [1000, 1100]], [540, 1020])), 80),
        (("book_meeting", ([[540, 600]], [600, 630])), [[540, 630]]),
        (("book_meeting", ([[540, 600]], [599, 630])), None),
        (("longest_free_slot", ([[[600, 660]], []], [540, 720])), [540, 600]),
        (("longest_free_slot", ([[[540, 720]]], [540, 720])), None),
        (("earliest_meeting", ([[[540, 600]], [[610, 700]]], [540, 1020], 10, 15)), [600, 610]),
        (("earliest_meeting", ([[[540, 610]]], [540, 1020], 30, 25)), [625, 655]),
        (("earliest_meeting", ([], [540, 560], 30)), None),
        (("earliest_meeting", ([], [540, 600], 30, 0)), ValueError),
        (("split_slot", ([10, 50], 15)), [[10, 15], [15, 30], [30, 45], [45, 50]]),
        (("split_slot", ([0, 30], 15)), [[0, 15], [15, 30]]),
        (("split_slot", ([20, 29], 30)), [[20, 29]]),
        (("split_slot", ([1410, 1441], 15)), ValueError),
    ],
    "cron_fields": [
        (("parse_field", ("50-59/5,*/20", "minute")), [0, 20, 40, 50, 55]),
        (("parse_field", ("0-6/7", "weekday")), [0]),
        (("parse_field", ("23,07,9-11", "hour")), [7, 9, 10, 11, 23]),
        (("parse_field", ("5/2", "minute")), ValueError),
        (("parse_field", ("1", "second")), ValueError),
        (("parse_field", ("20-24", "hour")), ValueError),
        (("parse_expression", ("  0  9-17\t1-5 ",)), [[0], list(range(9, 18)), [1, 2, 3, 4, 5]]),
        (("parse_expression", ("* *",)), ValueError),
        (("matches", ("*/15 9-17 1-5", 5, 17, 45)), True),
        (("matches", ("*/15 9-17 1-5", 6, 10, 0)), False),
        (("matches", ("* * *", 7, 0, 0)), ValueError),
        (("next_match", ("0 9 1", 1, 9, 0)), (1, 9, 0)),
        (("next_match", ("*/30 * *", 6, 23, 45)), (0, 0, 0)),
        (("next_match", ("15,45 9-10 2", 2, 10, 45)), (2, 9, 15)),
        (("next_match", ("0 12 *", 3, 8, 30)), (3, 12, 0)),
        (("previous_match", ("*/30 * *", 0, 0, 0)), (6, 23, 30)),
        (("previous_match", ("0 9-17 1-5", 3, 9, 0)), (2, 17, 0)),
        (("minutes_until", ("0 0 0", 6, 23, 59)), 1),
        (("minutes_until", ("0 9 1", 1, 9, 0)), 10080),
        (("minutes_until", ("*/15 * *", 2, 10, 7)), 8),
    ],
    "duration_text": [
        (("parse_duration", (" 2D 4h",)), 187200),
        (("parse_duration", ("1:02:03",)), 3723),
        (("parse_duration", ("0h5m0s",)), 300),
        (("parse_duration", ("007",)), 7),
        (("parse_duration", ("75:00",)), 4500),
        (("parse_duration", ("1h1h",)), ValueError),
        (("parse_duration", ("1 h",)), ValueError),
        (("parse_duration", ("1:60",)), ValueError),
        (("format_duration", (93784,)), "1d2h3m4s"),
        (("format_duration", (0,)), "0s"),
        (("format_duration", (86400,)), "1d"),
        (("format_duration", (-1,)), ValueError),
        (("add_durations", ("59:59", "1s")), "1h"),
        (("subtract_durations", ("90s", "2m")), "0s"),
        (("subtract_durations", ("1d", "1s")), "23h59m59s"),
        (("round_duration", (90, "m")), 120),
        (("round_duration", (89, "m")), 60),
        (("round_duration", (43199, "d")), 0),
        (("round_duration", (60, "M")), ValueError),
        (("humanize", (3605,)), "1 hour"),
        (("humanize", (3725,)), "1 hour 2 minutes"),
        (("humanize", (61,)), "1 minute 1 second"),
        (("humanize", (172859,)), "2 days"),
        (("humanize", (0,)), "0 seconds"),
    ],
    "range_set": [
        (
            ([[1, 3]], [("add", 4, 6), ("spans",), ("add", 8, 9), ("spans",), ("count",)]),
            [None, [[1, 6]], None, [[1, 6], [8, 9]], 8],
        ),
        (
            ([[1, 10]], [("remove", 4, 6), ("spans",), ("remove", 1, 1), ("remove", 10, 12), ("spans",)]),
            [None, [[1, 3], [7, 10]], None, None, [[2, 3], [7, 9]]],
        ),
        (
            ([[5, 5], [1, 2], [8, 9]], [("add", 3, 7), ("spans",), ("add", 2, 1), ("contains", 9), ("contains", 10)]),
            [None, [[1, 9]], "!ValueError", True, False],
        ),
        (
            ([[0, 4], [10, 14]], [("intersection", [[3, 11], [13, 20]]), ("union", [[5, 9]]), ("spans",)]),
            [[[3, 4], [10, 11], [13, 14]], [[0, 14]], [[0, 4], [10, 14]]],
        ),
        (
            ([[2, 4], [8, 9]], [("gaps", 0, 10), ("gaps", 2, 4), ("gaps", 5, 7), ("gaps", 3, 2)]),
            [[[0, 1], [5, 7], [10, 10]], [], [[5, 7]], "!ValueError"],
        ),
        (
            (
                [[2, 4], [6, 6]],
                [("first_missing", 2), ("first_missing", 5), ("first_missing", 6), ("first_missing", 0)],
            ),
            [5, 5, 7, 0],
        ),
        (
            ([], [("count",), ("spans",), ("gaps", 1, 3), ("intersection", []), ("first_missing", -4)]),
            [0, [], [[1, 3]], [], -4],
        ),
        (
            ([[1, 3]], [("intersection", [[0, 1], [3, 3]]), ("union", [[5, 6], [4, 4]]), ("count",)]),
            [[[1, 1], [3, 3]], [[1, 6]], 3],
        ),
        (
            ([[1, 2], [1, 3]], [("remove", 0, 9), ("count",), ("contains", 1), ("first_missing", 1)]),
            [None, 0, False, 1],
        ),
        (([[3, 1]], [("count",)]), ValueError),
    ],
    "version_ranges": [
        (("parse_version", ("1.0.0-rc.1",)), (1, 0, 0, ["rc", 1])),
        (("parse_version", ("10.2.0-alpha.beta.0",)), (10, 2, 0, ["alpha", "beta", 0])),
        (("parse_version", ("1.2.3-01",)), ValueError),
        (("parse_version", ("01.2.3",)), ValueError),
        (("compare_versions", ("1.0.0-alpha", "1.0.0-alpha.1")), -1),
        (("compare_versions", ("1.0.0-beta.11", "1.0.0-beta.2")), 1),
        (("compare_versions", ("1.0.0-1", "1.0.0-alpha")), -1),
        (("compare_versions", ("1.10.0", "1.9.9")), 1),
        (("compare_versions", ("2.0.0", "2.0.0-rc.1")), 1),
        (("compare_versions", ("1.0.0-Beta", "1.0.0-alpha")), -1),
        (
            ("sort_versions", (["1.0.0", "1.0.0-rc.1", "0.9.10", "0.9.9", "1.0.0-Beta"],)),
            ["0.9.9", "0.9.10", "1.0.0-Beta", "1.0.0-rc.1", "1.0.0"],
        ),
        (("satisfies", ("2.0.0-alpha", "^1.2.3")), True),
        (("satisfies", ("0.3.0", "^0.2.3")), False),
        (("satisfies", ("0.0.4", "^0.0.3 || ~0.0.4")), True),
        (("satisfies", ("1.5.0", ">=1.0.0 <1.5.0 || =2.0.0")), False),
        (("satisfies", ("1.3.0-alpha", "~1.2.0")), True),
        (("satisfies", ("1.2.3", ">= 1.2.3")), ValueError),
        (("satisfies", ("1.2.3", "=1.2.3 ||")), ValueError),
        (("max_satisfying", (["1.2.3", "1.3.0", "1.2.10", "2.0.0"], "~1.2.0")), "1.2.10"),
        (("max_satisfying", (["0.1.0", "0.2.0"], ">=1.0.0")), None),
        (("max_satisfying", (["1.0.0", "1.x"], "<2.0.0")), ValueError),
    ],
}


def test_reference_behaviour_on_hand_worked_calls(subtests):
    assert set(_SPOT_CHECKS) == {module.name for module in _MODULES}
    for module in _MODULES:
        rows = _SPOT_CHECKS[module.name]
        assert len(rows) >= 8
        for (case, expected), output in zip(rows, run_reference(module, [case for case, _ in rows]), strict=True):
            with subtests.test(module.describe_case(case)):
                assert _observed(output) == _expected(expected)


def test_each_module_offers_enough_mutations_the_hidden_tests_detect(sandbox, subtests):
    assert _MODULES
    with sandbox.open_session() as session:
        for module in _MODULES:
            with subtests.test(module.name):
                assert len(list_detectable_bugs(session, module, random.Random(0))) >= 12


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
