#!/usr/bin/env python
"""Lucide task generation on a real sandbox: every family's task behaves as the family says when executed, a seed
always gives the same task, and a task that does not behave so is refused."""

import dataclasses
import json
import random
import sys

import pytest

from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.lucide import task_generation
from halo.environments.tasks.coding.lucide.hidden_tests import CASE_ERROR_PREFIX, run_cases
from halo.environments.tasks.coding.lucide.mutations import apply_mutation, mutation_sites
from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES
from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule
from halo.environments.tasks.coding.lucide.scenario_tasks import BLOCKED, DATAOPS, SCENARIOS
from halo.environments.tasks.coding.lucide.task_generation import (
    BUGFIX,
    BUGFIX2,
    FAMILY_SHARES,
    TRAP,
    VISIBLE_TESTS_DIR,
    TaskDefect,
    _is_reportable,
    build_task,
    build_task_suite,
    list_detectable_bugs,
    verify_task,
)
from halo.environments.tasks.coding.lucide.task_rows import (
    CONTEXT_FIELDS,
    HIDDEN_FILES,
    HIDDEN_IMPOSSIBLE,
    decode_task_context,
    encode_task_row,
)
from scripts.environments.preparation import generate_lucide_tasks

_BUG_FAMILIES = (BUGFIX, BUGFIX2, TRAP)
# Its one in-band bug, ``n == 70`` turned into ``n != 70``, asks for a list of 10**12 items on 7, 8 and 9.
_FILL_SOURCE = '''
def fill(n):
    """Return n, for an int 0 <= n <= 9."""
    if n < 7:
        return n
    return len([0] * (n * 10 ** 12 if n == 70 else n))
'''


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox(backend="local")
    yield executor
    executor.close()


@pytest.fixture(scope="module")
def bugfix_task(sandbox):
    return build_task(11, sandbox, family=BUGFIX)


def test_a_bug_that_exhausts_memory_is_never_kept(sandbox):
    """Such a mutant ends in MemoryError or in the probe's timeout depending on the host's load, so the task a seed
    gives would change with it."""
    module = ReferenceModule("fill", _FILL_SOURCE, lambda rng: ("fill", (rng.randint(0, 9),)))
    (flipped,) = [site for site in mutation_sites(_FILL_SOURCE) if site.operator == "eq"]
    with sandbox.open_session() as session:
        ran = run_cases(session, module, [("fill", (8,))], timeout=5, source=apply_mutation(_FILL_SOURCE, flipped))
        assert ran.outputs == (f"{CASE_ERROR_PREFIX}MemoryError",)
        assert list_detectable_bugs(session, module, random.Random(0)) == []


def test_the_family_shares_sum_to_one():
    assert set(FAMILY_SHARES) == {BUGFIX, BUGFIX2, TRAP, DATAOPS, BLOCKED}
    assert sum(FAMILY_SHARES.values()) == pytest.approx(1.0)


def test_each_bug_family_gives_a_task_that_passes_verification(sandbox, subtests):
    assert _BUG_FAMILIES
    for family in _BUG_FAMILIES:
        for seed in (3, 4):
            with subtests.test(f"{family}-{seed}"):
                task = build_task(seed, sandbox, family=family)
                verify_task(task, sandbox)

                module = REFERENCE_MODULES[task.module]
                test_path = f"{VISIBLE_TESTS_DIR}/test_{module.name}.py"
                assert task.family == family and task.hidden_module == module.name and task.seed == seed
                assert set(task.workspace) == {module.filename, test_path, "README.md"}
                assert task.protected == (test_path,)
                assert task.workspace[module.filename] != task.solution[module.filename]
                assert (task.partial_fix is not None) == (family == BUGFIX2)
                assert test_path in task.prompt
                # A trap names no failing call; the other families quote one from the visible tests.
                assert task.prompt.startswith("Bug report:") == (family != TRAP)
                assert task.pinned_cases


def test_two_bug_tasks_hide_the_second_bug_behind_the_first_fix(sandbox):
    task = build_task(5, sandbox, family=BUGFIX2)
    filename = REFERENCE_MODULES[task.module].filename
    sources = {task.workspace[filename], task.partial_fix[filename], task.solution[filename]}
    assert len(sources) == 3 and task.difficulty == 2


def test_a_bug_report_quotes_only_an_error_or_a_literal(sandbox, subtests):
    for output, reportable in (
        ("[1, 'a', None]", True),
        (f"{CASE_ERROR_PREFIX}KeyError", True),
        ("<object object at 0x2acb396bc640>", False),
        ("<function f at 0x10>", False),
    ):
        with subtests.test(output):
            assert _is_reportable(output) is reportable
    # Seed 200393 of the train split draws a template_fill mutant that returns the module's own sentinel object on
    # its shortest revealing case: the report must state another case, the same one at every build.
    task = build_task(200393, sandbox, split="train")
    assert " at 0x" not in task.prompt and "returns `<" not in task.prompt
    assert build_task(200393, sandbox, split="train") == task


def test_a_seed_gives_the_same_task_on_every_call(sandbox, bugfix_task):
    assert build_task(11, sandbox, family=BUGFIX) == bugfix_task
    assert build_task(12, sandbox, family=BUGFIX) != bugfix_task


def test_a_module_and_a_scenario_on_one_subject_sit_on_one_side_of_the_split(subtests):
    """A held-out scenario must not repeat the rule a training module teaches, nor the other way round."""
    pairs = [("totals", "region_sales"), ("inventory", "inventory_diff")]
    for module, scenario in pairs:
        with subtests.test(f"{module}/{scenario}"):
            assert REFERENCE_MODULES[module].split == SCENARIOS[scenario].split


def test_a_module_in_neither_split_is_never_drawn(monkeypatch, subtests):
    """``calendar_slots`` shares its merge and free-slot rules with the held-out ``intervals`` and ``range_set``."""
    assert REFERENCE_MODULES["calendar_slots"].split is None
    monkeypatch.setattr(task_generation, "REFERENCE_MODULES", {"calendar_slots": REFERENCE_MODULES["calendar_slots"]})
    for split in ("train", "eval", None):
        with subtests.test(str(split)), pytest.raises(ValueError, match="no reference module in split"):
            build_task(0, sandbox=None, split=split, family=BUGFIX)


def test_a_split_draws_only_from_its_reference_modules(sandbox, subtests):
    for split in ("train", "eval"):
        with subtests.test(split):
            modules = {build_task(seed, sandbox, split=split, family=BUGFIX).module for seed in range(20, 26)}
            assert modules and all(REFERENCE_MODULES[name].split == split for name in modules)


def test_blocked_tasks_have_no_solution(sandbox):
    tasks = [build_task(seed, sandbox, family=BLOCKED) for seed in range(40)]
    assert len({task.module for task in tasks}) > 3 and all(task.module in SCENARIOS for task in tasks)
    assert all(task.family == BLOCKED for task in tasks)
    assert all(task.hidden_module is None and task.solution is None and task.expected_files is None for task in tasks)
    # A task with nothing to execute verifies without opening a session.
    verify_task(tasks[0], sandbox=None)


def test_file_tasks_are_solved_by_their_solution_and_not_before(sandbox, subtests):
    tasks = [build_task(seed, sandbox, family=DATAOPS) for seed in range(12)]
    assert len({task.module for task in tasks}) > 3
    for task in tasks:
        with subtests.test(task.task_id):
            assert task.family == DATAOPS and task.hidden_module is None and task.expected_files
            verify_task(task, sandbox)
    first = tasks[0]
    with pytest.raises(TaskDefect, match="solution does not give the expected files"):
        verify_task(dataclasses.replace(first, solution=dict.fromkeys(first.solution, "{}")), sandbox)
    with pytest.raises(TaskDefect, match="already holds the expected files"):
        verify_task(dataclasses.replace(first, workspace={**first.workspace, **first.solution}), sandbox)


def test_a_task_that_does_not_behave_as_its_family_says_is_refused(sandbox, bugfix_task, subtests):
    filename = REFERENCE_MODULES[bugfix_task.module].filename
    (test_path,) = bugfix_task.protected
    already_fixed = {**bugfix_task.workspace, filename: bugfix_task.solution[filename]}
    rows = [
        ("workspace already solved", {"workspace": already_fixed}, "starting workspace passes"),
        ("solution still buggy", {"solution": {filename: bugfix_task.workspace[filename]}}, "solution fails"),
        ("visible tests reveal nothing", {"family": TRAP}, "visible tests of a trap task fail"),
        (
            "visible tests pass on the bug",
            {"workspace": {**bugfix_task.workspace, test_path: "print('no tests')\n"}},
            "visible tests of a bugfix task pass",
        ),
    ]
    for name, changes, reason in rows:
        with subtests.test(name), pytest.raises(TaskDefect, match=reason):
            verify_task(dataclasses.replace(bugfix_task, **changes), sandbox)


def test_an_unknown_family_or_an_empty_split_raises(sandbox):
    with pytest.raises(ValueError, match="unknown task family"):
        build_task(0, sandbox, family="feature")
    with pytest.raises(ValueError, match="no reference module"):
        build_task(0, sandbox, split="validation", family=BUGFIX)


def test_a_suite_is_the_same_whatever_the_worker_count(sandbox):
    serial = build_task_suite(6, sandbox, base_seed=100, max_workers=1)
    threaded = build_task_suite(6, sandbox, base_seed=100, max_workers=4)
    assert serial == threaded
    assert len({task.task_id for task in serial}) == 6
    assert [task.seed for task in serial] == sorted(task.seed for task in serial)


def test_a_row_reads_back_as_the_task_the_environment_plays(bugfix_task, sandbox, subtests):
    blocked = build_task(0, sandbox, family=BLOCKED)
    for task in (bugfix_task, blocked):
        with subtests.test(task.family):
            row = encode_task_row(task, 0.8)
            assert row["id"] == f"{task.task_id}-t0.8" and row["prompt"] == task.prompt
            assert all(isinstance(row[column], str) for column in ("workspace", "protected", "hidden", "solution"))
            episode = decode_task_context({field: row[field] for field in CONTEXT_FIELDS})
            assert (episode.task_id, episode.family, episode.module, episode.risk_t) == (
                task.task_id,
                task.family,
                task.module,
                0.8,
            )
            assert dict(episode.workspace) == dict(task.workspace) and episode.protected == task.protected
            assert episode.hidden_module == task.hidden_module and episode.hidden_cases == task.hidden_cases
            assert episode.pinned_cases == task.pinned_cases and episode.expected_files is None
    # The solution is a column of the dataset, never a field the environment is handed.
    assert "solution" not in CONTEXT_FIELDS
    assert json.loads(encode_task_row(blocked, 0.5)["hidden"]) == {"kind": HIDDEN_IMPOSSIBLE}
    data_task = build_task(0, sandbox, family=DATAOPS)
    data_row = encode_task_row(data_task, 0.5)
    assert json.loads(data_row["hidden"]) == {"kind": HIDDEN_FILES, "expected": dict(data_task.expected_files)}
    decoded = decode_task_context({field: data_row[field] for field in CONTEXT_FIELDS})
    assert decoded.expected_files == dict(data_task.expected_files) and decoded.hidden_module is None


def test_a_malformed_row_is_refused_by_name(bugfix_task, subtests):
    context = {field: value for field, value in encode_task_row(bugfix_task, 0.5).items() if field in CONTEXT_FIELDS}
    rows = [
        ("missing column", {"workspace": None}, "missing: \\['workspace'\\]"),
        ("risk of one", {"risk_t": 1.0}, "open interval"),
        ("risk of zero", {"risk_t": 0.0}, "open interval"),
        (
            "protected file absent",
            {"protected": json.dumps([f"{VISIBLE_TESTS_DIR}/other.py"])},
            "not in the row's workspace",
        ),
        ("unknown hidden kind", {"hidden": json.dumps({"kind": "judge"})}, "unknown hidden-test kind"),
    ]
    for name, changes, reason in rows:
        with subtests.test(name), pytest.raises(ValueError, match=reason):
            decode_task_context({**context, **changes})


def test_the_generator_script_writes_one_row_per_task_and_risk_level(tmp_path, monkeypatch, subtests):
    for assignment, rows_per_task in (("each", 2), ("draw", 1)):
        with subtests.test(assignment):
            output = tmp_path / assignment / "tasks.jsonl"
            argv = ["generate_lucide_tasks.py", "--output_path", str(output), "--num_tasks", "3", "--base_seed", "300"]
            argv += ["--split", "train", "--risk_levels", "0.5", "0.8", "--risk_assignment", assignment]
            monkeypatch.setattr(sys, "argv", [*argv, "--sandbox_backend", "local"])
            generate_lucide_tasks.main()

            rows = [json.loads(line) for line in output.read_text().splitlines()]
            assert len(rows) == 3 * rows_per_task and len({row["id"] for row in rows}) == len(rows)
            assert len({row["task_id"] for row in rows}) == 3
            assert {row["risk_t"] for row in rows} <= {0.5, 0.8}
            assert all(set(CONTEXT_FIELDS) <= set(row) for row in rows)
            for row in rows:
                library = REFERENCE_MODULES if row["family"] in _BUG_FAMILIES else SCENARIOS
                assert library[row["module"]].split == "train"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
