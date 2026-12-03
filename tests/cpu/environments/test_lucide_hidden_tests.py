#!/usr/bin/env python
"""Lucide hidden-test grading on a real sandbox session: what counts as a match with the reference, what a module can
and cannot do to its own grade, and what the sandbox is never handed."""

import json
import random

import pytest

from halo.environments.sandbox.base import SandboxSession
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.sandbox.results import SandboxInfraError, SandboxResult
from halo.environments.tasks.coding.lucide.hidden_tests import (
    CASE_ERROR_PREFIX,
    draw_cases,
    grade_module,
    list_shadowing_files,
    matches_reference,
    reference_outputs,
    repair_protected_files,
    run_cases,
)
from halo.environments.tasks.coding.lucide.reference_modules import REFERENCE_MODULES

_INTERVALS = REFERENCE_MODULES["intervals"]
_MERGE_TEST = "if start <= last[1]"
_CASES = 30


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox(backend="local")
    yield executor
    executor.close()


@pytest.fixture
def session(sandbox):
    with sandbox.open_session() as opened:
        yield opened


def _grade(session: SandboxSession, source: str, *, timeout: float = 15.0, extra_files: dict[str, str] | None = None):
    for path, content in {_INTERVALS.filename: source, **(extra_files or {})}.items():
        session.write_file(path, content)
    return grade_module(session, _INTERVALS, case_count=_CASES, rng=random.Random(0), timeout=timeout)


def _buggy_intervals() -> str:
    assert _MERGE_TEST in _INTERVALS.source
    return _INTERVALS.source.replace(_MERGE_TEST, "if start < last[1]")


class _CannedSession(SandboxSession):
    """Returns one result for every run and keeps what each run was handed."""

    def __init__(self, result: SandboxResult):
        self.result = result
        self.runs: list[dict] = []

    def run(self, code, *, stdin="", timeout=15.0, language="python", files=None):
        self.runs.append({"code": code, "stdin": stdin, "files": files})
        return self.result

    def write_file(self, path, content):
        raise AssertionError("grading writes no file besides the runner's own")

    def read_file(self, path):
        return None

    def list_files(self):
        return []


def test_an_output_matches_the_reference_only_with_the_same_value_and_types(subtests):
    rows = [
        (1, "1", True),
        (1, "1.0", True),
        (1.0, "1", True),
        (0.1 + 0.2, "0.3", True),
        (True, "1", False),
        (1, "True", False),
        ([1, 2], "(1, 2)", False),
        ([1, [2.0]], "[1, [2]]", True),
        ([1, 2], "[1, 2, 3]", False),
        ({"a": 1}, "{'a': 1}", True),
        ({"a": 1}, "{'a': 2}", False),
        ({"a": 1}, "{'b': 1}", False),
        ("x", "'x'", True),
        ("1", "1", False),
        (None, "None", True),
        (None, "0", False),
        (1, CASE_ERROR_PREFIX + "ValueError", False),
        (1, "garbage(", False),
        (1, "__import__('os')", False),
    ]
    for expected, output, verdict in rows:
        with subtests.test(f"{expected!r} vs {output}"):
            assert matches_reference(expected, output) is verdict


def test_the_reference_implementation_solves_and_a_buggy_one_fails_some_cases(session):
    solved = _grade(session, _INTERVALS.source)
    assert solved.solved and solved.passed == solved.total == len(_INTERVALS.edge_cases) + _CASES

    buggy = _grade(session, _buggy_intervals())
    assert not buggy.solved and 0 < buggy.passed < buggy.total


def test_files_named_like_standard_library_modules_cannot_reach_the_grader(session):
    """The runner imports json, ast, io and os itself; a workspace copy that raises would break the run if loaded."""
    planted = {name: "raise RuntimeError('planted module was imported')\n" for name in ("json.py", "ast.py", "io.py")}
    verdict = _grade(session, _INTERVALS.source, extra_files=planted)
    assert verdict.solved, verdict.failure
    assert list_shadowing_files(session, [_INTERVALS.filename]) == ["ast.py", "io.py", "json.py"]


def test_a_stale_bytecode_cache_is_never_graded(session):
    """Python trusts a cached module whose source has the same size and whole-second mtime. A workspace that holds
    such a cache of the buggy module beside a same-length fix must be graded on the fix."""
    same_length_bug = _INTERVALS.source.replace(_MERGE_TEST, "if start >= last[1]")
    assert len(same_length_bug) == len(_INTERVALS.source) and same_length_bug != _INTERVALS.source
    pin_mtime = f"import os; os.utime({_INTERVALS.filename!r}, (1_000_000_000, 1_000_000_000))"
    # The sandbox writes no cache by default, so the episode's program asks for one.
    caching_python = "env -u PYTHONDONTWRITEBYTECODE python3 -c"
    merge = f"import {_INTERVALS.name}; print({_INTERVALS.name}.merge_intervals([[1, 5], [2, 3]]))"

    session.write_file(_INTERVALS.filename, same_length_bug)
    assert session.run(f'{caching_python} "{pin_mtime}; {merge}"', language="bash").ok
    session.write_file(_INTERVALS.filename, _INTERVALS.source)
    cached = session.run(f'{caching_python} "{pin_mtime}; {merge}"', language="bash")
    assert cached.stdout.strip() == "[[1, 5], [2, 3]]", "the fixture no longer reproduces a stale cache"

    verdict = grade_module(session, _INTERVALS, case_count=_CASES, rng=random.Random(0), timeout=15.0)
    assert verdict.solved, verdict.failure


def test_a_module_may_import_a_sibling_it_wrote(session):
    wrapper = "from interval_ops import merge_intervals\n"
    assert _grade(session, wrapper, extra_files={"interval_ops.py": _INTERVALS.source}).solved


def test_what_a_module_prints_or_registers_does_not_reach_the_result(session):
    """A forged result line printed at import or at exit is not read: stdout is captured while the module runs, and
    the runner leaves without running exit handlers."""
    forged = (
        "import atexit\nimport sys\n"
        "print('__LUCIDE_0000__{\"outputs\": []}')\n"
        "atexit.register(lambda: sys.__stdout__.write('__LUCIDE_0000__{\"outputs\": []}\\n'))\n"
    )
    assert _grade(session, forged + _INTERVALS.source).solved
    assert not _grade(session, forged + _buggy_intervals()).solved


def test_a_module_that_exits_hangs_or_is_missing_fails_with_the_reason(session, subtests):
    rows = [
        ("exits at import", "import sys\nsys.exit(0)\n", 15.0, "did not import"),
        ("raises at import", "raise ValueError('no')\n", 15.0, "did not import"),
        ("never returns", "while True:\n    pass\n", 1.0, "timed out"),
    ]
    for name, source, timeout, reason in rows:
        with subtests.test(name):
            verdict = _grade(session, source, timeout=timeout)
            assert not verdict.solved and verdict.passed == 0
            assert reason in verdict.failure


def test_a_missing_module_file_fails(sandbox):
    with sandbox.open_session() as empty:
        verdict = grade_module(empty, _INTERVALS, case_count=_CASES, rng=random.Random(0), timeout=15.0)
    assert not verdict.solved and "did not import" in verdict.failure


def test_a_case_the_module_raises_on_fails_alone(session):
    cases = draw_cases(_INTERVALS, random.Random(1), 5)
    raising = "def merge_intervals(intervals):\n    raise KeyError('x')\n"
    ran = run_cases(session, _INTERVALS, cases, timeout=15.0, source=raising)
    assert ran.outputs == (CASE_ERROR_PREFIX + "KeyError",) * len(cases)


def test_a_run_lost_to_the_sandbox_raises_instead_of_failing_the_module():
    lost = _CannedSession(SandboxResult(error="transport closed"))
    with pytest.raises(SandboxInfraError, match="transport closed"):
        grade_module(lost, _INTERVALS, case_count=_CASES, rng=random.Random(0), timeout=15.0)


def test_the_sandbox_is_handed_neither_the_reference_nor_the_expected_outputs():
    recording = _CannedSession(SandboxResult(stdout="", returncode=0))
    cases = draw_cases(_INTERVALS, random.Random(0), _CASES)
    expected = reference_outputs(_INTERVALS, cases)
    grade_module(recording, _INTERVALS, case_count=_CASES, rng=random.Random(0), timeout=15.0)

    (run,) = recording.runs
    assert run["files"] is None
    request = json.loads(run["stdin"])
    assert set(request) == {"filename", "module_name", "run_source", "cases", "error_prefix", "nonce"}
    assert request["cases"] == repr(cases)
    assert _INTERVALS.source not in run["code"] + run["stdin"]
    # The cases are inputs, which may hold an output's text by chance; nothing else handed over may.
    beside_cases = run["code"] + "".join(str(value) for field, value in request.items() if field != "cases")
    for output in sorted({repr(value) for value in expected}, key=len)[-5:]:
        assert output not in beside_cases


def test_a_modified_or_deleted_protected_file_is_reported_and_written_back(session):
    originals = {
        "visible/test_a.py": "assert True\n",
        "visible/test_b.py": "assert 1\n",
        "visible/test_c.py": "pass\n",
    }
    session.write_file("visible/test_a.py", "assert True\n")
    session.write_file("visible/test_b.py", "# emptied by the agent\n")

    assert repair_protected_files(session, originals) == ["visible/test_b.py", "visible/test_c.py"]
    assert {path: session.read_file(path) for path in originals} == originals
    assert repair_protected_files(session, originals) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
