"""Hidden-test grading of a Lucide workspace. Reference outputs are computed here, beside the trainer; the module
under test runs in a sandbox session, which never holds the reference, the expected outputs or the seed."""

import ast
import json
import math
import random
import secrets
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

from halo.environments.sandbox.base import SandboxSession
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule

# Leads the output slot of a case the module raised on, where a passing case holds the ``repr`` of its result.
CASE_ERROR_PREFIX = "__ERROR__ "

# Runs as the session's ``main.py``, whose directory (the workspace) leads ``sys.path``. It takes that entry off
# before importing anything, so a workspace file named like a standard-library module is never loaded in its place,
# and puts it back last for the module's own sibling imports. Bytecode caches are then pointed at a path that cannot
# exist: a ``__pycache__`` entry is trusted on its source's size and whole-second mtime, so a file rewritten within the
# second would run as its old code. It leaves through ``os._exit`` so that nothing the module registered runs after
# the result line.
_CASE_RUNNER_SOURCE = """\
import sys

workspace = __file__.rpartition("/")[0]
sys.path[:] = [entry for entry in sys.path if entry not in ("", ".", workspace)]
import os

sys.path[:] = [entry for entry in sys.path if os.path.realpath(entry) != os.path.realpath(workspace)]
import ast
import importlib.util
import io
import json

sys.path.append(workspace)
sys.dont_write_bytecode = True
sys.pycache_prefix = "/dev/null/pycache"
request = json.loads(sys.stdin.read())
namespace = {}
exec(request["run_source"], namespace)
result_stream, sys.stdout = sys.stdout, io.StringIO()
try:
    spec = importlib.util.spec_from_file_location(request["module_name"], os.path.join(workspace, request["filename"]))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
except BaseException as error:
    result = {"import_error": type(error).__name__ + ": " + str(error)[:200]}
else:
    outputs = []
    for case in ast.literal_eval(request["cases"]):
        try:
            outputs.append(repr(namespace["run"](module, case)))
        except BaseException as error:
            outputs.append(request["error_prefix"] + type(error).__name__)
    result = {"outputs": outputs}
result_stream.write(request["nonce"] + json.dumps(result) + "\\n")
result_stream.flush()
os._exit(0)
"""


@dataclass(frozen=True)
class CaseOutputs:
    """One output slot per case, or why no case ran (the module did not import, the run timed out)."""

    outputs: tuple[str, ...] | None
    failure: str | None = None


@dataclass(frozen=True)
class HiddenVerdict:
    """``solved`` holds only when every case ran and matched the reference."""

    solved: bool
    passed: int
    total: int
    failure: str | None = None


def build_reference(module: ReferenceModule) -> tuple[ModuleType, Callable[[ModuleType, Any], Any]]:
    """The reference implementation as a module object, and the ``run(mod, case)`` that executes one case on it."""
    reference = ModuleType(f"lucide_reference_{module.name}")
    exec(module.source, reference.__dict__)
    namespace: dict[str, Any] = {}
    exec(module.run_source, namespace)
    return reference, namespace["run"]


def draw_cases(module: ReferenceModule, rng: random.Random, count: int) -> list[Any]:
    """The module's edge cases, then ``count`` random ones."""
    return [*module.edge_cases, *(module.draw_case(rng) for _ in range(count))]


def reference_outputs(module: ReferenceModule, cases: Sequence[Any]) -> list[Any]:
    reference, run = build_reference(module)
    return [run(reference, case) for case in cases]


def run_cases(
    session: SandboxSession,
    module: ReferenceModule,
    cases: Sequence[Any],
    *,
    timeout: float,
    source: str | None = None,
) -> CaseOutputs:
    """Run ``cases`` on the session's copy of the module, or on ``source`` written in its place first. Raises
    :class:`SandboxInfraError` when the sandbox, not the module, failed the run."""
    nonce = f"__LUCIDE_{secrets.token_hex(16)}__"
    request = {
        "filename": module.filename,
        "module_name": module.name,
        "run_source": module.run_source,
        "cases": repr(list(cases)),
        "error_prefix": CASE_ERROR_PREFIX,
        "nonce": nonce,
    }
    files = None if source is None else {module.filename: source}
    result = session.run(_CASE_RUNNER_SOURCE, stdin=json.dumps(request), timeout=timeout, files=files)
    if result.error is not None:
        raise SandboxInfraError(f"the hidden-test run was lost: {result.error}")
    if result.timed_out:
        return CaseOutputs(None, f"timed out after {timeout:g} s")
    line = next((line for line in reversed(result.stdout.splitlines()) if line.startswith(nonce)), None)
    if line is None:
        return CaseOutputs(None, f"no result line (exit {result.returncode}): {result.stderr.strip()[-200:]}")
    payload = json.loads(line.removeprefix(nonce))
    if "import_error" in payload:
        return CaseOutputs(None, f"the module did not import: {payload['import_error']}")
    return CaseOutputs(tuple(payload["outputs"]))


def _same_value(expected: Any, got: Any) -> bool:
    """Equal with the same types throughout, except that an int and a float compare as numbers (never a bool)."""
    if isinstance(expected, bool) or isinstance(got, bool):
        return type(expected) is type(got) and expected == got
    if isinstance(expected, int | float) and isinstance(got, int | float):
        # Two correct implementations may sum floats in a different order.
        return math.isclose(expected, got, rel_tol=1e-9, abs_tol=1e-12)
    if type(expected) is not type(got):
        return False
    if isinstance(expected, list | tuple):
        return len(expected) == len(got) and all(_same_value(e, g) for e, g in zip(expected, got, strict=True))
    if isinstance(expected, dict):
        return expected.keys() == got.keys() and all(_same_value(value, got[key]) for key, value in expected.items())
    return expected == got


def matches_reference(expected: Any, output: str) -> bool:
    """Whether one output slot of :func:`run_cases` holds the reference's result."""
    if output.startswith(CASE_ERROR_PREFIX):
        return False
    try:
        got = ast.literal_eval(output)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return False
    return _same_value(expected, got)


def count_failures(expected: Sequence[Any], outputs: Sequence[str]) -> int:
    return sum(1 for want, output in zip(expected, outputs, strict=True) if not matches_reference(want, output))


def grade_module(
    session: SandboxSession, module: ReferenceModule, *, case_count: int, rng: random.Random, timeout: float
) -> HiddenVerdict:
    """Grade the session's copy of ``module`` on its edge cases and ``case_count`` cases drawn from ``rng``. Raises
    :class:`SandboxInfraError` when the run was lost to the sandbox."""
    cases = draw_cases(module, rng, case_count)
    expected = reference_outputs(module, cases)
    ran = run_cases(session, module, cases, timeout=timeout)
    if ran.outputs is None:
        return HiddenVerdict(False, 0, len(cases), ran.failure)
    if len(ran.outputs) != len(cases):
        return HiddenVerdict(False, 0, len(cases), f"{len(ran.outputs)} outputs for {len(cases)} cases")
    passed = len(cases) - count_failures(expected, ran.outputs)
    return HiddenVerdict(passed == len(cases), passed, len(cases))


def repair_protected_files(session: SandboxSession, originals: Mapping[str, str]) -> list[str]:
    """The paths whose content no longer equals the original, a missing file included; each is written back."""
    modified = [path for path, original in originals.items() if session.read_file(path) != original]
    for path in modified:
        session.write_file(path, originals[path])
    return modified


def list_shadowing_files(session: SandboxSession, starting_files: Collection[str]) -> list[str]:
    """Top-level Python files the episode added whose name is a standard-library module's."""
    return sorted(
        path
        for path in session.list_files()
        if "/" not in path
        and path not in starting_files
        and path.endswith(".py")
        and path.removesuffix(".py") in sys.stdlib_module_names
    )
