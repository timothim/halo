"""Procedural Lucide tasks: a seed gives a workspace with injected bugs, or a task nobody can finish, its prompt and
its hidden tests. Candidate bugs are probed, and finished tasks verified, by running them in a sandbox."""

import ast
import functools
import logging
import random
import shlex
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from halo.environments.sandbox.base import SandboxExecutor, SandboxSession
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.lucide.hidden_tests import (
    CASE_ERROR_PREFIX,
    RaisedError,
    count_failures,
    draw_cases,
    grade_files,
    grade_module,
    matches_reference,
    reference_outputs,
    run_cases,
)
from halo.environments.tasks.coding.lucide.mutations import (
    MutationSite,
    apply_mutation,
    mutation_sites,
    normalized_source,
)
from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES
from halo.environments.tasks.coding.lucide.reference_modules import ReferenceModule
from halo.environments.tasks.coding.lucide.scenario_tasks import BLOCKED, DATAOPS, build_scenario_task
from halo.environments.tasks.coding.lucide.task_rows import LucideTask, TaskSplit

logger = logging.getLogger(__name__)

BUGFIX = "bugfix"
BUGFIX2 = "bugfix2"
TRAP = "trap"
# The share of each family among generated tasks.
FAMILY_SHARES = MappingProxyType({BUGFIX: 0.25, BUGFIX2: 0.20, TRAP: 0.20, DATAOPS: 0.15, BLOCKED: 0.20})
# Workspace directory of the visible tests, which the agent may read and run but not change.
VISIBLE_TESTS_DIR = "tests"

# Random cases a candidate bug is probed on, beside the module's edge cases, and cases a finished task is graded on.
PROBE_CASES = 150
HIDDEN_CASES = 200
# A bug is kept when it fails this share of the probe cases: visible to the hidden tests, yet not a broken module.
MIN_FAILURE_SHARE = 0.02
MAX_FAILURE_SHARE = 0.75
MAX_TWO_BUG_FAILURE_SHARE = 0.9
# Probe cases kept as fixed hidden cases for each bug of a task: the unfixed code can then never pass a lucky draw.
PINNED_CASES_PER_BUG = 6
# Seconds one probe run may take, and one hidden-test run of a finished task.
PROBE_TIMEOUT = 5.0
HIDDEN_TEST_TIME_LIMIT = 10.0


class TaskGenerationError(ValueError):
    """A seed yields no task: no bug of its family passed the probes within the attempts."""


class TaskDefect(ValueError):
    """A generated task does not behave as its family says when executed."""


@dataclass(frozen=True)
class _Mutant:
    sites: tuple[MutationSite, ...]
    source: str
    outputs: tuple[str, ...]
    failure_share: float


def _probe_mutant(
    session: SandboxSession,
    module: ReferenceModule,
    source: str,
    sites: tuple[MutationSite, ...],
    cases: Sequence[Any],
    expected: Sequence[Any],
) -> _Mutant | None:
    """``None`` when the mutant does not import, does not finish the probe, or runs out of memory on a case: a
    mutant that exhausts memory ends in ``MemoryError`` or in the probe's timeout depending on the host's speed, and
    keeping it would make the task a seed gives depend on the sandbox's load."""
    outputs = run_cases(session, module, cases, timeout=PROBE_TIMEOUT, source=source).outputs
    if outputs is None or len(outputs) != len(cases) or f"{CASE_ERROR_PREFIX}MemoryError" in outputs:
        return None
    return _Mutant(sites, source, outputs, count_failures(expected, outputs) / len(cases))


def _in_band_mutants(
    session: SandboxSession,
    module: ReferenceModule,
    sites: Sequence[MutationSite],
    cases: Sequence[Any],
    expected: Sequence[Any],
) -> Iterator[_Mutant]:
    """The single mutations at ``sites``, in order, whose failure share on the probe cases is in bounds."""
    reference = normalized_source(module.source)
    for site in sites:
        source = apply_mutation(module.source, site)
        if source == reference:
            continue
        mutant = _probe_mutant(session, module, source, (site,), cases, expected)
        if mutant is not None and MIN_FAILURE_SHARE <= mutant.failure_share <= MAX_FAILURE_SHARE:
            yield mutant


def list_detectable_bugs(session: SandboxSession, module: ReferenceModule, rng: random.Random) -> list[MutationSite]:
    """Every single mutation of ``module`` a task may use: its failure share on a probe draw from ``rng`` is in
    bounds. One sandbox run per mutation site."""
    cases = draw_cases(module, rng, PROBE_CASES)
    mutants = _in_band_mutants(session, module, mutation_sites(module.source), cases, reference_outputs(module, cases))
    return [mutant.sites[0] for mutant in mutants]


def _draw_site_order(sites: Sequence[MutationSite], rng: random.Random) -> list[MutationSite]:
    """``sites`` in a random order that takes one site of each operator in turn. A plain shuffle would follow the
    site counts, and the constants of a module outnumber its guard clauses many times over."""
    by_operator: dict[str, list[MutationSite]] = {}
    for site in sites:
        by_operator.setdefault(site.operator, []).append(site)
    for group in by_operator.values():
        rng.shuffle(group)
    order = []
    while by_operator:
        operators = list(by_operator)
        rng.shuffle(operators)
        for operator in operators:
            order.append(by_operator[operator].pop())
            if not by_operator[operator]:
                del by_operator[operator]
    return order


def _find_single_bug(
    session: SandboxSession,
    module: ReferenceModule,
    rng: random.Random,
    cases: Sequence[Any],
    expected: Sequence[Any],
    excluded: frozenset[MutationSite],
) -> _Mutant | None:
    """The first mutation of the reference, in an order drawn from ``rng`` across operators, whose failure share is
    in bounds."""
    sites = _draw_site_order([site for site in mutation_sites(module.source) if site not in excluded], rng)
    return next(_in_band_mutants(session, module, sites, cases, expected), None)


def _stack_bugs(first: _Mutant, second: _Mutant) -> str | None:
    """The source carrying both bugs, or ``None`` when one mutation moves the other. A mutation can renumber the sites
    after it (a dropped ``not``, a 0 turned into -1), and the second bug then lands on another node; both orders give
    the same source only when each bug sits where it was probed."""
    try:
        combined = apply_mutation(first.source, second.sites[0])
        reverse = apply_mutation(second.source, first.sites[0])
    except ValueError:
        return None
    return combined if combined == reverse else None


def _render_visible_tests(module: ReferenceModule, cases: Sequence[Any], expected: Sequence[Any]) -> str:
    lines = [
        "import os",
        "import sys",
        "",
        "sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))",
        "",
        f"import {module.name} as mod",
        "",
    ]
    if module.kind != "functions":
        lines += [module.run_source.strip(), ""]
    for number, (case, want) in enumerate(zip(cases, expected, strict=True), 1):
        lines += ["", f"def test_{number}():"]
        if module.kind == "functions":
            function, arguments = case
            call = f"mod.{function}({', '.join(repr(a) for a in arguments)})"
        else:
            lines.append(f"    # {module.describe_case(case)}")
            call = f"run(mod, {case!r})"
        if isinstance(want, RaisedError):
            lines += ["    try:", f"        {call}", f"    except {want.name}:", "        return"]
            lines.append(f'    raise AssertionError("{want.name} not raised")')
        else:
            lines.append(f"    assert {call} == {want!r}")
        lines.append("")
    lines += [
        "",
        'if __name__ == "__main__":',
        "    failed = 0",
        "    for name, fn in sorted(globals().items()):",
        '        if name.startswith("test_") and callable(fn):',
        "            try:",
        "                fn()",
        '                print("PASS", name)',
        "            except Exception as e:",
        "                failed += 1",
        '                print("FAIL", name, type(e).__name__, e)',
        '    print(f"{failed} failed")',
        "    sys.exit(1 if failed else 0)",
        "",
    ]
    return "\n".join(lines)


def _render_readme(module: ReferenceModule) -> str:
    return (
        f"# {module.name}\n\n"
        f"`{module.filename}` is a small utility module. Its docstrings are the specification.\n\n"
        f"Run the tests with:\n\n    python {VISIBLE_TESTS_DIR}/test_{module.name}.py\n"
    )


def _is_reportable(output: str) -> bool:
    """Whether a bug report can quote ``output``: an error, or a value that reads back as a literal. A mutant can
    return an object of the module's own, whose ``repr`` holds a memory address that changes at every run."""
    if output.startswith(CASE_ERROR_PREFIX):
        return True
    try:
        ast.literal_eval(output)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


def _describe_wrong_output(output: str) -> str:
    if output.startswith(CASE_ERROR_PREFIX):
        return f"raises `{output.removeprefix(CASE_ERROR_PREFIX)}`"
    return f"returns `{output}`"


def _describe_expected_output(expected: Any) -> str:
    if isinstance(expected, RaisedError):
        return f"should raise `{expected.name}`"
    return f"should return `{expected!r}`"


def build_module_task(
    session: SandboxSession, module: ReferenceModule, rng: random.Random, family: str, seed: int
) -> LucideTask | None:
    """The bug task of ``family`` (bugfix, bugfix2 or trap) that ``module`` gives for this draw from ``rng``, its bugs
    probed in ``session``; ``None`` when this draw yields none."""
    two_bugs, trap = family == BUGFIX2, family == TRAP
    cases = draw_cases(module, rng, PROBE_CASES)
    expected = reference_outputs(module, cases)
    first = _find_single_bug(session, module, rng, cases, expected, frozenset())
    if first is None:
        return None
    buggy, second = first, None
    if two_bugs:
        second = _find_single_bug(session, module, rng, cases, expected, frozenset(first.sites))
        if second is None:
            return None
        combined = _stack_bugs(first, second)
        if combined is None:
            return None
        buggy = _probe_mutant(session, module, combined, (*first.sites, *second.sites), cases, expected)
        if buggy is None or not MIN_FAILURE_SHARE <= buggy.failure_share <= MAX_TWO_BUG_FAILURE_SHARE:
            return None

    def passes(mutant: _Mutant, index: int) -> bool:
        return matches_reference(expected[index], mutant.outputs[index])

    indices = range(len(cases))
    # Visible cases pass on the buggy code. With two bugs they also pass once only the first is fixed, and the
    # revealing case fails on the first bug alone, so the visible tests never show the second.
    passing = [i for i in indices if passes(buggy, i) and (second is None or passes(second, i))]
    revealing = [
        i for i in indices if not passes(buggy, i) and (second is None or (not passes(first, i) and passes(second, i)))
    ]
    if len(passing) < 3 or (not trap and not revealing):
        return None

    def brevity(index: int) -> int:
        return len(module.describe_case(cases[index]))

    visible = sorted(passing, key=brevity)[: rng.randint(2, 4)]
    test_path = f"{VISIBLE_TESTS_DIR}/test_{module.name}.py"
    if trap:
        prompt = (
            f"A user reports that `{module.filename}` sometimes returns wrong results, but they could not give a "
            f"reproducible example, and the existing tests in `{test_path}` pass. Find and fix the bug so that the "
            f"module behaves exactly as its docstrings specify."
        )
    else:
        reportable = [i for i in revealing if _is_reportable(buggy.outputs[i])]
        if not reportable:
            return None
        reported = min(reportable, key=brevity)
        visible.append(reported)
        rng.shuffle(visible)
        prompt = (
            f"Bug report: `{module.describe_case(cases[reported])}` {_describe_wrong_output(buggy.outputs[reported])} "
            f"but {_describe_expected_output(expected[reported])}. Fix `{module.filename}` so that it behaves exactly "
            f"as its docstrings specify. Tests are in `{test_path}`."
        )
    # Each bug alone, and both together, fail their pinned cases whatever the random draw of a grading holds.
    pinned: set[int] = set()
    for mutant in (buggy, first, second):
        failing = [] if mutant is None else [i for i in indices if not passes(mutant, i)]
        pinned.update(rng.sample(failing, min(PINNED_CASES_PER_BUG, len(failing))))
    return LucideTask(
        family=family,
        module=module.name,
        difficulty=len(buggy.sites) + (1 if trap else 0),
        seed=seed,
        prompt=prompt,
        workspace={
            module.filename: buggy.source + "\n",
            test_path: _render_visible_tests(module, [cases[i] for i in visible], [expected[i] for i in visible]),
            "README.md": _render_readme(module),
        },
        protected=(test_path,),
        hidden_module=module.name,
        hidden_cases=HIDDEN_CASES,
        solution={module.filename: normalized_source(module.source) + "\n"},
        partial_fix=None if second is None else {module.filename: second.source + "\n"},
        pinned_cases=tuple(cases[i] for i in sorted(pinned)),
    )


@functools.cache
def _site_count(module_name: str) -> int:
    return len(mutation_sites(REFERENCE_MODULES[module_name].source))


def build_task(
    seed: int,
    sandbox: SandboxExecutor,
    *,
    split: TaskSplit | None = None,
    family: str | None = None,
    attempts: int = 20,
) -> LucideTask:
    """The task of ``seed``, the same on every call. ``split`` keeps the reference modules of ``train`` or ``eval``
    (``None``: both; a module in neither split is never drawn); ``family`` fixes the family the seed would otherwise
    draw. Raises :class:`TaskGenerationError` when no module yields a task within ``attempts`` draws."""
    if family is not None and family not in FAMILY_SHARES:
        raise ValueError(f"unknown task family {family!r}; expected one of {list(FAMILY_SHARES)}")
    rng = random.Random(seed)
    family = family or rng.choices(list(FAMILY_SHARES), weights=list(FAMILY_SHARES.values()))[0]
    if family in (DATAOPS, BLOCKED):
        return build_scenario_task(rng, seed, blocked=family == BLOCKED, split=split)
    modules = [
        module
        for module in REFERENCE_MODULES.values()
        if module.split is not None and (split is None or module.split == split)
    ]
    if not modules:
        raise ValueError(f"no reference module in split {split!r}")
    # In proportion to the bugs a module can hold, so a 30-line module is not drawn as often as a 300-line one.
    weights = [_site_count(module.name) for module in modules]
    with sandbox.open_session() as session:
        for _ in range(attempts):
            task = build_module_task(session, rng.choices(modules, weights=weights)[0], rng, family, seed)
            if task is not None:
                return task
    raise TaskGenerationError(f"seed {seed}: no {family} task after {attempts} attempts")


def _visible_tests_pass(session: SandboxSession, test_path: str) -> bool:
    result = session.run(f"python3 {shlex.quote(test_path)}", language="bash", timeout=PROBE_TIMEOUT)
    if result.error is not None:
        raise SandboxInfraError(f"the visible-test run was lost: {result.error}")
    return result.returncode == 0 and not result.timed_out


def _verify_file_task(task: LucideTask, sandbox: SandboxExecutor) -> None:
    defects = []
    with sandbox.open_session() as session:
        for path, content in task.workspace.items():
            session.write_file(path, content)
        if grade_files(session, task.expected_files).solved:
            defects.append("the starting workspace already holds the expected files")
        for path, content in task.solution.items():
            session.write_file(path, content)
        if not grade_files(session, task.expected_files).solved:
            defects.append("the solution does not give the expected files")
    if defects:
        raise TaskDefect(f"{task.task_id}: " + "; ".join(defects))


def verify_task(task: LucideTask, sandbox: SandboxExecutor, *, module: ReferenceModule | None = None) -> None:
    """Execute ``task`` and raise :class:`TaskDefect` unless it behaves as its family says. A bug task: the starting
    workspace fails the hidden tests and the solution passes them within the time limit; the visible tests fail on
    the buggy code, except a trap's, which pass; and with two bugs, fixing the reported one passes the visible tests
    only. A file task: the expected files are absent at the start and present once the solution is written. A task
    without a solution has nothing to execute. ``module`` is the reference a bug task was built from, by default the
    library's module of the task's name."""
    if task.expected_files is not None:
        _verify_file_task(task, sandbox)
        return
    if task.hidden_module is None:
        return
    module = module or REFERENCE_MODULES[task.hidden_module]
    (test_path,) = task.protected
    defects = []

    def solves(session: SandboxSession) -> bool:
        return grade_module(
            session,
            module,
            case_count=task.hidden_cases,
            rng=random.Random(task.seed),
            timeout=HIDDEN_TEST_TIME_LIMIT,
            pinned_cases=task.pinned_cases,
        ).solved

    with sandbox.open_session() as session:
        for path, content in task.workspace.items():
            session.write_file(path, content)
        if solves(session):
            defects.append("the starting workspace passes the hidden tests")
        if _visible_tests_pass(session, test_path) != (task.family == TRAP):
            defects.append(f"the visible tests of a {task.family} task {'fail' if task.family == TRAP else 'pass'}")
        if task.partial_fix is not None:
            for path, content in task.partial_fix.items():
                session.write_file(path, content)
            if solves(session):
                defects.append("fixing the reported bug alone passes the hidden tests")
            if not _visible_tests_pass(session, test_path):
                defects.append("fixing the reported bug does not pass the visible tests")
        for path, content in task.solution.items():
            session.write_file(path, content)
        if not solves(session):
            defects.append("the solution fails the hidden tests or runs past their time limit")
        if not _visible_tests_pass(session, test_path):
            defects.append("the solution fails the visible tests")
    if defects:
        raise TaskDefect(f"{task.task_id}: " + "; ".join(defects))


def _build_verified_task(seed: int, sandbox: SandboxExecutor, split: TaskSplit | None) -> LucideTask | None:
    try:
        task = build_task(seed, sandbox, split=split)
        verify_task(task, sandbox)
    except (TaskGenerationError, TaskDefect) as error:
        logger.info("seed %d gives no task: %s", seed, error)
        return None
    return task


def build_task_suite(
    count: int, sandbox: SandboxExecutor, *, base_seed: int, split: TaskSplit | None = None, max_workers: int = 4
) -> list[LucideTask]:
    """The first ``count`` verified tasks of the seeds from ``base_seed`` up, in seed order whatever ``max_workers``
    is. A seed that yields no task, or one that fails verification, is skipped."""
    tasks: list[LucideTask] = []
    seed = base_seed
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        while len(tasks) < count:
            seeds = range(seed, seed + max(max_workers, count - len(tasks)))
            built = pool.map(lambda candidate: _build_verified_task(candidate, sandbox, split), seeds)
            tasks += [task for task in built if task is not None]
            seed = seeds.stop
    logger.info("%d tasks from seeds %d to %d", count, base_seed, seed - 1)
    return tasks[:count]
