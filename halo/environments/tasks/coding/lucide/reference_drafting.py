"""Reference modules drafted by a hosted model for Lucide's training split: the prompts, the checks a candidate passes
in order (each recorded with its reason), and the library-ready file, report and run summary it leaves. A candidate's
code, its generator and its blind rewrite run only in the sandbox."""

import ast
import asyncio
import inspect
import json
import logging
import random
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from openai import APIError, AsyncOpenAI

from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.lucide.candidate_modules import (
    MAX_LITERAL_CHARS,
    MIN_EDGE_CASES,
    Candidate,
    CandidateRefused,
    DrawFailure,
    build_sandboxed_module,
    case_shape_problem,
    draw_in_sandbox,
    interface_source,
    parse_drafted_file,
    public_interface,
    read_output,
    read_python_block,
    static_findings,
)
from halo.environments.tasks.coding.lucide.hidden_tests import CASE_ERROR_PREFIX, matches_reference, run_cases
from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES
from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule
from halo.environments.tasks.coding.lucide.references import duration_text
from halo.environments.tasks.coding.lucide.scenario_tasks import SCENARIOS
from halo.environments.tasks.coding.lucide.split_overlap import NearestPair, measure_separation
from halo.environments.tasks.coding.lucide.task_generation import (
    BUGFIX,
    BUGFIX2,
    HIDDEN_TEST_TIME_LIMIT,
    TRAP,
    TaskDefect,
    build_module_task,
    build_task_suite,
    list_detectable_bugs,
    verify_task,
)
from halo.environments.tasks.coding.lucide.task_rows import DEFAULT_RISK_LEVELS, LucideTask, encode_task_rows
from halo.inference.openai_client import EmptyChoicesError, generate_openai_response

logger = logging.getLogger(__name__)

# The checks in the order a candidate goes through them; the first it fails is its verdict.
CHECKS = ("parse", "static", "generator", "reference", "rewrite", "rules", "tasks", "contamination")
# Cases the generator draws for its own check and for the reference's, and fresh ones the blind rewrite is compared on.
GENERATOR_CASES = 300
REWRITE_CASES = 300
# Of the generator's cases, how many must be distinct, and how many may end on a specified raise.
MIN_DISTINCT_CASES = 200
MAX_RAISING_SHARE = 0.5
# Verified tasks per bug family, from at most TASK_SEEDS seeds of TASK_ATTEMPTS draws each.
TASK_FAMILIES = (BUGFIX, BUGFIX2, TRAP)
TASKS_PER_FAMILY = 2
TASK_SEEDS = 6
TASK_ATTEMPTS = 5
# Single bugs whose failure share is in the generator's band: fewer, and the module's tasks repeat the same bugs.
MIN_DETECTABLE_BUGS = 10
# A reasoning model spends most of a reply thinking; a slow one takes minutes for it.
MAX_REPLY_TOKENS = 32000
REPLY_TIMEOUT_SECONDS = 900.0
JUDGE_ATTEMPTS = 2
# The domains and shapes drafts are spread over, one per candidate index in turn.
DOMAINS = (
    "parsing a small line-based configuration or record format",
    "tournaments: brackets, round-robin pairings and standings",
    "text processing: tokenizing, case rules, abbreviations or slugs",
    "integer arithmetic and number formatting: bases, digit rules, ordinals",
    "a finite state machine: a protocol, a vending machine or an order workflow",
    "a data structure: a queue, a ring buffer, a priority list or a multiset",
    "encodings and checksums on strings or digit sequences",
    "validating identifiers or codes against written rules",
    "geometry on integer grids: rectangles, paths, flood fills or Manhattan distances",
    "small graphs given as edge lists: reachability, ordering, components",
    "money in integer cents: splitting bills, taxes, discounts and rounding rules",
    "the scoring rules of a game or a sport, computed from a list of events",
    "a booking or reservation ledger",
    "comparing and matching strings: edit operations, wildcards, prefixes",
    "unit conversions and quantities with integers and exact rules",
    "pretty-printing: aligning columns, numbering lists, indenting outlines",
    "permissions and access rules: roles, grants and overrides",
    "a deterministic simulation: an elevator, traffic lights, a print queue",
    "ranking and sorting records with explicit tie-breaks",
    "calendar arithmetic on dates given as (year, month, day) integers",
    "bit manipulation and flags packed into integers",
    "small integer matrices: rotation, transposition, path sums",
    "slash-separated paths or dotted keys handled as plain strings",
    "encoding sequences compactly: deltas, dictionaries of repeats, escapes",
)
SHAPES = {
    "functions": "three to six public functions that share private helpers",
    "class": "one public class whose methods change and read its state",
}

_DRAFT_PROMPT = """\
You write one reference module for a library of small Python modules that coding agents train on. A task gives the \
agent your module with a bug injected; hidden tests then compare the agent's fix with your module on random cases. \
So the docstrings must specify the behaviour completely: two careful programmers who read only the docstrings must \
write modules that agree on every case your generator draws, raises included.

Write one file in exactly the format of the example at the end:
- `_SOURCE = r'''...'''`: the module, as a raw string so its backslashes stay as written. Standard library only, \
deterministic, 80 to 300 lines. No I/O, no printing, no network, no clock, no randomness, no environment, no state \
kept between calls. A module docstring states the domain; every public function and class has a docstring giving \
its inputs, its result, every rule, ordering, tie-break and rounding, and which exception it raises on which input, \
by name (raise only where a docstring says so). Results are ints, strings, bools, None, and tuples, lists and dicts \
of them: no floats, no sets, no objects.
- The case generator: `_draw_case(rng)` draws one case from `rng` (a random.Random) alone and builds it from \
literals; it may define private helpers and constants, import only random, string, itertools, math, collections, \
types and typing, and never call the module: no name defined in `_SOURCE` exists where it runs. Its cases reach \
every public {members} and the boundaries the docstrings name, and about one case in ten hits a documented raise.
- `MODULE = ReferenceModule(name=..., source=_SOURCE, draw_case=_draw_case, edge_cases=(...), kind="{kind}")`: \
the name is a new lowercase identifier; 4 to 12 edge cases, the inputs a careless reader of the docstrings gets \
wrong. Write no other argument.

A case of this module is {case_form}

Topic: {domain}. Shape: {shape}. Invent a concrete rule set in that topic, with enough branches and arithmetic for \
a bug to hide in.

The library already holds or holds out these sources; write none of them, nor one that contains one of their rules:
{avoid}

Reply with the file alone, in one ```python block.

The example, a module of the library:
```python
{example}
```
"""
_CASE_FORMS = {
    "functions": '`("function_name", (arg1, arg2, ...))`, and its result is that call\'s return value.',
    "class": '`("ClassName", (constructor args...), [("method", (args...)), ...])`, and its result is the list of '
    "the method calls' return values, in order, on one instance (a call that raises ends the case on that raise).",
}
_REWRITE_PROMPT = """\
Below are the docstrings and signatures of a Python module; every body is removed. Write the whole module so that \
it behaves exactly as the docstrings specify: the same results and the same exceptions on every input. Standard \
library only, no I/O. Keep every public name and signature. Reply with the module alone, in one ```python block.

```python
{interface}
```
"""
_RULES_PROMPT = """\
A new Python module must not share a rule with the sources listed after it: a shared rule would leak a held-out \
test into training, or duplicate a training source. For each listed source, say whether the new module implements \
the same rule (the same behaviour, perhaps renamed or reworded), a sub-rule (one of them implements a rule the other \
contains as a part, such as merging intervals inside a calendar module), or a different rule. A shared generic \
technique (parsing an integer, sorting by a key) is not a shared rule; a shared specific rule is.

Reply with a JSON array holding one object per listed source, in the order listed: \
{{"source": "<name>", "relation": "same" | "sub-rule" | "different", "reason": "<one line>"}}.

The new module:
```python
{candidate}
```

The sources:
{sources}
"""
_RELATIONS = ("same", "sub-rule", "different")


class DuplicateCandidate(CandidateRefused):
    """A candidate that implements a training source's rule: kept out, as a duplicate rather than a defect."""


@dataclass
class TokenCount:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class HostedModels:
    """The models of one OpenAI-compatible service, asked one prompt at a time, with the tokens each one used."""

    def __init__(self, client: AsyncOpenAI, service: str):
        self.client = client
        self.service = service
        self.usage: dict[str, TokenCount] = {}

    async def ask(self, model: str, prompt: str) -> str:
        """The reply's text, empty when the model gave none (a reply cut at the token cap included)."""
        response = await generate_openai_response(
            model,
            prompt,
            client=self.client,
            temperature=None,
            max_tokens=MAX_REPLY_TOKENS,
            request_timeout=REPLY_TIMEOUT_SECONDS,
        )
        count = self.usage.setdefault(model, TokenCount())
        count.requests += 1
        count.prompt_tokens += response.prompt_tokens
        count.completion_tokens += response.completion_tokens
        return response.answer or ""


@dataclass(frozen=True)
class DraftingModels:
    """The model that drafts candidates, the one that rewrites a candidate from its docstrings, and the judge of rules
    shared with the library."""

    draft: str
    rewrite: str
    judge: str


@dataclass(frozen=True)
class LibrarySource:
    """A source of the library a candidate is compared with: a reference module (its interface) or a scenario (a
    prompt of its doable form). ``held_out`` for a source of the eval split or of no split."""

    name: str
    held_out: bool
    summary: str
    specification: str


def _docstring_summary(source: str) -> str:
    tree = ast.parse(source)
    nodes = [tree, *(node for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef))]
    docstring = next((text for node in nodes if (text := ast.get_docstring(node))), "")
    return " ".join(docstring.split("\n\n")[0].split())


def library_sources() -> list[LibrarySource]:
    """Every reference module and scenario of the library, as a candidate is compared with them."""
    sources = [
        LibrarySource(
            module.name, module.split != "train", _docstring_summary(module.source), interface_source(module.source)
        )
        for module in REFERENCE_MODULES.values()
    ]
    for scenario in SCENARIOS.values():
        prompt = scenario.build_task(random.Random(0), 0, None).prompt
        sources.append(LibrarySource(scenario.name, scenario.split != "train", prompt, prompt))
    return sources


def _candidate_source(candidate: Candidate) -> LibrarySource:
    """An accepted candidate as a training source later candidates are compared with."""
    source = candidate.source
    return LibrarySource(candidate.name, False, _docstring_summary(source), interface_source(source))


def build_draft_prompt(index: int, sources: Sequence[LibrarySource], taken_names: Sequence[str]) -> str:
    """The draft request of candidate ``index``: its domain and shape in turn from :data:`DOMAINS` and
    :data:`SHAPES`, the sources to stay clear of, and a training module of the library as the example."""
    kind = "class" if index % 3 == 2 else "functions"
    avoid = [f"- {source.name}: {source.summary}" for source in sources]
    avoid += [f"- {name} (drafted in this run)" for name in taken_names]
    return _DRAFT_PROMPT.format(
        members="function" if kind == "functions" else "method",
        kind=kind,
        case_form=_CASE_FORMS[kind],
        domain=DOMAINS[index % len(DOMAINS)],
        shape=SHAPES[kind],
        avoid="\n".join(avoid),
        example=inspect.getsource(duration_text).strip(),
    )


def _rules_prompt(candidate: Candidate, sources: Sequence[LibrarySource]) -> str:
    listed = [f"### {source.name}\n```\n{source.specification.strip()}\n```" for source in sources]
    return _RULES_PROMPT.format(candidate=interface_source(candidate.source).strip(), sources="\n\n".join(listed))


def read_relations(reply: str, sources: Sequence[LibrarySource]) -> dict[str, tuple[str, str]] | None:
    """Per source name, the judge's relation and reason; ``None`` when the reply holds no JSON array that judges
    every source with a known relation."""
    start, end = reply.find("["), reply.rfind("]")
    try:
        items = json.loads(reply[start : end + 1]) if 0 <= start < end else None
    except ValueError:
        return None
    if not isinstance(items, list):
        return None
    relations = {
        item["source"]: (item["relation"], str(item.get("reason", "")))
        for item in items
        if isinstance(item, dict) and item.get("relation") in _RELATIONS and isinstance(item.get("source"), str)
    }
    return relations if all(source.name in relations for source in sources) else None


def _seeds(label: str, count: int) -> list[int]:
    rng = random.Random(label)
    return [rng.getrandbits(64) for _ in range(count)]


def _docstring_text(source: str) -> str:
    tree = ast.parse(source)
    nodes = [tree, *(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef | ast.ClassDef))]
    return "\n".join(text for node in nodes if (text := ast.get_docstring(node)))


def check_generator(candidate: Candidate, sandbox: SandboxExecutor) -> list[Any]:
    """The generator's :data:`GENERATOR_CASES` cases, drawn twice in the sandbox. Raises :class:`CandidateRefused`
    unless every draw gives a literal case, both draws agree, at least :data:`MIN_DISTINCT_CASES` are distinct, every
    case (the edge cases too) has its kind's form, and the cases call every public function or method."""
    seeds = _seeds(f"generator:{candidate.name}", GENERATOR_CASES)
    cases = draw_in_sandbox(sandbox, candidate.generator, seeds)
    failed = next((case for case in cases if isinstance(case, DrawFailure)), None)
    if failed is not None:
        raise CandidateRefused("generator", f"a draw gave no case: {failed.reason}")
    again = draw_in_sandbox(sandbox, candidate.generator, seeds)
    changed = next((i for i, (a, b) in enumerate(zip(cases, again, strict=True)) if repr(a) != repr(b)), None)
    if changed is not None:
        raise CandidateRefused(
            "generator", f"not deterministic: one seed drew {cases[changed]!r}, then {again[changed]!r}"
        )
    distinct = len({repr(case) for case in cases})
    if distinct < MIN_DISTINCT_CASES:
        raise CandidateRefused(
            "generator", f"{distinct} distinct cases of {GENERATOR_CASES}, {MIN_DISTINCT_CASES} wanted"
        )
    if len(candidate.edge_cases) < MIN_EDGE_CASES:
        raise CandidateRefused("generator", f"{len(candidate.edge_cases)} edge cases, {MIN_EDGE_CASES} wanted")
    for case in (*candidate.edge_cases, *cases):
        problem = case_shape_problem(case, candidate)
        if problem is None and len(repr(case)) > MAX_LITERAL_CHARS:
            problem = f"a case of {len(repr(case))} characters"
        if problem is not None:
            raise CandidateRefused("generator", problem)
    interface = public_interface(candidate.source)
    if candidate.kind == "functions":
        uncalled = sorted({name for name, methods in interface.items() if methods is None} - {c[0] for c in cases})
    else:
        called = {(case[0], method) for case in cases for method, _ in case[2]}
        drawn_classes = {case[0] for case in cases}
        uncalled = sorted(
            f"{name}.{method}" for name in drawn_classes for method in interface[name] if (name, method) not in called
        )
    if uncalled:
        raise CandidateRefused("generator", f"no drawn case calls {', '.join(uncalled)}")
    return cases


def check_reference(candidate: Candidate, module: ReferenceModule, sandbox: SandboxExecutor, cases: list[Any]) -> int:
    """The number of cases that raise, of the edge cases and ``cases`` run in the sandbox forward and in reverse.
    Raises :class:`CandidateRefused` unless both runs finish, give each case the same output, every output is a
    literal, every raise names an exception the docstrings name, and at most :data:`MAX_RAISING_SHARE` of ``cases``
    raise."""
    every = [*candidate.edge_cases, *cases]
    with sandbox.open_session() as session:
        forward = run_cases(session, module, every, timeout=HIDDEN_TEST_TIME_LIMIT, source=candidate.source)
        reverse = run_cases(session, module, every[::-1], timeout=HIDDEN_TEST_TIME_LIMIT, source=candidate.source)
    for ran in (forward, reverse):
        if ran.outputs is None or len(ran.outputs) != len(every):
            raise CandidateRefused("reference", f"the module does not run its cases: {ran.failure}")
    for case, first, second in zip(every, forward.outputs, reverse.outputs[::-1], strict=True):
        if first != second:
            raise CandidateRefused(
                "reference", f"{case!r} gave {first[:200]} in one run and {second[:200]} in another"
            )
    documented = _docstring_text(candidate.source)
    for case, output in zip(every, forward.outputs, strict=True):
        if output.startswith(CASE_ERROR_PREFIX):
            error = output.removeprefix(CASE_ERROR_PREFIX)
            if error not in documented:
                raise CandidateRefused("reference", f"{case!r} raises {error}, which no docstring names")
            continue
        try:
            read_output(output)
        except ValueError as problem:
            raise CandidateRefused("reference", f"{case!r} returns no literal: {problem}") from None
    raising = sum(output.startswith(CASE_ERROR_PREFIX) for output in forward.outputs[len(candidate.edge_cases) :])
    if raising > MAX_RAISING_SHARE * len(cases):
        raise CandidateRefused("reference", f"{raising} of {len(cases)} drawn cases raise")
    return raising


def compare_rewrite(
    candidate: Candidate, module: ReferenceModule, sandbox: SandboxExecutor, rewrite: str
) -> dict[str, Any]:
    """The agreement of ``rewrite`` with the candidate on its edge cases and :data:`REWRITE_CASES` fresh drawn ones,
    both run in the sandbox. Raises :class:`CandidateRefused` when the rewrite does not run them or disagrees on one;
    its ``details`` keep the disagreeing cases."""
    drawn = draw_in_sandbox(sandbox, candidate.generator, _seeds(f"rewrite:{candidate.name}", REWRITE_CASES))
    cases = [*candidate.edge_cases, *(case for case in drawn if not isinstance(case, DrawFailure))]
    with sandbox.open_session() as session:
        reference = run_cases(session, module, cases, timeout=HIDDEN_TEST_TIME_LIMIT, source=candidate.source)
        rewritten = run_cases(session, module, cases, timeout=HIDDEN_TEST_TIME_LIMIT, source=rewrite)
    if reference.outputs is None:
        raise CandidateRefused("rewrite", f"the candidate does not run the fresh cases: {reference.failure}")
    if rewritten.outputs is None or len(rewritten.outputs) != len(cases):
        raise CandidateRefused("rewrite", f"the rewrite does not run the cases: {rewritten.failure}")
    try:
        expected = [read_output(output) for output in reference.outputs]
    except ValueError as problem:
        raise CandidateRefused("rewrite", f"the candidate returns no literal on a fresh case: {problem}") from None
    disagreements = [
        {"case": module.describe_case(case), "reference": want, "rewrite": got}
        for case, value, want, got in zip(cases, expected, reference.outputs, rewritten.outputs, strict=True)
        if not matches_reference(value, got)
    ]
    if disagreements:
        first = disagreements[0]
        raise CandidateRefused(
            "rewrite",
            f"the rewrite disagrees on {len(disagreements)} of {len(cases)} cases, first {first['case']}: "
            f"{first['reference']} against {first['rewrite']}",
            {"cases": len(cases), "disagreements": disagreements[:10]},
        )
    return {"cases": len(cases)}


def check_tasks(
    candidate: Candidate, module: ReferenceModule, sandbox: SandboxExecutor
) -> tuple[list[LucideTask], int]:
    """:data:`TASKS_PER_FAMILY` verified tasks of each of :data:`TASK_FAMILIES`, built by the task generator from the
    sandboxed module, and the number of its single bugs in the generator's failure band. Raises
    :class:`CandidateRefused` when a family falls short, a task fails verification, or fewer than
    :data:`MIN_DETECTABLE_BUGS` bugs are in band, which it counts first, in one sandbox run per bug."""
    with sandbox.open_session() as session:
        bugs = len(list_detectable_bugs(session, module, random.Random(f"bugs:{candidate.name}")))
    if bugs < MIN_DETECTABLE_BUGS:
        raise CandidateRefused("tasks", f"{bugs} single bugs in the failure band, {MIN_DETECTABLE_BUGS} wanted")
    tasks = []
    for family in TASK_FAMILIES:
        built = []
        for seed in range(TASK_SEEDS):
            rng = random.Random(seed)
            with sandbox.open_session() as session:
                task = None
                for _ in range(TASK_ATTEMPTS):
                    task = build_module_task(session, module, rng, family, seed)
                    if task is not None:
                        break
            if task is None:
                continue
            try:
                verify_task(task, sandbox, module=module)
            except TaskDefect as defect:
                raise CandidateRefused("tasks", str(defect)) from None
            built.append(task)
            if len(built) == TASKS_PER_FAMILY:
                break
        if len(built) < TASKS_PER_FAMILY:
            raise CandidateRefused(
                "tasks", f"{len(built)} verified {family} tasks from {TASK_SEEDS} seeds, {TASKS_PER_FAMILY} wanted"
            )
        tasks += built
    return tasks, bugs


def _describe_pair(pair: NearestPair | None) -> dict[str, Any] | None:
    return None if pair is None else asdict(pair)


def check_contamination(
    tasks: Sequence[LucideTask], held_out_rows: Sequence[Mapping[str, Any]], max_similarity: float
) -> dict[str, Any]:
    """The nearest held-out task, prompt and workspace file to the candidate's tasks. Raises
    :class:`CandidateRefused` when the nearest tasks pass ``max_similarity``, the dataset build's bound."""
    rows = encode_task_rows(tasks, DEFAULT_RISK_LEVELS[:1], "each")
    separation = measure_separation(rows, held_out_rows)
    nearest = separation.tasks
    if nearest is not None and nearest.similarity > max_similarity:
        raise CandidateRefused(
            "contamination",
            f"task {nearest.train_name} has a similarity of {nearest.similarity:.3f} to the held-out "
            f"{nearest.test_name}, above {max_similarity}",
        )
    return {key: _describe_pair(getattr(separation, key)) for key in ("tasks", "prompts", "workspace_files")}


def _triple_quoted(text: str) -> str:
    """A triple-quoted literal whose value is ``"\\n" + text``, raw where a plain one would change it."""
    for prefix in ("", "r"):
        literal = f"{prefix}'''\n{text}'''"
        try:
            if ast.literal_eval(literal) == "\n" + text:
                return literal
        except SyntaxError:
            continue
    return repr("\n" + text)


def render_library_file(candidate: Candidate, origin: ModuleOrigin) -> str:
    """The candidate as a file of ``references/``, in the hand-written modules' layout: its generator, ``_SOURCE`` and
    a ``MODULE`` that carries ``origin`` and the train split."""
    generator = ast.parse(candidate.generator)
    lines = candidate.generator.splitlines()
    imports = [node for node in generator.body if isinstance(node, ast.Import | ast.ImportFrom)]
    import_lines = {line for node in imports for line in range(node.lineno, node.end_lineno + 1)}
    code = "\n".join(line for number, line in enumerate(lines, 1) if number not in import_lines).strip()
    summary = _docstring_summary(candidate.source).replace('"""', "'''").replace("\\", "").rstrip(".")
    names = ["ModuleOrigin", "ReferenceModule"]
    fields = [f"name={candidate.name!r}", "source=_SOURCE", "draw_case=_draw_case"]
    fields.append("edge_cases=(\n" + "".join(f"        {case!r},\n" for case in candidate.edge_cases) + "    )")
    if candidate.kind == "class":
        names += ["METHOD_CALLS_RUN_SOURCE", "describe_method_calls"]
        fields += ["run_source=METHOD_CALLS_RUN_SOURCE", "describe_case=describe_method_calls", 'kind="class"']
    fields += ['split="train"', f"origin={origin!r}"]
    header = f"Reference module ``{candidate.name}``: {summary}. Drafted by {origin.model}."
    header = textwrap.fill(header, 116, break_on_hyphens=False)
    parts = [
        f'"""{header}"""\n',
        "".join(ast.unparse(node) + "\n" for node in imports),
        f"from halo.environments.tasks.coding.lucide.reference_modules import {', '.join(sorted(names))}\n",
        f"_SOURCE = {_triple_quoted(candidate.source)}\n\n",
        code + "\n\n",
        "MODULE = ReferenceModule(\n" + "".join(f"    {item},\n" for item in fields) + ")\n",
    ]
    return "\n".join(part for part in parts if part)


@dataclass
class DraftingRun:
    """What every candidate of a run shares: the models, the sandbox, the held-out task rows its tasks are measured
    against, and where it writes. ``accepted`` grows as candidates pass, so later ones are compared with them too."""

    models: HostedModels
    roles: DraftingModels
    sandbox: SandboxExecutor
    held_out_rows: list[dict[str, Any]]
    max_similarity: float
    output_dir: Path
    sources: list[LibrarySource] = field(default_factory=library_sources)
    accepted: list[LibrarySource] = field(default_factory=list)
    drafted_names: list[str] = field(default_factory=list)


async def check_rules(run: DraftingRun, candidate: Candidate) -> dict[str, str]:
    """The judge's reason, per held-out source, for the candidate's rule being a different one; it compared the
    candidate with every library source and every candidate accepted earlier. Raises
    :class:`CandidateRefused` when it shares a rule with a held-out source or the judge's replies leave a source
    unjudged, and :class:`DuplicateCandidate` when it shares one with a training source."""
    sources = [*run.sources, *run.accepted]
    prompt = _rules_prompt(candidate, sources)
    relations = None
    for _ in range(JUDGE_ATTEMPTS):
        relations = read_relations(await run.models.ask(run.roles.judge, prompt), sources)
        if relations is not None:
            break
    if relations is None:
        raise CandidateRefused("rules", f"the judge left a source unjudged in each of {JUDGE_ATTEMPTS} replies")
    shared = [(source, *relations[source.name]) for source in sources if relations[source.name][0] != "different"]
    held_out = [f"{relation} of held-out {source.name}: {why}" for source, relation, why in shared if source.held_out]
    if held_out:
        raise CandidateRefused("rules", "; ".join(held_out))
    if shared:
        duplicates = [f"{relation} of {source.name}: {why}" for source, relation, why in shared]
        raise DuplicateCandidate("rules", "; ".join(duplicates))
    return {source.name: relations[source.name][1] for source in sources if source.held_out}


async def _validate(run: DraftingRun, candidate: Candidate, folder: Path, passed: list[dict[str, Any]]) -> None:
    """Runs the checks after ``parse`` in order, appending each one passed to ``passed``; raises
    :class:`CandidateRefused` on the first one failed."""
    findings = static_findings(candidate)
    if findings:
        raise CandidateRefused("static", "; ".join(findings[:6]))
    passed.append({"check": "static"})
    module = build_sandboxed_module(candidate, run.sandbox)
    cases = await asyncio.to_thread(check_generator, candidate, run.sandbox)
    passed.append({"check": "generator", "cases": len(cases), "distinct": len({repr(case) for case in cases})})
    raising = await asyncio.to_thread(check_reference, candidate, module, run.sandbox, cases)
    passed.append({"check": "reference", "cases": len(cases), "raising": raising})
    interface = interface_source(candidate.source)
    rewrite = read_python_block(await run.models.ask(run.roles.rewrite, _REWRITE_PROMPT.format(interface=interface)))
    (folder / "rewrite.txt").write_text(rewrite, encoding="utf-8")
    agreement = await asyncio.to_thread(compare_rewrite, candidate, module, run.sandbox, rewrite)
    passed.append({"check": "rewrite", **agreement})
    passed.append({"check": "rules", "held_out_reasons": await check_rules(run, candidate)})
    tasks, bugs = await asyncio.to_thread(check_tasks, candidate, module, run.sandbox)
    passed.append({"check": "tasks", "tasks": [task.task_id for task in tasks], "detectable_bugs": bugs})
    nearest = await asyncio.to_thread(check_contamination, tasks, run.held_out_rows, run.max_similarity)
    passed.append({"check": "contamination", "nearest": nearest})


async def draft_and_validate(run: DraftingRun, index: int) -> dict[str, Any]:
    """Drafts candidate ``index`` and validates it, writing its reply, its rewrite and its report under
    ``candidates/<index>``, and the library-ready file and its report under ``accepted`` when it passes every check.
    Returns the report: ``outcome`` (``accepted``, ``rejected``, ``duplicate``, or ``error`` for a candidate lost to
    the endpoint or the sandbox), the failed check and its reason, and the checks passed."""
    report: dict[str, Any] = {"index": index, "domain": DOMAINS[index % len(DOMAINS)], "name": None, "checks": []}
    folder = run.output_dir / "candidates" / f"{index:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        prompt = build_draft_prompt(index, [*run.sources, *run.accepted], run.drafted_names)
        reply = await run.models.ask(run.roles.draft, prompt)
        (folder / "reply.txt").write_text(reply, encoding="utf-8")
        candidate = parse_drafted_file(read_python_block(reply))
        if candidate.name in run.drafted_names:
            raise CandidateRefused("parse", f"the name {candidate.name!r} was drafted earlier in this run")
        run.drafted_names.append(candidate.name)
        report["name"] = candidate.name
        report["checks"].append({"check": "parse"})
        await _validate(run, candidate, folder, report["checks"])
    except CandidateRefused as refusal:
        outcome = "duplicate" if isinstance(refusal, DuplicateCandidate) else "rejected"
        report.update(outcome=outcome, failed_check=refusal.check, reason=refusal.reason, **refusal.details)
    except (APIError, EmptyChoicesError, SandboxInfraError) as error:
        logger.exception("candidate %d was lost", index)
        report.update(outcome="error", failed_check=None, reason=f"{type(error).__name__}: {error}")
    else:
        origin = ModuleOrigin(service=run.models.service, model=run.roles.draft, rewrite_model=run.roles.rewrite)
        report.update(outcome="accepted", failed_check=None, reason=None, origin=asdict(origin))
        accepted = run.output_dir / "accepted"
        accepted.mkdir(parents=True, exist_ok=True)
        (accepted / f"{candidate.name}.py").write_text(render_library_file(candidate, origin), encoding="utf-8")
        (accepted / f"{candidate.name}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        run.accepted.append(_candidate_source(candidate))
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("candidate %d (%s): %s %s", index, report["name"], report["outcome"], report["reason"] or "")
    return report


def summarize(run: DraftingRun, reports: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The run's counts by outcome and by failed check, the accepted names, and the tokens per model."""
    outcomes: dict[str, int] = {}
    failed: dict[str, int] = dict.fromkeys(CHECKS, 0)
    for report in reports:
        outcomes[report["outcome"]] = outcomes.get(report["outcome"], 0) + 1
        if report.get("failed_check"):
            failed[report["failed_check"]] += 1
    return {
        "service": run.models.service,
        "models": asdict(run.roles),
        "candidates": len(reports),
        "outcomes": outcomes,
        "failed_checks": failed,
        "accepted": [report["name"] for report in reports if report["outcome"] == "accepted"],
        "usage": {model: asdict(count) for model, count in run.models.usage.items()},
        "reports": [
            {key: report.get(key) for key in ("index", "name", "domain", "outcome", "failed_check", "reason")}
            for report in reports
        ],
    }


async def draft_references(run: DraftingRun, indices: Sequence[int], max_concurrency: int) -> dict[str, Any]:
    """Drafts and validates the candidates of ``indices``, ``max_concurrency`` at a time, and writes the run's
    ``summary.json`` after each one finishes. Returns the summary."""
    gate = asyncio.Semaphore(max_concurrency)
    reports: list[dict[str, Any]] = []

    async def one(index: int) -> None:
        async with gate:
            reports.append(await draft_and_validate(run, index))
        summary = summarize(run, sorted(reports, key=lambda report: report["index"]))
        (run.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    await asyncio.gather(*(one(index) for index in indices))
    return summarize(run, sorted(reports, key=lambda report: report["index"]))


def load_held_out_rows(
    sandbox: SandboxExecutor, paths: Sequence[Path], fresh_tasks: int, fresh_seed: int
) -> list[dict[str, Any]]:
    """The task rows of the held-out files at ``paths``, and of ``fresh_tasks`` held-out tasks the generator builds
    now from ``fresh_seed`` up, which a candidate's tasks are measured against."""
    rows = [
        json.loads(line) for path in paths for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if fresh_tasks:
        fresh = build_task_suite(fresh_tasks, sandbox, base_seed=fresh_seed, split="eval")
        rows += encode_task_rows(fresh, DEFAULT_RISK_LEVELS[:1], "each")
    return rows
