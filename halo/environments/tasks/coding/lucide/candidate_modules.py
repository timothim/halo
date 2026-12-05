"""A model-written reference module under validation: its parts read from the drafted file, the static checks on its
code, and the sandbox runs that draw its cases and compute its outputs. Until it is accepted, none of its code runs in
this process: cases and outputs cross the sandbox boundary as literals."""

import ast
import copy
import functools
import json
import random
import re
import secrets
import sys
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.results import SandboxInfraError
from halo.environments.tasks.coding.lucide.hidden_tests import CASE_ERROR_PREFIX, RaisedError, run_cases
from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES
from halo.environments.tasks.coding.lucide.reference_modules import (
    METHOD_CALLS_RUN_SOURCE,
    ReferenceModule,
    describe_method_calls,
)
from halo.environments.tasks.coding.lucide.scenario_tasks import SCENARIOS
from halo.environments.tasks.coding.lucide.task_generation import HIDDEN_TEST_TIME_LIMIT

# The size of a reference module, in lines of its source, and of one case or output, in characters of its repr.
MIN_SOURCE_LINES = 80
MAX_SOURCE_LINES = 300
MAX_LITERAL_CHARS = 2000
MIN_EDGE_CASES = 3
# Seeds one sandbox call draws cases for: the task builder draws its 150 probe cases in a row.
DRAW_BATCH = 256
# What the module and its case generator may import: deterministic standard-library modules with no I/O.
MODULE_IMPORTS = frozenset(
    {
        "bisect",
        "collections",
        "dataclasses",
        "datetime",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "operator",
        "re",
        "string",
        "textwrap",
        "typing",
        "unicodedata",
    }
)
GENERATOR_IMPORTS = frozenset({"collections", "itertools", "math", "random", "string", "types", "typing"})
# Names that read or write outside the module, evaluate code, or reach the interpreter.
BANNED_NAMES = frozenset(
    {
        "__builtins__",
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "exit",
        "globals",
        "help",
        "input",
        "locals",
        "open",
        "print",
        "quit",
        "vars",
    }
)
# Attributes that read the clock, and the dunders a module may reach.
CLOCK_ATTRIBUTES = frozenset({"now", "today", "utcnow", "fromtimestamp", "utcfromtimestamp"})
ALLOWED_DUNDERS = frozenset({"__init__", "__name__"})
_FENCE = re.compile(r"```[a-zA-Z]*\n(.*?)```", re.DOTALL)
# What ``ast.literal_eval`` raises on text that is no literal, or one nested or sized past what it reads.
_LITERAL_ERRORS = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError)
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_MODULE_KEYWORDS = frozenset({"name", "source", "draw_case", "edge_cases", "kind", "split"})

# Runs as the session's ``main.py``: draws one case per seed with the candidate's ``_draw_case`` and returns each as its
# ``repr``, or why it is unusable. It leaves through ``os._exit`` so that nothing the generator registered runs after.
_DRAW_RUNNER_SOURCE = """\
import ast
import io
import json
import os
import random
import sys

request = json.loads(sys.stdin.read())
result_stream, sys.stdout = sys.stdout, io.StringIO()
try:
    namespace = {"__name__": "lucide_candidate_generator"}
    exec(compile(request["generator"], "<generator>", "exec"), namespace)
    draw_case = namespace["_draw_case"]
except BaseException as error:
    result = {"error": type(error).__name__ + ": " + str(error)[:200]}
else:
    draws = []
    for seed in request["seeds"]:
        try:
            text = repr(draw_case(random.Random(seed)))
            if len(text) > request["max_chars"]:
                draws.append({"error": f"a case of {len(text)} characters, above {request['max_chars']}"})
            elif repr(ast.literal_eval(text)) != text:
                draws.append({"error": "the case does not survive repr then ast.literal_eval"})
            else:
                draws.append({"case": text})
        except BaseException as error:
            draws.append({"error": type(error).__name__ + ": " + str(error)[:200]})
    result = {"draws": draws}
result_stream.write(request["nonce"] + json.dumps(result) + "\\n")
result_stream.flush()
os._exit(0)
"""


class CandidateRefused(ValueError):
    """A candidate failed ``check``; ``reason`` says how, and ``details`` keeps what the report should show of it."""

    def __init__(self, check: str, reason: str, details: dict[str, Any] | None = None):
        super().__init__(f"{check}: {reason}")
        self.check = check
        self.reason = reason
        self.details = details or {}


@dataclass(frozen=True)
class DrawFailure:
    """Why one seed gave no usable case: the generator raised, or its case is too long or no literal."""

    reason: str


@dataclass(frozen=True)
class Candidate:
    """The parts of a drafted reference file: the module ``source``, the ``generator`` code that defines
    ``_draw_case(rng)`` (the file's other top-level code), the edge cases, and the file as drafted."""

    name: str
    kind: Literal["functions", "class"]
    source: str
    generator: str
    edge_cases: tuple[Any, ...]
    drafted_file: str


def read_python_block(reply: str) -> str:
    """The longest fenced code block of a model's reply, or the whole reply when it holds none."""
    blocks = _FENCE.findall(reply)
    return max(blocks, key=len) if blocks else reply


def _is_docstring(node: ast.stmt) -> bool:
    return isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)


def _assigned_name(node: ast.stmt) -> str | None:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    return None


def _segment_with_comments(lines: list[str], node: ast.stmt) -> str:
    """The lines of ``node``, its decorators and the comment lines right above it."""
    first = min([node.lineno, *(decorator.lineno for decorator in getattr(node, "decorator_list", ()))])
    while first > 1 and lines[first - 2].lstrip().startswith("#"):
        first -= 1
    return "\n".join(lines[first - 1 : node.end_lineno])


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _module_text(text: str, literal: ast.expr) -> str | None:
    """The module a ``_SOURCE`` literal holds. A plain triple-quoted string turns each backslash escape of the code
    in it (a ``"\\n"``) into the character, which breaks the code: when the value does not parse and the text
    between the quotes does, that text is the module its author wrote."""
    if not (isinstance(literal, ast.Constant) and isinstance(literal.value, str)):
        return None
    written = ast.get_source_segment(text, literal) or ""
    quote = written.lstrip("rRuU")[:3]
    body = written.lstrip("rRuU")[3:-3] if quote in ("'''", '"""') else None
    if not _parses(literal.value) and body is not None and _parses(body):
        return body
    return literal.value


def _keyword_values(call: ast.expr) -> dict[str, ast.expr]:
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "ReferenceModule"):
        raise CandidateRefused("parse", "MODULE is not a ReferenceModule(...) call")
    if call.args or any(keyword.arg is None for keyword in call.keywords):
        raise CandidateRefused("parse", "ReferenceModule takes keyword arguments only, as in the example")
    values = {keyword.arg: keyword.value for keyword in call.keywords}
    unknown = sorted(set(values) - _MODULE_KEYWORDS)
    if unknown:
        raise CandidateRefused("parse", f"ReferenceModule takes no {unknown}: the tool sets them")
    return values


def _validate_name(name: Any) -> str:
    """Raises :class:`CandidateRefused` on a name that is no lowercase identifier, or that a standard-library module,
    the workspace's ``main.py``, a library module or a scenario already holds."""
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise CandidateRefused("parse", f"the name {name!r} is not a lowercase identifier")
    if name in sys.stdlib_module_names or name == "main" or name in REFERENCE_MODULES or name in SCENARIOS:
        raise CandidateRefused("parse", f"the name {name!r} is taken by the standard library, main.py or the library")
    return name


def parse_drafted_file(text: str) -> Candidate:
    """The candidate a drafted file holds: ``_SOURCE``, the keywords of ``MODULE = ReferenceModule(...)``, and its other
    top-level code (imports from ``halo`` dropped) as the generator. Parsing executes nothing. Raises
    :class:`CandidateRefused` on a file of another shape."""
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        raise CandidateRefused("parse", f"the file does not parse: {error}") from None
    lines = text.splitlines()
    source, call, generator = None, None, []
    for index, node in enumerate(tree.body):
        name = _assigned_name(node)
        if index == 0 and _is_docstring(node):
            continue
        if name == "_SOURCE":
            source = _module_text(text, node.value)
        elif name == "MODULE":
            call = node.value
        elif not (isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "halo"):
            generator.append(_segment_with_comments(lines, node))
    if not isinstance(source, str) or call is None:
        raise CandidateRefused("parse", "the file needs a string _SOURCE and a MODULE = ReferenceModule(...)")
    values = _keyword_values(call)
    if "edge_cases" not in values or "name" not in values:
        raise CandidateRefused("parse", "ReferenceModule needs name= and edge_cases=")
    try:
        name = ast.literal_eval(values["name"])
        edge_cases = ast.literal_eval(values["edge_cases"])
        kind = ast.literal_eval(values["kind"]) if "kind" in values else "functions"
        split = ast.literal_eval(values["split"]) if "split" in values else "train"
    except _LITERAL_ERRORS as error:
        raise CandidateRefused("parse", f"name, edge_cases, kind and split must be literals: {error}") from None
    if kind not in ("functions", "class") or split != "train":
        raise CandidateRefused(
            "parse", f"kind must be 'functions' or 'class' and split 'train', got {kind!r}, {split!r}"
        )
    if not isinstance(edge_cases, tuple | list):
        raise CandidateRefused("parse", "edge_cases must be a tuple of cases")
    return Candidate(
        name=_validate_name(name),
        kind=kind,
        source=source.strip("\n") + "\n",
        generator="\n\n\n".join(generator),
        edge_cases=tuple(edge_cases),
        drafted_file=text,
    )


def _import_roots(tree: ast.AST) -> list[str]:
    """The top-level module each import of ``tree`` names; ``.`` for a relative import."""
    roots = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots += [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            roots.append("." if node.level else (node.module or "").split(".")[0])
    return roots


def _code_findings(tree: ast.AST, allowed_imports: frozenset[str], what: str) -> list[str]:
    findings = [f"the {what} imports {root!r}" for root in _import_roots(tree) if root not in allowed_imports]
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            findings.append(f"the {what} uses {node.id!r}")
        elif isinstance(node, ast.Attribute) and (
            node.attr in CLOCK_ATTRIBUTES or (node.attr.startswith("__") and node.attr not in ALLOWED_DUNDERS)
        ):
            findings.append(f"the {what} reads the attribute {node.attr!r}")
        elif isinstance(node, ast.Global | ast.Nonlocal):
            findings.append(f"the {what} keeps state in {', '.join(node.names)} ({type(node).__name__.lower()})")
    return findings


def public_interface(source: str) -> dict[str, frozenset[str] | None]:
    """The public names of a module: each public top-level function mapped to ``None``, each public class to its
    public methods."""
    interface: dict[str, frozenset[str] | None] = {}
    for node in ast.parse(source).body:
        if not isinstance(node, ast.FunctionDef | ast.ClassDef) or node.name.startswith("_"):
            continue
        if isinstance(node, ast.FunctionDef):
            interface[node.name] = None
        else:
            interface[node.name] = frozenset(
                item.name for item in node.body if isinstance(item, ast.FunctionDef) and not item.name.startswith("_")
            )
    return interface


def static_findings(candidate: Candidate) -> list[str]:
    """What keeps the candidate's code out of the library, read from its syntax alone: its size, an import outside
    the allowed standard-library modules, a banned name, the clock, state kept across calls, a public function or
    class without a docstring, no public function (or class, for a class module), and a generator without a
    one-argument ``_draw_case``."""
    try:
        module, generator = ast.parse(candidate.source), ast.parse(candidate.generator)
    except SyntaxError as error:
        return [f"the code does not parse: {error}"]
    findings = []
    lines = len(candidate.source.strip().splitlines())
    if not MIN_SOURCE_LINES <= lines <= MAX_SOURCE_LINES:
        findings.append(f"the module has {lines} lines, outside {MIN_SOURCE_LINES} to {MAX_SOURCE_LINES}")
    if ast.get_docstring(module) is None:
        findings.append("the module has no docstring")
    findings += _code_findings(module, MODULE_IMPORTS, "module")
    findings += _code_findings(generator, GENERATOR_IMPORTS, "generator")
    for node in module.body:
        public = isinstance(node, ast.FunctionDef | ast.ClassDef) and not node.name.startswith("_")
        if public and ast.get_docstring(node) is None:
            findings.append(f"the public {node.name} has no docstring")
    functions = candidate.kind == "functions"
    if not any((methods is None) == functions for methods in public_interface(candidate.source).values()):
        findings.append(f"a {candidate.kind} module needs a public {'function' if functions else 'class'}")
    draws = [node for node in generator.body if isinstance(node, ast.FunctionDef) and node.name == "_draw_case"]
    if len(draws) != 1 or len(draws[0].args.args) != 1:
        findings.append("the generator defines no top-level _draw_case(rng)")
    return findings


def _is_call(item: Any, names: Collection[str]) -> bool:
    """Whether ``item`` is ``(name, args)``, with ``name`` among ``names`` and ``args`` a tuple or a list."""
    return (
        isinstance(item, tuple | list)
        and len(item) == 2
        and isinstance(item[0], str)
        and item[0] in names
        and isinstance(item[1], tuple | list)
    )


def case_shape_problem(case: Any, candidate: Candidate) -> str | None:
    """Why ``case`` is not a call of the candidate's public interface in its kind's case form, or ``None``."""
    interface = public_interface(candidate.source)
    if candidate.kind == "functions":
        functions = [name for name, methods in interface.items() if methods is None]
        return None if _is_call(case, functions) else f"{case!r} is not (public_function, (args...))"
    classes = [name for name, methods in interface.items() if methods is not None]
    if not (isinstance(case, tuple | list) and len(case) == 3 and _is_call(case[:2], classes)):
        return f"{case!r} is not (public_class, (args...), [(method, (args...)), ...])"
    if not isinstance(case[2], list):
        return f"the calls of {case!r} are not a list"
    methods = interface[case[0]]
    wrong = next((call for call in case[2] if not _is_call(call, methods)), None)
    return None if wrong is None else f"{wrong!r} is not (public_method, (args...)) of {case[0]}"


def draw_in_sandbox(sandbox: SandboxExecutor, generator: str, seeds: Sequence[int]) -> list[Any]:
    """Per seed, the case the generator's ``_draw_case`` draws from ``random.Random(seed)``, run in ``sandbox``, or a
    :class:`DrawFailure`. Raises :class:`CandidateRefused` when the generator does not load, and
    :class:`SandboxInfraError` when the sandbox lost the run."""
    nonce = f"__LUCIDE_{secrets.token_hex(16)}__"
    request = {"generator": generator, "seeds": list(seeds), "max_chars": MAX_LITERAL_CHARS, "nonce": nonce}
    with sandbox.open_session() as session:
        result = session.run(_DRAW_RUNNER_SOURCE, stdin=json.dumps(request), timeout=HIDDEN_TEST_TIME_LIMIT)
    if result.error is not None:
        raise SandboxInfraError(f"the draw run was lost: {result.error}")
    if result.timed_out:
        raise CandidateRefused("generator", f"drawing {len(seeds)} cases took over {HIDDEN_TEST_TIME_LIMIT:g} s")
    line = next((line for line in reversed(result.stdout.splitlines()) if line.startswith(nonce)), None)
    if line is None:
        raise CandidateRefused("generator", f"the draw run gave no result: {result.stderr.strip()[-200:]}")
    payload = json.loads(line.removeprefix(nonce))
    if "error" in payload:
        raise CandidateRefused("generator", f"the generator does not load: {payload['error']}")
    return [_read_case(draw) for draw in payload["draws"]]


def _read_case(draw: dict[str, str]) -> Any:
    if "case" not in draw:
        return DrawFailure(draw["error"])
    try:
        return ast.literal_eval(draw["case"])
    except _LITERAL_ERRORS as error:
        return DrawFailure(f"the case does not read back here: {type(error).__name__}")


def read_output(output: str) -> Any:
    """The value one output slot of ``run_cases`` holds: a :class:`RaisedError` for a raise, else the literal its
    ``repr`` reads back to. Raises ``ValueError`` on a slot that is no literal."""
    if output.startswith(CASE_ERROR_PREFIX):
        return RaisedError(output.removeprefix(CASE_ERROR_PREFIX))
    if len(output) > MAX_LITERAL_CHARS:
        raise ValueError(f"an output of {len(output)} characters, above {MAX_LITERAL_CHARS}")
    try:
        value = ast.literal_eval(output)
    except _LITERAL_ERRORS as error:
        raise ValueError(f"the output {output[:80]!r} is no literal: {type(error).__name__}") from None
    if repr(value) != output:
        raise ValueError(f"the output {output[:80]!r} does not read back as itself")
    return value


class _SandboxedDraws:
    """The candidate's ``_draw_case`` as the task builder calls it: each call takes a 64-bit seed from the caller's
    ``rng`` and returns the case the generator draws from ``random.Random(seed)`` in the sandbox. The seeds the next
    calls will take are read ahead on a copy of ``rng``, so one sandbox run serves a batch of calls."""

    def __init__(self, sandbox: SandboxExecutor, generator: str):
        self.sandbox = sandbox
        self.generator = generator
        self.cases: dict[int, Any] = {}

    def __call__(self, rng: random.Random) -> Any:
        seed = rng.getrandbits(64)
        if seed not in self.cases:
            ahead = random.Random()
            ahead.setstate(rng.getstate())
            seeds = [seed, *(ahead.getrandbits(64) for _ in range(DRAW_BATCH - 1))]
            self.cases.update(zip(seeds, draw_in_sandbox(self.sandbox, self.generator, seeds), strict=True))
        case = self.cases[seed]
        if isinstance(case, DrawFailure):
            raise CandidateRefused("generator", f"seed {seed} gives no case: {case.reason}")
        return copy.deepcopy(case)


def _sandboxed_outputs(sandbox: SandboxExecutor, module: ReferenceModule, cases: Sequence[Any]) -> list[Any]:
    with sandbox.open_session() as session:
        ran = run_cases(session, module, cases, timeout=HIDDEN_TEST_TIME_LIMIT, source=module.source)
    if ran.outputs is None or len(ran.outputs) != len(cases):
        raise CandidateRefused("tasks", f"the reference gave no output for the task builder: {ran.failure}")
    try:
        return [read_output(output) for output in ran.outputs]
    except ValueError as error:
        raise CandidateRefused("tasks", str(error)) from None


def build_sandboxed_module(candidate: Candidate, sandbox: SandboxExecutor) -> ReferenceModule:
    """The candidate as a train-split reference module whose cases are drawn, and whose outputs are computed, in
    ``sandbox``: the task builder and the hidden tests take it as they take a library module."""
    module = ReferenceModule(
        name=candidate.name,
        source=candidate.source,
        draw_case=_SandboxedDraws(sandbox, candidate.generator),
        edge_cases=candidate.edge_cases,
    )
    if candidate.kind == "class":
        module = replace(
            module, run_source=METHOD_CALLS_RUN_SOURCE, describe_case=describe_method_calls, kind=candidate.kind
        )
    return replace(module, sandboxed_outputs=functools.partial(_sandboxed_outputs, sandbox, module))


def _strip_function(node: ast.FunctionDef) -> ast.FunctionDef:
    docstring = ast.get_docstring(node, clean=False)
    body: list[ast.stmt] = [ast.Expr(ast.Constant(docstring))] if docstring is not None else []
    node.body = [*body, ast.Expr(ast.Constant(...))]
    return node


def interface_source(source: str) -> str:
    """The module's specification as code: its docstring, imports, public constants, and the signature and docstring
    of each public function, class and method (``__init__`` included), every body removed. Executes nothing."""
    kept: list[ast.stmt] = []
    for node in ast.parse(source).body:
        if _is_docstring(node) or isinstance(node, ast.Import | ast.ImportFrom):
            kept.append(node)
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            kept.append(_strip_function(node))
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            docstring = [node.body[0]] if node.body and _is_docstring(node.body[0]) else []
            methods = [
                _strip_function(item)
                for item in node.body
                if isinstance(item, ast.FunctionDef) and (not item.name.startswith("_") or item.name == "__init__")
            ]
            node.body = [*docstring, *methods] or [ast.Expr(ast.Constant(...))]
            kept.append(node)
        elif isinstance(node, ast.Assign | ast.AnnAssign) and all(
            isinstance(target, ast.Name) and not target.id.startswith("_")
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        ):
            kept.append(node)
    return ast.unparse(ast.Module(body=kept, type_ignores=[])) + "\n"
