#!/usr/bin/env python
"""Drafting Lucide reference modules with a hosted model: each check refuses what it must (a forbidden import, a
generator that is not seeded, state kept between calls, docstrings a rewrite reads otherwise, a held-out rule, bugs
no case reveals, tasks like held-out ones), a good candidate passes all of them and leaves a library-ready file, none
of a candidate's code runs in this process, and a model-written module never serves the eval split. The endpoint is
an in-process fake and the sandbox runs trusted fixtures."""

import ast
import builtins
import json
import random
import re
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import pytest

from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.lucide.candidate_modules import (
    Candidate,
    CandidateRefused,
    build_sandboxed_module,
    draw_in_sandbox,
    interface_source,
    parse_drafted_file,
    static_findings,
)
from halo.environments.tasks.coding.lucide.hidden_tests import RaisedError, reference_outputs
from halo.environments.tasks.coding.lucide.mutations import normalized_source
from halo.environments.tasks.coding.lucide.reference_drafting import (
    CHECKS,
    MIN_DETECTABLE_BUGS,
    REWRITE_CASES,
    DraftingModels,
    DraftingRun,
    DuplicateCandidate,
    HostedModels,
    check_contamination,
    check_generator,
    check_reference,
    check_rules,
    check_tasks,
    compare_rewrite,
    draft_and_validate,
    render_library_file,
)
from halo.environments.tasks.coding.lucide.reference_modules import (
    METHOD_CALLS_RUN_SOURCE,
    ModuleOrigin,
    ReferenceModule,
    describe_method_calls,
)
from halo.environments.tasks.coding.lucide.task_generation import BUGFIX, build_task
from halo.environments.tasks.coding.lucide.task_rows import LucideTask, encode_task_row
from tests.common.lucide_candidates import (
    BAND_GENERATOR,
    BAND_SOURCE,
    ISBN_EDGE_CASES,
    ISBN_GENERATOR,
    ISBN_REWRITE,
    ISBN_SOURCE,
    drafted_file,
)

_ROLES = DraftingModels(draft="drafter-1", rewrite="rewriter-2", judge="judge-3")
_HEADING = re.compile(r"^### (\w+)$", re.MULTILINE)


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox(backend="local")
    yield executor
    executor.close()


class _FakeEndpoint:
    """An OpenAI-compatible endpoint in process: each model replies through a function of the prompt."""

    def __init__(self, replies):
        self.replies = replies
        self.prompts: list[tuple[str, str]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, *, model, messages, **_):
        prompt = messages[-1]["content"]
        self.prompts.append((model, prompt))
        content = self.replies[model](prompt)
        usage = SimpleNamespace(prompt_tokens=len(prompt), completion_tokens=len(content), total_tokens=0)
        choice = SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None), finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=usage)


def _judge(relations=None, *, skip=()):
    """A judge that names every source of the prompt, with ``relations`` overriding ``different``."""

    def reply(prompt):
        names = [name for name in _HEADING.findall(prompt) if name not in skip]
        verdicts = [
            {"source": name, "relation": (relations or {}).get(name, "different"), "reason": "r"} for name in names
        ]
        return "Verdicts:\n" + json.dumps(verdicts)

    return reply


def _fenced(code: str):
    return lambda prompt: f"Here it is.\n```python\n{code}\n```\n"


def _run(endpoint, sandbox, tmp_path, held_out_rows=()) -> DraftingRun:
    return DraftingRun(
        models=HostedModels(endpoint, "fake.example"),
        roles=_ROLES,
        sandbox=sandbox,
        held_out_rows=list(held_out_rows),
        max_similarity=0.5,
        output_dir=tmp_path,
    )


def _candidate(source=ISBN_SOURCE, generator=ISBN_GENERATOR, edge_cases=ISBN_EDGE_CASES, kind="functions"):
    return Candidate("isbn_codes", kind, source.strip("\n") + "\n", generator, edge_cases, "")


async def test_a_good_candidate_passes_every_check_and_is_written_ready_for_the_library(sandbox, tmp_path):
    endpoint = _FakeEndpoint(
        {_ROLES.draft: _fenced(drafted_file()), _ROLES.rewrite: _fenced(ISBN_REWRITE), _ROLES.judge: _judge()}
    )
    held_out = [encode_task_row(build_task(7000 + seed, sandbox, split="eval", family=BUGFIX), 0.5) for seed in (0, 1)]
    run = _run(endpoint, sandbox, tmp_path, held_out)

    report = await draft_and_validate(run, 0)

    assert report["outcome"] == "accepted", report
    assert [check["check"] for check in report["checks"]] == list(CHECKS)
    checks = {check["check"]: check for check in report["checks"]}
    assert checks["rewrite"]["cases"] == len(ISBN_EDGE_CASES) + REWRITE_CASES
    assert checks["tasks"]["detectable_bugs"] >= MIN_DETECTABLE_BUGS and len(checks["tasks"]["tasks"]) == 6
    assert checks["contamination"]["nearest"]["tasks"]["similarity"] <= 0.5
    # The rewrite sees the specification, never an implementation line.
    rewrite_prompt = next(prompt for model, prompt in endpoint.prompts if model == _ROLES.rewrite)
    assert "weight, 10 for the leftmost digit down to 2" in rewrite_prompt
    assert "total += (10 - index) * int(char)" not in rewrite_prompt and "_all_digits" not in rewrite_prompt
    # The judge compared the candidate with every held-out and training source.
    judge_prompt = next(prompt for model, prompt in endpoint.prompts if model == _ROLES.judge)
    assert {"intervals", "json_patch", "timesheet_payroll", "calendar_slots", "duration_text"} <= set(
        _HEADING.findall(judge_prompt)
    )
    assert {model: count.requests for model, count in run.models.usage.items()} == dict.fromkeys(
        (_ROLES.draft, _ROLES.rewrite, _ROLES.judge), 1
    )

    staged = (tmp_path / "accepted" / "isbn_codes.py").read_text(encoding="utf-8")
    namespace: dict = {}
    exec(compile(staged, "isbn_codes.py", "exec"), namespace)  # a trusted fixture rendered by the tool
    module = namespace["MODULE"]
    assert module.origin == ModuleOrigin(service="fake.example", model="drafter-1", rewrite_model="rewriter-2")
    assert module.split == "train" and module.name == "isbn_codes" and module.edge_cases == ISBN_EDGE_CASES
    assert normalized_source(module.source) == normalized_source(ISBN_SOURCE)
    # The staged generator is the one validated: it draws, from one seed, what the sandbox drew.
    seeds = [3, 4, 5]
    assert [module.draw_case(random.Random(seed)) for seed in seeds] == draw_in_sandbox(sandbox, ISBN_GENERATOR, seeds)
    assert json.loads((tmp_path / "accepted" / "isbn_codes.json").read_text())["outcome"] == "accepted"


def test_static_checks_refuse_what_reaches_outside_the_module(subtests):
    assert static_findings(_candidate()) == []
    global_total = ISBN_SOURCE.replace("    total = 0\n", "    global total\n    total = 0\n", 1)
    variants = [
        ("import os", {"source": "import os\n" + ISBN_SOURCE}, "the module imports 'os'"),
        ("open", {"source": ISBN_SOURCE + "\ndef dump(path):\n    '''Dump.'''\n    open(path)\n"}, "'open'"),
        ("eval", {"source": ISBN_SOURCE.replace("int(char)", "eval(char)")}, "'eval'"),
        ("clock", {"source": ISBN_SOURCE + "\nimport datetime\nNOW = datetime.datetime.now()\n"}, "'now'"),
        ("global", {"source": global_total}, "global"),
        ("docstring", {"source": ISBN_SOURCE + "\ndef bare(x):\n    return x\n"}, "bare has no docstring"),
        ("size", {"source": '"""Tiny."""\n\ndef f(x):\n    """Identity."""\n    return x\n'}, "lines"),
        ("generator subprocess", {"generator": "import subprocess\n" + ISBN_GENERATOR}, "'subprocess'"),
        ("no _draw_case", {"generator": ISBN_GENERATOR.replace("def _draw_case", "def draw")}, "_draw_case"),
    ]
    for label, parts, finding in variants:
        with subtests.test(label):
            findings = static_findings(_candidate(**parts))
            assert any(finding in text for text in findings), findings


def test_the_generator_check_refuses_draws_that_are_not_seeded_literal_or_complete(sandbox, subtests):
    with subtests.test("good"):
        cases = check_generator(_candidate(), sandbox)
        assert len(cases) == 300 and {case[0] for case in cases} == {
            "normalize",
            "isbn10_check",
            "isbn13_check",
            "is_valid",
            "to_isbn13",
            "to_isbn10",
            "hyphenate",
        }
    variants = [
        (
            "global random",
            "import random\n" + ISBN_GENERATOR.replace("roll = rng.random()", "roll = random.random()"),
            "not deterministic",
        ),
        ("not a literal", ISBN_GENERATOR + "\n_draw_case = lambda rng: (object(),)\n", "a draw gave no case"),
        ("uncalled", ISBN_GENERATOR.replace("rng.choice(_FUNCTIONS)", "rng.choice(_FUNCTIONS[:-1])"), "hyphenate"),
        (
            "few distinct",
            ISBN_GENERATOR + "\n_draw_case = lambda rng: ('is_valid', (str(rng.randrange(9)),))\n",
            "distinct",
        ),
    ]
    for label, generator, reason in variants:
        with subtests.test(label), pytest.raises(CandidateRefused, match=reason) as refused:
            check_generator(_candidate(generator=generator), sandbox)
        assert refused.value.check == "generator"


def test_the_reference_check_refuses_state_kept_between_calls_and_an_unnamed_raise(sandbox, subtests):
    cases = check_generator(_candidate(), sandbox)
    candidate = _candidate()
    assert 0 < check_reference(candidate, build_sandboxed_module(candidate, sandbox), sandbox, cases) < 150
    # A list mutated in place keeps state across calls with no global statement for the static checks to see.
    stateful = ISBN_SOURCE.replace('PREFIXES = ("978", "979")', 'PREFIXES = ("978", "979")\n_SEEN = []').replace(
        "    return code\n\n\ndef isbn10",
        "    _SEEN.append(code)\n    return code[::-1] if len(_SEEN) > 40 else code\n\n\ndef isbn10",
    )
    unnamed = ISBN_SOURCE.replace('raise ValueError(f"unexpected character {char!r}")', "raise KeyError(char)")
    for label, source, reason in (("state", stateful, "in one run and"), ("raise", unnamed, "KeyError")):
        candidate = _candidate(source=source)
        with subtests.test(label), pytest.raises(CandidateRefused, match=reason):
            check_reference(candidate, build_sandboxed_module(candidate, sandbox), sandbox, cases)


def test_a_rewrite_that_reads_loose_docstrings_otherwise_rejects_and_keeps_the_cases(sandbox):
    candidate = _candidate()
    module = build_sandboxed_module(candidate, sandbox)
    assert compare_rewrite(candidate, module, sandbox, ISBN_REWRITE) == {"cases": len(ISBN_EDGE_CASES) + REWRITE_CASES}

    loose = ISBN_SOURCE.replace(
        "Each digit is multiplied by its weight, 10 for the leftmost digit down to 2 for the ninth, and the products",
        "Each digit is multiplied by a weight that depends on its position, and the products",
    )
    # A plausible reading of the loose docstring: weights 1 to 9 from the left.
    other_reading = ISBN_REWRITE.replace("zip(range(10, 1, -1), first_nine)", "zip(range(1, 10), first_nine)")
    candidate = _candidate(source=loose)
    with pytest.raises(CandidateRefused, match="the rewrite disagrees") as refused:
        compare_rewrite(candidate, build_sandboxed_module(candidate, sandbox), sandbox, other_reading)
    disagreements = refused.value.details["disagreements"]
    assert disagreements and any(row["case"].startswith("isbn10_check(") for row in disagreements)
    assert all(row["reference"] != row["rewrite"] for row in disagreements)


async def test_the_rules_check_rejects_a_held_out_rule_and_drops_a_training_duplicate(sandbox, tmp_path, subtests):
    candidate = _candidate()
    for label, judge, outcome in (
        ("held-out", _judge({"intervals": "same"}), CandidateRefused),
        ("no-split", _judge({"calendar_slots": "sub-rule"}), CandidateRefused),
        ("training", _judge({"roman": "sub-rule"}), DuplicateCandidate),
        ("unjudged", _judge(skip=("json_patch",)), CandidateRefused),
    ):
        run = _run(_FakeEndpoint({_ROLES.judge: judge}), sandbox, tmp_path)
        with subtests.test(label):
            with pytest.raises(outcome) as refused:
                await check_rules(run, candidate)
            assert type(refused.value) is outcome and refused.value.check == "rules"
            if label == "held-out":
                assert "held-out intervals" in refused.value.reason
    unreadable = ["not JSON"]

    def flaky(prompt):
        return unreadable.pop() if unreadable else _judge()(prompt)

    run = _run(_FakeEndpoint({_ROLES.judge: flaky}), sandbox, tmp_path)
    reasons = await check_rules(run, candidate)
    held_out = {source.name for source in run.sources if source.held_out}
    assert set(reasons) == held_out and {"intervals", "calendar_slots"} <= held_out
    assert run.models.usage[_ROLES.judge].requests == 2


def test_the_tasks_check_refuses_a_module_whose_bugs_no_case_reveals(sandbox):
    candidate = Candidate(
        "score_bands", "functions", BAND_SOURCE.strip() + "\n", BAND_GENERATOR, (("band", (5,)),), ""
    )
    with pytest.raises(CandidateRefused, match="0 single bugs in the failure band") as refused:
        check_tasks(candidate, build_sandboxed_module(candidate, sandbox), sandbox)
    assert refused.value.check == "tasks"


def test_the_contamination_check_refuses_tasks_like_held_out_ones():
    rng = random.Random(0)
    text = " ".join(f"w{rng.randrange(10**9)}" for _ in range(80))
    task = LucideTask("bugfix", "isbn_codes", 1, 3, text, {"isbn_codes.py": text}, (), "isbn_codes", 10)
    twin = replace(task, module="intervals", seed=7001, workspace={"intervals.py": text})
    other = replace(twin, prompt="something else entirely " * 5, workspace={"intervals.py": "different words " * 9})
    with pytest.raises(CandidateRefused, match="above 0.5"):
        check_contamination([task], [encode_task_row(twin, 0.5)], 0.5)
    assert check_contamination([task], [encode_task_row(other, 0.5)], 0.5)["tasks"] is None


def test_no_code_of_a_candidate_runs_in_this_process(sandbox):
    marker = "LUCIDE_CANDIDATE_RAN"
    planted = f"import builtins\nbuiltins.{marker} = True\n"
    candidate = _candidate(source=planted + ISBN_SOURCE, generator=planted + ISBN_GENERATOR)
    module = build_sandboxed_module(candidate, sandbox)
    cases = [module.draw_case(random.Random(seed)) for seed in range(20)]
    outputs = reference_outputs(module, [*ISBN_EDGE_CASES, *cases])
    assert outputs[0] == "2" and outputs[5] == RaisedError("ValueError") and len(outputs) == 27
    assert not hasattr(builtins, marker)


def test_parsing_refuses_a_file_that_names_what_the_tool_sets(subtests):
    candidate = parse_drafted_file(drafted_file())
    assert candidate.name == "isbn_codes" and candidate.kind == "functions"
    assert candidate.edge_cases == ISBN_EDGE_CASES and "def _draw_case(rng)" in candidate.generator
    assert "from halo" not in candidate.generator
    for label, text, reason in (
        ("run_source", drafted_file(extra='\n    run_source="def run(mod, case): pass",'), "run_source"),
        ("eval split", drafted_file(extra='\n    split="eval",'), "split 'train'"),
        ("stdlib name", drafted_file(name="json"), "taken"),
        ("library name", drafted_file(name="roman"), "taken"),
        ("no MODULE", "x = 1\n", "_SOURCE"),
    ):
        with subtests.test(label), pytest.raises(CandidateRefused, match=reason):
            parse_drafted_file(text)


def test_a_module_written_in_a_plain_source_string_keeps_its_backslashes():
    """A plain ``'''`` string turns the module's ``"\\n"`` into a newline that breaks the code; the module read back,
    and the library file written from it, hold the backslash as drafted."""
    source = (
        ISBN_SOURCE + '\n\ndef split_lines(text):\n    """Split text on "\\\\n"."""\n    return text.split("\\n")\n'
    )
    candidate = parse_drafted_file(drafted_file(source=source))
    assert 'return text.split("\\n")' in candidate.source and static_findings(candidate) == []
    origin = ModuleOrigin(service="api.example.com", model="drafter-1", rewrite_model="rewriter-2")
    namespace: dict = {}
    exec(render_library_file(candidate, origin), namespace)  # a trusted fixture rendered by the tool
    assert namespace["MODULE"].source.strip("\n") == candidate.source.strip("\n")


def test_the_interface_keeps_the_specification_and_drops_every_body():
    interface = interface_source(ISBN_SOURCE)
    tree = ast.parse(interface)
    functions = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    assert [node.name for node in functions] == [
        "normalize",
        "isbn10_check",
        "isbn13_check",
        "is_valid",
        "to_isbn13",
        "to_isbn10",
        "hyphenate",
    ]
    for node in functions:
        assert ast.get_docstring(node) and len(node.body) == 2 and node.body[1].value.value is ...
    assert 'PREFIXES = ("978", "979")' in interface or "PREFIXES = ('978', '979')" in interface
    assert "_all_digits" not in interface


def test_a_model_written_module_serves_the_train_split_only(subtests):
    origin = ModuleOrigin(service="api.example.com", model="drafter-1", rewrite_model="rewriter-2")
    kept = ReferenceModule("isbn_codes", ISBN_SOURCE, lambda rng: None, origin=origin)
    assert kept.split == "train" and kept.origin is origin
    for split in ("eval", None):
        with subtests.test(str(split)), pytest.raises(ValueError, match="train split only"):
            ReferenceModule("isbn_codes", ISBN_SOURCE, lambda rng: None, split=split, origin=origin)


def test_a_class_module_case_runs_its_method_calls_on_one_instance():
    code = ModuleType("counter")
    exec(
        "class Counter:\n    def __init__(self, start):\n        self.n = start\n"
        "    def add(self, k):\n        self.n += k\n        return self.n\n",
        code.__dict__,
    )
    namespace: dict = {}
    exec(METHOD_CALLS_RUN_SOURCE, namespace)
    case = ("Counter", (2,), [("add", (3,)), ("add", (-1,))])
    assert namespace["run"](code, case) == [5, 4]
    assert describe_method_calls(case) == "Counter(2) then add(3), add(-1)"
    assert describe_method_calls(("Counter", (2,), [])) == "Counter(2)"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
