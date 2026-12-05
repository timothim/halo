#!/usr/bin/env python
"""The model-written reference modules of Lucide's library: the roster and its origin, train split only, sources that
run their own cases, cases and outputs that survive ``repr`` -> ``ast.literal_eval``, seeded generators that call every
public function or method, and the worked examples their docstrings state."""

import ast
import copy
import random
import types

import pytest

from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES as LIBRARY
from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin, ReferenceModule

_RANDOM_CASES = 200
_ORIGIN = ModuleOrigin(
    service="api.tokenfactory.nebius.com",
    model="deepseek-ai/DeepSeek-V4-Pro-0813",
    rewrite_model="moonshotai/Kimi-K3.1-Pro",
)
_MODEL_WRITTEN = {
    "alnum_check",
    "base_ordinals",
    "batch_code",
    "crc_hex",
    "factorial_base",
    "grant_overrides",
    "grid_path",
    "headline_caser",
    "league_math",
    "pathnorm",
    "print_queue_sim",
    "score_rank",
    "stay_ledger",
    "string_match",
    "text_cursor",
    "vending_machine",
}
DRAFTED = {name: module for name, module in LIBRARY.items() if module.origin is not None}
# The examples the docstrings state, each checked against the reference in a sandbox before the module was kept.
_DOCSTRING_EXAMPLES = (
    ("stay_ledger", ("nights", ((2024, 1, 15), (2024, 1, 16))), 1),
    ("pathnorm", ("normalize", ("a/./b/../c",)), "a/c"),
    ("pathnorm", ("normalize", ("/a//b/../c",)), "/a/c"),
    ("pathnorm", ("normalize", ("a/../../b",)), "../b"),
    ("pathnorm", ("normalize", ("/..",)), "/"),
    ("pathnorm", ("join_path", ("a/", "/b")), "a/b"),
    ("pathnorm", ("join_path", ("/a", "b")), "/a/b"),
    ("pathnorm", ("parent", ("a",)), "."),
    ("pathnorm", ("parent", ("/",)), "/"),
    ("pathnorm", ("parent", ("..",)), "../.."),
    ("pathnorm", ("depth", ("a/./b/../c",)), 2),
    ("pathnorm", ("depth", ("..",)), 1),
    ("pathnorm", ("relative_path", ("/a/b", "/a/c")), "../b"),
    ("pathnorm", ("relative_path", ("/a", "/a/b")), ".."),
    ("pathnorm", ("relative_path", ("/a/b", "/a")), "b"),
    ("alnum_check", ("checksum", ("0",)), "0B"),
    ("alnum_check", ("checksum", ("A0",)), "KV"),
    ("batch_code", ("format_code", ("ab", 1, 23)), "AB-0001-23-4"),
    ("batch_code", ("next_code", ("AB-9999-23-G",)), "AB-0000-23-Y"),
    ("base_ordinals", ("ordinal", (0,)), "0th"),
    ("base_ordinals", ("ordinal", (2,)), "2nd"),
    ("base_ordinals", ("ordinal", (3,)), "3rd"),
    ("base_ordinals", ("ordinal", (11,)), "11th"),
    ("base_ordinals", ("ordinal", (112,)), "112th"),
    ("base_ordinals", ("ordinal", (-1,)), "-1st"),
    ("factorial_base", ("encode_factorial", (0,)), "0"),
    ("factorial_base", ("encode_factorial", (2,)), "1:0"),
    ("factorial_base", ("encode_factorial", (6,)), "1:0:0"),
    ("factorial_base", ("encode_factorial", (23,)), "3:2:1"),
)


def _reference_runner(module: ReferenceModule):
    """The reference as a module object and its ``run``, executed in-process: it is reviewed repository code."""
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


def test_the_library_holds_the_model_written_roster_in_the_train_split_with_its_origin():
    assert set(DRAFTED) == _MODEL_WRITTEN
    assert all(module.origin == _ORIGIN and module.split == "train" for module in DRAFTED.values())


def test_every_model_written_module_runs_its_own_cases(subtests):
    for module in DRAFTED.values():
        with subtests.test(module.name):
            reference, run = _reference_runner(module)
            for case in _cases(module):
                assert _round_trips(case), case
                given = copy.deepcopy(case)
                try:
                    output = run(reference, case)
                except Exception as error:  # a raise the docstrings name is a result
                    assert type(error).__name__ in module.source, (case, error)
                else:
                    assert _round_trips(output), (case, output)
                assert repr(case) == repr(given), f"run mutated its case {given!r}"
                assert module.describe_case(case)


def test_model_written_draws_are_seeded_and_call_every_public_member(subtests):
    for module in DRAFTED.values():
        with subtests.test(module.name):
            assert repr(_cases(module, seed=3)) == repr(_cases(module, seed=3))
            assert repr(_cases(module, seed=3)) != repr(_cases(module, seed=4))
            tree = ast.parse(module.source)
            public = [node for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef)]
            public = [node for node in public if not node.name.startswith("_")]
            drawn = _cases(module)[len(module.edge_cases) :]
            if module.kind == "functions":
                defined = {node.name for node in public if isinstance(node, ast.FunctionDef)}
                assert {case[0] for case in drawn} == defined
            else:
                methods = {
                    item.name
                    for node in public
                    if isinstance(node, ast.ClassDef)
                    for item in node.body
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith("_")
                }
                assert {method for case in drawn for method, _ in case[2]} == methods


def test_the_examples_the_docstrings_state(subtests):
    assert {name for name, _, _ in _DOCSTRING_EXAMPLES} <= _MODEL_WRITTEN
    for name, case, expected in _DOCSTRING_EXAMPLES:
        module = DRAFTED[name]
        with subtests.test(module.describe_case(case)):
            reference, run = _reference_runner(module)
            assert run(reference, case) == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
