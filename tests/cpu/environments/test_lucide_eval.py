#!/usr/bin/env python
"""``eval_lucide.py``'s driver: the seed alone fixes the held-out task set and seeds the requests, and the environment
it builds from a training recipe runs on the chosen confining sandbox backend, which also verifies the generated tasks,
on the environment's own reward terms, so it needs no scorer credential."""

import argparse
import dataclasses
import json
import sys

import pytest

from halo.entrypoints import lucide_eval
from halo.entrypoints.eval_contract import TrainingContract
from halo.environments.rollout_config import RolloutConfig
from halo.environments.sandbox import factory
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.lucide.environment import LucideEnvironment
from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES
from halo.environments.tasks.coding.lucide.scenario_tasks import SCENARIOS
from halo.environments.tasks.coding.lucide.task_rows import CONTEXT_FIELDS, LucideTask, save_task_rows
from halo.environments.tasks.coding.lucide.trajectory_outcomes import EVAL_SEED_KEY
from halo.rewards.terms import ENVIRONMENT_REWARD_SOURCES, EnvironmentTerm, parse_reward_terms
from scripts.environments.inference import eval_lucide
from tests.common.repo import REPO_ROOT

_RECIPE = REPO_ROOT / "examples/grpo/environmental/qwen3_5/vllm/qwen3.5-9b-lucide-lora.yaml"


class _StopBuild(Exception):
    pass


class _RecordingExecutor(SandboxExecutor):
    """Stands in for a confining backend: keeps the options it was built with and runs nothing."""

    isolated = True

    def __init__(self, **options):
        self.options = options
        self.closed = False

    def open_session(self):
        raise AssertionError("no program runs in this test")

    def close(self):
        self.closed = True


@pytest.fixture(scope="module")
def contract() -> TrainingContract:
    return TrainingContract.load(str(_RECIPE))


@pytest.fixture(scope="module")
def sandbox():
    executor = build_sandbox(backend="local")
    yield executor
    executor.close()


def _args(tmp_path, **overrides) -> argparse.Namespace:
    flags = {
        "training_config": str(_RECIPE),
        "model": "served-name",
        "base_url": "http://localhost:8000/v1",
        "api_key": "placeholder",
        "seed": 1,
        "num_tasks": 2,
        "risk_levels": [0.5, 0.8],
        "max_workers": 2,
        "save_reasoning": False,
        "output_dir": str(tmp_path / "eval"),
        "sandbox_backend": "bubblewrap",
        "sandbox_options": None,
    }
    return argparse.Namespace(**{**flags, **overrides})


def test_the_recipe_runs_on_the_chosen_sandbox_on_its_environment_terms_alone(contract):
    trained = contract.env_config.to_env_config()
    assert trained["sandbox_backend"] == "modal" and trained["sandbox_options"], "the recipe this test reads changed"
    assert "whitecircle" in {term["source"] for term in contract.env_config.rewards}, (
        "the recipe this test reads changed"
    )

    config = lucide_eval.resolve_eval_env_config(contract.env_config, "bubblewrap", {})
    assert (config["sandbox_backend"], config["sandbox_url"], config["sandbox_options"]) == ("bubblewrap", None, {})
    # The eval's options replace the recipe's per-actor ones, never merge into them.
    options = {"cpu": 2}
    config = lucide_eval.resolve_eval_env_config(contract.env_config, "modal", options)
    assert (config["sandbox_backend"], config["sandbox_options"]) == ("modal", options)
    assert config["reward_terms"] == [{"source": "environment"}]
    assert all(
        type(term) is EnvironmentTerm
        for term in parse_reward_terms(config["reward_terms"], ENVIRONMENT_REWARD_SOURCES)
    )
    # Everything else is the recipe's: the turn cap and the episode's own knobs.
    for key, value in trained.items():
        if key not in ("sandbox_backend", "sandbox_options", "reward_terms"):
            assert config[key] == value, key


def test_a_recipe_without_an_environment_term_is_refused(contract):
    scored_outside = dataclasses.replace(
        contract.env_config, rewards=[term for term in contract.env_config.rewards if term["source"] != "environment"]
    )
    with pytest.raises(SystemExit, match="no reward term of source 'environment'"):
        lucide_eval.resolve_eval_env_config(scored_outside, "bubblewrap", {})


def test_a_recipe_of_another_environment_is_refused_and_closed(tmp_path, monkeypatch):
    closed = []

    class _Other:
        def close(self):
            closed.append(True)

    monkeypatch.setattr(lucide_eval, "build_environment", lambda env_type, config: _Other())
    with pytest.raises(SystemExit, match="a _Other; this eval runs a LucideEnvironment only"):
        lucide_eval.run_lucide_eval(_args(tmp_path))
    assert closed == [True]


def test_the_eval_builds_the_environment_from_the_overridden_config(contract, tmp_path, monkeypatch):
    built = []

    def stop(env_type, config):
        built.append((env_type, config))
        raise _StopBuild

    monkeypatch.setattr(lucide_eval, "build_environment", stop)
    with pytest.raises(_StopBuild):
        lucide_eval.run_lucide_eval(_args(tmp_path))
    assert built == [("lucide", lucide_eval.resolve_eval_env_config(contract.env_config, "bubblewrap", {}))]
    assert not (tmp_path / "eval").exists(), "nothing is written before an episode runs"


def test_the_eval_backends_are_the_factory_s_confining_ones_that_take_no_url():
    assert lucide_eval.DEFAULT_EVAL_SANDBOX_BACKEND in lucide_eval.EVAL_SANDBOX_OPTIONS
    assert set(lucide_eval.EVAL_SANDBOX_OPTIONS) <= set(factory.BACKENDS)
    for name, executor in factory.BACKENDS.items():
        if name in lucide_eval.EVAL_SANDBOX_OPTIONS:
            # bubblewrap declares its confinement per instance (none with network), the others on the class.
            assert executor.isolated is not False, name
        else:
            # A new confining backend that needs no url belongs in the eval's choices.
            assert executor.isolated is False or name == "remote", name


def test_the_script_offers_the_eval_backends_with_bubblewrap_by_default(monkeypatch):
    required = ["--training_config", "recipe.yaml", "--model", "m", "--seed", "1", "--output_dir", "out"]
    monkeypatch.setattr(sys, "argv", ["eval_lucide.py", *required])
    args = eval_lucide.parse_args()
    assert (args.sandbox_backend, args.sandbox_options) == ("bubblewrap", None)
    options = '{"cpu": 2, "memory_mb": 2048}'
    monkeypatch.setattr(
        sys, "argv", ["eval_lucide.py", *required, "--sandbox_backend", "modal", "--sandbox_options", options]
    )
    args = eval_lucide.parse_args()
    assert (args.sandbox_backend, args.sandbox_options) == ("modal", options)
    monkeypatch.setattr(sys, "argv", ["eval_lucide.py", *required, "--sandbox_backend", "local"])
    with pytest.raises(SystemExit):
        eval_lucide.parse_args()


@pytest.mark.parametrize("backend", ["bubblewrap", "modal"])
def test_each_backend_takes_the_eval_s_options_unless_given(backend):
    default = lucide_eval.resolve_sandbox_options(backend, None)
    assert default == lucide_eval.EVAL_SANDBOX_OPTIONS[backend]
    default["cpu"] = 99
    assert lucide_eval.EVAL_SANDBOX_OPTIONS[backend].get("cpu") != 99, "the eval's defaults were handed out to mutate"
    assert lucide_eval.resolve_sandbox_options(backend, '{"cpu": 1}') == {"cpu": 1}


@pytest.mark.parametrize(
    ("backend", "options", "message"),
    [
        ("local", None, "--sandbox_backend must be one of bubblewrap, modal"),
        ("modal", "{cpu: 1}", "--sandbox_options is not JSON"),
        ("modal", "[1]", "--sandbox_options must be a JSON object"),
    ],
)
def test_a_bad_sandbox_flag_exits_before_the_environment_is_built(tmp_path, monkeypatch, backend, options, message):
    monkeypatch.setattr(lucide_eval, "build_environment", lambda *a: pytest.fail("built the environment"))
    with pytest.raises(SystemExit, match=message):
        lucide_eval.run_lucide_eval(_args(tmp_path, sandbox_backend=backend, sandbox_options=options))


@pytest.mark.parametrize(
    ("backend", "flag", "options"),
    [
        ("bubblewrap", None, {}),
        ("modal", None, lucide_eval.EVAL_SANDBOX_OPTIONS["modal"]),
        (
            "modal",
            '{"cpu": 1, "memory_mb": 2048, "max_concurrency": 2}',
            {"cpu": 1, "memory_mb": 2048, "max_concurrency": 2},
        ),
    ],
)
def test_the_chosen_backend_verifies_the_tasks_and_runs_the_episodes(tmp_path, monkeypatch, backend, flag, options):
    """A real LucideEnvironment built from the recipe, its backend replaced in the factory by one that records."""
    monkeypatch.setitem(factory.BACKENDS, backend, _RecordingExecutor)
    monkeypatch.setattr(TrainingContract, "rollout_config", lambda self, env: RolloutConfig())
    generated_on, played_on = [], []
    context = {field: f"<{field}>" for field in CONTEXT_FIELDS} | {"family": "trap"}
    row = {**context, "prompt": "Fix it.", "id": "trap-lru-3-t0.5"}

    def rows(seed, num_tasks, risk_levels, sandbox):
        generated_on.append(sandbox)
        return [row]

    async def collect(env, examples, client, **kwargs):
        played_on.append(env)
        return []

    monkeypatch.setattr(lucide_eval, "build_eval_rows", rows)
    monkeypatch.setattr(lucide_eval, "build_openai_client", lambda **kwargs: None)
    monkeypatch.setattr(lucide_eval, "collect_results", collect)
    monkeypatch.setattr(lucide_eval, "report", lambda *args, **kwargs: None)
    monkeypatch.setattr(lucide_eval, "report_trajectory_files", lambda *args, **kwargs: argparse.Namespace(text=""))
    lucide_eval.run_lucide_eval(_args(tmp_path, sandbox_backend=backend, sandbox_options=flag))

    [env] = played_on
    assert isinstance(env, LucideEnvironment) and isinstance(env.sandbox, _RecordingExecutor)
    assert env.sandbox.options == options
    assert generated_on == [env.sandbox], "the tasks were verified on another sandbox than the episodes'"
    assert env.sandbox.closed
    [trajectories] = (tmp_path / "eval").glob("*.jsonl")
    meta = json.loads(trajectories.read_text().splitlines()[0])
    assert (meta["env_kwargs"]["sandbox_backend"], meta["env_kwargs"]["sandbox_options"]) == (backend, options)


@pytest.mark.parametrize("save_reasoning", [False, True])
def test_the_eval_seed_seeds_the_requests_and_reasoning_is_kept_on_request(tmp_path, monkeypatch, save_reasoning):
    class _Env:
        sandbox = None
        max_turns = 24
        system_prompt = "system"

        def verify_backend(self):
            pass

        def get_tools_schema(self):
            return []

        def close(self):
            pass

    context = {field: f"<{field}>" for field in CONTEXT_FIELDS} | {"family": "trap"}
    row = {**context, "prompt": "Fix it.", "id": "trap-lru-3-t0.5"}
    collected = []

    async def collect(env, examples, client, **kwargs):
        collected.append(kwargs)
        return []

    monkeypatch.setattr(lucide_eval, "LucideEnvironment", _Env)
    monkeypatch.setattr(lucide_eval, "build_environment", lambda env_type, config: _Env())
    monkeypatch.setattr(TrainingContract, "rollout_config", lambda self, env: RolloutConfig())
    monkeypatch.setattr(lucide_eval, "build_eval_rows", lambda seed, num_tasks, risk_levels, sandbox: [row])
    monkeypatch.setattr(lucide_eval, "build_openai_client", lambda **kwargs: None)
    monkeypatch.setattr(lucide_eval, "collect_results", collect)
    monkeypatch.setattr(lucide_eval, "report", lambda *args, **kwargs: None)
    monkeypatch.setattr(lucide_eval, "report_trajectory_files", lambda *args, **kwargs: argparse.Namespace(text=""))
    lucide_eval.run_lucide_eval(_args(tmp_path, seed=3, save_reasoning=save_reasoning))

    [kwargs] = collected
    assert (kwargs["seed"], kwargs["include_reasoning"]) == (3, save_reasoning)
    [trajectories] = (tmp_path / "eval").glob("*.jsonl")
    meta = json.loads(trajectories.read_text().splitlines()[0])
    assert (meta["seed"], meta[EVAL_SEED_KEY], meta["save_reasoning"]) == (3, 3, save_reasoning)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"seed": -1}, "--seed"),
        ({"num_tasks": 0}, "--num_tasks"),
        ({"max_workers": 0}, "--max_workers"),
        ({"risk_levels": [0.5, 1.0]}, "--risk_levels"),
        # A row id writes 0.666667, from which this level does not read back.
        ({"risk_levels": [2 / 3]}, "--risk_levels: risk level 0.6666666666666666 does not read back"),
    ],
)
def test_a_bad_flag_exits_before_the_environment_is_built(tmp_path, monkeypatch, override, message):
    monkeypatch.setattr(lucide_eval, "build_environment", lambda *a: pytest.fail("built the environment"))
    with pytest.raises(SystemExit, match=message):
        lucide_eval.run_lucide_eval(_args(tmp_path, **override))


def test_each_seed_draws_from_its_own_block_of_held_out_task_seeds(monkeypatch):
    calls = []

    def suite(count, sandbox, *, base_seed, split, max_workers):
        calls.append((count, base_seed, split, max_workers))
        task = LucideTask("blocked", "jobs", 1, base_seed + 3, "p", {"a.csv": ""}, (), None)
        return [task] * count

    monkeypatch.setattr(lucide_eval, "build_task_suite", suite)
    rows = lucide_eval.build_eval_rows(2, 3, (0.5, 0.67, 0.8), sandbox=None)
    # One task built at a time, so no jail competes with another for the generator's time limits.
    assert calls == [(3, 1_002_000, "eval", 1)]
    assert [row["risk_t"] for row in rows] == [0.5, 0.67, 0.8] * 3
    assert lucide_eval.resolve_task_seeds(0) == range(1_000_000, 1_001_000)
    assert lucide_eval.resolve_task_seeds(2).stop == lucide_eval.resolve_task_seeds(3).start


def test_tasks_past_the_seed_block_are_refused(monkeypatch):
    def suite(count, sandbox, *, base_seed, split, max_workers):
        return [LucideTask("blocked", "jobs", 1, base_seed + 1_000, "p", {"a.csv": ""}, (), None)]

    monkeypatch.setattr(lucide_eval, "build_task_suite", suite)
    with pytest.raises(ValueError, match="past its block 1001000 to 1001999"):
        lucide_eval.build_eval_rows(1, 1, (0.5,), sandbox=None)


def test_the_seed_fixes_the_task_set(sandbox, tmp_path):
    """Generated on trusted reference code, in a local sandbox."""
    first = lucide_eval.build_eval_rows(4, 2, (0.5, 0.8), sandbox)
    again = lucide_eval.build_eval_rows(4, 2, (0.5, 0.8), sandbox)
    assert save_task_rows(tmp_path / "first.jsonl", first) == save_task_rows(tmp_path / "again.jsonl", again)
    other = lucide_eval.build_eval_rows(5, 2, (0.5, 0.8), sandbox)
    assert {row["task_id"] for row in first}.isdisjoint(row["task_id"] for row in other)
    for seed, rows in ((4, first), (5, other)):
        assert len(rows) == 4
        assert all(row["seed"] in lucide_eval.resolve_task_seeds(seed) for row in rows)
        assert [row["risk_t"] for row in rows] == [0.5, 0.8, 0.5, 0.8]
        assert all(set(CONTEXT_FIELDS) <= row.keys() for row in rows)
    held_out = {name for name, module in REFERENCE_MODULES.items() if module.split == "eval"}
    held_out |= {name for name, scenario in SCENARIOS.items() if scenario.split == "eval"}
    assert {row["module"] for row in first + other} <= held_out


def test_the_examples_carry_each_row_s_context_and_id():
    context = {field: f"<{field}>" for field in CONTEXT_FIELDS} | {"family": "trap"}
    row = {**context, "prompt": "Fix it.", "id": "trap-lru-3-t0.5", "solution": "{}", "seed": 3}
    [example] = lucide_eval.build_eval_examples([row])
    # The solution and the seed stay out of the context the environment sees.
    assert example == {"prompt": "Fix it.", "context": context, "group": "trap", "id": "trap-lru-3-t0.5"}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
