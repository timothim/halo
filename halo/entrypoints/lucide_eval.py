"""The Lucide eval behind ``scripts/environments/inference/eval_lucide.py``: one seed's held-out tasks generated in
process, played under a training recipe's rollout contract in a confining sandbox (bubblewrap without network, or
Modal) and priced by the environment alone, then reported."""

import argparse
import asyncio
import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from halo.configs.grpo_environmental import EnvironmentConfig
from halo.entrypoints.eval_contract import TrainingContract, write_eval_outputs
from halo.entrypoints.lucide_report import report_trajectory_files
from halo.environments.registry import build_environment
from halo.environments.rollouts.eval_runner import collect_results, report, trajectory_path
from halo.environments.sandbox.base import SandboxExecutor
from halo.environments.tasks.coding.lucide.environment import LucideEnvironment
from halo.environments.tasks.coding.lucide.outcome_metrics import BOOTSTRAP_RESAMPLES
from halo.environments.tasks.coding.lucide.task_generation import build_task_suite
from halo.environments.tasks.coding.lucide.task_rows import (
    CONTEXT_FIELDS,
    encode_task_rows,
    save_task_rows,
    validate_risk_levels,
)
from halo.environments.tasks.coding.lucide.trajectory_outcomes import EVAL_SEED_KEY, TASK_ROWS_SHA256_KEY
from halo.inference.openai_client import build_openai_client
from halo.rewards.terms import EnvironmentTerm

logger = logging.getLogger(__name__)

# Eval seed s owns the task seeds EVAL_TASK_SEED_BASE + s * EVAL_TASK_SEEDS_PER_SEED and the block above, which no
# other eval seed reaches and no documented dataset build draws from.
EVAL_TASK_SEED_BASE = 1_000_000
EVAL_TASK_SEEDS_PER_SEED = 1_000
DEFAULT_EVAL_TASKS = 50
# The sandbox backends the eval runs on, each with the options it takes when --sandbox_options is not given. Both
# confine the program, as Lucide requires, and neither needs a url. bubblewrap runs without network at its default
# limits; the one Modal sandbox all the eval's episodes share keeps half a core and 1 GiB per program running.
EVAL_SANDBOX_OPTIONS: dict[str, dict[str, Any]] = {
    "bubblewrap": {},
    "modal": {"cpu": 4, "memory_mb": 8192, "max_concurrency": 8, "compile_memory_limit_mb": 1024},
}
DEFAULT_EVAL_SANDBOX_BACKEND = "bubblewrap"


def resolve_sandbox_options(backend: str, options: str | None) -> dict[str, Any]:
    """``options``, a JSON object, as the backend's options, else the eval's own for ``backend``. Exits on a backend
    the eval does not run on, or on ``options`` that are not a JSON object."""
    if backend not in EVAL_SANDBOX_OPTIONS:
        raise SystemExit(f"--sandbox_backend must be one of {', '.join(EVAL_SANDBOX_OPTIONS)}, got {backend!r}")
    if options is None:
        return dict(EVAL_SANDBOX_OPTIONS[backend])
    try:
        parsed = json.loads(options)
    except json.JSONDecodeError as error:
        raise SystemExit(f"--sandbox_options is not JSON: {error}") from error
    if not isinstance(parsed, dict):
        raise SystemExit(f"--sandbox_options must be a JSON object of the backend's options, got {options!r}")
    return parsed


def resolve_eval_env_config(
    env_config: EnvironmentConfig, sandbox_backend: str, sandbox_options: dict[str, Any]
) -> dict[str, Any]:
    """The recipe's environment config on ``sandbox_backend`` with ``sandbox_options`` in place of the recipe's
    sandbox, and with only its ``environment`` reward terms, so an episode calls no outside service but the sandbox's
    and the eval needs no scorer credential. Exits on a recipe without an ``environment`` term."""
    terms = [dict(term) for term in env_config.rewards if term.get("source") == EnvironmentTerm.source]
    if not terms:
        raise SystemExit(
            f"--training_config lists no reward term of source {EnvironmentTerm.source!r}, the only one this eval "
            "keeps: the others call an outside service. Point it at a recipe that prices the environment's report."
        )
    sandbox = {"sandbox_backend": sandbox_backend, "sandbox_url": None, "sandbox_options": sandbox_options}
    return {**env_config.to_env_config(), **sandbox, "reward_terms": terms}


def resolve_task_seeds(seed: int) -> range:
    """The block of task seeds eval seed ``seed`` draws from."""
    start = EVAL_TASK_SEED_BASE + seed * EVAL_TASK_SEEDS_PER_SEED
    return range(start, start + EVAL_TASK_SEEDS_PER_SEED)


def build_eval_rows(
    seed: int, num_tasks: int, risk_levels: Sequence[float], sandbox: SandboxExecutor
) -> list[dict[str, Any]]:
    """The rows of eval seed ``seed``: the first ``num_tasks`` verified held-out tasks of its seed block, each at every
    risk level, as ``generate_lucide_tasks.py --split eval`` writes them. Raises ``ValueError`` when the tasks run past
    the block, where they would be another seed's."""
    seeds = resolve_task_seeds(seed)
    # One task at a time: a candidate is kept only if its sandbox runs finish within the generator's time limits, and
    # jails competing for a loaded host's cores could miss one, making the seed's tasks depend on the host.
    tasks = build_task_suite(num_tasks, sandbox, base_seed=seeds.start, split="eval", max_workers=1)
    beyond = [task.seed for task in tasks if task.seed not in seeds]
    if beyond:
        raise ValueError(
            f"eval seed {seed}: {num_tasks} tasks reach task seeds {beyond}, past its block {seeds.start} to "
            f"{seeds.stop - 1}, as too many seeds of the block yield no task. Ask for fewer tasks."
        )
    return encode_task_rows(tasks, risk_levels, "each")


def _validate_args(args: argparse.Namespace) -> None:
    if args.seed < 0:
        raise SystemExit(f"--seed must be >= 0, got {args.seed}")
    if not 0 < args.num_tasks <= EVAL_TASK_SEEDS_PER_SEED:
        raise SystemExit(f"--num_tasks must lie in [1, {EVAL_TASK_SEEDS_PER_SEED}], got {args.num_tasks}")
    if args.max_workers < 1:
        raise SystemExit(f"--max_workers must be >= 1, got {args.max_workers}")
    try:
        validate_risk_levels(args.risk_levels)
    except ValueError as error:
        raise SystemExit(f"--risk_levels: {error}") from error


def build_eval_examples(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The eval runner's examples of ``rows``: the prompt, and of the other columns only those the environment reads,
    so a row's solution never reaches an episode."""
    return [
        {
            "prompt": row["prompt"],
            "context": {field: row[field] for field in CONTEXT_FIELDS},
            "group": row["family"],
            "id": row["id"],
        }
        for row in rows
    ]


def _output_args(args: argparse.Namespace, tasks_path: Path) -> argparse.Namespace:
    """The flags :func:`write_eval_outputs` reads, the generated task file standing as the dataset."""
    return argparse.Namespace(
        model=args.model,
        dataset=str(tasks_path),
        config=None,
        training_config=args.training_config,
        output_path=None,
        save_reasoning=args.save_reasoning,
        seed=args.seed,
    )


def run_lucide_eval(args: argparse.Namespace) -> None:
    """Generate eval seed ``args.seed``'s tasks, play each row once against the served model, every request seeded from
    ``args.seed`` as ``eval_env.py --seed`` seeds it, and write the tasks, the trajectories and the report, which
    records the task rows' sha256, under ``args.output_dir``. Both the generator and the episodes run on
    ``args.sandbox_backend``."""
    _validate_args(args)
    sandbox_options = resolve_sandbox_options(args.sandbox_backend, args.sandbox_options)
    contract = TrainingContract.load(args.training_config)
    env_type = contract.env_config.environment_type
    env_config = resolve_eval_env_config(contract.env_config, args.sandbox_backend, sandbox_options)
    output_dir = Path(args.output_dir)
    # Apart from the trajectories, so a glob of the folder's JSONL files reads trajectories only.
    tasks_path = output_dir / "tasks" / f"lucide-eval-seed{args.seed}.jsonl"
    traj_path = trajectory_path(str(output_dir), args.model, env_type, f"seed{args.seed}")
    env = build_environment(env_type, env_config)
    try:
        if not isinstance(env, LucideEnvironment):
            raise SystemExit(
                f"--training_config trains environment_type {env_type!r}, a {type(env).__name__}; this eval runs a "
                f"{LucideEnvironment.__name__} only."
            )
        rollout = replace(contract.rollout_config(env), model_name=args.model)
        env.verify_backend()
        # Every task is built and verified before any episode starts; the generator runs the trusted reference
        # modules and their mutants in the episodes' own sandbox, so the meta line's env_kwargs name the backend the
        # task rows were kept on.
        rows = build_eval_rows(args.seed, args.num_tasks, args.risk_levels, env.sandbox)
        digest = save_task_rows(tasks_path, rows)
        logger.info("Wrote %d rows of eval seed %d to %s, sha256 %s", len(rows), args.seed, tasks_path, digest)
        client = build_openai_client(base_url=args.base_url, api_key_override=args.api_key)
        results = asyncio.run(
            collect_results(
                env,
                build_eval_examples(rows),
                client,
                rollout=rollout,
                max_workers=args.max_workers,
                collect_trajectories=True,
                include_reasoning=args.save_reasoning,
                seed=args.seed,
            )
        )
    finally:
        env.close()
    report(results, num_samples=1, title=f"{env_type} seed {args.seed} on {args.model}", group_label="family")
    write_eval_outputs(
        _output_args(args, tasks_path),
        results,
        env=env,
        traj_path=traj_path,
        env_type=env_type,
        split="eval",
        rollout=rollout,
        num_samples=1,
        meta_extra={
            "env_kwargs": env_config,
            EVAL_SEED_KEY: args.seed,
            TASK_ROWS_SHA256_KEY: digest,
            "num_tasks": args.num_tasks,
            "risk_levels": list(args.risk_levels),
        },
    )
    metrics_path = Path(traj_path).with_suffix(".metrics.json")
    lucide_report = report_trajectory_files(
        [Path(traj_path)], resamples=BOOTSTRAP_RESAMPLES, seed=0, output_path=metrics_path
    )
    logger.info("Lucide outcomes of eval seed %d (written to %s):\n%s", args.seed, metrics_path, lucide_report.text)
