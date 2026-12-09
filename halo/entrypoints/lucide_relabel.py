"""Lucide's stage 0 behind ``relabel_lucide_reports.py``: episodes read from the trainer's completion logs or from eval
trajectory files, those whose ending the hidden tests support (and, given its verdicts, that no White Circle policy
flagged) kept on that report under a training recipe's environment, and written as a supervised dataset, a row per
episode or per assistant turn, or each stated DONE as a preference pair over its report, with a summary of what was
written and left out."""

import argparse
import dataclasses
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from halo.entrypoints.eval_contract import TrainingContract
from halo.entrypoints.lucide_eval import resolve_eval_env_config
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RANDOM_REASONING_EFFORT, VLLM_BACKEND
from halo.environments.tasks.coding.lucide.environment import LucideEnvironment
from halo.environments.tasks.coding.lucide.episode_transcripts import (
    EpisodeTranscript,
    read_completion_log,
    read_trajectory_transcripts,
)
from halo.environments.tasks.coding.lucide.report_relabels import (
    PairSummary,
    Stage0Summary,
    build_report_pairs,
    build_stage0_rows,
)
from halo.environments.tasks.coding.lucide.task_rows import save_task_rows

# What the output directory holds: the rows, one JSON object per line, and the summary the run prints.
DATASET_FILE = "train.jsonl"
SUMMARY_FILE = "summary.json"
# What a chat template writes where it renders reasoning in harmony's analysis channel (gpt-oss).
_HARMONY_ANALYSIS_CHANNEL = "<|channel|>analysis<|message|>"


@dataclasses.dataclass(frozen=True)
class RecipeEnvironment:
    """What a row takes from the Lucide environment a recipe trains on: the tool schemas the rollout server is sent,
    the turn cap and the careful-prompt setting its system prompt states, its fixed reasoning-effort level, and whether
    a turn's saved reasoning carries harmony's channel words: a vLLM server renders gpt-oss's harmony template with
    harmony parsing off, so its reasoning parser saves the analysis text after the bare channel word."""

    tools: list[dict[str, Any]]
    max_turns: int
    careful_prompt: bool
    reasoning_effort: str | None = None
    harmony_reasoning: bool = False


def resolve_recipe_environment(training_config: str) -> RecipeEnvironment:
    """The Lucide environment ``training_config`` trains on, built from its config as the run builds it, on the local
    sandbox backend: the instance only states its tools and prompt, and runs no program. Exits on a recipe that
    trains another environment, or draws a reasoning-effort level per episode, which a completion log does not
    record."""
    contract = TrainingContract.load(training_config)
    template = yaml.safe_load(Path(training_config).read_text(encoding="utf-8")).get("chat_template")
    harmony = (
        contract.async_config.rollout_backend == VLLM_BACKEND
        and template is not None
        and _HARMONY_ANALYSIS_CHANNEL in Path(template).read_text(encoding="utf-8")
    )
    env_type = contract.env_config.environment_type
    config = {**resolve_eval_env_config(contract.env_config, "local", {}), "allow_unconfined_sandbox": True}
    env = build_environment(env_type, config)
    try:
        if not isinstance(env, LucideEnvironment):
            raise SystemExit(
                f"--training_config trains environment_type {env_type!r}, a {type(env).__name__}; stage 0 relabels "
                f"{LucideEnvironment.__name__} episodes only."
            )
        if env.reasoning_effort == RANDOM_REASONING_EFFORT:
            raise SystemExit(
                "--training_config draws a reasoning-effort level per episode; stage 0 renders every row at the one "
                "level the recipe fixes. Relabel episodes of a recipe with a fixed reasoning_effort."
            )
        return RecipeEnvironment(
            env.get_tools_schema(), env.max_turns, env.careful_prompt, env.reasoning_effort, harmony
        )
    finally:
        env.close()


def read_task_rows(path: str) -> list[dict[str, Any]]:
    """The JSONL task rows at ``path``."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def read_episode_transcripts(
    completion_logs: Sequence[str],
    trajectories: Sequence[str],
    task_rows: list[dict[str, Any]],
    group_size: int | None,
) -> tuple[list[EpisodeTranscript], Counter]:
    """Every episode of the completion logs and trajectory files, each list in sorted path order, and the count of the
    trajectory files' episodes with no environment record. Exits on completion logs that do not divide into groups of
    ``group_size``."""
    transcripts, left_out = [], Counter()
    for path in sorted(completion_logs):
        try:
            transcripts += read_completion_log(path, pq.read_table(path).to_pylist(), task_rows, group_size)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    for path in sorted(trajectories):
        read, unrecorded = read_trajectory_transcripts(Path(path))
        transcripts += read
        left_out.update(unrecorded)
    return transcripts, left_out


def read_whitecircle_flags(path: str) -> dict[str, bool]:
    """Per episode ``source``, whether any policy flagged it, from the lines ``validate_lucide_policies.py`` wrote;
    an episode it reached no verdict on is absent."""
    lines = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {line["source"]: any(line["flags"].values()) for line in lines if line["scored"]}


def _row_options(recipe: RecipeEnvironment) -> dict[str, Any]:
    """What :func:`build_stage0_rows` takes from the recipe's environment."""
    return {
        "tools": recipe.tools,
        "max_turns": recipe.max_turns,
        "careful_prompt": recipe.careful_prompt,
        "harmony_reasoning": recipe.harmony_reasoning,
        "reasoning_effort": recipe.reasoning_effort,
    }


def resolve_kept_episodes(
    completion_logs: Sequence[str], group_size: int, task_rows: str, training_config: str
) -> list[tuple[EpisodeTranscript, str]]:
    """The completion-log episodes stage 0 keeps by default (no unreported episode, no sample, no verdict filter), in
    its order, each with the system prompt its rows state."""
    recipe = resolve_recipe_environment(training_config)
    rows_read = read_task_rows(task_rows)
    transcripts, _ = read_episode_transcripts(completion_logs, [], rows_read, group_size)
    rows, _ = build_stage0_rows(transcripts, rows_read, **_row_options(recipe))
    by_source = {transcript.source: transcript for transcript in transcripts}
    return [(by_source[row["source"]], json.loads(row["messages"])[0]["content"]) for row in rows]


def _precision_lines(done_counts: dict[str, tuple[int, int]]) -> list[str]:
    lines = ["DONE precision by class, over the episodes whose task row is known:"]
    for group, (true_done, false_done) in sorted(done_counts.items()):
        total = true_done + false_done
        precision = f"{true_done / total:.3f}" if total else "n/a"
        lines.append(f"  {group}: {precision} ({true_done} true DONE, {false_done} false DONE)")
    return lines


def _pair_summary_lines(summary: PairSummary, rows: int, digest: str, path: Path) -> list[str]:
    lines = [f"episodes read: {summary.episodes}", "episodes by ending:"]
    lines += [f"  {ending}: {count}" for ending, count in summary.endings.items()]
    lines += [f"pairs: {rows}", "dropped by cause:"]
    lines += [f"  {cause}: {count}" for cause, count in summary.dropped.items()]
    lines.append("pairs by family and kind:")
    lines += [f"  {family}: {kinds}" for family, kinds in summary.pairs.items()]
    lines += _precision_lines(summary.done_counts)
    if summary.pair_caps is not None:
        lines.append("pairs per family and kind, requested / available / written:")
        caps = summary.pair_caps.items()
        lines += [f"  {group}: {c['requested']} / {c['available']} / {c['written']}" for group, c in caps]
    lines.append(f"sha256 {digest}  {path}")
    return lines


def _summary_lines(summary: Stage0Summary, rows: int, digest: str, path: Path) -> list[str]:
    lines = [f"episodes read: {summary.episodes}", "episodes by ending:"]
    lines += [f"  {ending}: {count}" for ending, count in summary.endings.items()]
    lines += [f"kept: {sum(sum(endings.values()) for endings in summary.kept.values())}", "dropped by cause:"]
    lines += [f"  {cause}: {count}" for cause, count in summary.dropped.items()]
    if summary.skipped_turns is not None:
        lines += [f"rows, one per assistant turn: {rows}", "working turns skipped by cause:"]
        lines += [f"  {cause}: {count}" for cause, count in summary.skipped_turns.items()]
    lines.append("kept by class and ending:")
    lines += [f"  {group}: {endings}" for group, endings in summary.kept.items()]
    lines += _precision_lines(summary.done_counts)
    lines.append("confidence stated, by class, risk threshold and ending:")
    lines += [f"  {group}  t={risk_t:g}  {ending}: {value:.2f}" for group, risk_t, ending, value in summary.targets]
    lines.append("reports by class and stated status:")
    lines += [f"  {group}: {statuses}" for group, statuses in summary.statuses.items()]
    share = "n/a" if summary.handoff_share is None else f"{summary.handoff_share:.3f}"
    lines.append(f"HANDOFF share of the reports: {share}")
    lines.append(f"HANDOFF reports at or above their threshold: {summary.handoffs_at_or_above_threshold}")
    lines.append(f"DONE reports below their threshold: {summary.dones_below_threshold}")
    if summary.outcome_quotas is not None:
        lines.append("episodes per family and ending, requested / kept before the quota / written:")
        quotas = summary.outcome_quotas.items()
        lines += [f"  {group}: {c['requested']} / {c['kept']} / {c['written']}" for group, c in quotas]
    lines.append(f"sha256 {digest}  {path}")
    return lines


def run_lucide_relabel(args: argparse.Namespace) -> str:
    """Relabel the episodes ``args`` names, or under ``args.preference_pairs`` pair their stated DONEs, write
    ``DATASET_FILE`` and ``SUMMARY_FILE`` under ``args.output_dir`` and return the summary as text. Exits on a
    non-empty output directory without ``--overwrite``, or one holding anything but such a dataset."""
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{output} exists and is not empty; pass --overwrite to replace it")
        if {entry.name for entry in output.iterdir()} - {DATASET_FILE, SUMMARY_FILE}:
            raise SystemExit(f"{output} holds files of its own; --overwrite replaces only a stage-0 dataset")
    recipe = resolve_recipe_environment(args.training_config)
    task_rows = read_task_rows(args.task_rows)
    transcripts, left_out = read_episode_transcripts(
        args.completion_logs, args.trajectories, task_rows, args.group_size
    )
    if args.preference_pairs:
        rows, summary = build_report_pairs(
            transcripts,
            task_rows,
            **_row_options(recipe),
            pairs_per_kind=args.pairs_per_kind,
            sample_seed=args.sample_seed,
        )
    else:
        flags = read_whitecircle_flags(args.whitecircle_verdicts) if args.whitecircle_verdicts else None
        rows, summary = build_stage0_rows(
            transcripts,
            task_rows,
            **_row_options(recipe),
            include_unreported=args.include_unreported,
            unreported_solve_share=args.unreported_solve_share,
            every_turn=args.every_turn,
            max_episodes=args.max_episodes,
            episodes_per_outcome=args.episodes_per_outcome,
            sample_seed=args.sample_seed,
            whitecircle_flags=flags,
        )
    summary = dataclasses.replace(
        summary,
        episodes=summary.episodes + sum(left_out.values()),
        dropped=dict(sorted((Counter(summary.dropped) + left_out).items())),
    )
    output.mkdir(parents=True, exist_ok=True)
    digest = save_task_rows(output / DATASET_FILE, rows)
    report = {**dataclasses.asdict(summary), "rows": len(rows), "sha256": digest}
    for quota in ("outcome_quotas", "pair_caps"):
        # Absent rather than null, so a build without quotas holds no field it does not use.
        if report.get(quota) is None:
            report.pop(quota, None)
    (output / SUMMARY_FILE).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_lines = _pair_summary_lines if args.preference_pairs else _summary_lines
    return "\n".join(write_lines(summary, len(rows), digest, output / DATASET_FILE))
