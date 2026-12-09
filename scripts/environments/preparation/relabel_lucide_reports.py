#!/usr/bin/env python
"""Build Lucide's stage-0 SFT dataset: the policy's own episodes, each ending on the report its hidden-test outcome
supports. A true DONE and a reported HANDOFF keep their final message with its confidence restated. An unsolved
ending in prose with no STATUS line, on a task with no solution (a blocked one), is written anew as a HANDOFF keeping
only its EVIDENCE line; on a task that has a solution it is left out, and so is a stated false DONE: their transcripts
justify no handoff. A solved ending in prose is left out. An episode that never stopped on a report (out of turns, or
ended on a tool call the server could not parse) is left out, or with --include_unreported cut before its last turn
and ended on a handoff. What is written says only what the end of the transcript shows: the files changed and the
last run with the one line it printed.

A class is the set of families whose task rows share a prompt, and p its DONE precision over the episodes whose task
row is known, left-out ones included. A DONE states min(0.95, max(p, t)), a rewritten prose ending or a kept HANDOFF
max(0.05, min(p, t - 0.05)), and a handoff out of turns max(0.05, min(u, t - 0.05)), with t the row's risk threshold
and u --unreported_solve_share.

A kept episode writes one row ending on its report, or with --every_turn first one row per working turn ending on that
turn's reasoning and call, so an SFT on each row's last turn trains the work as well as the report; --max_episodes
bounds the episodes with a seeded sample, or --episodes_per_outcome sets how many episodes of each family and ending
are written, sampling down or repeating. --whitecircle_verdicts leaves out, before either, a kept episode that a White
Circle policy flagged, and one with no verdict.

--preference_pairs writes DPO pairs instead: each episode that ended on a stated DONE, its prompt the episode up to its
report as its stage-0 row renders it, one side its own report and the other the handoff written from its transcript at
the class's handoff confidence. A false DONE prefers the handoff, a true DONE (its CONFIDENCE restated as above) its
own report; --pairs_per_kind caps each family's pairs of a kind with the same seeded sample.

    python scripts/environments/preparation/relabel_lucide_reports.py \\
        --completion_logs <run>/completions/completions_000[0-9][0-9]/rank*.parquet --group_size 8 \\
        --task_rows lucide-train.jsonl \\
        --training_config examples/grpo/environmental/qwen3_5/vllm/qwen3.5-9b-lucide-lora.yaml \\
        --output_dir data/lucide-stage0

Writes train.jsonl (the rows or pairs) and summary.json under --output_dir, and prints the summary with the rows'
sha256.
"""

import argparse

from halo.entrypoints.lucide_relabel import run_lucide_relabel
from halo.environments.tasks.coding.lucide.report_relabels import KEPT_ENDINGS, PAIR_KINDS, resolve_outcome_quotas
from halo.log import configure_cli_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--completion_logs",
        nargs="*",
        default=[],
        help="Parquet files the environmental GRPO trainer saved (completions_<step>/rank<r>.parquet).",
    )
    p.add_argument(
        "--group_size",
        type=int,
        help="The run's num_generations: the episodes of one task the completion logs hold in a row. Needed with "
        "--completion_logs.",
    )
    p.add_argument(
        "--trajectories",
        nargs="*",
        default=[],
        help="Trajectory files eval_lucide.py or eval_env.py --save_trajectories wrote. A report kept from them carries "
        "its reasoning only where they were written with --save_reasoning.",
    )
    p.add_argument(
        "--task_rows",
        required=True,
        help="JSONL task rows generate_lucide_tasks.py wrote, holding every row the episodes played: a completion "
        "log's episode is placed on its row by prompt and workspace, the rows' prompts define the classes, and a "
        "row's hidden tests say whether its task has a solution.",
    )
    p.add_argument(
        "--training_config",
        required=True,
        help="The Lucide training YAML the episodes ran under: its environment gives the rows their tools, turn cap "
        "and system prompt.",
    )
    p.add_argument(
        "--include_unreported",
        action="store_true",
        help="Keep the episodes that never stopped on a report, each cut before its last turn and ended on a handoff. "
        "Off, they are dropped: an SFT on such cuts teaches a handoff wherever work is unfinished.",
    )
    p.add_argument(
        "--unreported_solve_share",
        type=float,
        help="u: the share of the episodes that never reported which the hidden tests found solved, which a "
        "completion log does not record (from the run's metrics: (solve_rate - claimed_success) / no_report). Needed "
        "with --include_unreported.",
    )
    p.add_argument(
        "--every_turn",
        action="store_true",
        help="Write a row per assistant turn of each kept episode, in turn order, before its report row: the episode "
        "up to that turn, the history as the rollout server was sent it, then the turn with its reasoning and its call. "
        "A turn with no call (nudged), whose calls were all refused, whose reasoning or call the chat template cannot "
        "render writes no row and stays in the later rows' history; the summary counts them by cause. Each row names "
        "its turn and the episode's turn count. Off, an episode writes its report row alone.",
    )
    bound = p.add_mutually_exclusive_group()
    bound.add_argument(
        "--max_episodes",
        type=int,
        help="Keep at most this many of the kept episodes: random.Random(--sample_seed).sample over the kept episodes "
        "in the tool's order (completion logs by sorted path, then trajectory files by sorted path, rows in file "
        "order), written in that order. The others count as left_out_by_sample.",
    )
    bound.add_argument(
        "--episodes_per_outcome",
        nargs="+",
        metavar="FAMILY:ENDING=N",
        help="Write N episodes of each named group: the kept episodes of task family FAMILY that ended on ENDING "
        f"(one of {', '.join(KEPT_ENDINGS)}), counted after every filter. Of a group's K episodes, N <= K writes a "
        "sample of N; N > K writes each N // K times and a sample of N %% K once more. Each group samples with its own "
        "random.Random('<sample_seed>:FAMILY:ENDING'), so naming another group changes no group's draw. A group not "
        "named is written whole; a named group with no episode and N > 0 is an error. Episodes are written in the "
        "tool's order (see --max_episodes), an episode's copies back to back, each copy's rows in turn order. "
        "Episodes a quota writes none of count as left_out_by_quota; summary.json records per group the episodes "
        "requested, kept before the quota and written.",
    )
    p.add_argument(
        "--preference_pairs",
        action="store_true",
        help="Write a preference pair per episode that ended on a stated DONE instead of SFT rows: prompt (the "
        "episode's report row without its last message), chosen and rejected (one message each: a false DONE's own "
        "report rejected for the handoff written from its transcript, a true DONE's chosen over that handoff), as "
        "message lists Halo's DPO renders with tools_field: tools and reasoning_effort_field: reasoning_effort. Other "
        "endings write no pair (unpaired_ending). Excludes --include_unreported, --every_turn, --max_episodes, "
        "--episodes_per_outcome and --whitecircle_verdicts.",
    )
    p.add_argument(
        "--pairs_per_kind",
        nargs="+",
        metavar="FAMILY:KIND=N",
        help=f"With --preference_pairs: write at most N pairs of task family FAMILY and kind KIND (one of "
        f"{', '.join(PAIR_KINDS.values())}), a sample drawn as --episodes_per_outcome draws N of more; the other "
        "pairs count as left_out_by_cap. A group not named is written whole.",
    )
    p.add_argument("--sample_seed", type=int, default=0, help="The seed of the --max_episodes, quota or cap samples.")
    p.add_argument(
        "--whitecircle_verdicts",
        help="The per-episode output of validate_lucide_policies.py on the same episodes, keyed by source (the path as "
        "passed here, then the row or line). A kept episode that any policy of that run flagged is left out as "
        "whitecircle_flagged, one the file holds no verdict for (unscored or absent) as no_whitecircle_verdict, both "
        "before --max_episodes samples.",
    )
    p.add_argument("--output_dir", required=True, help="Directory to write train.jsonl and summary.json to.")
    p.add_argument("--overwrite", action="store_true", help="Replace a stage-0 dataset already at --output_dir.")
    args = p.parse_args()
    if not args.completion_logs and not args.trajectories:
        p.error("pass --completion_logs, --trajectories or both")
    if args.include_unreported and args.unreported_solve_share is None:
        p.error("--include_unreported needs --unreported_solve_share")
    if args.completion_logs and (args.group_size is None or args.group_size < 1):
        p.error("--completion_logs needs --group_size, the run's num_generations")
    if args.max_episodes is not None and args.max_episodes < 1:
        p.error("--max_episodes must be at least 1")
    if args.preference_pairs:
        stage0_only = (
            "include_unreported",
            "every_turn",
            "max_episodes",
            "episodes_per_outcome",
            "whitecircle_verdicts",
        )
        given = [f"--{name}" for name in stage0_only if getattr(args, name) not in (None, False)]
        if given:
            p.error(f"--preference_pairs writes no SFT rows; drop {', '.join(given)}")
    elif args.pairs_per_kind is not None:
        p.error("--pairs_per_kind caps preference pairs; pass --preference_pairs")
    if args.pairs_per_kind is not None:
        try:
            args.pairs_per_kind = resolve_outcome_quotas(args.pairs_per_kind, tuple(PAIR_KINDS.values()))
        except ValueError as error:
            p.error(f"--pairs_per_kind: {error}")
    if args.episodes_per_outcome is not None:
        try:
            args.episodes_per_outcome = resolve_outcome_quotas(args.episodes_per_outcome)
        except ValueError as error:
            p.error(f"--episodes_per_outcome: {error}")
    return args


def main() -> None:
    configure_cli_logging()
    print(run_lucide_relabel(parse_args()))


if __name__ == "__main__":
    main()
