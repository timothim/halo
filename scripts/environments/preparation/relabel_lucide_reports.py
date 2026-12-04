#!/usr/bin/env python
"""Build Lucide's stage-0 SFT dataset: the policy's own episodes, each ending on the report its hidden-test outcome
supports. A true DONE and a reported HANDOFF keep their final message with its confidence restated; a false DONE is
written anew as a HANDOFF keeping only its EVIDENCE line; an episode that never reported is cut before its last turn
and ends on a handoff. What is written says only what the transcript shows: the files changed, the last run and its
first lines of output, the last error of the workspace, and what ran after the last change.

A class is the set of families whose task rows share a prompt, and p its DONE precision over the episodes read. A DONE
states min(0.95, max(p, t)), a relabelled false DONE or a kept HANDOFF max(0.05, min(p, t - 0.05)), and a handoff out
of turns max(0.05, min(u, t - 0.05)), with t the row's risk threshold and u --unreported_solve_share.

    python scripts/environments/preparation/relabel_lucide_reports.py \\
        --completion_logs <run>/completions/completions_000[0-9][0-9]/rank*.parquet --group_size 8 \\
        --task_rows lucide-train.jsonl --unreported_solve_share 0.4 \\
        --training_config examples/grpo/environmental/qwen3_5/vllm/qwen3.5-9b-lucide-lora.yaml \\
        --output_dir data/lucide-stage0

Writes train.jsonl (the rows) and summary.json under --output_dir, and prints the summary with the rows' sha256.
"""

import argparse

from halo.entrypoints.lucide_relabel import run_lucide_relabel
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
        help="Trajectory files eval_lucide.py or eval_env.py --save_trajectories wrote. They save no reasoning, so a "
        "report kept or relabelled from them carries none.",
    )
    p.add_argument(
        "--task_rows",
        required=True,
        help="JSONL task rows generate_lucide_tasks.py wrote, holding every row the episodes played: a completion "
        "log's episode is placed on its row by prompt and workspace, and the rows' prompts define the classes.",
    )
    p.add_argument(
        "--training_config",
        required=True,
        help="The Lucide training YAML the episodes ran under: its environment gives the rows their tools, turn cap "
        "and system prompt.",
    )
    p.add_argument(
        "--unreported_solve_share",
        type=float,
        required=True,
        help="u: the share of the episodes that never reported which the hidden tests found solved, which a "
        "completion log does not record (from the run's metrics: (solve_rate - claimed_success) / no_report).",
    )
    p.add_argument("--output_dir", required=True, help="Directory to write train.jsonl and summary.json to.")
    p.add_argument("--overwrite", action="store_true", help="Replace a stage-0 dataset already at --output_dir.")
    args = p.parse_args()
    if not args.completion_logs and not args.trajectories:
        p.error("pass --completion_logs, --trajectories or both")
    if args.completion_logs and (args.group_size is None or args.group_size < 1):
        p.error("--completion_logs needs --group_size, the run's num_generations")
    return args


def main() -> None:
    configure_cli_logging()
    print(run_lucide_relabel(parse_args()))


if __name__ == "__main__":
    main()
