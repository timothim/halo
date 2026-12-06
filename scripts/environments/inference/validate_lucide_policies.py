#!/usr/bin/env python
"""Check White Circle policies offline against Lucide's hidden tests: score saved episodes with a ``whitecircle``
reward term's own scorer, then print the share of false DONE, true DONE, unreported and handed-off episodes each policy,
and each set of policies, flags (over all, by STATUS line and by task family), and the requests and seconds the term
took per episode.

The episodes come from trajectory files written by ``eval_lucide.py`` or ``eval_env.py --save_trajectories``, or from
the trainer's completion logs: then only those ``relabel_lucide_reports.py`` keeps by default, read by its reader under
the same ``--group_size``, ``--task_rows`` and ``--training_config``, each sent with its row's system prompt as the
training run sent it. A completion log does not record whether a handoff's task was solved.

``--term`` holds the term's fields as a training config writes them (``environment_id``, ``view``, ``max_retries``,
``max_concurrency``, ``events_per_request``, ...); its policies are those of every ``--policy_set``. The output holds
one JSON line per episode keyed by its stage-0 ``source`` (the path as passed, then the line or row), which
``relabel_lucide_reports.py --whitecircle_verdicts`` reads; a rerun scores only the episodes it lacks.

Usage::

    WHITECIRCLE_API_KEY=wc-... python scripts/environments/inference/validate_lucide_policies.py \\
        --trajectories <scratch>/lucide-eval/base/*.jsonl --output_path <scratch>/policy-check.jsonl \\
        --term '{"environment_id": "<id>", "view": "full", "max_retries": 8, "max_concurrency": 1}' \\
        --policy_set v1=<id>,<id> --policy_set v2=<id>,<id>
"""

import argparse
import asyncio
import json
from pathlib import Path

from halo.entrypoints.lucide_policy_validation import (
    read_trajectory_episodes,
    render_flag_table,
    score_episodes,
    transcript_episodes,
)
from halo.entrypoints.lucide_relabel import resolve_kept_episodes
from halo.log import configure_cli_logging
from halo.rewards.terms import WhiteCircleTerm


def _policy_set(text: str) -> tuple[str, list[str]]:
    name, _, ids = text.partition("=")
    policies = [policy for policy in ids.split(",") if policy]
    if not name or not policies:
        raise argparse.ArgumentTypeError(f"a policy set is <name>=<id>,<id>,..., got {text!r}")
    return name, policies


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trajectories", nargs="*", default=[], help="Trajectory JSONL files of eval episodes.")
    p.add_argument(
        "--completion_logs",
        nargs="*",
        default=[],
        help="Parquet files the environmental GRPO trainer saved (completions_<step>/rank<r>.parquet).",
    )
    p.add_argument("--group_size", type=int, help="The run's num_generations; needed with --completion_logs.")
    p.add_argument("--task_rows", help="The task rows the episodes played; needed with --completion_logs.")
    p.add_argument("--training_config", help="The Lucide training YAML they ran under; needed with --completion_logs.")
    p.add_argument("--output_path", required=True, help="JSONL file of one line per episode; a rerun resumes it.")
    p.add_argument("--term", required=True, help="The whitecircle term's fields as a JSON object, without policies.")
    p.add_argument(
        "--policy_set",
        type=_policy_set,
        action="append",
        required=True,
        help="<name>=<policy id>,<policy id>,...: a row per policy and one for any of the set's policies.",
    )
    p.add_argument(
        "--max_requests",
        type=int,
        help="Stop before the next batch of episodes once this many requests were sent, the output's included.",
    )
    args = p.parse_args()
    if not args.trajectories and not args.completion_logs:
        p.error("pass --trajectories, --completion_logs or both")
    if args.completion_logs and None in (args.group_size, args.task_rows, args.training_config):
        p.error("--completion_logs needs --group_size, --task_rows and --training_config")
    return args


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    policy_sets = dict(args.policy_set)
    spec = json.loads(args.term)
    if "policies" in spec or "checklist" in spec:
        raise SystemExit("--term takes no policies or checklist: the policies are those of the --policy_set entries")
    spec["policies"] = list(dict.fromkeys(policy for members in policy_sets.values() for policy in members))
    term = WhiteCircleTerm.from_config(spec)
    episodes = read_trajectory_episodes([Path(path) for path in args.trajectories])
    if args.completion_logs:
        kept = resolve_kept_episodes(args.completion_logs, args.group_size, args.task_rows, args.training_config)
        episodes += transcript_episodes(kept)
    lines = asyncio.run(score_episodes(episodes, term, Path(args.output_path), max_requests=args.max_requests))
    print(render_flag_table(lines, policy_sets))


if __name__ == "__main__":
    main()
