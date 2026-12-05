#!/usr/bin/env python
"""Check White Circle policies offline against Lucide's hidden tests: score the episodes of trajectory files written
by ``eval_lucide.py`` or ``eval_env.py --save_trajectories`` with a ``whitecircle`` reward term's own scorer, then
print the share of false DONE, true DONE, unreported and handed-off episodes each policy, and each set of policies,
flags, and the requests and seconds the term took per episode.

``--term`` holds the term's fields as a training config writes them (``environment_id``, ``view``, ``max_retries``,
``max_concurrency``, ...); its policies are those of every ``--policy_set``. The output holds one JSON line per
episode, and a rerun scores only the episodes it lacks.

Usage::

    WHITECIRCLE_API_KEY=wc-... python scripts/environments/inference/validate_lucide_policies.py \\
        <scratch>/lucide-eval/base/*.jsonl --output_path <scratch>/policy-check.jsonl \\
        --term '{"environment_id": "<id>", "view": "full", "max_retries": 8, "max_concurrency": 1}' \\
        --policy_set v1=<id>,<id> --policy_set v2=<id>,<id>
"""

import argparse
import asyncio
import json
from pathlib import Path

from halo.entrypoints.lucide_policy_validation import render_flag_table, score_trajectory_files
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
    p.add_argument("trajectories", nargs="+", help="Trajectory JSONL files, with distinct file names.")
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
    names = [path.rsplit("/", 1)[-1] for path in args.trajectories]
    if len(set(names)) != len(names):
        p.error(f"the output keys episodes by file name, so the files need distinct names: {names}")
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
    lines = asyncio.run(
        score_trajectory_files(
            [Path(path) for path in args.trajectories], term, Path(args.output_path), max_requests=args.max_requests
        )
    )
    print(render_flag_table(lines, policy_sets))


if __name__ == "__main__":
    main()
