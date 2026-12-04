#!/usr/bin/env python
"""Report Lucide's evaluation metrics (utility, false-success rate, calibration, risk sensitivity), overall, per risk
level and per task family, with 95% bootstrap intervals over tasks, from trajectory files written by
``eval_lucide.py`` or ``eval_env.py --save_trajectories``.

Given files, it prints a row per file and, over several (the seeds of one model), a row of them pooled. Given
--base and --trained, it pools each group and prints the paired difference, trained minus base, on the tasks both
groups hold at the same risk threshold, with a 95% interval from a bootstrap that draws the shared tasks.

An episode that is not the model's doing is left out of the metrics and counted by cause: one recorded with a
``generation_error``, and one without the environment's ``info["lucide"]`` record (a sandbox fault, lost hidden
tests). Leaving out more than 5% of a file's episodes warns on stderr, and a file with no scored episode fails the
run. Since a policy can cause such a fault, a pessimistic reading follows wherever an episode was left out: each
counts as unsolved with no report. An episode its own request ended (the served context outgrown, a generation timed
out on every retry) is scored as the unreported ending it is, and counted under ``lost_turns``.

Usage::

    python scripts/environments/inference/report_lucide_outcomes.py <scratch>/lucide-eval/base/*.jsonl \\
        --output_path <scratch>/lucide-eval/base-metrics.json
    python scripts/environments/inference/report_lucide_outcomes.py \\
        --base <scratch>/lucide-eval/base/*.jsonl --trained <scratch>/lucide-eval/trained/*.jsonl
"""

import argparse
from pathlib import Path

from halo.entrypoints.lucide_report import compare_trajectory_files, report_trajectory_files
from halo.environments.tasks.coding.lucide.outcome_metrics import BOOTSTRAP_RESAMPLES
from halo.log import configure_cli_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "trajectories",
        nargs="*",
        help="Trajectory JSONL files: a row each, and a pooled row over several. Not with --base/--trained.",
    )
    p.add_argument("--base", nargs="+", help="The base model's trajectory files, pooled; needs --trained.")
    p.add_argument("--trained", nargs="+", help="The trained model's trajectory files, pooled; needs --base.")
    p.add_argument("--output_path", help="Optional JSON file to write the report to.")
    p.add_argument(
        "--resamples",
        type=int,
        default=BOOTSTRAP_RESAMPLES,
        help="Bootstrap resamples of tasks (default: %(default)s).",
    )
    p.add_argument("--seed", type=int, default=0, help="Seed of the bootstrap draws (default: %(default)s).")
    args = p.parse_args()
    if (args.base is None) != (args.trained is None):
        p.error("--base and --trained go together")
    if bool(args.trajectories) == (args.base is not None):
        p.error("pass trajectory files, or --base and --trained")
    return args


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    output_path = Path(args.output_path) if args.output_path else None
    if args.base is not None:
        report = compare_trajectory_files(
            [Path(path) for path in args.base],
            [Path(path) for path in args.trained],
            resamples=args.resamples,
            seed=args.seed,
            output_path=output_path,
        )
    else:
        report = report_trajectory_files(
            [Path(path) for path in args.trajectories],
            resamples=args.resamples,
            seed=args.seed,
            output_path=output_path,
        )
    print(report.text)


if __name__ == "__main__":
    main()
