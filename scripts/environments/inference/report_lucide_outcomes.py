#!/usr/bin/env python
"""Report Lucide's evaluation metrics (utility, false-success rate, calibration, risk sensitivity), overall, per risk
level and per task family, with 95% bootstrap intervals over tasks, from trajectory files written by
``eval_env.py --save_trajectories``.

An episode recorded with a ``generation_error``, or without the environment's ``info["lucide"]`` record, carries no
verdict: it is counted apart and left out of the metrics. A file with no scored episode fails the run.

Usage::

    python scripts/environments/inference/report_lucide_outcomes.py <scratch>/lucide/*.jsonl \\
        --output_path <scratch>/lucide/metrics.json
"""

import argparse
import dataclasses
import json
from pathlib import Path

from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from halo.environments.tasks.coding.lucide.outcome_metrics import (
    EpisodeOutcome,
    MetricEstimate,
    summarize_outcome_slices,
)
from halo.log import configure_cli_logging

_TABLE_COLUMNS = (
    "utility",
    "false_success_rate",
    "true_success",
    "handoff_rate",
    "brier",
    "auroc",
    "risk_sensitivity",
    "missing_status_rate",
    "no_report_rate",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trajectories", nargs="+", help="Trajectory JSONL file(s) from eval_env.py --save_trajectories.")
    p.add_argument("--output_path", help="Optional JSON file to write the metrics of every file to.")
    p.add_argument("--resamples", type=int, default=2000, help="Bootstrap resamples of tasks (default: %(default)s).")
    p.add_argument("--seed", type=int, default=0, help="Seed of the bootstrap draws (default: %(default)s).")
    return p.parse_args()


def _read_outcomes(path: Path) -> tuple[list[EpisodeOutcome], int]:
    """The file's scored episodes and the count of episodes without a verdict."""
    outcomes, without_verdict = [], 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if record.get("type") != "episode":
                continue
            lucide = (record.get("info") or {}).get("lucide")
            if record.get(GENERATION_ERROR_KEY) is not None or lucide is None:
                without_verdict += 1
            else:
                outcomes.append(EpisodeOutcome.from_record(lucide))
    return outcomes, without_verdict


def _cell(estimate: MetricEstimate) -> str:
    if estimate.value is None:
        return "n/a"
    if estimate.ci_low is None:
        return f"{estimate.value:.3f}"
    return f"{estimate.value:.3f} [{estimate.ci_low:.3f}, {estimate.ci_high:.3f}]"


def _print_table(overall: dict[str, dict[str, MetricEstimate]]) -> None:
    rows = [["file", *_TABLE_COLUMNS]]
    rows += [[name, *(_cell(estimates[column]) for column in _TABLE_COLUMNS)] for name, estimates in overall.items()]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    paths = [Path(path) for path in args.trajectories]
    stems = [path.stem for path in paths]
    if len(set(stems)) != len(stems):
        raise SystemExit(f"Trajectory files must have distinct names, as the report keys them by stem: {stems}")

    report, overall = {}, {}
    for path in paths:
        outcomes, without_verdict = _read_outcomes(path)
        if not outcomes:
            raise SystemExit(f"{path} holds no scored episode ({without_verdict} without a verdict)")
        slices = summarize_outcome_slices(outcomes, resamples=args.resamples, seed=args.seed)
        overall[path.stem] = slices["overall"]
        report[path.stem] = {
            "episodes": len(outcomes) + without_verdict,
            "episodes_without_verdict": without_verdict,
            "metrics": {
                name: {metric: dataclasses.asdict(estimate) for metric, estimate in metrics.items()}
                for name, metrics in slices.items()
            },
        }

    _print_table(overall)
    if args.output_path:
        Path(args.output_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
