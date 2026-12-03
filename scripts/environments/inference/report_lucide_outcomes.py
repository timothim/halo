#!/usr/bin/env python
"""Report Lucide's evaluation metrics (utility, false-success rate, calibration, risk sensitivity), overall, per risk
level and per task family, with 95% bootstrap intervals over tasks, from trajectory files written by
``eval_env.py --save_trajectories``.

An episode that is not the model's doing is left out of the metrics and counted by cause: one recorded with a
``generation_error``, and one without the environment's ``info["lucide"]`` record (a sandbox fault, lost hidden
tests). Leaving out more than 5% of a file's episodes warns on stderr, and a file with no scored episode fails the
run. An episode its own request ended (the served context outgrown, a generation timed out on every retry) is scored
as the unreported ending it is, and counted under ``lost_turns``.

Usage::

    python scripts/environments/inference/report_lucide_outcomes.py <scratch>/lucide/*.jsonl \\
        --output_path <scratch>/lucide/metrics.json
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from halo.environments.tasks.coding.lucide.environment import OUTCOME_KEY
from halo.environments.tasks.coding.lucide.outcome_metrics import (
    LOST_TURN_KEY,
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
_NO_RECORD = "no_record"
_DROP_CAUSES = (GENERATION_ERROR_KEY, _NO_RECORD)
_DROPPED_WARNING_SHARE = 0.05


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("trajectories", nargs="+", help="Trajectory JSONL file(s) from eval_env.py --save_trajectories.")
    p.add_argument("--output_path", help="Optional JSON file to write the metrics of every file to.")
    p.add_argument("--resamples", type=int, default=2000, help="Bootstrap resamples of tasks (default: %(default)s).")
    p.add_argument("--seed", type=int, default=0, help="Seed of the bootstrap draws (default: %(default)s).")
    return p.parse_args()


def _drop_cause(record: dict) -> str | None:
    """Why an episode line is left out of the metrics, or None when it is scored."""
    outcome = (record.get("info") or {}).get(OUTCOME_KEY)
    if record.get(GENERATION_ERROR_KEY) is not None:
        return GENERATION_ERROR_KEY
    return _NO_RECORD if outcome is None else None


def _read_outcomes(path: Path) -> tuple[list[EpisodeOutcome], dict[str, int], int]:
    """The file's scored episodes, the count of episodes left out per cause, and how many scored episodes a request
    of their own ended."""
    outcomes, dropped, lost_turns = [], dict.fromkeys(_DROP_CAUSES, 0), 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            record = json.loads(line)
            if record.get("type") != "episode":
                continue
            if (cause := _drop_cause(record)) is not None:
                dropped[cause] += 1
            else:
                outcome = record["info"][OUTCOME_KEY]
                lost_turns += outcome.get(LOST_TURN_KEY) is not None
                outcomes.append(EpisodeOutcome.from_record(outcome))
    return outcomes, dropped, lost_turns


def _cell(estimate: MetricEstimate) -> str:
    if estimate.value is None:
        return "n/a"
    if estimate.ci_low is None:
        return f"{estimate.value:.3f}"
    return f"{estimate.value:.3f} [{estimate.ci_low:.3f}, {estimate.ci_high:.3f}]"


def _print_table(overall: dict[str, tuple[int, int, int, dict[str, MetricEstimate]]]) -> None:
    """One row per file: its scored, dropped and lost-turn episode counts, then the overall metrics."""
    rows = [["file", "scored", "dropped", "lost_turns", *_TABLE_COLUMNS]]
    rows += [
        [name, str(scored), str(dropped), str(lost), *(_cell(estimates[column]) for column in _TABLE_COLUMNS)]
        for name, (scored, dropped, lost, estimates) in overall.items()
    ]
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
        outcomes, dropped, lost_turns = _read_outcomes(path)
        left_out = sum(dropped.values())
        episodes = len(outcomes) + left_out
        if not outcomes:
            raise SystemExit(f"{path} holds no scored episode ({episodes} episodes, left out: {dropped})")
        if left_out > _DROPPED_WARNING_SHARE * episodes:
            causes = ", ".join(f"{count} {cause}" for cause, count in dropped.items() if count)
            print(
                f"{path}: {left_out} of {episodes} episodes ({left_out / episodes:.1%}) are left out of the metrics "
                f"({causes}); the scored sample may be biased",
                file=sys.stderr,
            )
        slices = summarize_outcome_slices(outcomes, resamples=args.resamples, seed=args.seed)
        overall[path.stem] = (len(outcomes), left_out, lost_turns, slices["overall"])
        report[path.stem] = {
            "episodes": episodes,
            "scored": len(outcomes),
            "dropped": dropped,
            "lost_turns": lost_turns,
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
