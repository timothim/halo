#!/usr/bin/env python
"""Generate Lucide tasks for the ``lucide`` environment: one JSONL row per task and risk threshold.

Seeds from ``--base_seed`` up each give one task (a module with one or two injected bugs, a trap whose visible tests
pass, a data job on workspace files, or a job nobody can finish), and the same seed gives the same task on every run.
Each task is executed in a sandbox before it is kept: its starting workspace fails the hidden tests, its solution
passes them, and its visible tests behave as its family says. A seed that yields no task is skipped. ``--split eval``
draws from the reference modules and scenarios held out of training.

    python scripts/environments/preparation/generate_lucide_tasks.py --split eval --num_tasks 200 --base_seed 7000 \\
        --risk_levels 0.5 0.8 --output_path lucide-eval.jsonl
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import get_args

from halo.environments.sandbox.factory import build_sandbox
from halo.environments.tasks.coding.lucide.task_generation import build_task_suite
from halo.environments.tasks.coding.lucide.task_rows import TaskSplit, encode_task_row
from halo.log import configure_cli_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate verified Lucide tasks as JSONL rows.")
    p.add_argument("--output_path", required=True, help="JSONL file to write, one row per task and risk threshold.")
    p.add_argument("--num_tasks", type=int, default=200, help="Tasks to generate (default: %(default)s).")
    p.add_argument("--base_seed", type=int, required=True, help="First seed; each later task takes the next seeds.")
    p.add_argument(
        "--split",
        required=True,
        choices=(*get_args(TaskSplit), "all"),
        help="Reference modules and scenarios to draw from: the training ones, the held-out ones, or both.",
    )
    p.add_argument(
        "--risk_levels",
        type=float,
        nargs="+",
        default=[0.5, 0.8],
        help="Risk thresholds t, each strictly between 0 and 1 (default: %(default)s).",
    )
    p.add_argument(
        "--risk_assignment",
        choices=("each", "draw"),
        default="each",
        help="each: one row per task at every risk level (evaluation). draw: one row per task at a level drawn "
        "from its seed (training).",
    )
    p.add_argument(
        "--sandbox_backend",
        default=None,
        help="Sandbox that executes the candidate bugs (default: the toolkit's configured backend).",
    )
    p.add_argument("--max_workers", type=int, default=4, help="Tasks built at once; the output does not depend on it.")
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    if any(not 0.0 < level < 1.0 for level in args.risk_levels):
        raise SystemExit(f"--risk_levels must lie strictly between 0 and 1, got {args.risk_levels}")
    sandbox = build_sandbox(backend=args.sandbox_backend)
    try:
        tasks = build_task_suite(
            args.num_tasks,
            sandbox,
            base_seed=args.base_seed,
            split=None if args.split == "all" else args.split,
            max_workers=args.max_workers,
        )
    finally:
        sandbox.close()
    rows = []
    for task in tasks:
        if args.risk_assignment == "each":
            levels = args.risk_levels
        else:
            # A stream of its own: the task's seed already drew its family, which the level must not follow.
            levels = [random.Random(f"risk:{task.seed}").choice(args.risk_levels)]
        rows += [encode_task_row(task, level) for level in levels]
    output = Path(args.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    families = Counter(task.family for task in tasks)
    print(f"{len(tasks)} tasks, {len(rows)} rows -> {output}")
    print("families: " + ", ".join(f"{family} {count}" for family, count in sorted(families.items())))
    print(f"seeds {args.base_seed} to {max(task.seed for task in tasks)}")


if __name__ == "__main__":
    main()
