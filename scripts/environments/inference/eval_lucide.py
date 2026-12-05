#!/usr/bin/env python
"""Score a served model on Lucide for one seed, with no scorer token. The seed's held-out tasks are generated in
process, each is played once at every risk threshold under the training recipe's rollout contract in a confining
sandbox (bubblewrap without network, or Modal), and the environment alone prices the reports: the recipe's other
reward terms, which call outside services, are dropped. Writes the task rows, the trajectories and the report under
--output_dir.

    python scripts/environments/inference/eval_lucide.py \\
        --training_config examples/grpo/environmental/qwen3_5/vllm/qwen3.5-9b-lucide-lora.yaml \\
        --model <served-name> --seed 1 --output_dir <scratch>/lucide-eval/base

Compare a base and a trained model over their seeds, played on one sandbox backend, with
report_lucide_outcomes.py --base ... --trained ....
"""

import argparse
import json

from halo.entrypoints.lucide_eval import (
    DEFAULT_EVAL_SANDBOX_BACKEND,
    DEFAULT_EVAL_TASKS,
    EVAL_SANDBOX_OPTIONS,
    EVAL_TASK_SEED_BASE,
    EVAL_TASK_SEEDS_PER_SEED,
    run_lucide_eval,
)
from halo.log import configure_cli_logging
from scripts.cli_arguments import add_openai_endpoint_args, add_risk_levels_arg
from scripts.environments.eval_arguments import add_save_reasoning_arg


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_openai_endpoint_args(p, model_help="Served model name.")
    p.add_argument(
        "--training_config",
        required=True,
        help="Lucide training YAML: its rollout contract (chat-template variables, stop tokens, reasoning cap, "
        "episode output budget, sampling) and environment config become the eval's, its sandbox replaced by "
        "--sandbox_backend and its reward terms cut to its environment ones.",
    )
    p.add_argument(
        "--sandbox_backend",
        choices=tuple(EVAL_SANDBOX_OPTIONS),
        default=DEFAULT_EVAL_SANDBOX_BACKEND,
        help="Sandbox that verifies the generated tasks and runs every episode's programs (default: %(default)s, "
        "without network; modal authenticates with Modal's own configuration). The task rows a seed yields can "
        "depend on it, so play the models you compare on one backend.",
    )
    p.add_argument(
        "--sandbox_options",
        default=None,
        help="JSON object of the backend's options, in place of the eval's own: "
        + "; ".join(f"{backend} {json.dumps(options)}" for backend, options in EVAL_SANDBOX_OPTIONS.items())
        + ".",
    )
    p.add_argument(
        "--seed",
        type=int,
        required=True,
        help=f"Selects the task set: the first --num_tasks held-out tasks from task seed {EVAL_TASK_SEED_BASE:,} + "
        f"{EVAL_TASK_SEEDS_PER_SEED:,} x seed up, whose rows' sha256 the report prints. It also seeds every request "
        "from the seed, the row and the request, as eval_env.py's --seed does. An integer >= 0.",
    )
    p.add_argument(
        "--output_dir",
        required=True,
        help="Folder for the task rows, the trajectories and the metrics JSON; one per served model, outside the "
        "repository.",
    )
    p.add_argument(
        "--num_tasks", type=int, default=DEFAULT_EVAL_TASKS, help="Held-out tasks per seed (default: %(default)s)."
    )
    add_risk_levels_arg(p)
    add_save_reasoning_arg(p)
    p.add_argument(
        "--max_workers",
        type=int,
        default=32,
        help="Concurrent episodes (default: %(default)s). The tasks are generated one at a time before any episode.",
    )
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    run_lucide_eval(parse_args())


if __name__ == "__main__":
    main()
