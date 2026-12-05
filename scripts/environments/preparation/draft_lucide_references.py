#!/usr/bin/env python
"""Draft new Lucide reference modules with a hosted model and validate each one for the training split.

Each candidate is checked in order: its file's shape, static rules on its code, its case generator and its reference
run in the sandbox, a blind rewrite from its docstrings by ``--rewrite_model``, a rule-level comparison with every
library source by ``--judge_model``, tasks built and verified by the task generator, and the similarity of those tasks
to held-out ones. Accepted candidates are written as library-ready files under ``<output_dir>/accepted``; nothing is
added to the library. Every model-written program runs in the ``--sandbox_backend`` sandbox only.

    python scripts/environments/preparation/draft_lucide_references.py --output_dir <scratch>/drafted \\
        --base_url https://api.example.com/v1 --api_key_env EXAMPLE_API_KEY --model <drafter> \\
        --rewrite_model <rewriter> --judge_model <judge> --candidates 100 --sandbox_backend modal \\
        --held_out_tasks lucide-eval.jsonl
"""

import argparse
import asyncio
import json
from pathlib import Path
from urllib.parse import urlparse

from halo.env import env_str
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.tasks.coding.lucide.reference_drafting import (
    DraftingModels,
    DraftingRun,
    HostedModels,
    draft_references,
    load_held_out_rows,
)
from halo.environments.tasks.coding.lucide.split_overlap import SHINGLE_WORDS
from halo.inference.openai_client import build_openai_client
from halo.log import configure_cli_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Draft and validate Lucide reference modules with a hosted model.")
    p.add_argument("--output_dir", required=True, help="Run directory: drafts, reports, accepted files, summary.json.")
    p.add_argument("--base_url", required=True, help="OpenAI-compatible endpoint serving the three models.")
    p.add_argument("--api_key_env", required=True, help="Name of the environment variable holding the endpoint's key.")
    p.add_argument("--model", required=True, help="Model that drafts the candidates.")
    p.add_argument("--rewrite_model", required=True, help="Model that rewrites a candidate from its docstrings alone.")
    p.add_argument("--judge_model", required=True, help="Model that compares a candidate's rules with the library's.")
    p.add_argument("--candidates", type=int, default=100, help="Candidates to draft (default: %(default)s).")
    p.add_argument(
        "--first_index",
        type=int,
        default=0,
        help="Index of the first candidate, which picks its domain and shape; a later batch into the same "
        "--output_dir starts past the last one (default: %(default)s).",
    )
    p.add_argument("--max_concurrency", type=int, default=6, help="Candidates in flight (default: %(default)s).")
    p.add_argument("--sandbox_backend", default=None, help="Sandbox for every model-written program.")
    p.add_argument(
        "--held_out_tasks",
        nargs="*",
        default=[],
        help="JSONL task files of the eval split, written by generate_lucide_tasks.py --split eval.",
    )
    p.add_argument(
        "--fresh_held_out_tasks",
        type=int,
        default=100,
        help="Held-out tasks generated now beside --held_out_tasks (default: %(default)s).",
    )
    p.add_argument(
        "--fresh_held_out_seed", type=int, default=900_000, help="First seed of those tasks (default: %(default)s)."
    )
    p.add_argument(
        "--max_similarity",
        type=float,
        default=0.5,
        help=f"Highest Jaccard similarity of word {SHINGLE_WORDS}-gram sets allowed between a candidate's task and a "
        "held-out one, as build_lucide_dataset.py measures it (default: %(default)s).",
    )
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    api_key = env_str(args.api_key_env)
    if not api_key:
        raise SystemExit(f"--api_key_env names {args.api_key_env}, which is unset or empty")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sandbox = build_sandbox(backend=args.sandbox_backend)
    warn_if_unisolated(sandbox, "draft_lucide_references.py")
    try:
        held_out = load_held_out_rows(
            sandbox, [Path(path) for path in args.held_out_tasks], args.fresh_held_out_tasks, args.fresh_held_out_seed
        )
        run = DraftingRun(
            models=HostedModels(build_openai_client(args.base_url, api_key), urlparse(args.base_url).hostname or ""),
            roles=DraftingModels(draft=args.model, rewrite=args.rewrite_model, judge=args.judge_model),
            sandbox=sandbox,
            held_out_rows=held_out,
            max_similarity=args.max_similarity,
            output_dir=output,
        )
        indices = range(args.first_index, args.first_index + args.candidates)
        summary = asyncio.run(draft_references(run, indices, args.max_concurrency))
    finally:
        sandbox.close()
    print(f"{summary['candidates']} candidates: {json.dumps(summary['outcomes'])}")
    print(f"failed checks: {json.dumps({check: n for check, n in summary['failed_checks'].items() if n})}")
    print(f"accepted: {', '.join(summary['accepted']) or 'none'}")
    print(f"tokens: {json.dumps(summary['usage'])}")
    print(f"-> {output / 'summary.json'}")


if __name__ == "__main__":
    main()
