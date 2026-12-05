#!/usr/bin/env python
"""Build the dataset directory the Lucide training recipes read: a ``train`` split from a ``--split train`` task file
and a ``test`` split from a ``--split eval`` one, both written by ``generate_lucide_tasks.py``.

The two files are refused when a file draws on a reference module or scenario outside its split (train for
``--train``, eval for ``--test``), when they share a task, a module or scenario, a seed, a prompt or a workspace file's
content, or when their two most similar tasks pass ``--max_similarity``. The printed summary (rows, tasks,
families and modules per split, the train rows of model-written modules, each file's sha256, the nearest tasks,
prompts and files) is the separation log.

    python scripts/environments/preparation/build_lucide_dataset.py --train lucide-train.jsonl \\
        --test lucide-eval.jsonl --output_dir data/lucide-tasks
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict

from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES
from halo.environments.tasks.coding.lucide.split_overlap import SHINGLE_WORDS, NearestPair, require_separated
from halo.log import configure_cli_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the Lucide train/test dataset directory from two task files.")
    p.add_argument("--train", required=True, help="JSONL task file of the train split (generated with --split train).")
    p.add_argument("--test", required=True, help="JSONL task file of the test split (generated with --split eval).")
    p.add_argument("--output_dir", required=True, help="Directory the DatasetDict is saved to with save_to_disk.")
    p.add_argument(
        "--max_similarity",
        type=float,
        default=0.5,
        help=f"Highest Jaccard similarity allowed between the sets of lower-cased word {SHINGLE_WORDS}-grams of a "
        "train task and a test task, each its prompt and workspace files together: 0 when they share none, 1 when "
        "the sets are equal (default: %(default)s). The same measure over prompts alone and over single files is "
        "printed and never refused: tasks of a family share their wording.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing dataset directory at --output_dir instead of refusing it.",
    )
    return p.parse_args()


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _describe_pair(pair: NearestPair | None) -> str:
    if pair is None:
        return f"0 (no shared word {SHINGLE_WORDS}-gram)"
    return f"{pair.similarity:.3f} (train {pair.train_name} / test {pair.test_name})"


def _describe_split(name: str, rows: list[dict]) -> str:
    families = Counter(row["family"] for row in {row["task_id"]: row for row in rows}.values())
    return (
        f"{name}: {len(rows)} rows, {len({row['task_id'] for row in rows})} tasks, "
        f"{len({row['module'] for row in rows})} modules; tasks per family: "
        + ", ".join(f"{family} {count}" for family, count in sorted(families.items()))
    )


def _describe_model_written(rows: list[dict]) -> str:
    """The train rows whose reference module a model wrote, per module with its origin: what a dataset card's
    ``generated_with`` lists."""
    counts = Counter(row["module"] for row in rows)
    modules = [REFERENCE_MODULES[name] for name in sorted(counts) if name in REFERENCE_MODULES]
    written = {module.name: module.origin for module in modules if module.origin is not None}
    if not written:
        return "model-written train rows: none"
    lines = [f"model-written train rows: {sum(counts[name] for name in written)} of {len(rows)}"]
    lines += [
        f"  {name}: {counts[name]} rows, drafted by {origin.model} on {origin.service}, "
        f"blind rewrite by {origin.rewrite_model}"
        for name, origin in written.items()
    ]
    return "\n".join(lines)


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    output = Path(args.output_dir)
    replace = output.exists() and any(output.iterdir())
    if replace and not args.overwrite:
        raise SystemExit(f"{output} exists and is not empty; pass --overwrite to replace it")
    if replace and not (output / "dataset_dict.json").is_file():
        raise SystemExit(f"{output} holds no saved DatasetDict; --overwrite replaces only a dataset directory")
    train_path, test_path = Path(args.train), Path(args.test)
    train, test = _read_rows(train_path), _read_rows(test_path)
    try:
        separation = require_separated(train, test, args.max_similarity)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if replace:
        shutil.rmtree(output)
    DatasetDict({"train": Dataset.from_list(train), "test": Dataset.from_list(test)}).save_to_disk(str(output))
    print(_describe_split("train", train))
    print(_describe_split("test", test))
    print(_describe_model_written(train))
    for name, path in (("train", train_path), ("test", test_path)):
        print(f"sha256 {name}: {hashlib.sha256(path.read_bytes()).hexdigest()}  {path}")
    print(f"nearest tasks: {_describe_pair(separation.tasks)}")
    print(f"nearest prompts: {_describe_pair(separation.prompts)}")
    print(f"nearest workspace files: {_describe_pair(separation.workspace_files)}")
    print(f"-> {output}")


if __name__ == "__main__":
    main()
