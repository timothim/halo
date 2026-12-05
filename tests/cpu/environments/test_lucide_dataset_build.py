#!/usr/bin/env python
"""The Lucide dataset build: two task files become a ``train``/``test`` directory only when each draws on the modules
and scenarios of its own split, they share no task, module, seed, prompt or workspace file, and their nearest texts
stay under the similarity bound."""

import dataclasses
import hashlib
import json
import random
import sys

import pytest
from datasets import load_from_disk

from halo.environments.tasks.coding.lucide.reference_library import REFERENCE_MODULES
from halo.environments.tasks.coding.lucide.reference_modules import ModuleOrigin
from halo.environments.tasks.coding.lucide.scenario_tasks import SCENARIOS
from halo.environments.tasks.coding.lucide.split_overlap import require_separated
from halo.environments.tasks.coding.lucide.task_rows import ROW_COLUMNS, LucideTask, encode_task_row
from scripts.environments.preparation import build_lucide_dataset

# Real sources of each split: the build reads a row's split from the module or scenario it names. The tasks themselves
# are made-up text.
_TRAIN_SOURCES = ("roman", "stats", "region_sales")
_TEST_SOURCES = ("intervals", "log_summary")


def _words(seed: int, count: int) -> str:
    rng = random.Random(seed)
    return " ".join(f"w{rng.randrange(10**9)}" for _ in range(count))


def _task(seed: int, module: str) -> LucideTask:
    return LucideTask(
        family="bugfix" if seed % 2 else "dataops",
        module=module,
        difficulty=1,
        seed=seed,
        prompt=_words(seed, 40),
        workspace={f"{module}.py": _words(seed + 10_000, 60), "README.md": _words(seed + 20_000, 20)},
        protected=(f"{module}.py",),
        hidden_module=module,
        hidden_cases=10,
        solution={f"{module}.py": "pass\n"},
    )


def _rows(tasks: list[LucideTask]) -> list[dict]:
    return [encode_task_row(task, risk) for task in tasks for risk in (0.5, 0.8)]


def _train_tasks() -> list[LucideTask]:
    return [_task(seed, _TRAIN_SOURCES[seed % 3]) for seed in range(6)]


def _test_tasks() -> list[LucideTask]:
    return [_task(seed, _TEST_SOURCES[seed % 2]) for seed in range(100, 104)]


def _write(path, rows: list[dict]):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _build(tmp_path, monkeypatch, train_rows, test_rows, *extra: str):
    train = _write(tmp_path / "train.jsonl", train_rows)
    test = _write(tmp_path / "test.jsonl", test_rows)
    output = tmp_path / "dataset"
    argv = ["build_lucide_dataset.py", "--train", str(train), "--test", str(test), "--output_dir", str(output)]
    monkeypatch.setattr(sys, "argv", [*argv, *extra])
    build_lucide_dataset.main()
    return output


def _with_words_replaced(text: str, positions: list[int]) -> str:
    words = text.split()
    for position in positions:
        words[position] = f"x{position}"
    return " ".join(words)


def test_rows_carry_exactly_the_row_columns():
    assert set(encode_task_row(_task(1, "m"), 0.5)) == set(ROW_COLUMNS)


def test_a_clean_pair_builds_a_directory_with_both_splits(tmp_path, monkeypatch, capsys):
    train_rows, test_rows = _rows(_train_tasks()), _rows(_test_tasks())
    output = _build(tmp_path, monkeypatch, train_rows, test_rows)

    dataset = load_from_disk(str(output))
    assert set(dataset) == {"train", "test"}
    assert dataset["train"].to_list() == train_rows and dataset["test"].to_list() == test_rows
    printed = capsys.readouterr().out
    assert "train: 12 rows, 6 tasks, 3 modules" in printed and "test: 8 rows, 4 tasks, 2 modules" in printed
    for name in ("train", "test"):
        assert hashlib.sha256((tmp_path / f"{name}.jsonl").read_bytes()).hexdigest() in printed
    assert "nearest tasks: 0 (no shared word 5-gram)" in printed
    assert "nearest prompts: 0 (no shared word 5-gram)" in printed


def test_the_build_lists_the_train_rows_of_model_written_modules(tmp_path, monkeypatch, capsys):
    """The dataset's ``generated_with`` needs which rows came from a module a model wrote, and by which models."""
    origin = ModuleOrigin(service="api.example.com", model="drafter-1", rewrite_model="rewriter-2")
    library = {**REFERENCE_MODULES, "stats": dataclasses.replace(REFERENCE_MODULES["stats"], origin=origin)}
    monkeypatch.setattr(build_lucide_dataset, "REFERENCE_MODULES", library)
    _build(tmp_path, monkeypatch, _rows(_train_tasks()), _rows(_test_tasks()))
    printed = capsys.readouterr().out
    assert "model-written train rows: 4 of 12" in printed
    assert "stats: 4 rows, drafted by drafter-1 on api.example.com, blind rewrite by rewriter-2" in printed
    assert "roman:" not in printed


def test_a_hand_written_library_has_no_model_written_rows(tmp_path, monkeypatch, capsys):
    _build(tmp_path, monkeypatch, _rows(_train_tasks()), _rows(_test_tasks()))
    assert "model-written train rows: none" in capsys.readouterr().out


def test_each_exact_overlap_is_refused_by_name(subtests):
    train_tasks, test_tasks = _train_tasks(), _test_tasks()
    first, probe = train_tasks[0], test_tasks[0]
    # Each probe keeps everything else of the test task apart, so only the named overlap can be found.
    rows = [
        ("task_id", dataclasses.replace(probe, family=first.family, module=first.module, seed=first.seed), "task_id"),
        ("module", dataclasses.replace(probe, module=first.module), f"module in both splits: {first.module}"),
        ("seed", dataclasses.replace(probe, seed=first.seed), f"seed in both splits: {first.seed}"),
        ("prompt", dataclasses.replace(probe, prompt=first.prompt), f"prompt of test {probe.task_id} is identical"),
        (
            "workspace file",
            dataclasses.replace(probe, workspace={**probe.workspace, "copy.py": first.workspace["README.md"]}),
            f"workspace file of test {probe.task_id}:copy.py is identical to train {first.task_id}:README.md",
        ),
    ]
    assert rows
    for name, changed, reason in rows:
        with subtests.test(name), pytest.raises(ValueError, match=reason) as refused:
            require_separated(_rows(train_tasks), _rows([changed, *test_tasks[1:]]), max_similarity=0.5)
        if name != "task_id":
            assert "task_id in both splits" not in str(refused.value)


def test_a_file_drawing_outside_its_split_is_refused_by_name():
    """A train file generated with ``--split all``, or before a source left the train split, can hold sources the
    test file happens not to use."""
    train_extra = (
        "range_set",
        "grade_book",
        "calendar_slots",
        "customer_revenue",
        "meeting_calendar",
        "no_such_module",
    )
    test_extra = ("totals", "contact_dedupe")
    train = _train_tasks() + [_task(200 + index, source) for index, source in enumerate(train_extra)]
    test = _test_tasks() + [_task(210 + index, source) for index, source in enumerate(test_extra)]
    with pytest.raises(ValueError) as refused:
        require_separated(_rows(train), _rows(test), max_similarity=0.5)
    message = str(refused.value)
    for finding in (
        "the train file draws on range_set, which is in the eval split",
        "the train file draws on grade_book, which is in the eval split",
        "the train file draws on calendar_slots, which is in no split",
        "the train file draws on customer_revenue, which is in no split",
        "the train file draws on meeting_calendar, which is in no split",
        "the train file draws on no_such_module, which is in no split",
        "the test file draws on totals, which is in the train split",
        "the test file draws on contact_dedupe, which is in the train split",
    ):
        assert finding in message
    assert "in both splits" not in message
    assert not [source for source in (*_TRAIN_SOURCES, *_TEST_SOURCES) if f"draws on {source}," in message]


def test_every_source_of_a_split_is_accepted_in_its_own_file():
    assert not REFERENCE_MODULES.keys() & SCENARIOS.keys()  # a row names its source by name alone
    splits = {name: owner.split for name, owner in {**REFERENCE_MODULES, **SCENARIOS}.items()}
    train_sources = [name for name, split in splits.items() if split == "train"]
    test_sources = [name for name, split in splits.items() if split == "eval"]
    train = [_task(seed, name) for seed, name in enumerate(train_sources)]
    test = [_task(500 + seed, name) for seed, name in enumerate(test_sources)]
    assert len(train) >= 20 and len(test) >= 14
    require_separated(_rows(train), _rows(test), max_similarity=0.5)


def test_every_finding_is_listed_in_one_error():
    first, probe = _train_tasks()[0], _test_tasks()[0]
    changed = dataclasses.replace(probe, prompt=first.prompt, seed=first.seed)
    with pytest.raises(ValueError) as refused:
        require_separated(_rows(_train_tasks()), _rows([changed]), max_similarity=0.5)
    message = str(refused.value)
    assert f"seed in both splits: {first.seed}" in message and "prompt of test" in message


def test_a_malformed_file_is_refused(subtests):
    rows = _rows(_train_tasks())
    cases = [
        ("empty", [], "the test file holds no row"),
        ("missing column", [{k: v for k, v in row.items() if k != "workspace"} for row in rows[:3]], "'workspace'"),
    ]
    assert cases
    for name, test_rows, reason in cases:
        with subtests.test(name), pytest.raises(ValueError, match=reason):
            require_separated(rows, test_rows, max_similarity=0.5)


def test_near_duplicate_tasks_are_refused_and_prompts_and_files_only_measured(subtests):
    train_tasks = _train_tasks()
    source = train_tasks[2]
    probe = _test_tasks()[0]
    words = len(source.prompt.split())
    # n words give n - 4 shingles; one changed word at an end breaks one of them: n - 5 shared over n - 3.
    near_prompt = _with_words_replaced(source.prompt, [words - 1])
    with subtests.test("a near prompt alone is measured, not refused"):
        separation = require_separated(
            _rows(train_tasks), _rows([dataclasses.replace(probe, prompt=near_prompt)]), max_similarity=0.5
        )
        assert separation.prompts.similarity == pytest.approx((words - 5) / (words - 3))
        assert (separation.prompts.train_name, separation.prompts.test_name) == (source.task_id, probe.task_id)
        # The probe's own files keep the task apart: 35 shared shingles of the prompt's 36 over all of both tasks.
        assert separation.tasks.similarity == pytest.approx(35 / (108 + 108 - 35))
    # A task whose prompt and files are a training task's with one end word changed in each: the prompt (40 words),
    # the module file (60) and the README (20) hold 36 + 56 + 16 = 108 shingles, of which 3 break.
    clone = dataclasses.replace(
        probe,
        prompt=near_prompt,
        workspace={path: _with_words_replaced(text, [0]) for path, text in source.workspace.items()},
    )
    with subtests.test("a near task is refused"):
        with pytest.raises(ValueError, match=f"the tasks train {source.task_id} and test {clone.task_id} .* 0.946"):
            require_separated(_rows(train_tasks), _rows([clone]), max_similarity=0.5)
    with subtests.test("and measured under a looser bound"):
        separation = require_separated(_rows(train_tasks), _rows([clone]), max_similarity=0.95)
        assert separation.tasks.similarity == pytest.approx(105 / 111)
        assert separation.workspace_files.train_name == f"{source.task_id}:{source.module}.py"
        assert separation.workspace_files.similarity == pytest.approx(55 / 57)


def test_an_existing_output_directory_needs_overwrite(tmp_path, monkeypatch):
    train_rows, test_rows = _rows(_train_tasks()), _rows(_test_tasks())
    output = _build(tmp_path, monkeypatch, train_rows, test_rows)
    with pytest.raises(SystemExit, match="pass --overwrite"):
        _build(tmp_path, monkeypatch, train_rows, test_rows[:2])
    assert len(load_from_disk(str(output))["test"]) == len(test_rows)

    _build(tmp_path, monkeypatch, train_rows, test_rows[:2], "--overwrite")
    assert len(load_from_disk(str(output))["test"]) == 2


def test_the_script_refuses_an_overlapping_pair_and_writes_nothing(tmp_path, monkeypatch):
    train_rows = _rows(_train_tasks())
    with pytest.raises(SystemExit, match="seed in both splits"):
        _build(tmp_path, monkeypatch, train_rows, _rows([dataclasses.replace(_test_tasks()[0], seed=0)]))
    assert not (tmp_path / "dataset").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
