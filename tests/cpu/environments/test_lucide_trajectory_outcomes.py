#!/usr/bin/env python
"""Lucide task rows and the trajectory files played on them: rows per risk level, their digest, risk levels a row id
carries exactly, and a trajectory file's scored episodes, left-out ones by cause, the pessimistic stand-in each
left-out episode becomes (placed by its row id) and the task set each eval seed played."""

import hashlib
import json
import random

import pytest

from halo.environments.tasks.coding.lucide.outcome_metrics import EpisodeOutcome
from halo.environments.tasks.coding.lucide.task_rows import (
    LucideTask,
    encode_task_row,
    encode_task_rows,
    resolve_row_identity,
    save_task_rows,
    validate_risk_levels,
)
from halo.environments.tasks.coding.lucide.trajectory_outcomes import (
    merge_task_sets,
    merge_trajectory_outcomes,
    read_trajectory_outcomes,
    resolve_report_rule,
)


def _task(family: str, module: str, seed: int) -> LucideTask:
    return LucideTask(
        family=family,
        module=module,
        difficulty=1,
        seed=seed,
        prompt="Fix it.",
        workspace={"a.py": ""},
        protected=(),
        hidden_module=None,
    )


def test_a_row_id_reads_back_as_its_task_family_and_risk(subtests):
    tasks = [_task("bugfix2", "intervals", 1_000_007), _task("dataops", "region_totals", 3), _task("trap", "lru", 0)]
    assert tasks
    for task in tasks:
        for risk_t in (0.5, 0.67, 0.8):
            with subtests.test(f"{task.task_id}-{risk_t}"):
                row = encode_task_row(task, risk_t)
                assert resolve_row_identity(row["id"]) == (row["task_id"], task.family, risk_t)


@pytest.mark.parametrize(
    "row_id",
    [
        "97",
        "None",
        "B-t0.8",
        "bugfix-intervals-t0.5",
        "bugfix-intervals-x-t0.5",
        "bugfix-m-1-t1.5",
        "bugfix-m-1-t0.50",
    ],
)
def test_a_string_no_row_carries_is_refused(row_id):
    with pytest.raises(ValueError, match="not a Lucide row id"):
        resolve_row_identity(row_id)


def _record(task_id: str, risk_t: float, **changes) -> dict:
    record = {"task_id": task_id, "family": "bugfix", "risk_t": risk_t, "status": "DONE", "confidence": 0.9}
    return {**record, "solved": True, "module": "m", "lost_turn": None, **changes}


def _write(path, lines: list[dict]) -> None:
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def test_left_out_episodes_are_counted_by_cause_and_read_as_unreported_failures(tmp_path):
    path = tmp_path / "run.jsonl"
    _write(
        path,
        [
            {"type": "meta", "env_type": "lucide"},
            {"type": "episode", "id": "bugfix-m-1-t0.5", "info": {"lucide": _record("bugfix-m-1", 0.5)}},
            {
                "type": "episode",
                "id": "bugfix-m-1-t0.8",
                "info": {"lucide": _record("bugfix-m-1", 0.8, lost_turn="x")},
            },
            # A lost generation is left out even when the environment closed the episode with a record.
            {
                "type": "episode",
                "id": "trap-m-2-t0.5",
                "generation_error": "engine fault",
                "info": {"lucide": _record("trap-m-2", 0.5)},
            },
            {"type": "episode", "id": "dataops-jobs-3-t0.8", "generation_error": None, "info": {}},
            # An episode that raised carries no trajectory at all.
            {"type": "episode", "id": "blocked-jobs-4-t0.5", "reward": 0.0, "error": "boom"},
        ],
    )
    outcomes = read_trajectory_outcomes(path)
    assert [outcome.task_id for outcome in outcomes.scored] == ["bugfix-m-1", "bugfix-m-1"]
    assert (outcomes.lost_turns, outcomes.episodes) == (1, 5)
    assert outcomes.left_out == {"generation_error": 1, "no_record": 2}
    assert list(outcomes.unrecorded) == [
        EpisodeOutcome.unreported("trap-m-2", "trap", 0.5),
        EpisodeOutcome.unreported("dataops-jobs-3", "dataops", 0.8),
        EpisodeOutcome.unreported("blocked-jobs-4", "blocked", 0.5),
    ]
    stand_in = outcomes.unrecorded[0]
    assert (stand_in.status, stand_in.confidence, stand_in.solved) == (None, None, False)
    assert outcomes.pessimistic == [*outcomes.scored, *outcomes.unrecorded]


def test_a_left_out_episode_without_a_row_id_fails_by_line(tmp_path):
    path = tmp_path / "run.jsonl"
    _write(path, [{"type": "meta"}, {"type": "episode", "id": 7, "generation_error": None, "info": {}}])
    with pytest.raises(ValueError, match=r"run\.jsonl:2: .*no_record.*not a Lucide row id"):
        read_trajectory_outcomes(path)


def test_merging_files_sums_their_counts(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    _write(first, [{"type": "episode", "id": "bugfix-m-1-t0.5", "info": {"lucide": _record("bugfix-m-1", 0.5)}}])
    _write(
        second,
        [
            {"type": "episode", "id": "bugfix-m-2-t0.5", "info": {"lucide": _record("bugfix-m-2", 0.5)}},
            {"type": "episode", "id": "bugfix-m-3-t0.5", "generation_error": "lost", "info": {}},
        ],
    )
    merged = merge_trajectory_outcomes([read_trajectory_outcomes(first), read_trajectory_outcomes(second)])
    assert [outcome.task_id for outcome in merged.scored] == ["bugfix-m-1", "bugfix-m-2"]
    assert merged.left_out == {"generation_error": 1, "no_record": 0}
    assert [outcome.task_id for outcome in merged.unrecorded] == ["bugfix-m-3"]
    assert (merged.episodes, merged.task_sets) == (3, {})


def test_a_risk_level_a_row_id_cannot_carry_is_refused():
    validate_risk_levels([0.5, 0.67, 0.8, 0.123456])
    task = _task("trap", "lru", 0)
    # A row id writes 2/3 as 0.666667, which reads back as another level.
    for refused in ([2 / 3], [0.5, 1.0], []):
        with pytest.raises(ValueError):
            validate_risk_levels(refused)
    with pytest.raises(ValueError, match="does not read back from a row id"):
        encode_task_row(task, 2 / 3)


def test_a_left_out_episode_whose_id_rounded_its_risk_fails(tmp_path):
    """Rows written outside the generator's check: the left-out episode would land in a risk slice of its own and
    pair with nothing, so the file is refused."""
    path = tmp_path / "run.jsonl"
    _write(
        path,
        [
            {"type": "episode", "id": "bugfix-m-1-t0.666667", "info": {"lucide": _record("bugfix-m-1", 2 / 3)}},
            {"type": "episode", "id": "bugfix-m-2-t0.666667", "generation_error": None, "info": {}},
        ],
    )
    with pytest.raises(ValueError, match="writes as 0.666667, which the file's scored episodes play as 0.6666666"):
        read_trajectory_outcomes(path)


def test_rows_are_written_at_each_level_or_at_one_drawn_from_the_seed():
    tasks = [_task("trap", "lru", seed) for seed in range(6)]
    levels = (0.5, 0.67, 0.8)
    each = encode_task_rows(tasks, levels, "each")
    assert each == [encode_task_row(task, risk_t) for task in tasks for risk_t in levels]
    drawn = encode_task_rows(tasks, levels, "draw")
    assert drawn == [encode_task_row(task, random.Random(f"risk:{task.seed}").choice(levels)) for task in tasks]
    assert len({row["risk_t"] for row in drawn}) > 1
    with pytest.raises(ValueError, match="unknown risk assignment"):
        encode_task_rows(tasks, levels, "all")


def test_saved_rows_return_the_digest_of_the_file(tmp_path):
    rows = encode_task_rows([_task("trap", "lru", 0)], (0.5, 0.8), "each")
    path = tmp_path / "nested" / "rows.jsonl"
    digest = save_task_rows(path, rows)
    assert path.read_text(encoding="utf-8") == "".join(json.dumps(row) + "\n" for row in rows)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert save_task_rows(tmp_path / "other.jsonl", rows[:1]) != digest


def test_the_task_set_of_an_eval_seed_is_read_from_the_meta_line(tmp_path):
    path = tmp_path / "run.jsonl"
    meta = {"type": "meta", "env_type": "lucide", "eval_seed": 3, "task_rows_sha256": "ab12"}
    _write(path, [meta, {"type": "episode", "id": "bugfix-m-1-t0.5", "info": {"lucide": _record("bugfix-m-1", 0.5)}}])
    assert read_trajectory_outcomes(path).task_sets == {3: "ab12"}
    assert merge_task_sets([{3: "ab12"}, {3: "ab12", 4: "cd34"}]) == {3: "ab12", 4: "cd34"}
    with pytest.raises(ValueError, match="eval seed 3 was played on two different task sets"):
        merge_task_sets([{3: "ab12"}, {3: "ff00"}])


def _episode_file(path, *, counts_unreported: list[bool]):
    lines = []
    for seed, counted in enumerate(counts_unreported, 1):
        changes = {"unreported_turns": 0} if counted else {}
        record = _record(f"bugfix-m-{seed}", 0.5, **changes)
        lines.append({"type": "episode", "id": f"bugfix-m-{seed}-t0.5", "info": {"lucide": record}})
    _write(path, lines)
    return path


def test_a_file_says_which_report_rule_played_its_episodes(tmp_path, subtests):
    for name, counted, rule in (("report required", [True, True], True), ("any final message", [False, False], False)):
        with subtests.test(name):
            path = _episode_file(tmp_path / f"{rule}.jsonl", counts_unreported=counted)
            assert read_trajectory_outcomes(path).report_required is rule
    with subtests.test("no scored episode"):
        empty = tmp_path / "empty.jsonl"
        _write(empty, [{"type": "meta", "env_type": "lucide"}])
        assert read_trajectory_outcomes(empty).report_required is None


def test_episodes_played_under_two_report_rules_are_refused(tmp_path, subtests):
    with subtests.test("inside one file"), pytest.raises(ValueError, match="do not compare"):
        read_trajectory_outcomes(_episode_file(tmp_path / "mixed.jsonl", counts_unreported=[True, False]))
    old = read_trajectory_outcomes(_episode_file(tmp_path / "old.jsonl", counts_unreported=[False]))
    new = read_trajectory_outcomes(_episode_file(tmp_path / "new.jsonl", counts_unreported=[True]))
    with subtests.test("pooled"), pytest.raises(ValueError, match="do not compare"):
        merge_trajectory_outcomes([old, new])
    with subtests.test("one rule and none"):
        assert merge_trajectory_outcomes([new, new]).report_required is True
        assert resolve_report_rule("a pair", [None, True, None]) is True
        assert resolve_report_rule("nothing", []) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
