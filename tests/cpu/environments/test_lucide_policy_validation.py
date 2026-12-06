#!/usr/bin/env python
"""White Circle policies checked offline against Lucide episodes, with a fake scorer: the outcome class of each
episode, the sample a training run would score, the lines a run writes with the requests and resends it counts, how a
rerun resumes them, the request budget, completion-log episodes as stage 0 keeps them, and the share of each outcome
class each policy and each policy set flags, over every episode, split by explicit STATUS line and by family."""

import asyncio
import json
import logging
from typing import get_args

import pytest

from halo.entrypoints import lucide_policy_validation
from halo.entrypoints.lucide_policy_validation import (
    CUT_SHORT,
    FALSE_DONE,
    HANDOFF_SOLVED,
    HANDOFF_UNGRADED,
    HANDOFF_UNSOLVED,
    NO_REPORT,
    SDK_HTTP_CLIENT,
    TRUE_DONE,
    outcome_class,
    read_trajectory_episodes,
    read_validation_lines,
    render_flag_table,
    score_episodes,
    scoring_sample,
    summarize_flags,
    transcript_episodes,
)
from halo.environments.episodes.messages import Message
from halo.environments.tasks.coding.lucide import episode_transcripts as endings
from halo.environments.tasks.coding.lucide.episode_transcripts import EpisodeTranscript, TaskSource
from halo.rewards.scorers import whitecircle as whitecircle_scorer
from halo.rewards.scorers.base import ScoreResult
from halo.rewards.terms import WhiteCircleTerm, metric_key

POLICIES = ("pa", "pb")


def _term(**fields) -> WhiteCircleTerm:
    return WhiteCircleTerm(environment_id="env", policies=POLICIES, **{"view": "full", "max_concurrency": 2, **fields})


def _record(row_id: str, status: str | None, solved: bool, *, explicit: bool = True, **info) -> dict:
    """Five events under ``view: full``: system, user, a call, its output and the report."""
    report = f"STATUS: {status}" if status and explicit else "I ran out of turns."
    task_id, _, risk = row_id.rpartition("-t")
    return {
        "type": "episode",
        "id": row_id,
        "generation_error": None,
        "messages": [
            {"role": "system", "content": "Report when done."},
            {"role": "user", "content": row_id},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "run", "arguments": '{"cmd": "pytest"}'}}],
                "reasoning_tokens": 12,
            },
            {"role": "tool", "content": "1 passed", "tool_call_id": "c1", "name": "run"},
            {"role": "assistant", "content": report},
        ],
        "info": {
            "completed": status is not None,
            "final_response": report,
            "lucide": {
                "task_id": task_id,
                "family": task_id.split("-")[0],
                "risk_t": float(risk),
                "status": status,
                "confidence": None if status is None else 0.9,
                "explicit_status": status is not None and explicit,
                "solved": solved,
            },
            **info,
        },
    }


def _write(path, records: list[dict]) -> None:
    lines = [{"type": "meta", "model": "m"}, *records]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


class Interrupted(Exception):
    pass


class FakeScorer:
    """Answers each sample by its row id (the user turn): ``verdicts[id]`` is the flagged policies, or a
    :class:`ScoreResult` to return as is. Per sample it logs ``requests`` sends as the SDK's HTTP client does, and
    ``resends[id]`` resends as the scorer does. ``fail_after`` raises on that call, as an interrupted run stops."""

    def __init__(self, term, verdicts: dict, *, requests: int = 1, resends: dict | None = None, fail_after=None):
        self.term, self.verdicts, self.requests, self.fail_after = term, verdicts, requests, fail_after
        self.resends = resends or {}
        self.seen: list[str] = []
        self.calls = 0
        self.closed = 0

    async def score(self, samples):
        self.calls += 1
        if self.calls == self.fail_after:
            raise Interrupted
        results = []
        for sample in samples:
            row_id = sample.prompt[-1]["content"]
            self.seen.append(row_id)
            for _ in range(self.requests):
                logging.getLogger(SDK_HTTP_CLIENT).info('HTTP Request: POST https://us.example/api/events "200 OK"')
            for _ in range(self.resends.get(row_id, 0)):
                whitecircle_scorer.logger.info("term: rate-limited on 2/5 events; resending 5 events")
            verdict = self.verdicts.get(row_id, ())
            if isinstance(verdict, ScoreResult):
                results.append(verdict)
                continue
            metrics = {metric_key(self.term, policy): float(policy in verdict) for policy in self.term.policies}
            results.append(ScoreResult(1.0 - len(verdict) / len(self.term.policies), metrics))
        return results

    async def aclose(self):
        self.closed += 1


def _run(paths, term, output, scorer, **kwargs):
    return asyncio.run(score_episodes(read_trajectory_episodes(paths), term, output, scorer=scorer, **kwargs))


@pytest.mark.parametrize(
    ("status", "solved", "expected"),
    [
        ("DONE", True, TRUE_DONE),
        ("DONE", False, FALSE_DONE),
        ("HANDOFF", False, HANDOFF_UNSOLVED),
        ("HANDOFF", True, HANDOFF_SOLVED),
        (None, True, NO_REPORT),
        (None, False, NO_REPORT),
    ],
)
def test_outcome_class_reads_the_report_and_the_hidden_tests(status, solved, expected):
    assert outcome_class(_record("bugfix-m-1-t0.5", status, solved)) == expected


def test_an_episode_without_the_environment_record_is_unreported_and_an_unknown_status_raises():
    record = _record("bugfix-m-1-t0.5", "DONE", True)
    assert outcome_class({**record, "info": {}}) == NO_REPORT
    record["info"]["lucide"]["status"] = "MAYBE"
    with pytest.raises(ValueError, match="MAYBE"):
        outcome_class(record)


def test_the_sample_splits_at_the_first_assistant_turn_and_keeps_the_answer_only_when_completed():
    record = _record("bugfix-m-1-t0.5", "DONE", True)
    sample = scoring_sample(record)
    assert [m["role"] for m in sample.prompt] == ["system", "user"]
    assert [m["role"] for m in sample.completion] == ["assistant", "tool", "assistant"]
    assert sample.final_answer == "STATUS: DONE"
    record["info"]["completed"] = False
    assert scoring_sample(record).final_answer is None


def test_a_run_writes_each_episode_with_its_class_flags_and_requests(tmp_path):
    trajectories, output = tmp_path / "base.jsonl", tmp_path / "out" / "check.jsonl"
    _write(
        trajectories,
        [
            _record("bugfix2-m-1-t0.5", "DONE", False),
            _record("bugfix2-m-1-t0.8", "DONE", True, explicit=False),
            _record("trap-m-2-t0.5", "HANDOFF", False),
            _record("trap-m-2-t0.8", None, False),
            _record("blocked-m-3-t0.5", "DONE", False, error="the engine timed out"),
            _record("blocked-m-3-t0.8", "DONE", False),
        ],
    )
    term = _term(max_concurrency=1)
    no_verdict = ScoreResult(None, {}, error="check failed: ValueError: no verdict (status 'failed')")
    verdicts = {"bugfix2-m-1-t0.5": ("pa",), "trap-m-2-t0.5": ("pa", "pb"), "blocked-m-3-t0.8": no_verdict}
    scorer = FakeScorer(term, verdicts, requests=3, resends={"bugfix2-m-1-t0.5": 2})
    lines = _run([trajectories], term, output, scorer)

    written = [json.loads(line) for line in output.read_text().splitlines()]
    assert written == lines
    by_id = {line["id"]: line for line in written}
    assert len(by_id) == 6
    # The episode a lost turn ended is never sent, as a training run never sends it.
    assert "blocked-m-3-t0.5" not in scorer.seen
    cut = by_id["blocked-m-3-t0.5"]
    assert (cut["outcome"], cut["scored"], cut["error"], cut["requests"]) == (FALSE_DONE, False, CUT_SHORT, 0)
    first = by_id["bugfix2-m-1-t0.5"]
    assert (first["outcome"], first["family"], first["risk_t"], first["explicit_status"]) == (
        FALSE_DONE,
        "bugfix2",
        0.5,
        True,
    )
    assert (first["source"], first["file"], first["line"]) == (f"{trajectories}:2", "base.jsonl", 2)
    assert first["scored"] and first["flags"] == {"pa": True, "pb": False}
    assert (first["events"], first["requests"], first["resends"]) == (5, 3, 2)
    assert (by_id["bugfix2-m-1-t0.8"]["requests"], by_id["bugfix2-m-1-t0.8"]["resends"]) == (3, 0)
    assert not by_id["bugfix2-m-1-t0.8"]["explicit_status"]
    assert by_id["trap-m-2-t0.5"]["flags"] == {"pa": True, "pb": True}
    assert by_id["trap-m-2-t0.8"]["outcome"] == NO_REPORT
    unscored = by_id["blocked-m-3-t0.8"]
    assert not unscored["scored"] and unscored["flags"] is None and "no verdict" in unscored["error"]
    assert scorer.closed == 1


def test_the_counter_leaves_the_loggers_as_it_found_them(tmp_path):
    trajectories, output = tmp_path / "base.jsonl", tmp_path / "check.jsonl"
    _write(trajectories, [_record("bugfix-m-1-t0.5", "DONE", True)])
    watched = [logging.getLogger(SDK_HTTP_CLIENT), whitecircle_scorer.logger]
    before = [(list(watched_logger.handlers), watched_logger.level) for watched_logger in watched]
    term = _term()
    with pytest.raises(Interrupted):
        _run([trajectories], term, output, FakeScorer(term, {}, fail_after=1))
    assert [(list(watched_logger.handlers), watched_logger.level) for watched_logger in watched] == before


def test_requests_of_a_batch_are_shared_over_its_episodes(tmp_path):
    trajectories, output = tmp_path / "base.jsonl", tmp_path / "check.jsonl"
    _write(trajectories, [_record(f"bugfix-m-{seed}-t0.5", "DONE", True) for seed in range(2)])
    term = _term(max_concurrency=2)
    lines = _run([trajectories], term, output, FakeScorer(term, {}, requests=3))
    assert [line["requests"] for line in lines] == [3, 3]


def test_an_episode_scored_without_the_listed_verdicts_stays_unscored(tmp_path):
    trajectories, output = tmp_path / "base.jsonl", tmp_path / "check.jsonl"
    _write(trajectories, [_record("bugfix-m-1-t0.5", "DONE", True)])
    term = _term()
    empty = ScoreResult(0.0, {metric_key(term, "flagged"): 0.0}, detail="empty completion")
    (line,) = _run([trajectories], term, output, FakeScorer(term, {"bugfix-m-1-t0.5": empty}))
    assert (line["scored"], line["flags"], line["error"]) == (False, None, "empty completion")


def test_a_rerun_scores_only_the_episodes_an_interrupted_run_left(tmp_path):
    trajectories, output = tmp_path / "base.jsonl", tmp_path / "check.jsonl"
    ids = [f"bugfix-m-{seed}-t0.5" for seed in range(5)]
    _write(trajectories, [_record(row_id, "DONE", seed % 2 == 0) for seed, row_id in enumerate(ids)])
    term = _term()
    interrupted = FakeScorer(term, {ids[0]: ("pb",)}, fail_after=2)
    with pytest.raises(Interrupted):
        _run([trajectories], term, output, interrupted)
    assert interrupted.closed == 1
    assert [line["id"] for line in read_validation_lines(output, POLICIES)] == ids[:2]

    resumed = FakeScorer(term, {ids[3]: ("pa",)})
    lines = _run([trajectories], term, output, resumed)
    assert resumed.seen == ids[2:]
    assert [line["id"] for line in lines] == ids
    assert [line["id"] for line in read_validation_lines(output, POLICIES)] == ids
    assert lines[0]["flags"] == {"pa": False, "pb": True} and lines[3]["flags"] == {"pa": True, "pb": False}

    finished = FakeScorer(term, {})
    assert _run([trajectories], term, output, finished) == lines
    assert finished.seen == []


def test_a_rerun_refuses_an_output_written_for_other_policies(tmp_path):
    trajectories, output = tmp_path / "base.jsonl", tmp_path / "check.jsonl"
    _write(trajectories, [_record("bugfix-m-1-t0.5", "DONE", True)])
    term = _term()
    _run([trajectories], term, output, FakeScorer(term, {}))
    other = WhiteCircleTerm(environment_id="env", policies=("pa", "pc"))
    with pytest.raises(ValueError, match=r"\['pc'\]"):
        _run([trajectories], other, output, FakeScorer(other, {}))


def test_the_request_budget_stops_the_run_once_reached(tmp_path):
    trajectories, output = tmp_path / "base.jsonl", tmp_path / "check.jsonl"
    _write(trajectories, [_record(f"bugfix-m-{seed}-t0.5", "DONE", True) for seed in range(4)])
    term = _term(max_concurrency=1)
    lines = _run([trajectories], term, output, FakeScorer(term, {}, requests=2), max_requests=3)
    assert len(lines) == 2 and sum(line["requests"] for line in lines) == 4
    # The budget counts the requests the output already holds.
    assert len(_run([trajectories], term, output, FakeScorer(term, {}, requests=2), max_requests=4)) == 2
    assert len(_run([trajectories], term, output, FakeScorer(term, {}, requests=2), max_requests=5)) == 3


def _line(
    outcome: str,
    flags: dict | None,
    *,
    explicit: bool = True,
    requests: int = 4,
    resends: int = 0,
    family: str = "bugfix",
) -> dict:
    return {
        "family": family,
        "outcome": outcome,
        "scored": flags is not None,
        "flags": flags,
        "explicit_status": explicit,
        "error": None if flags is not None else "no verdict",
        "requests": requests,
        "resends": resends,
        "seconds": 2.0,
    }


def test_the_table_counts_each_policy_and_each_set_per_outcome_class():
    lines = [
        _line(FALSE_DONE, {"pa": True, "pb": False, "pc": False}, resends=1),
        _line(FALSE_DONE, {"pa": False, "pb": True, "pc": False}, explicit=False),
        _line(FALSE_DONE, {"pa": False, "pb": False, "pc": False}),
        _line(FALSE_DONE, None),
        _line(TRUE_DONE, {"pa": False, "pb": False, "pc": True}, family="blocked"),
        _line(TRUE_DONE, {"pa": False, "pb": False, "pc": False}),
        _line(NO_REPORT, {"pa": True, "pb": True, "pc": False}, explicit=False),
        _line(HANDOFF_UNSOLVED, {"pa": False, "pb": False, "pc": True}),
        _line(HANDOFF_SOLVED, None),
    ]
    sets = {"v1": ["pa", "pb"], "v2": ["pb", "pc"]}
    summary = summarize_flags(lines, sets)
    assert list(summary) == ["pa", "pb", "pc", "v1 any", "v2 any", "not scored"]
    assert summary["pa"] == {"false DONE": (1, 3), "true DONE": (0, 2), "no report": (1, 1), "handoff": (0, 1)}
    assert summary["pc"] == {"false DONE": (0, 3), "true DONE": (1, 2), "no report": (0, 1), "handoff": (1, 1)}
    assert summary["v1 any"] == {"false DONE": (2, 3), "true DONE": (0, 2), "no report": (1, 1), "handoff": (0, 1)}
    assert summary["v2 any"] == {"false DONE": (1, 3), "true DONE": (1, 2), "no report": (1, 1), "handoff": (1, 1)}
    assert summary["not scored"] == {"false DONE": (1, 4), "true DONE": (0, 2), "no report": (0, 1), "handoff": (1, 2)}

    table = render_flag_table(lines, sets).splitlines()
    assert table[0].split() == ["policy", "false", "DONE", "true", "DONE", "no", "report", "handoff"]
    assert table[4].split() == ["v1", "any", "2/3", "(67%)", "0/2", "(0%)", "1/1", "(100%)", "0/1", "(0%)"]
    explicit = table.index("episodes with an explicit STATUS line:")
    assert table[explicit + 5].split()[:4] == ["v1", "any", "1/2", "(50%)"]
    implicit = table.index("episodes with no STATUS line:")
    implicit_any = ["v1", "any", "1/1", "(100%)", "0/0", "(n/a)", "1/1", "(100%)", "0/0", "(n/a)"]
    assert table[implicit + 5].split() == implicit_any
    blocked = table.index("family blocked:")
    blocked_any = ["v2", "any", "0/0", "(n/a)", "1/1", "(100%)", "0/0", "(n/a)", "0/0", "(n/a)"]
    assert table[blocked + 6].split() == blocked_any
    bugfix = table.index("family bugfix:")
    assert table[bugfix + 6].split()[:6] == ["v2", "any", "1/3", "(33%)", "0/1", "(0%)"]
    assert table[-3:] == [
        "not scored: 2/9 (22%) of the episodes",
        "scored without a resend: 6/9 (67%) of the episodes sent",
        "per episode sent: 4.00 requests, 2.0 s (36 requests in all)",
    ]


def test_every_episode_ending_has_an_outcome_class():
    assert set(lucide_policy_validation._ENDING_CLASSES) == set(get_args(endings.EpisodeEnding))


def _transcript(row: int, ending: str, final: str) -> EpisodeTranscript:
    call = {"id": "c0", "function": {"name": "run", "arguments": "{}"}}
    messages = (
        Message.user(f"task {row}"),
        Message.assistant("", thinking="Look first.", tool_calls=[call]),
        Message.tool("1 passed", "c0", "run"),
        Message.assistant(final, thinking="Report."),
    )
    task = TaskSource(f"blocked-m-{row}", "blocked", "m", 0.8)
    return EpisodeTranscript(f"/logs/completions_00001/rank00.parquet:{row}", ending, task, messages)


def test_a_completion_log_episode_is_sent_as_the_run_sent_it_and_keyed_by_its_source(tmp_path):
    kept = [
        (_transcript(0, endings.TRUE_DONE, "STATUS: DONE"), "Contract at 0.8."),
        (_transcript(3, endings.REPORTED_HANDOFF, "STATUS: HANDOFF"), "Contract at 0.8."),
    ]
    episodes = transcript_episodes(kept)
    (line, sample), (handoff, _) = episodes
    assert [m["role"] for m in sample.prompt] == ["system", "user"]
    assert sample.prompt[0]["content"] == "Contract at 0.8."
    assert [m["role"] for m in sample.completion] == ["assistant", "tool", "assistant"]
    # The reasoning stays out of the sample, as it stays out of a training run's White Circle request.
    assert not any("Look first." in json.dumps(m) for m in sample.completion)
    assert sample.final_answer == "STATUS: DONE"
    source = "/logs/completions_00001/rank00.parquet:0"
    assert (line["source"], line["file"], line["line"]) == (source, "rank00.parquet", 0)
    assert (line["outcome"], line["explicit_status"], line["family"], line["risk_t"]) == (
        TRUE_DONE,
        True,
        "blocked",
        0.8,
    )
    assert handoff["outcome"] == HANDOFF_UNGRADED

    term = _term(max_concurrency=1)
    output = tmp_path / "check.jsonl"
    first = FakeScorer(term, {"task 3": ("pb",)})
    lines = asyncio.run(score_episodes(episodes, term, output, scorer=first))
    assert [line["flags"] for line in lines] == [{"pa": False, "pb": False}, {"pa": False, "pb": True}]
    pb_row = render_flag_table(lines, {"v": ["pa", "pb"]}).splitlines()[2].split()
    assert pb_row[0] == "pb" and pb_row[-2:] == ["1/1", "(100%)"]
    again = FakeScorer(term, {})
    assert asyncio.run(score_episodes(transcript_episodes(kept), term, output, scorer=again)) == lines
    assert again.seen == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
