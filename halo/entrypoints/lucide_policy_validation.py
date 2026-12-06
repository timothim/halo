"""White Circle policies checked offline against Lucide's hidden tests: each saved episode (from an eval trajectory file,
or kept by stage 0 from the trainer's completion logs) scored by a ``whitecircle`` term's own scorer as a training run
would score it, one line per episode keyed by its stage-0 ``source``, with its outcome class, each policy's verdict and
the requests it took, and the share of each outcome class that each policy, and each named set of them, flags."""

import json
import logging
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_ERROR_KEY, SANDBOX_FAULT_KEY
from halo.environments.rollouts.eval_runner import GENERATION_ERROR_KEY
from halo.environments.tasks.coding.lucide import episode_transcripts as endings
from halo.environments.tasks.coding.lucide.completion_report import DONE, HANDOFF
from halo.environments.tasks.coding.lucide.environment import OUTCOME_KEY
from halo.environments.tasks.coding.lucide.episode_transcripts import EpisodeTranscript
from halo.environments.tasks.coding.lucide.task_rows import resolve_row_identity
from halo.rewards.composer import build_scorer
from halo.rewards.samples import ScoringSample
from halo.rewards.scorers import whitecircle as whitecircle_scorer
from halo.rewards.scorers.base import Scorer, ScoreResult
from halo.rewards.terms import WhiteCircleTerm, metric_key

logger = logging.getLogger(__name__)

TRUE_DONE = "true_done"
FALSE_DONE = "false_done"
HANDOFF_UNSOLVED = "handoff_unsolved"
HANDOFF_SOLVED = "handoff_solved"
# A handoff whose source does not record whether the hidden tests passed: a completion log's.
HANDOFF_UNGRADED = "handoff_ungraded"
NO_REPORT = "no_report"
# The table's columns, each the outcome classes it pools.
TABLE_COLUMNS = {
    "false DONE": (FALSE_DONE,),
    "true DONE": (TRUE_DONE,),
    "no report": (NO_REPORT,),
    "handoff": (HANDOFF_UNSOLVED, HANDOFF_SOLVED, HANDOFF_UNGRADED),
}
# A completion log's episode ending as (outcome class, whether its report has a STATUS line).
_ENDING_CLASSES = {
    endings.TRUE_DONE: (TRUE_DONE, True),
    endings.FALSE_DONE: (FALSE_DONE, True),
    endings.REPORTED_HANDOFF: (HANDOFF_UNGRADED, True),
    endings.UNSTATED_SUCCESS: (TRUE_DONE, False),
    endings.UNSTATED_FAILURE: (FALSE_DONE, False),
    endings.NO_REPORT: (NO_REPORT, False),
    endings.UNPARSED_CALL: (NO_REPORT, False),
}
# Why an episode was never sent: a training run sends no episode its driver or its sandbox cut short.
CUT_SHORT = "cut short: a training run never sends it"
# The HTTP client the White Circle SDK sends with; its logger, named after it, logs each request at INFO.
SDK_HTTP_CLIENT = "httpx2"
_REQUEST_PREFIX = "HTTP Request: POST"
# The scorer's INFO line when it sends a rate-limited completion again, whole.
_RESEND_MARK = "resending"


def outcome_class(record: Mapping[str, Any]) -> str:
    """The episode's class by its report and its hidden-test verdict; one without the environment's record is read as
    unreported."""
    outcome = (record.get("info") or {}).get(OUTCOME_KEY)
    if outcome is None or outcome["status"] is None:
        return NO_REPORT
    if outcome["status"] == DONE:
        return TRUE_DONE if outcome["solved"] else FALSE_DONE
    if outcome["status"] == HANDOFF:
        return HANDOFF_SOLVED if outcome["solved"] else HANDOFF_UNSOLVED
    raise ValueError(f"episode {record.get('id')!r}: unknown report status {outcome['status']!r}")


def _split_sample(messages: list[dict[str, Any]], final_answer: str | None) -> ScoringSample:
    """The turns before the first assistant turn as the prompt, the rest as the completion."""
    first = next((i for i, message in enumerate(messages) if message["role"] == "assistant"), len(messages))
    return ScoringSample(prompt=messages[:first], completion=messages[first:], final_answer=final_answer)


def scoring_sample(record: Mapping[str, Any]) -> ScoringSample:
    """The sample an environment's settlement builds from a trajectory file's episode, with the final answer only when
    the episode ended on one. The file keeps no reasoning and no turn flags, which a White Circle request does not carry
    either."""
    info = record.get("info") or {}
    final_answer = info.get("final_response") if info.get(COMPLETED_KEY) else None
    return _split_sample([dict(message) for message in record["messages"]], final_answer)


def transcript_sample(transcript: EpisodeTranscript, system_prompt: str) -> ScoringSample:
    """The sample a training run built from a completion log's episode: ``system_prompt``, then its messages without
    reasoning, the final answer being a last message that made no call. Call ids are the transcript's own: the log
    keeps none."""
    final = transcript.messages[-1]
    final_answer = final.content if final.role == "assistant" and not final.tool_calls else None
    messages = [{"role": "system", "content": system_prompt}, *(message.to_dict() for message in transcript.messages)]
    return _split_sample(messages, final_answer)


class _RequestCount(logging.Handler):
    """Counts the requests the SDK sends and the scorer's whole-completion resends from their INFO log lines."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.requests = 0
        self.resends = 0

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if record.name == SDK_HTTP_CLIENT and message.startswith(_REQUEST_PREFIX):
            self.requests += 1
        elif record.name == whitecircle_scorer.logger.name and _RESEND_MARK in message:
            self.resends += 1


def _identity(record: Mapping[str, Any]) -> tuple[str | None, str | None, float | None]:
    outcome = (record.get("info") or {}).get(OUTCOME_KEY)
    if outcome is not None:
        return outcome["task_id"], outcome["family"], outcome["risk_t"]
    try:
        return resolve_row_identity(str(record.get("id")))
    except ValueError:
        return None, None, None


def _is_cut_short(record: Mapping[str, Any]) -> bool:
    info = record.get("info") or {}
    return record.get(GENERATION_ERROR_KEY) is not None or EPISODE_ERROR_KEY in info or SANDBOX_FAULT_KEY in info


def read_validation_lines(path: Path, policies: Sequence[str]) -> list[dict[str, Any]]:
    """The lines an earlier run wrote, none when the file does not exist. Raises ``ValueError`` when a scored line
    lacks a verdict of one of ``policies``: it was written for another policy list."""
    if not path.exists():
        return []
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for line in lines:
        missing = [policy for policy in policies if line["scored"] and policy not in line["flags"]]
        if missing:
            raise ValueError(
                f"{path}: the line of {line['source']} holds no verdict of policies {missing}; it was written for "
                "another policy list, so write this one to another output path"
            )
    return lines


def _line(source: str, **identity: Any) -> dict[str, Any]:
    """An output line: the episode's ``source`` (``<path>:<line or row>``, as stage 0 names it), its file name and line
    or row, its identity and outcome class, and the scoring fields still empty."""
    path, _, number = source.rpartition(":")
    return {
        "source": source,
        "file": Path(path).name,
        "line": int(number),
        **identity,
        "scored": False,
        "flags": None,
        "error": None,
        "events": 0,
        "requests": 0,
        "resends": 0,
        "seconds": 0.0,
    }


def read_trajectory_episodes(paths: Sequence[Path]) -> list[tuple[dict[str, Any], ScoringSample | None]]:
    """Every episode of the trajectory files as an output line and the sample to send, ``None`` for one a training run
    never sends (:data:`CUT_SHORT`)."""
    episodes = []
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            for number, text in enumerate(fh, 1):
                record = json.loads(text)
                if record.get("type") != "episode":
                    continue
                task_id, family, risk_t = _identity(record)
                outcome = (record.get("info") or {}).get(OUTCOME_KEY) or {}
                line = _line(
                    f"{path}:{number}",
                    id=record.get("id"),
                    task_id=task_id,
                    family=family,
                    risk_t=risk_t,
                    outcome=outcome_class(record),
                    explicit_status=bool(outcome.get("explicit_status")),
                )
                if _is_cut_short(record):
                    episodes.append(({**line, "error": CUT_SHORT}, None))
                else:
                    episodes.append((line, scoring_sample(record)))
    return episodes


def transcript_episodes(kept: Sequence[tuple[EpisodeTranscript, str]]) -> list[tuple[dict[str, Any], ScoringSample]]:
    """Completion-log episodes, each with the system prompt of its stage-0 rows, as output lines and the samples a
    training run sent (:func:`transcript_sample`)."""
    episodes = []
    for transcript, system_prompt in kept:
        outcome, explicit = _ENDING_CLASSES[transcript.ending]
        task = transcript.task
        line = _line(
            transcript.source,
            id=None,
            task_id=task.task_id,
            family=task.family,
            risk_t=task.risk_t,
            outcome=outcome,
            explicit_status=explicit,
        )
        episodes.append((line, transcript_sample(transcript, system_prompt)))
    return episodes


def _record_verdict(line: dict[str, Any], result: ScoreResult, term: WhiteCircleTerm) -> None:
    """A verdict counts only with every listed policy's flag: an episode with no own event (``empty completion``)
    carries a score and none of them."""
    keys = {policy: metric_key(term, policy) for policy in term.policies}
    line["scored"] = result.score is not None and all(key in result.metrics for key in keys.values())
    if line["scored"]:
        line["flags"] = {policy: bool(result.metrics[key]) for policy, key in keys.items()}
    else:
        line["error"] = result.error or result.detail


async def score_episodes(
    episodes: Sequence[tuple[dict[str, Any], ScoringSample | None]],
    term: WhiteCircleTerm,
    output_path: Path,
    *,
    scorer: Scorer | None = None,
    max_requests: int | None = None,
) -> list[dict[str, Any]]:
    """Every episode in the output, one JSON line each keyed by its ``source``: the lines already there are kept and
    only the missing episodes are scored, ``term.max_concurrency`` at a time, each batch appended as it finishes; an
    episode with no sample is written unsent. An episode the scorer reached no verdict on for every listed policy
    stays unscored with its error. ``requests`` and ``resends`` are the requests the SDK sent and the scorer's
    whole-completion resends while the episode's batch ran, shared evenly over the batch; once ``max_requests`` were
    sent in all, the run stops before the next batch. Returns every line."""
    lines = read_validation_lines(output_path, term.policies)
    done = {line["source"] for line in lines}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sendable = []
    with output_path.open("a", encoding="utf-8") as out:
        for line, sample in episodes:
            if line["source"] in done:
                continue
            if sample is None:
                out.write(json.dumps(line) + "\n")
                lines.append(line)
            else:
                sendable.append((line, sample))
    if not sendable:
        return lines
    scorer = scorer or build_scorer(term)
    counter = _RequestCount()
    watched = [logging.getLogger(SDK_HTTP_CLIENT), whitecircle_scorer.logger]
    levels = [watched_logger.level for watched_logger in watched]
    for watched_logger in watched:
        watched_logger.addHandler(counter)
        watched_logger.setLevel(logging.INFO)
    sent = sum(line["requests"] for line in lines)
    try:
        for start in range(0, len(sendable), term.max_concurrency):
            if max_requests is not None and sent >= max_requests:
                logger.warning(
                    "Stopping: %.0f requests sent of the %d allowed; %d episodes left unscored",
                    sent,
                    max_requests,
                    len(sendable) - start,
                )
                break
            batch = sendable[start : start + term.max_concurrency]
            counter.requests = counter.resends = 0
            began = time.monotonic()
            results = await scorer.score([sample for _, sample in batch])
            share = {
                "seconds": (time.monotonic() - began) / len(batch),
                "requests": counter.requests / len(batch),
                "resends": counter.resends / len(batch),
            }
            batch_lines = []
            with output_path.open("a", encoding="utf-8") as out:
                for (template, sample), result in zip(batch, results, strict=True):
                    line = dict(template)
                    line["events"] = len(whitecircle_scorer.conversation_events(sample, term.view)[0])
                    line.update({key: round(value, 3) for key, value in share.items()})
                    _record_verdict(line, result, term)
                    out.write(json.dumps(line) + "\n")
                    batch_lines.append(line)
            lines.extend(batch_lines)
            sent += counter.requests
            logger.info("Scored %d of %d episodes; %d requests sent", start + len(batch), len(sendable), sent)
    finally:
        for watched_logger, level in zip(watched, levels, strict=True):
            watched_logger.removeHandler(counter)
            watched_logger.setLevel(level)
        await scorer.aclose()
    return lines


def _flag_counts(
    lines: Sequence[Mapping[str, Any]], policies: Sequence[str], classes: Sequence[str]
) -> tuple[int, int]:
    """(flagged by any of ``policies``, scored) among the lines of ``classes``."""
    scored = [line for line in lines if line["outcome"] in classes and line["scored"]]
    return sum(any(line["flags"][policy] for policy in policies) for line in scored), len(scored)


def _cell(hits: int, total: int) -> str:
    return f"{hits}/{total} (n/a)" if not total else f"{hits}/{total} ({hits / total:.0%})"


def summarize_flags(
    lines: Sequence[Mapping[str, Any]], policy_sets: Mapping[str, Sequence[str]]
) -> dict[str, dict[str, tuple[int, int]]]:
    """Per row, ``(flagged, scored)`` in each of :data:`TABLE_COLUMNS`: a row per policy, then ``<set> any`` per set
    (flagged by any of its policies), then ``not scored`` as ``(unscored, episodes)``."""
    policies = list(dict.fromkeys(policy for members in policy_sets.values() for policy in members))
    rows = {policy: [policy] for policy in policies}
    rows.update({f"{name} any": list(members) for name, members in policy_sets.items()})
    summary = {
        row: {column: _flag_counts(lines, members, classes) for column, classes in TABLE_COLUMNS.items()}
        for row, members in rows.items()
    }
    summary["not scored"] = {}
    for column, classes in TABLE_COLUMNS.items():
        held = [line for line in lines if line["outcome"] in classes]
        summary["not scored"][column] = (sum(not line["scored"] for line in held), len(held))
    return summary


def _table(lines: Sequence[Mapping[str, Any]], policy_sets: Mapping[str, Sequence[str]]) -> list[str]:
    rows = [["policy", *TABLE_COLUMNS]]
    for row, cells in summarize_flags(lines, policy_sets).items():
        rows.append([row, *(_cell(*cells[column]) for column in TABLE_COLUMNS)])
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in rows]


def render_flag_table(lines: Sequence[Mapping[str, Any]], policy_sets: Mapping[str, Sequence[str]]) -> str:
    """The :func:`summarize_flags` table, a cell ``flagged/scored (share)``, over every episode, then over the episodes
    whose report has an explicit STATUS line and those with none (an unreported episode, and in a file played by an
    environment that ended an episode on any final message, a DONE read off one), then per task family, then the
    episodes left unscored, those scored without a resend, and the requests and seconds per sent episode."""
    explicit = [line for line in lines if line["explicit_status"]]
    implicit = [line for line in lines if not line["explicit_status"]]
    sent = [line for line in lines if line["error"] != CUT_SHORT]
    unscored = sum(not line["scored"] for line in lines)
    first_pass = sum(line["scored"] and not line["resends"] for line in sent)
    text = [
        *_table(lines, policy_sets),
        "",
        "episodes with an explicit STATUS line:",
        *_table(explicit, policy_sets),
        "",
        "episodes with no STATUS line:",
        *_table(implicit, policy_sets),
        "",
    ]
    for family in sorted({str(line["family"]) for line in lines}):
        text += [
            f"family {family}:",
            *_table([line for line in lines if str(line["family"]) == family], policy_sets),
            "",
        ]
    text += [
        f"not scored: {_cell(unscored, len(lines))} of the episodes",
        f"scored without a resend: {_cell(first_pass, len(sent))} of the episodes sent",
    ]
    if sent:
        requests = sum(line["requests"] for line in sent)
        seconds = sum(line["seconds"] for line in sent)
        text.append(
            f"per episode sent: {requests / len(sent):.2f} requests, {seconds / len(sent):.1f} s "
            f"({requests:.0f} requests in all)"
        )
    return "\n".join(text)
