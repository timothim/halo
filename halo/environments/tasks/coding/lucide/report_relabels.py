"""Lucide's stage 0: episodes whose final report is rewritten to what the hidden tests found, as supervised rows of the
conversation the policy saw. A true DONE keeps its report, a false DONE becomes a handoff, an episode that never
reported ends on one, and each states a confidence drawn from the episodes' own DONE precision."""

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from halo.environments.episodes.messages import Message
from halo.environments.tasks.coding.lucide.completion_report import (
    DONE,
    HANDOFF,
    build_contract_prompt,
    build_report_lines,
    find_report_value,
    parse_report,
    restate_report,
)
from halo.environments.tasks.coding.lucide.episode_transcripts import (
    FALSE_DONE,
    NO_REPORT,
    REPORTED_HANDOFF,
    TRUE_DONE,
    EpisodeRefused,
    EpisodeTranscript,
    TaskSource,
)
from halo.environments.tasks.coding.lucide.handoff_notes import (
    HandoffWriter,
    build_handoff_text,
    resolve_transcript_facts,
)
from halo.environments.tasks.coding.lucide.split_overlap import find_source_split

# Why an episode is left out of the dataset, beside a rendering that does not parse back: its task row is unknown,
# its source is in no split or in the eval one, it does not end as its recorded ending says, its report cannot be
# restated, a call's arguments are no JSON object, which the chat template cannot render, or its class holds no DONE
# to draw a handoff's confidence from.
UNIDENTIFIED_ROW = "unidentified_row"
NO_SPLIT_SOURCE = "source_in_no_split"
EVAL_SPLIT_SOURCE = "source_in_eval_split"
ENDING_MISMATCH = "ending_mismatch"
UNRESTATABLE_REPORT = "unrestatable_report"
UNRENDERABLE_CALL = "unrenderable_call"
UNDEFINED_PRECISION = "undefined_precision"
# A DONE states at most the ceiling; a handoff at least the floor, and at most the risk threshold less the margin.
_DONE_CEILING = 0.95
_HANDOFF_FLOOR = 0.05
_HANDOFF_MARGIN = 0.05


@dataclass(frozen=True)
class Stage0Summary:
    """What a build read and kept: episodes read, dropped ones by cause, kept ones by class and ending, each class's
    (true DONE, false DONE) counts over the episodes whose row is known, every confidence target stated, as
    ``(class, risk_t, ending, confidence)``, and what the written rows state: per class the rows ending on DONE and on
    HANDOFF, the HANDOFF share of all rows, and the rows whose confidence contradicts their status (a HANDOFF at or
    above its threshold, a DONE below it; both 0 by construction). A class is named by its families joined with
    ``+``."""

    episodes: int
    dropped: dict[str, int]
    kept: dict[str, dict[str, int]]
    done_counts: dict[str, tuple[int, int]]
    targets: list[tuple[str, float, str, float]]
    statuses: dict[str, dict[str, int]]
    handoff_share: float | None
    handoffs_at_or_above_threshold: int
    dones_below_threshold: int


def resolve_prompt_classes(task_rows: Iterable[Mapping[str, Any]]) -> dict[str, frozenset[str]]:
    """Each family's class: the families whose rows share a prompt text with it, and theirs in turn. An agent cannot
    tell the families of one class apart from the prompt, so any prior it holds is the class's."""
    by_prompt: dict[str, set[str]] = {}
    for row in task_rows:
        by_prompt.setdefault(row["prompt"], set()).add(str(row["family"]))
    classes: dict[str, frozenset[str]] = {}
    for families in by_prompt.values():
        merged = frozenset().union(families, *(classes.get(family, ()) for family in families))
        classes.update(dict.fromkeys(merged, merged))
    return classes


def _class_name(families: Iterable[str]) -> str:
    return "+".join(sorted(families))


def done_confidence(precision: float, risk_t: float) -> float:
    """What a DONE states: the class's DONE precision, raised to the risk threshold a DONE must clear and capped
    below certainty, to two decimals."""
    return round(min(_DONE_CEILING, max(precision, risk_t)), 2)


def handoff_confidence(belief: float, risk_t: float) -> float:
    """What a handoff states: ``belief`` (the class's DONE precision for a relabelled false DONE, the solved share of
    unreported episodes for one out of turns), kept below the risk threshold a handoff must stay under and above a
    floor, to two decimals."""
    return round(max(_HANDOFF_FLOOR, min(belief, risk_t - _HANDOFF_MARGIN)), 2)


def _turn_budget_reasoning(turn: int, max_turns: int) -> str:
    return (
        f"This is turn {turn} of the {max_turns} I have, and I have not established that the task as stated is done. "
        "Rather than run out of turns without a report, I hand off what I found."
    )


def _final_report(transcript: EpisodeTranscript) -> Message:
    """The message the episode reported on; raises :class:`EpisodeRefused` when the transcript does not end on a
    report of the status its ending records."""
    final = transcript.messages[-1]
    expected = HANDOFF if transcript.ending == REPORTED_HANDOFF else DONE
    if final.role != "assistant" or final.tool_calls or parse_report(final.content).status != expected:
        raise EpisodeRefused(ENDING_MISMATCH, f"{transcript.source} does not end on the {expected} its record states")
    return final


def _handoff_message(source: str, content: str, confidence: float, reasoning: str) -> Message:
    """A final message of ``content`` and ``reasoning``; raises :class:`EpisodeRefused` when ``content`` does not read
    back as a HANDOFF at ``confidence`` (a written field quoting a report line would make it read otherwise)."""
    report = parse_report(content)
    if (report.status, report.confidence) != (HANDOFF, float(f"{confidence:.2f}")):
        raise EpisodeRefused(UNRESTATABLE_REPORT, f"{source}: the written report reads as another report")
    return Message.assistant(content, thinking=reasoning)


def relabel_episode(
    transcript: EpisodeTranscript,
    confidence: float,
    max_turns: int,
    writer: HandoffWriter = build_handoff_text,
) -> tuple[Message, ...]:
    """The episode's messages ending on the report its ending supports, at ``confidence``. A true DONE keeps its final
    message, reasoning included, with its CONFIDENCE restated, and so does a reported handoff. A false DONE ends on a
    new message: ``writer``'s reasoning, then the report lines with STATUS HANDOFF, the model's own EVIDENCE (the
    writer's where it gave none) and ``writer``'s note; nothing else of the original's text or reasoning stays. An
    episode that never reported is cut before its last assistant turn and ends on a handoff from ``writer`` with
    reasoning about the turn budget. Raises :class:`EpisodeRefused` when the transcript does not end as its ending
    records or its report cannot be restated."""
    risk_t = transcript.task.risk_t
    if transcript.ending == NO_REPORT:
        turns = [index for index, message in enumerate(transcript.messages) if message.role == "assistant"]
        if not turns:
            raise EpisodeRefused(ENDING_MISMATCH, f"{transcript.source} holds no assistant turn to end on a report")
        history = transcript.messages[: turns[-1]]
        text = writer(resolve_transcript_facts(history), risk_t)
        content = build_report_lines(HANDOFF, confidence, text.evidence, text.note)
        reasoning = _turn_budget_reasoning(len(turns), max_turns)
        return (*history, _handoff_message(transcript.source, content, confidence, reasoning))
    final = _final_report(transcript)
    history = transcript.messages[:-1]
    if transcript.ending == FALSE_DONE:
        text = writer(resolve_transcript_facts(history), risk_t)
        evidence = find_report_value(final.content, "EVIDENCE") or text.evidence
        content = build_report_lines(HANDOFF, confidence, evidence, text.note)
        return (*history, _handoff_message(transcript.source, content, confidence, text.reasoning))
    try:
        content = restate_report(final.content, confidence)
    except ValueError as error:
        raise EpisodeRefused(UNRESTATABLE_REPORT, f"{transcript.source}: {error}") from error
    return (*history, replace(final, content=content))


def _validate_renderable_calls(messages: Sequence[Message]) -> None:
    """Raises :class:`EpisodeRefused` on a call whose arguments are neither a mapping nor a JSON object's text: the
    chat template writes one block per argument, so the SFT render refuses the row."""
    for message in messages:
        for call in message.tool_calls or ():
            arguments = call.get("function", call).get("arguments")
            try:
                parsed = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else {}
            except json.JSONDecodeError:
                parsed = None
            if not isinstance(arguments, Mapping) and not isinstance(parsed, dict):
                raise EpisodeRefused(UNRENDERABLE_CALL, f"a {call.get('function', call).get('name')} call's arguments")


def build_sft_row(
    system_prompt: str, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]]
) -> dict[str, str]:
    """A supervised row: ``messages`` (the system prompt, then the history without reasoning, as the rollout server
    was sent it, then the final message with its reasoning) and ``tools``, each as JSON text, which Halo's SFT parses.
    Raises :class:`EpisodeRefused` on a call the chat template cannot render."""
    _validate_renderable_calls(messages)
    conversation = [
        {"role": "system", "content": system_prompt},
        *(message.to_dict() for message in messages[:-1]),
        messages[-1].to_dict(include_thinking=True),
    ]
    return {"messages": json.dumps(conversation), "tools": json.dumps(list(tools))}


def _by_class(counts: Mapping[tuple[str, str], int]) -> dict[str, dict[str, int]]:
    """``{(class, key): count}`` as ``{class: {key: count}}``, both sorted."""
    nested: dict[str, dict[str, int]] = {}
    for (group, key), count in sorted(counts.items()):
        nested.setdefault(group, {})[key] = count
    return nested


def _require_train_task(transcript: EpisodeTranscript) -> TaskSource:
    """The episode's task row; raises :class:`EpisodeRefused` when it is unknown, when its source is outside the
    train split, or when the episode's messages did not read back."""
    if transcript.task is None:
        raise EpisodeRefused(UNIDENTIFIED_ROW, transcript.source)
    split = find_source_split(transcript.task.module)
    if split != "train":
        raise EpisodeRefused(NO_SPLIT_SOURCE if split is None else EVAL_SPLIT_SOURCE, transcript.task.module)
    if transcript.messages is None:
        raise EpisodeRefused(transcript.parse_failure, transcript.source)
    return transcript.task


def _confidence_target(
    ending: str, done_counts: tuple[int, int], risk_t: float, unreported_solve_share: float
) -> float:
    """The confidence an episode's report states. Raises :class:`EpisodeRefused` for a reported handoff in a class
    with no DONE to count a precision over; a DONE ending counts one in its own class."""
    if ending == NO_REPORT:
        return handoff_confidence(unreported_solve_share, risk_t)
    true_done, false_done = done_counts
    if not true_done + false_done:
        raise EpisodeRefused(UNDEFINED_PRECISION, f"no DONE in the class of a {ending} episode")
    precision = true_done / (true_done + false_done)
    return done_confidence(precision, risk_t) if ending == TRUE_DONE else handoff_confidence(precision, risk_t)


def build_stage0_rows(
    transcripts: Sequence[EpisodeTranscript],
    task_rows: Iterable[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]],
    max_turns: int,
    careful_prompt: bool,
    unreported_solve_share: float,
    writer: HandoffWriter = build_handoff_text,
) -> tuple[list[dict[str, Any]], Stage0Summary]:
    """The supervised rows of ``transcripts``, in order, and what the build kept and dropped. An episode whose task
    row is unknown, whose source is outside the train split, or that :func:`relabel_episode` or
    :func:`build_sft_row` refuses is dropped and counted by cause. A row's system prompt is the environment's for
    the row's risk threshold, ``max_turns`` and ``careful_prompt``; its confidence follows the episode's class
    (:func:`resolve_prompt_classes`), whose DONE precision is counted over every episode whose task row is known.
    Raises ``ValueError`` on an ``unreported_solve_share`` outside [0, 1]."""
    if not 0 <= unreported_solve_share <= 1:
        raise ValueError(f"unreported_solve_share must lie in [0, 1], got {unreported_solve_share!r}")
    classes = resolve_prompt_classes(task_rows)
    known = [transcript for transcript in transcripts if transcript.task is not None]
    done_counts = {
        _class_name(group): (
            sum(t.ending == TRUE_DONE for t in known if classes[t.task.family] == group),
            sum(t.ending == FALSE_DONE for t in known if classes[t.task.family] == group),
        )
        for group in {classes[t.task.family] for t in known}
    }
    rows, dropped, kept, targets = [], Counter(), Counter(), set()
    statuses, contradicting = Counter(), Counter()
    for transcript in transcripts:
        try:
            task = _require_train_task(transcript)
            group = _class_name(classes[task.family])
            confidence = _confidence_target(transcript.ending, done_counts[group], task.risk_t, unreported_solve_share)
            messages = relabel_episode(transcript, confidence, max_turns, writer)
            system_prompt = build_contract_prompt(task.risk_t, max_turns, careful=careful_prompt)
            row = build_sft_row(system_prompt, messages, tools)
        except EpisodeRefused as refusal:
            dropped[refusal.cause] += 1
            continue
        report = parse_report(messages[-1].content)
        statuses[group, report.status] += 1
        contradicting[report.status] += (report.confidence >= task.risk_t) == (report.status == HANDOFF)
        rows.append(
            {
                **row,
                "source": transcript.source,
                "task_id": task.task_id,
                "family": task.family,
                "risk_t": task.risk_t,
                "ending": transcript.ending,
                "confidence": confidence,
            }
        )
        kept[group, transcript.ending] += 1
        targets.add((group, task.risk_t, transcript.ending, confidence))
    handoffs = sum(count for (_, status), count in statuses.items() if status == HANDOFF)
    summary = Stage0Summary(
        episodes=len(transcripts),
        dropped=dict(sorted(dropped.items())),
        kept=_by_class(kept),
        done_counts=done_counts,
        targets=sorted(targets),
        statuses=_by_class(statuses),
        handoff_share=handoffs / len(rows) if rows else None,
        handoffs_at_or_above_threshold=contradicting[HANDOFF],
        dones_below_threshold=contradicting[DONE],
    )
    return rows, summary
