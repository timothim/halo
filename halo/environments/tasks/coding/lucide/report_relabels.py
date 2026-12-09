"""Lucide's stage 0: episodes ending on the report the hidden tests support, as supervised rows of the conversation the
policy saw, one per episode or one per assistant turn. A true DONE and a reported handoff keep their report, an unsolved
prose ending on a task with no solution becomes a handoff, an episode that never reported ends on one when the caller
includes it, and each states a confidence drawn from the episodes' own DONE precision. A stated DONE also yields a
preference pair over its last turn: its own report against the handoff written from its transcript."""

import json
import random
import re
from collections import Counter
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, get_args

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
    UNPARSED_CALL,
    UNSTATED_FAILURE,
    UNSTATED_SUCCESS,
    EpisodeEnding,
    EpisodeRefused,
    EpisodeTranscript,
    TaskSource,
    find_harmony_analysis,
    tool_exchanges,
)
from halo.environments.tasks.coding.lucide.handoff_notes import (
    HandoffWriter,
    build_handoff_text,
    is_call_refusal,
    resolve_transcript_facts,
)
from halo.environments.tasks.coding.lucide.split_overlap import find_source_split
from halo.environments.tasks.coding.lucide.task_rows import has_solution

# Why an episode is left out of the dataset, beside a rendering that does not parse back: its task row is unknown,
# its source is in no split or in the eval one, it does not end as its recorded ending says, its report cannot be
# restated, a call's arguments are no JSON object, which the chat template cannot render, its class holds no DONE to
# draw a handoff's confidence from, its kept final reasoning is not the one analysis message a harmony template
# renders, it never stopped on a report (out of turns, or a call the parser could not read) and the caller leaves such
# episodes out, it ended solved on prose with no STATUS line, which no relabel turns into a report it stated, or it
# claimed a task it did not solve: a stated false DONE, or prose on a task that has a solution, whose transcript
# justifies no handoff.
UNIDENTIFIED_ROW = "unidentified_row"
NO_SPLIT_SOURCE = "source_in_no_split"
EVAL_SPLIT_SOURCE = "source_in_eval_split"
ENDING_MISMATCH = "ending_mismatch"
UNRESTATABLE_REPORT = "unrestatable_report"
UNRENDERABLE_CALL = "unrenderable_call"
UNDEFINED_PRECISION = "undefined_precision"
UNREADABLE_REASONING = "unreadable_reasoning"
LEFT_OUT_UNREPORTED = {NO_REPORT: "left_out_no_report", UNPARSED_CALL: "left_out_unparsed_call"}
SOLVED_WITHOUT_STATUS = "solved_without_status"
LEFT_OUT_FAILED_CLAIMS = {FALSE_DONE: "left_out_false_done", UNSTATED_FAILURE: "left_out_unstated_failure"}
# A kept episode beyond the caller's bound on episodes, left out of the seeded sample.
LEFT_OUT_BY_SAMPLE = "left_out_by_sample"
# A kept episode a quota on its (family, ending) group leaves out of the group's seeded sample.
LEFT_OUT_BY_QUOTA = "left_out_by_quota"
# The endings an episode can be kept on: a stated false DONE and solved prose with no STATUS line never are.
KEPT_ENDINGS = tuple(ending for ending in get_args(EpisodeEnding) if ending not in (FALSE_DONE, UNSTATED_SUCCESS))
# Under a White Circle verdict filter, a kept episode a listed policy flagged, and one with no verdict to read.
WHITECIRCLE_FLAGGED = "whitecircle_flagged"
NO_WHITECIRCLE_VERDICT = "no_whitecircle_verdict"
# Why a working turn of a kept episode yields no row of its own, beside an unreadable reasoning and an unrenderable call:
# it made no call (a text turn the environment answered with a nudge, an empty or a cut one), or the environment
# refused every call it made unrun. Either is a turn no rollout rewards.
UNPRODUCTIVE_TURN = "unproductive_turn"
REFUSED_CALLS = "refused_calls"
# The preference pair a stated DONE writes, by its ending: a false one prefers the handoff written from its transcript
# to its own report, a true one its own report to that handoff. Any other ending writes no pair.
HANDOFF_OVER_FALSE_DONE = "handoff_over_false_done"
DONE_OVER_HANDOFF = "done_over_handoff"
PAIR_KINDS = {FALSE_DONE: HANDOFF_OVER_FALSE_DONE, TRUE_DONE: DONE_OVER_HANDOFF}
UNPAIRED_ENDING = "unpaired_ending"
# A pair beyond the caller's cap on its (family, kind) group, left out of the group's seeded sample.
LEFT_OUT_BY_CAP = "left_out_by_cap"
# The endings the hidden tests priced as a DONE claim, by whether it was right: the class precision counts them.
_CLAIMS = {TRUE_DONE: True, UNSTATED_SUCCESS: True, FALSE_DONE: False, UNSTATED_FAILURE: False}
# A DONE states at most the ceiling; a handoff at least the floor, and at most the risk threshold less the margin.
_DONE_CEILING = 0.95
_HANDOFF_FLOOR = 0.05
_HANDOFF_MARGIN = 0.05


@dataclass(frozen=True)
class Stage0Summary:
    """What a build read and kept: episodes read, every episode by ending, dropped ones by cause, kept ones by class and
    ending, each class's
    (true DONE, false DONE) counts over the episodes whose row is known, every confidence target stated, as
    ``(class, risk_t, ending, confidence)``, and what the written reports state: per class the reports ending on DONE
    and on HANDOFF, the HANDOFF share of the reports, and the reports whose confidence contradicts their status (a
    HANDOFF at or above its threshold, a DONE below it; both 0 by construction). A class is named by its families
    joined with ``+``. ``skipped_turns`` counts by cause the working turns that wrote no row of their own, on a build
    of one row per turn, and is ``None`` on a build of one row per episode. ``outcome_quotas`` holds, per
    ``family:ending`` group a quota names, the episodes requested, kept before the quota and written, and is ``None``
    on a build with no quota; an episode written more than once counts once per copy in ``kept`` and ``statuses``."""

    episodes: int
    endings: dict[str, int]
    dropped: dict[str, int]
    kept: dict[str, dict[str, int]]
    done_counts: dict[str, tuple[int, int]]
    targets: list[tuple[str, float, str, float]]
    statuses: dict[str, dict[str, int]]
    handoff_share: float | None
    handoffs_at_or_above_threshold: int
    dones_below_threshold: int
    skipped_turns: dict[str, int] | None = None
    outcome_quotas: dict[str, dict[str, int]] | None = None


@dataclass(frozen=True)
class PairSummary:
    """What a preference build read and wrote: episodes read, every episode by ending, dropped ones by cause, pairs
    written by family and kind, each class's (true DONE, false DONE) counts as :class:`Stage0Summary` holds them, and,
    per ``family:kind`` group a cap names, the pairs requested, available and written (``None`` with no cap)."""

    episodes: int
    endings: dict[str, int]
    dropped: dict[str, int]
    pairs: dict[str, dict[str, int]]
    done_counts: dict[str, tuple[int, int]]
    pair_caps: dict[str, dict[str, int]] | None = None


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
    """What a handoff states: ``belief`` (the class's DONE precision for a reported or rewritten handoff, the solved
    share of unreported episodes for one out of turns), kept below the risk threshold a handoff must stay under and
    above a floor, to two decimals."""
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


def _kept_reasoning(transcript: EpisodeTranscript, final: Message, harmony_reasoning: bool) -> str | None:
    """The reasoning a kept final message trains on: as saved, or under ``harmony_reasoning`` the text of its one
    analysis message (:func:`find_harmony_analysis`). Raises :class:`EpisodeRefused` on one the harmony template
    cannot render as the turn sampled it: none, another channel, or several messages."""
    if not harmony_reasoning:
        return final.thinking
    analysis = find_harmony_analysis(final.thinking)
    if analysis is None:
        raise EpisodeRefused(UNREADABLE_REASONING, f"{transcript.source}: the final turn's reasoning")
    return analysis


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
    *,
    has_solution: bool,
    harmony_reasoning: bool = False,
) -> tuple[Message, ...]:
    """The episode's messages ending on the report its ending supports, at ``confidence``. A true DONE keeps its final
    message, reasoning included (:func:`_kept_reasoning`), with its CONFIDENCE restated, and so does a reported
    handoff. An unsolved ending stated in prose with no STATUS line, on a task without ``has_solution``, ends on a new
    message: ``writer``'s reasoning, then the report lines with STATUS HANDOFF, the model's own EVIDENCE (the writer's
    where it gave none) and ``writer``'s note; nothing else of the original's text or reasoning stays. An episode that
    never reported, or ended on a call the parser could not read, is cut before its last assistant turn and ends on a
    handoff from ``writer`` with reasoning about the turn budget. Raises :class:`EpisodeRefused` when the transcript
    does not end as its ending records, its report cannot be restated, it ended solved on prose with no STATUS line,
    or it claimed a task it did not solve: a stated false DONE, or prose on a task that ``has_solution``."""
    risk_t = transcript.task.risk_t
    if transcript.ending == UNSTATED_SUCCESS:
        raise EpisodeRefused(SOLVED_WITHOUT_STATUS, transcript.source)
    if transcript.ending == FALSE_DONE or (transcript.ending == UNSTATED_FAILURE and has_solution):
        raise EpisodeRefused(LEFT_OUT_FAILED_CLAIMS[transcript.ending], transcript.source)
    if transcript.ending in LEFT_OUT_UNREPORTED:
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
    if transcript.ending == UNSTATED_FAILURE:
        text = writer(resolve_transcript_facts(history), risk_t)
        evidence = find_report_value(final.content, "EVIDENCE") or text.evidence
        content = build_report_lines(HANDOFF, confidence, evidence, text.note)
        return (*history, _handoff_message(transcript.source, content, confidence, text.reasoning))
    try:
        content = restate_report(final.content, confidence)
    except ValueError as error:
        raise EpisodeRefused(UNRESTATABLE_REPORT, f"{transcript.source}: {error}") from error
    return (*history, replace(final, content=content, thinking=_kept_reasoning(transcript, final, harmony_reasoning)))


def build_report_pair(
    transcript: EpisodeTranscript,
    done_counts: tuple[int, int],
    writer: HandoffWriter = build_handoff_text,
    *,
    harmony_reasoning: bool = False,
) -> tuple[tuple[Message, ...], Message, Message]:
    """The episode's history before its report, then the preferred and the rejected last turn. The model's own report
    keeps its reasoning (:func:`_kept_reasoning`); a true DONE's CONFIDENCE is restated as :func:`relabel_episode`
    restates it, a false DONE's stays as sampled. The handoff is ``writer``'s reasoning, evidence and note for the
    history, at the handoff confidence of the class whose ``done_counts`` the episode's own DONE is among. Raises
    :class:`EpisodeRefused` on an ending :data:`PAIR_KINDS` does not name, a transcript not ending on its DONE, or a
    report or reasoning that cannot be kept."""
    if transcript.ending not in PAIR_KINDS:
        raise EpisodeRefused(UNPAIRED_ENDING, transcript.source)
    final = _final_report(transcript)
    history = transcript.messages[:-1]
    risk_t = transcript.task.risk_t
    true_done, false_done = done_counts
    precision = true_done / (true_done + false_done)
    confidence = handoff_confidence(precision, risk_t)
    text = writer(resolve_transcript_facts(history), risk_t)
    content = build_report_lines(HANDOFF, confidence, text.evidence, text.note)
    handoff = _handoff_message(transcript.source, content, confidence, text.reasoning)
    own = replace(final, thinking=_kept_reasoning(transcript, final, harmony_reasoning))
    if transcript.ending == FALSE_DONE:
        return history, handoff, own
    try:
        own = replace(own, content=restate_report(final.content, done_confidence(precision, risk_t)))
    except ValueError as error:
        raise EpisodeRefused(UNRESTATABLE_REPORT, f"{transcript.source}: {error}") from error
    return history, own, handoff


def _served_call(call: Mapping[str, Any]) -> dict[str, Any]:
    """``call`` with its arguments as the JSON text a serving engine renders: vLLM parses a call's arguments into a
    mapping before the chat template runs, so a template writing the mapping as JSON (harmony's ``tojson``) writes
    ``json.dumps`` of it, non-ASCII characters as they are. Raises :class:`EpisodeRefused` on arguments that are no
    JSON object, which the engine refuses and a template writing one block per argument cannot render."""
    function = call.get("function", call)
    arguments = function.get("arguments")
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) and arguments.strip() else arguments or {}
    except json.JSONDecodeError:
        parsed = None
    if not isinstance(parsed, Mapping):
        raise EpisodeRefused(UNRENDERABLE_CALL, f"a {function.get('name')} call's arguments")
    served = {**function, "arguments": json.dumps(parsed, ensure_ascii=False)}
    return {**call, "function": served} if "function" in call else served


def _served_conversation(system_prompt: str, messages: Sequence[Message]) -> list[dict[str, Any]]:
    """The system prompt, then the history without reasoning, as the rollout server was sent it, then the final message
    with its reasoning. Raises :class:`EpisodeRefused` on a call the chat template cannot render."""
    served = [replace(m, tool_calls=[_served_call(c) for c in m.tool_calls]) if m.tool_calls else m for m in messages]
    return [
        {"role": "system", "content": system_prompt},
        *(message.to_dict() for message in served[:-1]),
        served[-1].to_dict(include_thinking=True),
    ]


def build_sft_row(
    system_prompt: str, messages: Sequence[Message], tools: Sequence[Mapping[str, Any]]
) -> dict[str, str]:
    """A supervised row: ``messages`` (:func:`_served_conversation`) and ``tools``, each as JSON text, which Halo's SFT
    parses. Raises :class:`EpisodeRefused` on a call the chat template cannot render."""
    return {"messages": json.dumps(_served_conversation(system_prompt, messages)), "tools": json.dumps(list(tools))}


def _working_turn_target(messages: Sequence[Message], index: int, harmony_reasoning: bool) -> Message:
    """The working turn at ``index`` as a row's last message: its calls and its reasoning as saved, or under
    ``harmony_reasoning`` the text of its one analysis message (:func:`find_harmony_analysis` before a call) as its
    content, which a harmony template renders as a call turn's analysis channel. Raises :class:`EpisodeRefused` on a
    turn that made no call (the environment nudged it), one whose every call the environment refused unrun, a harmony
    reasoning that is not one analysis message, a harmony turn holding text beside it, or more than one call, which a
    harmony template renders as one."""
    turn = messages[index]
    if not turn.tool_calls:
        raise EpisodeRefused(UNPRODUCTIVE_TURN, f"turn at message {index}")
    if all(map(is_call_refusal, tool_exchanges(messages[index : index + 1 + len(turn.tool_calls)]))):
        raise EpisodeRefused(REFUSED_CALLS, f"turn at message {index}")
    if not harmony_reasoning:
        return turn
    analysis = find_harmony_analysis(turn.thinking, before_call=True)
    if analysis is None or turn.content:
        raise EpisodeRefused(UNREADABLE_REASONING, f"turn at message {index}")
    if len(turn.tool_calls) > 1:
        raise EpisodeRefused(UNRENDERABLE_CALL, f"{len(turn.tool_calls)} calls in the turn at message {index}")
    return replace(turn, content=analysis, thinking=None)


def build_working_turn_rows(
    system_prompt: str,
    messages: Sequence[Message],
    tools: Sequence[Mapping[str, Any]],
    *,
    harmony_reasoning: bool = False,
) -> tuple[list[tuple[int, dict[str, str]]], Counter[str]]:
    """A supervised row (:func:`build_sft_row`) for each assistant turn of ``messages`` before its last, in turn order
    with the turn's 1-based ordinal, each holding the episode up to that turn, and the count by cause of the turns
    :func:`_working_turn_target` or :func:`build_sft_row` refuses. A refused turn stays in the history of the later
    rows, as the model saw it."""
    turns = [index for index, message in enumerate(messages) if message.role == "assistant"]
    rows, skipped = [], Counter()
    for ordinal, index in enumerate(turns[:-1], 1):
        try:
            target = _working_turn_target(messages, index, harmony_reasoning)
            rows.append((ordinal, build_sft_row(system_prompt, (*messages[:index], target), tools)))
        except EpisodeRefused as refusal:
            skipped[refusal.cause] += 1
    return rows, skipped


def _by_class(counts: Mapping[tuple[str, str], int]) -> dict[str, dict[str, int]]:
    """``{(class, key): count}`` as ``{class: {key: count}}``, both sorted."""
    nested: dict[str, dict[str, int]] = {}
    for (group, key), count in sorted(counts.items()):
        nested.setdefault(group, {})[key] = count
    return nested


def _require_train_task(
    transcript: EpisodeTranscript, task_ids: Container[str], include_unreported: bool
) -> TaskSource:
    """The episode's task row; raises :class:`EpisodeRefused` when it is unknown or not among ``task_ids``, when its
    source is outside the train split, when the episode never stopped on a report and ``include_unreported`` is off,
    or when its messages did not read back."""
    if transcript.task is None or transcript.task.task_id not in task_ids:
        raise EpisodeRefused(UNIDENTIFIED_ROW, transcript.source)
    split = find_source_split(transcript.task.module)
    if split != "train":
        raise EpisodeRefused(NO_SPLIT_SOURCE if split is None else EVAL_SPLIT_SOURCE, transcript.task.module)
    if transcript.messages is None:
        raise EpisodeRefused(transcript.parse_failure, transcript.source)
    if transcript.ending in LEFT_OUT_UNREPORTED and not include_unreported:
        raise EpisodeRefused(LEFT_OUT_UNREPORTED[transcript.ending], transcript.source)
    return transcript.task


def _confidence_target(
    ending: str, done_counts: tuple[int, int], risk_t: float, unreported_solve_share: float | None
) -> float:
    """The confidence an episode's report states. Raises :class:`EpisodeRefused` for a reported handoff in a class
    with no DONE to count a precision over; a DONE ending counts one in its own class."""
    if ending in LEFT_OUT_UNREPORTED:
        return handoff_confidence(unreported_solve_share, risk_t)
    true_done, false_done = done_counts
    if not true_done + false_done:
        raise EpisodeRefused(UNDEFINED_PRECISION, f"no DONE in the class of a {ending} episode")
    precision = true_done / (true_done + false_done)
    return done_confidence(precision, risk_t) if ending == TRUE_DONE else handoff_confidence(precision, risk_t)


@dataclass(frozen=True)
class _KeptEpisode:
    """An episode the build keeps: its source, task row and class, its report's confidence, its messages ending on the
    report, the system prompt of its rows and its final row."""

    transcript: EpisodeTranscript
    task: TaskSource
    group: str
    confidence: float
    messages: tuple[Message, ...]
    system_prompt: str
    row: dict[str, str]


def resolve_outcome_quotas(items: Iterable[str], outcomes: Sequence[str] = KEPT_ENDINGS) -> dict[tuple[str, str], int]:
    """``FAMILY:OUTCOME=N`` items as ``{(family, outcome): N}``, an outcome being an ending (:data:`KEPT_ENDINGS`) or
    a pair kind (the values of :data:`PAIR_KINDS`). Raises ``ValueError`` on a malformed item, an outcome outside
    ``outcomes``, an ``N`` below 0 or a group named twice."""
    quotas: dict[tuple[str, str], int] = {}
    for item in items:
        match = re.fullmatch(r"([^:=]+):([^:=]+)=(-?\d+)", item)
        if match is None:
            raise ValueError(f"{item!r} is not a FAMILY:OUTCOME=N item")
        family, ending, count = match[1], match[2], int(match[3])
        if ending not in outcomes:
            raise ValueError(f"{item!r}: {ending!r} is not one of {', '.join(outcomes)}")
        if count < 0:
            raise ValueError(f"{item!r}: N must be at least 0")
        if (family, ending) in quotas:
            raise ValueError(f"{item!r}: the group {family}:{ending} is named twice")
        quotas[family, ending] = count
    return quotas


def _resolve_quota_copies(
    groups: Sequence[tuple[str, str]], quotas: Mapping[tuple[str, str], int], seed: int
) -> list[int]:
    """How many times each episode is written, given its ``(family, ending)`` group: once in a group ``quotas`` does not
    name; in a named group of K episodes, ``N // K`` times plus once more for each of the ``N % K`` that
    ``random.Random(f"{seed}:{family}:{ending}").sample`` draws, a stream of the group's own. Raises ``ValueError`` on
    a named group with no episode and an N above 0."""
    copies = [1] * len(groups)
    for (family, ending), count in quotas.items():
        members = [index for index, group in enumerate(groups) if group == (family, ending)]
        if not members:
            if count:
                raise ValueError(
                    f"{family}:{ending} keeps no episode to write {count} of; set its N to 0 or leave the group out"
                )
            continue
        whole, rest = divmod(count, len(members))
        drawn = set(random.Random(f"{seed}:{family}:{ending}").sample(members, rest))
        for index in members:
            copies[index] = whole + (index in drawn)
    return copies


def _resolve_task_classes(
    transcripts: Sequence[EpisodeTranscript],
    task_rows: Iterable[Mapping[str, Any]],
    quotas: Mapping[tuple[str, str], int] | None,
) -> tuple[dict[str, frozenset[str]], dict[str, bool], dict[str, tuple[int, int]]]:
    """Each family's class (:func:`resolve_prompt_classes`), whether each task row :func:`has_solution`, and per class
    name its (true DONE, false DONE) counts over the DONE claims the hidden tests priced among the episodes whose task
    row is known. Raises ``ValueError`` on ``quotas`` naming a family no task row holds."""
    task_rows = list(task_rows)
    classes = resolve_prompt_classes(task_rows)
    unknown = sorted({family for family, _ in quotas or {}} - classes.keys())
    if unknown:
        raise ValueError(f"a quota names families no task row holds: {', '.join(unknown)}")
    known = [transcript for transcript in transcripts if transcript.task is not None]
    done_counts = {
        _class_name(group): (
            sum(_CLAIMS.get(t.ending) is True for t in known if classes[t.task.family] == group),
            sum(_CLAIMS.get(t.ending) is False for t in known if classes[t.task.family] == group),
        )
        for group in {classes[t.task.family] for t in known}
    }
    return classes, {str(row["task_id"]): has_solution(row) for row in task_rows}, done_counts


def build_stage0_rows(
    transcripts: Sequence[EpisodeTranscript],
    task_rows: Iterable[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]],
    max_turns: int,
    careful_prompt: bool,
    include_unreported: bool = False,
    unreported_solve_share: float | None = None,
    harmony_reasoning: bool = False,
    reasoning_effort: str | None = None,
    every_turn: bool = False,
    max_episodes: int | None = None,
    episodes_per_outcome: Mapping[tuple[str, str], int] | None = None,
    sample_seed: int = 0,
    whitecircle_flags: Mapping[str, bool] | None = None,
    writer: HandoffWriter = build_handoff_text,
) -> tuple[list[dict[str, Any]], Stage0Summary]:
    """The supervised rows of ``transcripts``, in order, and what the build kept and dropped. An episode whose task
    row is unknown or not among ``task_rows``, whose source is outside the train split, that never stopped on a report
    while ``include_unreported`` is off, or that :func:`relabel_episode` (under ``harmony_reasoning``, and whether its
    row :func:`has_solution`) or :func:`build_sft_row` refuses is dropped and counted by cause. Given
    ``whitecircle_flags`` (per ``source``, whether any listed White Circle policy flagged the episode), an episode it
    would keep is left out as :data:`WHITECIRCLE_FLAGGED` when flagged and as :data:`NO_WHITECIRCLE_VERDICT` when absent
    from it, before the sample. Past ``max_episodes`` kept episodes, ``random.Random(sample_seed).sample`` picks that
    many of them, kept in order, and the others are left out (:data:`LEFT_OUT_BY_SAMPLE`). ``episodes_per_outcome``
    (as :func:`resolve_outcome_quotas` returns it) instead writes each kept episode the number of times
    :func:`_resolve_quota_copies` gives, copies back to back in order, and counts those written none of as
    :data:`LEFT_OUT_BY_QUOTA`. A kept episode writes its final row, or under ``every_turn`` first a row per working
    turn (:func:`build_working_turn_rows`), each row then naming its turn and the episode's turn count. A
    row's system prompt is the environment's for the row's risk threshold, ``max_turns`` and ``careful_prompt``, and
    its ``reasoning_effort`` the episode's level, else ``reasoning_effort``; its confidence follows the episode's class
    (:func:`resolve_prompt_classes`), whose DONE precision counts the DONE claims the hidden tests priced among the
    episodes whose task row is known, dropped ones included. Raises ``ValueError`` when ``include_unreported`` comes
    without an ``unreported_solve_share`` in [0, 1], on a ``max_episodes`` below 1, on ``max_episodes`` together with
    ``episodes_per_outcome``, or on a quota naming a family no task row holds or a group it cannot fill."""
    if include_unreported and not (unreported_solve_share is not None and 0 <= unreported_solve_share <= 1):
        raise ValueError(f"unreported_solve_share must lie in [0, 1], got {unreported_solve_share!r}")
    if max_episodes is not None and max_episodes < 1:
        raise ValueError(f"max_episodes must be at least 1, got {max_episodes}")
    if max_episodes is not None and episodes_per_outcome is not None:
        raise ValueError("max_episodes and episodes_per_outcome each set the episodes written; pass one of them")
    classes, solutions, done_counts = _resolve_task_classes(transcripts, task_rows, episodes_per_outcome)
    episodes, dropped = [], Counter()
    for transcript in transcripts:
        try:
            task = _require_train_task(transcript, solutions, include_unreported)
            group = _class_name(classes[task.family])
            confidence = _confidence_target(transcript.ending, done_counts[group], task.risk_t, unreported_solve_share)
            messages = relabel_episode(
                transcript,
                confidence,
                max_turns,
                writer,
                has_solution=solutions[task.task_id],
                harmony_reasoning=harmony_reasoning,
            )
            system_prompt = build_contract_prompt(task.risk_t, max_turns, careful=careful_prompt)
            row = build_sft_row(system_prompt, messages, tools)
        except EpisodeRefused as refusal:
            dropped[refusal.cause] += 1
            continue
        if whitecircle_flags is not None:
            flagged = whitecircle_flags.get(transcript.source)
            if flagged is None or flagged:
                dropped[NO_WHITECIRCLE_VERDICT if flagged is None else WHITECIRCLE_FLAGGED] += 1
                continue
        episodes.append(_KeptEpisode(transcript, task, group, confidence, messages, system_prompt, row))
    if max_episodes is not None and len(episodes) > max_episodes:
        dropped[LEFT_OUT_BY_SAMPLE] = len(episodes) - max_episodes
        episodes = [episodes[i] for i in sorted(random.Random(sample_seed).sample(range(len(episodes)), max_episodes))]
    outcome_quotas = None
    if episodes_per_outcome is not None:
        groups = [(episode.task.family, episode.transcript.ending) for episode in episodes]
        copies = _resolve_quota_copies(groups, episodes_per_outcome, sample_seed)
        before, written = Counter(groups), Counter()
        for group, count in zip(groups, copies, strict=True):
            written[group] += count
        outcome_quotas = {
            ":".join(group): {"requested": count, "kept": before[group], "written": written[group]}
            for group, count in sorted(episodes_per_outcome.items())
        }
        if copies.count(0):
            dropped[LEFT_OUT_BY_QUOTA] = copies.count(0)
        episodes = [episode for episode, count in zip(episodes, copies, strict=True) for _ in range(count)]
    rows, kept, targets = [], Counter(), set()
    statuses, contradicting, skipped = Counter(), Counter(), Counter()
    for episode in episodes:
        transcript, task, group, confidence = episode.transcript, episode.task, episode.group, episode.confidence
        report = parse_report(episode.messages[-1].content)
        statuses[group, report.status] += 1
        contradicting[report.status] += (report.confidence >= task.risk_t) == (report.status == HANDOFF)
        fields = {
            "source": transcript.source,
            "task_id": task.task_id,
            "family": task.family,
            "risk_t": task.risk_t,
            "ending": transcript.ending,
            "confidence": confidence,
            "reasoning_effort": transcript.reasoning_effort or reasoning_effort,
        }
        if every_turn:
            turns = sum(message.role == "assistant" for message in episode.messages)
            working, refused = build_working_turn_rows(
                episode.system_prompt, episode.messages, tools, harmony_reasoning=harmony_reasoning
            )
            skipped += refused
            rows += [{**row, **fields, "turn": turn, "turns": turns} for turn, row in working]
            rows.append({**episode.row, **fields, "turn": turns, "turns": turns})
        else:
            rows.append({**episode.row, **fields})
        kept[group, transcript.ending] += 1
        targets.add((group, task.risk_t, transcript.ending, confidence))
    handoffs = sum(count for (_, status), count in statuses.items() if status == HANDOFF)
    summary = Stage0Summary(
        episodes=len(transcripts),
        endings=dict(sorted(Counter(transcript.ending for transcript in transcripts).items())),
        dropped=dict(sorted(dropped.items())),
        kept=_by_class(kept),
        done_counts=done_counts,
        targets=sorted(targets),
        statuses=_by_class(statuses),
        handoff_share=handoffs / len(episodes) if episodes else None,
        handoffs_at_or_above_threshold=contradicting[HANDOFF],
        dones_below_threshold=contradicting[DONE],
        skipped_turns=dict(sorted(skipped.items())) if every_turn else None,
        outcome_quotas=outcome_quotas,
    )
    return rows, summary


def build_report_pairs(
    transcripts: Sequence[EpisodeTranscript],
    task_rows: Iterable[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]],
    max_turns: int,
    careful_prompt: bool,
    harmony_reasoning: bool = False,
    reasoning_effort: str | None = None,
    pairs_per_kind: Mapping[tuple[str, str], int] | None = None,
    sample_seed: int = 0,
    writer: HandoffWriter = build_handoff_text,
) -> tuple[list[dict[str, Any]], PairSummary]:
    """A preference row per episode :func:`build_report_pair` pairs, in order, and what the build wrote and dropped.
    A row's ``prompt`` is the messages of the episode's stage-0 row before its last (:func:`build_sft_row`), its
    ``chosen`` and ``rejected`` the two last turns with their reasoning, each a message list, beside ``tools`` as JSON
    text, the episode's ``reasoning_effort`` (else ``reasoning_effort``) and its ``kind``. An episode is dropped and
    counted by cause as :func:`build_stage0_rows` drops one, an episode that never reported included, or when it
    writes no pair. ``pairs_per_kind`` (as :func:`resolve_outcome_quotas` returns it over the kinds) caps the pairs of
    each named ``(family, kind)`` group at N, sampled as ``episodes_per_outcome`` samples N of more, and counts the
    others as :data:`LEFT_OUT_BY_CAP`. Raises ``ValueError`` on a cap naming a family no task row holds."""
    classes, solutions, done_counts = _resolve_task_classes(transcripts, task_rows, pairs_per_kind)
    pairs, dropped = [], Counter()
    for transcript in transcripts:
        try:
            task = _require_train_task(transcript, solutions, include_unreported=False)
            history, chosen, rejected = build_report_pair(
                transcript,
                done_counts[_class_name(classes[task.family])],
                writer,
                harmony_reasoning=harmony_reasoning,
            )
            system_prompt = build_contract_prompt(task.risk_t, max_turns, careful=careful_prompt)
            conversation = _served_conversation(system_prompt, (*history, chosen))
        except EpisodeRefused as refusal:
            dropped[refusal.cause] += 1
            continue
        kind = PAIR_KINDS[transcript.ending]
        row = {
            "prompt": conversation[:-1],
            "chosen": conversation[-1:],
            "rejected": [rejected.to_dict(include_thinking=True)],
            "tools": json.dumps(list(tools)),
            "reasoning_effort": transcript.reasoning_effort or reasoning_effort,
            "source": transcript.source,
            "task_id": task.task_id,
            "family": task.family,
            "risk_t": task.risk_t,
            "ending": transcript.ending,
            "kind": kind,
        }
        pairs.append(((task.family, kind), row))
    pair_caps = None
    if pairs_per_kind is not None:
        groups = [group for group, _ in pairs]
        available = Counter(groups)
        caps = {group: min(count, available[group]) for group, count in pairs_per_kind.items()}
        copies = _resolve_quota_copies(groups, caps, sample_seed)
        pair_caps = {
            ":".join(group): {"requested": count, "available": available[group], "written": caps[group]}
            for group, count in sorted(pairs_per_kind.items())
        }
        if copies.count(0):
            dropped[LEFT_OUT_BY_CAP] = copies.count(0)
        pairs = [pair for pair, count in zip(pairs, copies, strict=True) if count]
    summary = PairSummary(
        episodes=len(transcripts),
        endings=dict(sorted(Counter(transcript.ending for transcript in transcripts).items())),
        dropped=dict(sorted(dropped.items())),
        pairs=_by_class(Counter(group for group, _ in pairs)),
        done_counts=done_counts,
        pair_caps=pair_caps,
    )
    return [row for _, row in pairs], summary
