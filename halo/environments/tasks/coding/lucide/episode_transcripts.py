"""Lucide episodes read back as the policy saw them: parsed from the text the trainer's completion logs hold, which must
render back to that text, with the task row identified from the rows sharing its prompt, or read from an eval
trajectory file; each with the ending its source records, a DONE read off a message with no STATUS line told apart."""

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

from halo.environments.episodes.messages import Message, task_prompt
from halo.environments.tasks.coding.lucide.completion_report import (
    HANDOFF,
    UNPARSED_CALL_MARKERS,
    false_claim_cost,
    parse_report,
)
from halo.environments.tasks.coding.lucide.environment import OUTCOME_KEY
from halo.environments.tasks.coding.lucide.trajectory_outcomes import find_left_out_cause
from halo.environments.tools.definitions import NativeToolCall
from halo.environments.tools.toolsets import EDIT_FILE_TOOL, WRITE_FILE_TOOL
from halo.rewards.samples import CUT_CALL_NOTE
from halo.rewards.terms import OBJECTIVE_TERM_NAME, REWARD_COMPONENT_PREFIX

# How an episode ended, by what the hidden tests made of its report. A record may hold a DONE read off a final message
# with no readable STATUS: an environment that ended an episode on any final message wrote it, and the message is a
# call the server's tool parser could not read (or no text at all), else prose the hidden tests found unsolved or
# solved. The environment that ends an episode only on a report writes no such record.
EpisodeEnding = Literal[
    "true_done", "false_done", "no_report", "handoff", "unparsed_call", "unstated_failure", "unstated_success"
]
TRUE_DONE = "true_done"
FALSE_DONE = "false_done"
NO_REPORT = "no_report"
REPORTED_HANDOFF = "handoff"
UNPARSED_CALL = "unparsed_call"
UNSTATED_FAILURE = "unstated_failure"
UNSTATED_SUCCESS = "unstated_success"
# A turn's reasoning as vLLM's harmony-off parser saves it: the message's channel word, then its text; a further
# message of the turn starts with the role word and its channel word.
_HARMONY_ANALYSIS = "analysis"
_HARMONY_ROLE = "assistant"
_HARMONY_HEADER = re.compile(rf"{_HARMONY_ROLE}(?:analysis|commentary|final)")
# Why a completion log's episode yields no transcript: its rendering breaks the episode's message order, or does not
# render back to itself.
UNPARSED_ORDER = "unparsed_order"
UNPARSED_ROUND_TRIP = "unparsed_round_trip"
# The SWE file tool that returns a workspace file's text.
READ_FILE_TOOL = "read_file"
# Lines per run of workspace lines a read must show for a task row to be told from the others sharing its prompt.
_CHUNK_LINES = 3
_ROLE_MARKER = re.compile(r"^\[(user|assistant|tool)\](?: |$)", re.MULTILINE)
_REASONING_MARKER = "\n  <reasoning> "
_CALL_MARKER = re.compile(rf"\n  <tool_call (.*?)( \({re.escape(CUT_CALL_NOTE)}\))?> ")


@dataclass(frozen=True)
class TaskSource:
    """The task row an episode played."""

    task_id: str
    family: str
    module: str
    risk_t: float

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Self:
        return cls(str(row["task_id"]), str(row["family"]), str(row["module"]), float(row["risk_t"]))


@dataclass(frozen=True)
class EpisodeTranscript:
    """An episode read from ``source``: its ``ending``, the task row it played (``None`` when the row could not be
    identified), its messages from the task prompt on, with no system message (``None`` when they did not read
    back, ``parse_failure`` naming why), and the reasoning-effort level it ran at where its source records one."""

    source: str
    ending: EpisodeEnding
    task: TaskSource | None
    messages: tuple[Message, ...] | None
    parse_failure: str | None = None
    reasoning_effort: str | None = None


@dataclass(frozen=True)
class ToolExchange:
    """A tool call and what it returned; ``output`` is ``None`` when the episode ended before the result."""

    name: str
    arguments: Mapping[str, Any]
    output: str | None


class EpisodeRefused(ValueError):
    """An episode that cannot enter a stage-0 dataset, a rendering that does not read back among them; ``cause`` names
    why, for the drop counts."""

    def __init__(self, cause: str, detail: str):
        super().__init__(f"{cause}: {detail}")
        self.cause = cause


def render_completion_log(messages: Sequence[Message]) -> str:
    """The text a completion log holds for ``messages``, as the environmental GRPO trainer writes it: each non-system
    message as ``[role] content``, then its reasoning and one line per tool call, a cut call marked."""
    parts = []
    for message in messages:
        if message.role == "system":
            continue
        segment = f"[{message.role}] {message.content or ''}".rstrip()
        if message.thinking:
            segment += f"{_REASONING_MARKER}{message.thinking}"
        calls = [(call, "") for call in message.tool_calls or []] + [
            (call, f" ({CUT_CALL_NOTE})") for call in message.cut_tool_calls or []
        ]
        for call, note in calls:
            function = call.get("function", call)
            segment += f"\n  <tool_call {function.get('name', '?')}{note}> {function.get('arguments', '')}"
        parts.append(segment)
    return "\n".join(parts)


def _parse_assistant(body: str, turn: int) -> Message:
    """The content before any reasoning or call marker, the reasoning up to the first call marker, then each call's
    arguments up to the next marker. Calls get ids of their own, ``call_<turn>_<k>``: the rendering names none."""
    markers = list(_CALL_MARKER.finditer(body))
    head = body[: markers[0].start()] if markers else body
    content, found, thinking = head.partition(_REASONING_MARKER)
    calls, cut_calls = [], []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() if index + 1 < len(markers) else len(body)
        call = {
            "id": f"call_{turn}_{index}",
            "type": "function",
            "function": {"name": marker[1], "arguments": body[marker.end() : end]},
        }
        (cut_calls if marker[2] else calls).append(call)
    return Message.assistant(
        content, tool_calls=calls or None, cut_tool_calls=cut_calls or None, thinking=thinking if found else None
    )


def _validate_episode_order(messages: Sequence[Message]) -> None:
    """Raises :class:`EpisodeRefused` unless the episode opens on the task prompt, each assistant turn's calls
    are answered by one tool message each before anything else (the last turn's may go unanswered, as an episode can
    end there), and a user message after the prompt follows an assistant turn that made no call: the nudge after an
    unproductive turn."""
    if not messages or messages[0].role != "user":
        raise EpisodeRefused(UNPARSED_ORDER, "the rendering does not open on a user message")
    unanswered = 0
    for previous, message in zip(messages, messages[1:], strict=False):
        if message.role == "tool":
            if not unanswered:
                raise EpisodeRefused(UNPARSED_ORDER, "a tool message answers no call")
            unanswered -= 1
            continue
        if unanswered:
            raise EpisodeRefused(UNPARSED_ORDER, f"a {message.role} message comes before every call is answered")
        if message.role == "assistant":
            if previous.role == "assistant":
                raise EpisodeRefused(UNPARSED_ORDER, "two assistant turns follow each other")
            unanswered = len(message.tool_calls or ())
        elif previous.role != "assistant" or previous.tool_calls:
            raise EpisodeRefused(UNPARSED_ORDER, "a user message follows anything but a turn with no call")


def parse_completion_log(text: str) -> tuple[Message, ...]:
    """The messages a completion log's text renders. A line opening on ``[user]``, ``[assistant]`` or ``[tool]`` starts
    a message, so a message whose text holds such a line reads as two; the episode order then breaks (a tool message
    no call asks for, a user message after a tool result) or the text does not render back. Raises
    :class:`EpisodeRefused` naming which."""
    markers = list(_ROLE_MARKER.finditer(text))
    messages: list[Message] = []
    unanswered: list[dict[str, Any]] = []
    for index, marker in enumerate(markers):
        end = markers[index + 1].start() - 1 if index + 1 < len(markers) else len(text)
        body = text[marker.end() : end]
        if marker[1] == "assistant":
            message = _parse_assistant(body, len(messages))
            unanswered = list(message.tool_calls or ())
        elif marker[1] == "tool" and unanswered:
            call = unanswered.pop(0)
            message = Message.tool(body, call["id"], call["function"]["name"])
        else:
            message = Message(role=marker[1], content=body)
        messages.append(message)
    if not markers or markers[0].start() != 0:
        raise EpisodeRefused(UNPARSED_ORDER, "the rendering does not open on a message")
    _validate_episode_order(messages)
    if render_completion_log(messages) != text:
        raise EpisodeRefused(UNPARSED_ROUND_TRIP, "the parsed messages do not render back to the logged text")
    return tuple(messages)


def resolve_logged_ending(components: Mapping[str, float]) -> EpisodeEnding:
    """An episode's ending from the reward components the trainer logged under the environment's report terms (not
    ``outcome_only``): a paid objective is a true DONE, a claim price a false DONE, the no-report cost an episode that
    never reported, and anything else a reported handoff."""
    if components.get(f"{REWARD_COMPONENT_PREFIX}{OBJECTIVE_TERM_NAME}", 0.0) > 0:
        return TRUE_DONE
    if components.get(f"{REWARD_COMPONENT_PREFIX}claim", 0.0) < 0:
        return FALSE_DONE
    if components.get(f"{REWARD_COMPONENT_PREFIX}no_report", 0.0) < 0:
        return NO_REPORT
    return REPORTED_HANDOFF


def resolve_stated_ending(ending: EpisodeEnding, final: Message | None) -> EpisodeEnding:
    """``ending`` told apart for a DONE a record holds for a ``final`` message with no readable STATUS: a call the
    tool parser left as text, or a blank message, is :data:`UNPARSED_CALL`, as the model meant to go on; prose is
    :data:`UNSTATED_FAILURE` or :data:`UNSTATED_SUCCESS` by the hidden tests. Any other ending, or no message read,
    stays."""
    if ending not in (TRUE_DONE, FALSE_DONE) or final is None or final.role != "assistant" or final.tool_calls:
        return ending
    if parse_report(final.content).explicit_status:
        return ending
    text = final.content or ""
    if not text.strip() or any(marker in text for marker in UNPARSED_CALL_MARKERS):
        return UNPARSED_CALL
    return UNSTATED_SUCCESS if ending == TRUE_DONE else UNSTATED_FAILURE


def find_harmony_analysis(reasoning: str | None, *, before_call: bool = False) -> str | None:
    """The text of the one analysis message a gpt-oss turn's saved reasoning holds, as vLLM's harmony-off parser writes
    it (``analysis<text>``, and for a turn that made a call ``before_call`` the call message's role word after it,
    which the tool parser leaves behind); ``None`` when the reasoning is empty, opens on another channel, holds a
    further message or, ``before_call``, does not end on that role word: a harmony template cannot render it as the
    turn's one analysis channel."""
    if not reasoning or not reasoning.startswith(_HARMONY_ANALYSIS):
        return None
    text = reasoning[len(_HARMONY_ANALYSIS) :]
    if before_call:
        if not text.endswith(_HARMONY_ROLE):
            return None
        text = text[: -len(_HARMONY_ROLE)]
    return text if text.strip() and not _HARMONY_HEADER.search(text) else None


def tool_exchanges(messages: Sequence[Message]) -> list[ToolExchange]:
    """Every tool call of ``messages`` with the tool message answering it: the environment appends one result per
    call, in the order of the calls. Arguments are read as the environment reads them."""
    exchanges: list[ToolExchange] = []
    pending: list[NativeToolCall] = []
    for message in messages:
        if message.role == "assistant":
            exchanges += [ToolExchange(call.name, call.arguments, None) for call in pending]
            pending = [NativeToolCall.from_openai_format(call) for call in message.tool_calls or ()]
        elif message.role == "tool" and pending:
            call = pending.pop(0)
            exchanges.append(ToolExchange(call.name, call.arguments, message.content))
    return exchanges + [ToolExchange(call.name, call.arguments, None) for call in pending]


def original_file_reads(messages: Sequence[Message]) -> list[str]:
    """What the ``read_file`` calls returned before the episode's first ``write_file`` or ``edit_file``: the task's
    workspace as it was handed over."""
    reads = []
    for exchange in tool_exchanges(messages):
        if exchange.name in (WRITE_FILE_TOOL, EDIT_FILE_TOOL):
            break
        if exchange.name == READ_FILE_TOOL and exchange.output is not None:
            reads.append(exchange.output)
    return reads


def _line_runs(text: str) -> set[tuple[str, ...]]:
    lines = text.splitlines()
    return {tuple(lines[start : start + _CHUNK_LINES]) for start in range(len(lines) - _CHUNK_LINES + 1)}


def identify_task_row(candidates: Sequence[Mapping[str, Any]], reads: Iterable[str]) -> Mapping[str, Any] | None:
    """The task row, among ``candidates`` that share a prompt, whose workspace ``reads`` show: a lone candidate, else
    the one candidate holding a run of three consecutive lines in its workspace files that no other candidate holds and
    that a read shows. ``None`` when no candidate, or more than one, qualifies."""
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    runs = [set().union(*map(_line_runs, json.loads(row["workspace"]).values())) for row in candidates]
    seen = set().union(*map(_line_runs, reads))
    shown = [
        row
        for index, row in enumerate(candidates)
        if (runs[index] - set().union(*runs[:index], *runs[index + 1 :])) & seen
    ]
    return shown[0] if len(shown) == 1 else None


def _matches_claim_price(row: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> bool:
    """Whether every false DONE among ``records`` was priced at ``row``'s risk threshold."""
    claims = [
        json.loads(record["reward_components"]).get(f"{REWARD_COMPONENT_PREFIX}claim", 0.0) for record in records
    ]
    return all(abs(claim + false_claim_cost(float(row["risk_t"]))) < 1e-9 for claim in claims if claim < 0)


def read_completion_log(
    source: str, records: Sequence[Mapping[str, Any]], task_rows: Sequence[Mapping[str, Any]], group_size: int
) -> list[EpisodeTranscript]:
    """The episodes of one completion-log file (its ``prompt``, ``completion`` and ``reward_components`` columns), in
    order, ``<source>:<row>`` each. Consecutive runs of ``group_size`` rows are the groups of one task the trainer
    writes; a group's task row is found among the ``task_rows`` sharing its prompt that a false DONE's claim price
    allows (it states the risk threshold) by :func:`identify_task_row` over the reads of the group's parsed episodes.
    Raises ``ValueError`` when the rows do not divide into such groups, or a group holds two prompts."""
    if len(records) % group_size:
        raise ValueError(f"{source}: {len(records)} rows do not divide into groups of {group_size}")
    by_prompt: dict[str, list[Mapping[str, Any]]] = {}
    for row in task_rows:
        by_prompt.setdefault(row["prompt"], []).append(row)
    transcripts = []
    for start in range(0, len(records), group_size):
        group = records[start : start + group_size]
        prompts = {task_prompt(record["prompt"]) for record in group}
        if len(prompts) != 1:
            raise ValueError(
                f"{source}: rows {start} to {start + group_size - 1} hold {len(prompts)} prompts, so they are not one "
                f"task's group: pass the run's num_generations as the group size"
            )
        parsed: list[tuple[tuple[Message, ...] | None, str | None]] = []
        for record in group:
            try:
                parsed.append((parse_completion_log(record["completion"]), None))
            except EpisodeRefused as error:
                parsed.append((None, error.cause))
        candidates = [row for row in by_prompt.get(prompts.pop(), []) if _matches_claim_price(row, group)]
        reads = [read for messages, _ in parsed if messages is not None for read in original_file_reads(messages)]
        row = identify_task_row(candidates, reads)
        task = None if row is None else TaskSource.from_row(row)
        for offset, (record, (messages, failure)) in enumerate(zip(group, parsed, strict=True)):
            logged = resolve_logged_ending(json.loads(record["reward_components"]))
            ending = resolve_stated_ending(logged, messages[-1] if messages else None)
            transcripts.append(EpisodeTranscript(f"{source}:{start + offset}", ending, task, messages, failure))
    return transcripts


def read_trajectory_transcripts(path: Path) -> tuple[list[EpisodeTranscript], Counter[str]]:
    """The episodes of a trajectory file ``eval_env.py --save_trajectories`` or ``eval_lucide.py`` wrote that hold
    the environment's record, ``<path>:<line>`` each, and the count of the others by the cause the outcome report
    leaves them out for. Its messages carry their reasoning where ``--save_reasoning`` kept it."""
    transcripts, left_out = [], Counter()
    with path.open(encoding="utf-8") as fh:
        for number, line in enumerate(fh, 1):
            record = json.loads(line)
            if record.get("type") != "episode":
                continue
            cause = find_left_out_cause(record)
            if cause is not None:
                left_out[cause] += 1
                continue
            outcome = record["info"][OUTCOME_KEY]
            if outcome["status"] is None:
                ending = NO_REPORT
            elif outcome["status"] == HANDOFF:
                ending = REPORTED_HANDOFF
            else:
                ending = TRUE_DONE if outcome["solved"] else FALSE_DONE
            task = TaskSource.from_row(outcome)
            messages = tuple(Message.from_dict(m) for m in record["messages"] if m["role"] != "system")
            ending = resolve_stated_ending(ending, messages[-1] if messages else None)
            level = record.get("reasoning_effort")
            transcripts.append(EpisodeTranscript(f"{path}:{number}", ending, task, messages, reasoning_effort=level))
    return transcripts, left_out
