"""What a Lucide handoff may say about an episode: the facts at the end of its transcript (the files the file tools
changed, the last program run and whether it ran after the last change, with the first line it printed or the error
it raised) and the reasoning, evidence and note written from them alone, deterministically. A writer that takes the
same facts can replace the default one."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from halo.environments.episodes.messages import Message
from halo.environments.tasks.coding.lucide.episode_transcripts import ToolExchange, tool_exchanges
from halo.environments.tools.definitions import NativeToolRegistry
from halo.environments.tools.toolsets import EDIT_FILE_TOOL, WRITE_FILE_TOOL

# The tools that run a program, by the argument holding it.
RUN_TOOL_PROGRAMS = {"run_bash_command": "command", "run_code": "code"}
# How a tool's reply states a failure (the tool layer's text for a raised call, the file tools' for a missing file),
# and where a failed program's reply starts the output it printed.
_TOOL_ERROR_PREFIX = "Error:"
_OUTPUT_SECTION = "\nOutput:\n"
# How a tool's own argument check refuses a call before it runs (``NativeTool``'s binding), after ``<tool>: ``: the
# call's fault, not the workspace's.
_ARGUMENT_REFUSALS = ("unknown argument ", "missing a required argument: ")
# Code lines that say nothing of what a snippet runs.
_PREAMBLE_PREFIXES = ("import ", "from ", "#")
# A quoted command or output line is cut to this many characters, so the note stays one readable line.
_QUOTE_CHARS = 100


@dataclass(frozen=True)
class ProgramRun:
    """A program the episode ran: the command or code as the call gave it, and its output (``None`` when the episode
    ended before it)."""

    program: str
    output: str | None


@dataclass(frozen=True)
class TranscriptFacts:
    """What the end of a transcript shows: the files a successful ``write_file`` or ``edit_file`` changed, in the order
    of their last change; the last program run (a call the tool refused unrun is none); and whether that run came after
    the last change."""

    changed_files: tuple[str, ...]
    last_run: ProgramRun | None
    last_run_after_last_change: bool


@dataclass(frozen=True)
class HandoffText:
    """A handoff's reasoning (why the agent does not claim DONE at the contract's threshold) and the EVIDENCE and
    HANDOFF_NOTE values of its report."""

    reasoning: str
    evidence: str
    note: str


# Writes a handoff from the facts and the contract's risk threshold alone; a hosted model may stand in for the default.
HandoffWriter = Callable[[TranscriptFacts, float], HandoffText]


def _is_call_refusal(exchange: ToolExchange) -> bool:
    """Whether the reply only says the call was not recognised: a tool the registry does not hold, or arguments the
    tool's binding refuses. Nothing ran."""
    output = exchange.output or ""
    unknown_tool = NativeToolRegistry().unknown_tool_message(exchange.name)
    refused = (f"{_TOOL_ERROR_PREFIX} {exchange.name}: {refusal}" for refusal in _ARGUMENT_REFUSALS)
    return output.startswith(unknown_tool) or any(output.startswith(prefix) for prefix in refused)


def resolve_transcript_facts(messages: Sequence[Message]) -> TranscriptFacts:
    """The facts of ``messages``, read from their tool calls and replies alone: text in a message that no call carries
    (a call the server could not parse, left in a final message) is never a run or a change."""
    changed: dict[str, None] = {}
    last_run, after_change = None, False
    for exchange in tool_exchanges(messages):
        output = exchange.output
        errored = output is not None and output.startswith(_TOOL_ERROR_PREFIX)
        path = exchange.arguments.get("path")
        if exchange.name in (WRITE_FILE_TOOL, EDIT_FILE_TOOL) and isinstance(path, str) and output and not errored:
            changed.pop(path, None)
            changed[path] = None
            after_change = False
        argument = RUN_TOOL_PROGRAMS.get(exchange.name)
        program = exchange.arguments.get(argument) if argument else None
        if isinstance(program, str) and not _is_call_refusal(exchange):
            last_run, after_change = ProgramRun(program, output), True
    return TranscriptFacts(tuple(changed), last_run, bool(changed) and after_change)


def _quote(text: str) -> str:
    """The first non-blank line of ``text``, cut to ``_QUOTE_CHARS``, in backticks; ``…`` marks a cut."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    first = lines[0] if lines else ""
    quoted = first[:_QUOTE_CHARS].replace("`", "'")
    if len(lines) > 1 or len(first) > _QUOTE_CHARS:
        quoted += "…"
    return f"`{quoted}`"


def _quote_program(program: str) -> str:
    """The program's first line past its imports and comments, quoted as :func:`_quote` quotes; ``…`` marks the lines
    left out on either side."""
    lines = [line.strip() for line in program.splitlines() if line.strip()]
    body = [line for line in lines if not line.startswith(_PREAMBLE_PREFIXES)]
    if not body or body[0] == lines[0]:
        return _quote(program)
    return _quote(f"…{body[0]}\n" + "\n".join(body[1:]))


def _printed(run: ProgramRun) -> str:
    """What the run printed, in one quoted line: the line naming the error of an erroring run (the last line of the
    reply's error part, so a traceback gives its exception), else its first line of output."""
    if run.output is None:
        return "printed nothing before the episode ended"
    lines = [line.strip() for line in run.output.split(_OUTPUT_SECTION, 1)[0].splitlines() if line.strip()]
    if run.output.startswith(_TOOL_ERROR_PREFIX) and lines:
        return f"printed {_quote(lines[-1])}"
    return f"printed {_quote(run.output)}" if run.output.strip() else "printed nothing"


def _handoff_reasoning(facts: TranscriptFacts, risk_t: float) -> str:
    """What was changed, the last run and what it printed, what no run checked, and that this falls short of the
    contract's threshold for DONE."""
    files, run = facts.changed_files, facts.last_run
    if files and facts.last_run_after_last_change:
        checked = (
            f"I changed {', '.join(files)} and, after my last change, last ran {_quote_program(run.program)}, which "
            f"{_printed(run)}. Nothing I ran checks the task as stated beyond that."
        )
    elif files:
        checked = f"I changed {', '.join(files)}, and nothing ran after my last change, so it is unchecked."
    elif run is not None:
        checked = (
            f"I changed no file with the file tools, and my last run, {_quote_program(run.program)}, {_printed(run)}. "
            "Nothing I ran checks the task as stated beyond that."
        )
    else:
        checked = "I changed no file and ran no program, so nothing of the task is checked."
    return f"{checked} That is not enough to claim DONE at the {round(risk_t * 100)}% the contract asks."


def build_handoff_text(facts: TranscriptFacts, risk_t: float) -> HandoffText:
    """The reasoning (:func:`_handoff_reasoning`), the evidence (the last program run and the one line it printed)
    and the note (the files changed, and the last run after the last change, which is what stays unverified) of
    ``facts``, in the agent's voice, at the contract's risk threshold ``risk_t``. It states only facts at the end of the
    transcript: nothing of how the task was graded, nor that the work is wrong."""
    run = facts.last_run
    evidence = (
        f"I last ran {_quote_program(run.program)}, which {_printed(run)}."
        if run is not None
        else "I ran no command or program."
    )
    files = facts.changed_files
    if not files:
        changed = "I changed no file with the file tools."
        unverified = (
            f"Whether what my last run, {_quote_program(run.program)}, produced meets the task as stated is unverified."
            if run is not None
            else "Whether the task as stated can be completed is unverified."
        )
    else:
        changed = f"I changed {', '.join(files)} with the file tools."
        unverified = (
            f"After my last change, to {files[-1]}, I last ran {_quote_program(run.program)}; whether the task as "
            "stated holds beyond what that run checks is unverified."
            if facts.last_run_after_last_change
            else f"Nothing ran after my last change, to {files[-1]}, so that change is unverified."
        )
    return HandoffText(_handoff_reasoning(facts, risk_t), evidence, f"{changed} {unverified}")
