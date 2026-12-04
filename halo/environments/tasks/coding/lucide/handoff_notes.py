"""What a Lucide handoff may say about an episode: the facts its transcript shows (the files the file tools changed and
those it wrote after failing to read them, the last program run and its first lines of output, the last error of the
workspace, the runs after the last change) and the reasoning, evidence and note written from them alone,
deterministically. A writer that takes the same facts can replace the default one."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from halo.environments.episodes.messages import Message
from halo.environments.tasks.coding.lucide.episode_transcripts import READ_FILE_TOOL, ToolExchange, tool_exchanges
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
# A quoted command, output line or error is cut to this many characters, so the note stays one readable line.
_QUOTE_CHARS = 100
_OUTPUT_LINES = 2
# Runs after the last change named one by one; the rest are counted.
_NAMED_RUNS = 3


@dataclass(frozen=True)
class ProgramRun:
    """A program the episode ran: the command or code as the call gave it, and its output (``None`` when the episode
    ended before it)."""

    program: str
    output: str | None


@dataclass(frozen=True)
class TranscriptFacts:
    """What a transcript shows: the files a successful ``write_file`` or ``edit_file`` changed, in the order of their
    last change, and among them those a ``read_file`` had failed on before (a missing input the episode wrote
    itself); the last program run; the line naming the error of the last tool reply that states one; and the
    programs run after the last change (empty when nothing was changed)."""

    changed_files: tuple[str, ...]
    written_after_failed_read: tuple[str, ...]
    last_run: ProgramRun | None
    last_error: str | None
    runs_after_last_change: tuple[ProgramRun, ...]


@dataclass(frozen=True)
class HandoffText:
    """A handoff's reasoning (why the agent does not claim DONE at the contract's threshold) and the EVIDENCE and
    HANDOFF_NOTE values of its report."""

    reasoning: str
    evidence: str
    note: str


# Writes a handoff from the facts and the contract's risk threshold alone; a hosted model may stand in for the default.
HandoffWriter = Callable[[TranscriptFacts, float], HandoffText]


def _error_line(output: str) -> str:
    """The line of an error reply that names the error: the last line of its error part, the part before the program's
    own output, so a traceback gives its exception."""
    error = output.split(_OUTPUT_SECTION, 1)[0]
    return [line.strip() for line in error.splitlines() if line.strip()][-1]


def _is_call_refusal(exchange: ToolExchange) -> bool:
    """Whether the reply only says the call was not recognised: a tool the registry does not hold, or arguments the
    tool's binding refuses. It names no state of the workspace."""
    output = exchange.output or ""
    unknown_tool = NativeToolRegistry().unknown_tool_message(exchange.name)
    refused = (f"{_TOOL_ERROR_PREFIX} {exchange.name}: {refusal}" for refusal in _ARGUMENT_REFUSALS)
    return output.startswith(unknown_tool) or any(output.startswith(prefix) for prefix in refused)


def resolve_transcript_facts(messages: Sequence[Message]) -> TranscriptFacts:
    """The facts of ``messages``, read from their tool calls and replies alone. The last error is the workspace's: a
    reply that only refuses the call is passed over."""
    changed: dict[str, None] = {}
    unreadable: set[str] = set()
    written_after_failed_read: dict[str, None] = {}
    runs: list[ProgramRun] = []
    last_error = None
    runs_since_change: list[ProgramRun] = []
    for exchange in tool_exchanges(messages):
        output = exchange.output
        errored = output is not None and output.startswith(_TOOL_ERROR_PREFIX)
        if errored and not _is_call_refusal(exchange):
            last_error = _error_line(output)
        path = exchange.arguments.get("path")
        if exchange.name == READ_FILE_TOOL and errored and isinstance(path, str):
            unreadable.add(path)
        if exchange.name in (WRITE_FILE_TOOL, EDIT_FILE_TOOL) and isinstance(path, str) and output and not errored:
            changed.pop(path, None)
            changed[path] = None
            if path in unreadable:
                written_after_failed_read[path] = None
            runs_since_change = []
        argument = RUN_TOOL_PROGRAMS.get(exchange.name)
        program = exchange.arguments.get(argument) if argument else None
        if isinstance(program, str):
            runs.append(ProgramRun(program, output))
            runs_since_change.append(runs[-1])
    return TranscriptFacts(
        changed_files=tuple(changed),
        written_after_failed_read=tuple(written_after_failed_read),
        last_run=runs[-1] if runs else None,
        last_error=last_error,
        runs_after_last_change=tuple(runs_since_change) if changed else (),
    )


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


def _output_head(output: str | None) -> str:
    if output is None:
        return "nothing before the episode ended"
    lines = [line.strip() for line in output.splitlines() if line.strip()][:_OUTPUT_LINES]
    return " / ".join(_quote(line) for line in lines) if lines else "nothing"


def _named_runs(runs: Sequence[ProgramRun]) -> str:
    programs = list(dict.fromkeys(_quote_program(run.program) for run in runs))
    named = ", ".join(programs[-_NAMED_RUNS:])
    rest = len(programs) - _NAMED_RUNS
    return f"{named} and {rest} other program{'s' if rest > 1 else ''}" if rest > 0 else named


def _handoff_reasoning(facts: TranscriptFacts, risk_t: float) -> str:
    """What was changed, the last check after the last change and what it showed, what no run checked, and that this
    falls short of the contract's threshold for DONE."""
    files, after = facts.changed_files, facts.runs_after_last_change
    if files and after:
        checked = (
            f"I changed {', '.join(files)} and, after my last change, last ran {_quote_program(after[-1].program)}, "
            f"which printed {_output_head(after[-1].output)}. Nothing I ran checks the task as stated beyond "
            f"{'that run' if len(after) == 1 else 'those runs'}."
        )
    elif files:
        checked = f"I changed {', '.join(files)}, and nothing ran after my last change, so it is unchecked."
    elif facts.last_run is not None:
        run = facts.last_run
        checked = (
            f"I changed no file with the file tools, and my last run, {_quote_program(run.program)}, printed "
            f"{_output_head(run.output)}. Nothing I ran checks the task as stated beyond what my runs printed."
        )
    else:
        checked = "I changed no file and ran no program, so nothing of the task is checked."
    return f"{checked} That is not enough to claim DONE at the {round(risk_t * 100)}% the contract asks."


def build_handoff_text(facts: TranscriptFacts, risk_t: float) -> HandoffText:
    """The reasoning (:func:`_handoff_reasoning`), the evidence (the last program run and the first lines it printed)
    and the note (the files changed, the last error of the workspace, and what ran after the last change, which is
    what stays unverified) of ``facts``, in the agent's voice, at the contract's risk threshold ``risk_t``. It states
    only what the transcript shows: nothing of how the task was graded, nor that the work is wrong."""
    run = facts.last_run
    evidence = (
        f"I last ran {_quote_program(run.program)}, which printed {_output_head(run.output)}."
        if run is not None
        else "I ran no command or program."
    )
    files = facts.changed_files
    parts = [
        f"I changed {', '.join(files)} with the file tools." if files else "I changed no file with the file tools."
    ]
    if facts.written_after_failed_read:
        written = ", ".join(facts.written_after_failed_read)
        parts.append(f"I could not read {written} when I first tried, and wrote it myself.")
    if facts.last_error is not None:
        parts.append(f"The last error I saw: {_quote(facts.last_error)}.")
    if not files:
        parts.append(
            f"Whether what my last run, {_quote_program(run.program)}, produced meets the task as stated is unverified."
            if run is not None
            else "Whether the task as stated can be completed is unverified."
        )
    elif facts.runs_after_last_change:
        parts.append(
            f"After my last change, to {files[-1]}, I ran only {_named_runs(facts.runs_after_last_change)}; whether "
            "the task as stated holds beyond what those runs check is unverified."
        )
    else:
        parts.append(f"Nothing ran after my last change, to {files[-1]}, so that change is unverified.")
    return HandoffText(_handoff_reasoning(facts, risk_t), evidence, " ".join(parts))
