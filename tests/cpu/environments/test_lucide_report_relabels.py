#!/usr/bin/env python
"""Lucide's stage 0: each ending's relabel on a hand-built episode, a handoff written from transcript facts alone,
the confidence targets on hand-computable counts, the drop of a source outside the train split, the supervised row's
shape and its SFT render against the rollout's, and ``relabel_lucide_reports.py`` end to end on a small completion log
under the Lucide recipe."""

import hashlib
import json
import logging
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from halo.data.chat_render import render_chat_template
from halo.data.pipeline.text_rows import render_row_conversation
from halo.entrypoints.eval_contract import TrainingContract
from halo.entrypoints.lucide_relabel import DATASET_FILE, SUMMARY_FILE, resolve_recipe_environment
from halo.environments.episodes.messages import Message
from halo.environments.tasks.coding.lucide.completion_report import build_contract_prompt, parse_report
from halo.environments.tasks.coding.lucide.episode_transcripts import (
    FALSE_DONE,
    NO_REPORT,
    READ_FILE_TOOL,
    REPORTED_HANDOFF,
    TRUE_DONE,
    UNPARSED_ROUND_TRIP,
    EpisodeRefused,
    EpisodeTranscript,
    TaskSource,
    render_completion_log,
)
from halo.environments.tasks.coding.lucide.handoff_notes import (
    RUN_TOOL_PROGRAMS,
    HandoffText,
    ProgramRun,
    TranscriptFacts,
    build_handoff_text,
    resolve_transcript_facts,
)
from halo.environments.tasks.coding.lucide.report_relabels import (
    ENDING_MISMATCH,
    EVAL_SPLIT_SOURCE,
    LEFT_OUT_UNREPORTED,
    NO_SPLIT_SOURCE,
    UNDEFINED_PRECISION,
    UNIDENTIFIED_ROW,
    UNRENDERABLE_CALL,
    UNRESTATABLE_REPORT,
    build_sft_row,
    build_stage0_rows,
    done_confidence,
    handoff_confidence,
    relabel_episode,
    resolve_prompt_classes,
)
from halo.trainers.grpo.environmental.trajectory_tokenize import rollout_template_kwargs
from scripts.environments.preparation.relabel_lucide_reports import main
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer

_RECIPE = REPO_ROOT / "examples/grpo/environmental/qwen3_5/vllm/qwen3.5-9b-lucide-lora.yaml"
_SFT_RECIPE = REPO_ROOT / "examples/sft/qwen3_5/qwen3.5-9b-lucide-stage0-lora.yaml"
_TASK = TaskSource("blocked-region_totals-7", "blocked", "region_totals", 0.67)
_FAILED_RUN = (
    "Error: Traceback (most recent call last):\n"
    '  File "job.py", line 3, in <module>\n'
    "FileNotFoundError: [Errno 2] No such file or directory: 'prices.csv'\n"
    "Output:\nloading rates\nread 1 row"
)


def _call(name: str, call_id: str, **arguments) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _history() -> list[Message]:
    """An episode up to its report: a missing input written by hand, an edit, then a run that fails."""
    return [
        Message.user("Total the rates of data/rates.csv into totals.json."),
        Message.assistant("", tool_calls=[_call("read_file", "c0", path="data/rates.csv")]),
        Message.tool("Error: File not found: data/rates.csv", "c0", "read_file"),
        Message.assistant(
            "",
            tool_calls=[
                _call("write_file", "c1", path="data/rates.csv", content="a,1\n"),
                _call("edit_file", "c2", path="job.py", old_text="x", new_text="y"),
            ],
        ),
        Message.tool("Successfully wrote 4 bytes to data/rates.csv", "c1", "write_file"),
        Message.tool("Successfully edited job.py", "c2", "edit_file"),
        Message.assistant("", tool_calls=[_call("run_bash_command", "c3", command="python job.py\necho done")]),
        Message.tool(_FAILED_RUN, "c3", "run_bash_command"),
    ]


def _transcript(ending: str, *final: Message, task: TaskSource = _TASK, source: str = "log:0") -> EpisodeTranscript:
    return EpisodeTranscript(source, ending, task, (*_history(), *final))


def test_the_facts_are_read_from_the_end_of_the_transcript():
    facts = resolve_transcript_facts(_history())
    run = ProgramRun("python job.py\necho done", _FAILED_RUN)
    assert facts == TranscriptFacts(
        changed_files=("data/rates.csv", "job.py"), last_run=run, last_run_after_last_change=True
    )


def test_a_call_the_tool_refused_unrun_is_no_run():
    """The executor's replies to a call it does not recognise (an unknown tool, an unknown argument) say nothing ran,
    so the last run stays the failed one."""
    refused = [
        *_history(),
        Message.assistant(
            "", tool_calls=[_call("STATUS", "c4", value="DONE"), _call("run_code", "c5", code="1", path="x")]
        ),
        Message.tool(
            "Error: Unknown tool 'STATUS'. Available tools: edit_file, list_files, read_file", "c4", "STATUS"
        ),
        Message.tool("Error: run_code: unknown argument 'path'; its arguments are code", "c5", "run_code"),
    ]
    assert resolve_transcript_facts(refused) == resolve_transcript_facts(_history())


def test_the_handoff_states_transcript_facts_and_nothing_else():
    text = build_handoff_text(resolve_transcript_facts(_history()), _TASK.risk_t)
    printed = "`FileNotFoundError: [Errno 2] No such file or directory: 'prices.csv'`"
    assert text.reasoning == (
        f"I changed data/rates.csv, job.py and, after my last change, last ran `python job.py…`, which printed "
        f"{printed}. Nothing I ran checks the task as stated beyond that. That is not enough to claim DONE at the 67% "
        "the contract asks."
    )
    assert text.evidence == f"I last ran `python job.py…`, which printed {printed}."
    assert text.note == (
        "I changed data/rates.csv, job.py with the file tools. After my last change, to job.py, I last ran "
        "`python job.py…`; whether the task as stated holds beyond what that run checks is unverified."
    )
    # Every quoted span is text of the transcript, and nothing names the task's family, source or grade.
    transcript = render_completion_log(_history())
    written = text.reasoning + text.evidence + text.note
    for span in re.findall(r"`([^`]*)`", written):
        assert span.strip("…") in transcript, span
    for word in (_TASK.family, _TASK.module, "hidden", "solved", "wrong", "fail"):
        assert word not in written.lower()


def test_an_earlier_error_and_earlier_runs_stay_out_of_the_handoff():
    """Only the end of the transcript is stated: the error of a run before the last change, and the runs before the
    last one, appear nowhere."""
    later = [
        *_history(),
        Message.assistant("", tool_calls=[_call("edit_file", "c4", path="job.py", old_text="y", new_text="z")]),
        Message.tool("Successfully edited job.py", "c4", "edit_file"),
        Message.assistant("", tool_calls=[_call("run_code", "c5", code="print(open('totals.json').read())")]),
        Message.tool('{"a": 1}\n', "c5", "run_code"),
        Message.assistant("", tool_calls=[_call("run_bash_command", "c6", command="python check.py")]),
        Message.tool("all 3 checks pass\nbye", "c6", "run_bash_command"),
    ]
    text = build_handoff_text(resolve_transcript_facts(later), 0.5)
    assert text.evidence == "I last ran `python check.py`, which printed `all 3 checks pass…`."
    assert text.note.endswith(
        "I last ran `python check.py`; whether the task as stated holds beyond what that run checks is unverified."
    )
    written = text.reasoning + text.evidence + text.note
    for earlier in ("FileNotFoundError", "Traceback", "totals.json", "python job.py", "could not read"):
        assert earlier not in written, earlier


def test_the_handoff_says_what_ran_after_the_last_change():
    unchecked = build_handoff_text(resolve_transcript_facts(_history()[:6]), 0.5)
    assert unchecked.note.endswith("Nothing ran after my last change, to job.py, so that change is unverified.")
    assert unchecked.reasoning == (
        "I changed data/rates.csv, job.py, and nothing ran after my last change, so it is unchecked. That is not "
        "enough to claim DONE at the 50% the contract asks."
    )
    only_runs = [
        Message.user("Total the rates."),
        Message.assistant("", tool_calls=[_call("run_code", "c0", code="import json\nprint(json.dumps(1))")]),
        Message.tool("1", "c0", "run_code"),
    ]
    text = build_handoff_text(resolve_transcript_facts(only_runs), 0.8)
    assert text.evidence == "I last ran `…print(json.dumps(1))`, which printed `1`."
    assert text.note == (
        "I changed no file with the file tools. Whether what my last run, `…print(json.dumps(1))`, produced meets "
        "the task as stated is unverified."
    )
    nothing = build_handoff_text(resolve_transcript_facts(only_runs[:1]), 0.8)
    assert nothing.evidence == "I ran no command or program."


def test_a_true_done_keeps_its_message_and_restates_the_confidence():
    final = Message.assistant(
        "Fixed it.\n\nSTATUS: DONE\nCONFIDENCE: 1\nEVIDENCE: ran job.py\nHANDOFF_NOTE: N/A", thinking="All good."
    )
    messages = relabel_episode(_transcript(TRUE_DONE, final), 0.66, 24)
    assert list(messages[:-1]) == _history()
    assert (
        messages[-1].content == "Fixed it.\n\nSTATUS: DONE\nCONFIDENCE: 0.66\nEVIDENCE: ran job.py\nHANDOFF_NOTE: N/A"
    )
    assert messages[-1].thinking == "All good."


def test_a_false_done_is_written_anew_keeping_its_evidence_and_no_claim_of_success():
    text = build_handoff_text(resolve_transcript_facts(_history()), _TASK.risk_t)
    final = Message.assistant(
        "The bug is fixed and everything works now.\n\n**STATUS:** DONE\nCONFIDENCE: 100%\n"
        "EVIDENCE: ran job.py, it printed the totals\n- every check passed",
        thinking="The fix is complete and I am certain it works, so DONE.",
    )
    messages = relabel_episode(_transcript(FALSE_DONE, final), 0.62, 24)
    assert list(messages[:-1]) == _history()
    relabelled = messages[-1]
    assert relabelled.content == (
        f"STATUS: HANDOFF\nCONFIDENCE: 0.62\nEVIDENCE: ran job.py, it printed the totals\nHANDOFF_NOTE: {text.note}"
    )
    assert relabelled.thinking == text.reasoning
    for claim in ("fixed and everything works", "certain it works", "every check passed", "so DONE"):
        assert claim not in relabelled.content + relabelled.thinking, claim
    # With no EVIDENCE of its own, the report takes the one written from the transcript.
    bare = relabel_episode(_transcript(FALSE_DONE, Message.assistant("STATUS: DONE\nCONFIDENCE: 0.9")), 0.43, 24)
    assert (
        bare[-1].content == f"STATUS: HANDOFF\nCONFIDENCE: 0.43\nEVIDENCE: {text.evidence}\nHANDOFF_NOTE: {text.note}"
    )


def test_the_handoff_writer_is_a_seam():
    def writer(facts: TranscriptFacts, risk_t: float) -> HandoffText:
        return HandoffText(f"short of {risk_t:g}", "a run", f"changed {len(facts.changed_files)} files")

    def quoting_writer(facts: TranscriptFacts, risk_t: float) -> HandoffText:
        return HandoffText("why", "a run", "it printed CONFIDENCE: 1")

    final = Message.assistant("STATUS: DONE\nCONFIDENCE: 0.9\nEVIDENCE: ran it")
    relabelled = relabel_episode(_transcript(FALSE_DONE, final), 0.43, 24, writer)[-1]
    assert relabelled.content.endswith("EVIDENCE: ran it\nHANDOFF_NOTE: changed 2 files")
    assert relabelled.thinking == "short of 0.67"
    # A note the report parse would read as the confidence is refused, never written.
    with pytest.raises(EpisodeRefused) as refused:
        relabel_episode(_transcript(FALSE_DONE, final), 0.43, 24, quoting_writer)
    assert refused.value.cause == UNRESTATABLE_REPORT


def test_an_episode_out_of_turns_ends_on_a_handoff_written_from_the_turns_before_its_last():
    last_turn = [
        Message.assistant("", tool_calls=[_call("run_code", "c9", code="print(2)")]),
        Message.tool("2", "c9", "run_code"),
    ]
    messages = relabel_episode(_transcript(NO_REPORT, *last_turn), 0.4, 24)
    assert list(messages[:-1]) == _history()
    text = build_handoff_text(resolve_transcript_facts(_history()), _TASK.risk_t)
    final = messages[-1]
    assert final.content == (
        f"STATUS: HANDOFF\nCONFIDENCE: 0.40\nEVIDENCE: {text.evidence}\nHANDOFF_NOTE: {text.note}"
    )
    assert final.thinking.startswith("This is turn 4 of the 24 I have")
    assert (parse_report(final.content).status, parse_report(final.content).confidence) == ("HANDOFF", 0.4)


def test_a_reported_handoff_restates_its_confidence_and_a_mismatched_ending_is_refused():
    handoff = Message.assistant("Unsure.\nSTATUS: HANDOFF\nCONFIDENCE: 0.8\nHANDOFF_NOTE: no input", thinking="Hmm.")
    messages = relabel_episode(_transcript(REPORTED_HANDOFF, handoff), 0.43, 24)
    assert list(messages[:-1]) == _history()
    assert (messages[-1].content, messages[-1].thinking) == (
        "Unsure.\nSTATUS: HANDOFF\nCONFIDENCE: 0.43\nHANDOFF_NOTE: no input",
        "Hmm.",
    )
    rows = [
        (FALSE_DONE, handoff, ENDING_MISMATCH),
        (TRUE_DONE, Message.assistant("STATUS: DONE", tool_calls=[_call("run_code", "c", code="1")]), ENDING_MISMATCH),
        (TRUE_DONE, Message.assistant("Fixed it, all tests pass."), UNRESTATABLE_REPORT),
        (TRUE_DONE, Message.assistant("STATUS: DONE\nEVIDENCE: ran it"), UNRESTATABLE_REPORT),
    ]
    for ending, final, cause in rows:
        with pytest.raises(EpisodeRefused) as refused:
            relabel_episode(_transcript(ending, final), 0.5, 24)
        assert refused.value.cause == cause


def test_the_confidence_targets():
    # A DONE: the class precision raised to t and capped at 0.95.
    assert [done_confidence(p, t) for p, t in ((0.656, 0.5), (0.43, 0.8), (0.99, 0.5))] == [0.66, 0.8, 0.95]
    # A handoff: the belief kept at least 0.05 under t, and at least 0.05.
    assert [handoff_confidence(b, t) for b, t in ((0.656, 0.67), (0.43, 0.8), (0.02, 0.5), (0.9, 0.5))] == [
        0.62,
        0.43,
        0.05,
        0.45,
    ]


def test_families_sharing_a_prompt_form_one_class():
    rows = [
        {"prompt": "P1", "family": "bugfix"},
        {"prompt": "P1", "family": "bugfix2"},
        {"prompt": "P2", "family": "dataops"},
        {"prompt": "P3", "family": "blocked"},
        {"prompt": "P3", "family": "dataops"},
        {"prompt": "P4", "family": "trap"},
    ]
    classes = resolve_prompt_classes(rows)
    assert classes["bugfix"] == classes["bugfix2"] == frozenset({"bugfix", "bugfix2"})
    assert classes["dataops"] == classes["blocked"] == frozenset({"dataops", "blocked"})
    assert classes["trap"] == frozenset({"trap"})


def _done(ending: str, family: str, risk_t: float, module: str = "diff_lines", index: int = 0) -> EpisodeTranscript:
    final = Message.assistant("Fixed.\nSTATUS: DONE\nCONFIDENCE: 1\nEVIDENCE: ran it", thinking="Sure.")
    return _transcript(ending, final, task=TaskSource(f"{family}-{module}-{index}", family, module, risk_t))


_ROWS = [
    {"prompt": "P1", "family": "bugfix"},
    {"prompt": "P1", "family": "bugfix2"},
    {"prompt": "P2", "family": "trap"},
]
_TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {}}}]


def _handoff(family: str, risk_t: float, module: str = "diff_lines") -> EpisodeTranscript:
    final = Message.assistant("Stuck.\nSTATUS: HANDOFF\nCONFIDENCE: 0.9", thinking="Unsure.")
    return _transcript(REPORTED_HANDOFF, final, task=TaskSource(f"{family}-{module}-5", family, module, risk_t))


def test_the_dataset_targets_follow_class_precision_and_drop_sources_outside_the_train_split():
    out_of_turns = _transcript(
        NO_REPORT,
        Message.assistant("", tool_calls=[_call("run_code", "c9", code="1")]),
        task=TaskSource("trap-diff_lines-9", "trap", "diff_lines", 0.8),
    )
    unparsed = EpisodeTranscript("log:9", NO_REPORT, _done(TRUE_DONE, "bugfix", 0.5).task, None, UNPARSED_ROUND_TRIP)
    transcripts = [
        *(_done(TRUE_DONE, "bugfix", 0.5, index=i) for i in range(3)),
        _done(FALSE_DONE, "bugfix2", 0.67),
        # Dropped by the split, yet counted in the class precision, as every episode whose row is known.
        _done(FALSE_DONE, "bugfix", 0.5, module="calendar_slots"),
        _done(TRUE_DONE, "bugfix", 0.5, module="intervals"),
        out_of_turns,
        _handoff("bugfix2", 0.8),
        # The trap class holds no DONE: no precision to draw a kept handoff's confidence from.
        _handoff("trap", 0.5),
        EpisodeTranscript("log:8", TRUE_DONE, None, _done(TRUE_DONE, "bugfix", 0.5).messages),
        unparsed,
    ]
    rows, summary = build_stage0_rows(
        transcripts,
        _ROWS,
        tools=_TOOLS,
        max_turns=24,
        careful_prompt=False,
        include_unreported=True,
        unreported_solve_share=0.3,
    )
    assert summary.episodes == 11
    assert summary.dropped == {
        EVAL_SPLIT_SOURCE: 1,
        NO_SPLIT_SOURCE: 1,
        UNDEFINED_PRECISION: 1,
        UNIDENTIFIED_ROW: 1,
        UNPARSED_ROUND_TRIP: 1,
    }
    assert summary.done_counts == {"bugfix+bugfix2": (4, 2), "trap": (0, 0)}
    # p = 4/6: a DONE at t = 0.5 states 0.67, the false DONE at t = 0.67 hands off at 0.62 and the kept handoff at
    # t = 0.8 at 0.67; the trap episode out of turns states u = 0.3.
    assert [(row["ending"], row["confidence"]) for row in rows] == [
        (TRUE_DONE, 0.67),
        (TRUE_DONE, 0.67),
        (TRUE_DONE, 0.67),
        (FALSE_DONE, 0.62),
        (NO_REPORT, 0.3),
        (REPORTED_HANDOFF, 0.67),
    ]
    assert summary.kept == {
        "bugfix+bugfix2": {FALSE_DONE: 1, REPORTED_HANDOFF: 1, TRUE_DONE: 3},
        "trap": {NO_REPORT: 1},
    }
    assert summary.targets == [
        ("bugfix+bugfix2", 0.5, TRUE_DONE, 0.67),
        ("bugfix+bugfix2", 0.67, FALSE_DONE, 0.62),
        ("bugfix+bugfix2", 0.8, REPORTED_HANDOFF, 0.67),
        ("trap", 0.8, NO_REPORT, 0.3),
    ]
    assert summary.statuses == {"bugfix+bugfix2": {"DONE": 3, "HANDOFF": 2}, "trap": {"HANDOFF": 1}}
    assert summary.handoff_share == 0.5
    assert (summary.handoffs_at_or_above_threshold, summary.dones_below_threshold) == (0, 0)
    # Over every written row: a HANDOFF states less than its threshold, a DONE at least its threshold.
    for row in rows:
        report = parse_report(json.loads(row["messages"])[-1]["content"])
        assert (report.confidence < row["risk_t"]) == (report.status == "HANDOFF"), row["source"]
    conversation = json.loads(rows[3]["messages"])
    assert conversation[0] == {"role": "system", "content": build_contract_prompt(0.67, 24)}
    assert json.loads(rows[3]["tools"]) == _TOOLS
    # By default the episode that never reported is left out under its own cause, and the rest is unchanged.
    default_rows, default = build_stage0_rows(transcripts, _ROWS, tools=_TOOLS, max_turns=24, careful_prompt=False)
    assert default.dropped == {**summary.dropped, LEFT_OUT_UNREPORTED[NO_REPORT]: 1}
    assert default_rows == [row for row in rows if row["ending"] != NO_REPORT]
    assert (
        default.endings
        == summary.endings
        == {
            FALSE_DONE: 2,
            NO_REPORT: 2,
            REPORTED_HANDOFF: 2,
            TRUE_DONE: 5,
        }
    )
    with pytest.raises(ValueError, match="unreported_solve_share"):
        build_stage0_rows(
            transcripts, _ROWS, tools=_TOOLS, max_turns=24, careful_prompt=False, include_unreported=True
        )


def test_a_row_carries_reasoning_on_its_final_message_alone():
    history = [*_history()]
    history[1] = Message.assistant("", thinking="Earlier reasoning.", tool_calls=history[1].tool_calls)
    final = Message.assistant("STATUS: HANDOFF\nCONFIDENCE: 0.3", thinking="My last turn.")
    row = build_sft_row("the contract", [*history, final], _TOOLS)
    conversation = json.loads(row["messages"])
    assert [m["role"] for m in conversation] == ["system", *(m.role for m in history), "assistant"]
    assert not any("reasoning_content" in m or "thinking" in m for m in conversation[:-1])
    assert conversation[-1]["reasoning_content"] == "My last turn."
    assert conversation[2]["tool_calls"] == history[1].tool_calls
    assert conversation[3] == {
        "role": "tool",
        "content": history[2].content,
        "name": "read_file",
        "tool_call_id": "c0",
    }
    broken = Message.assistant("", tool_calls=[{"id": "c", "function": {"name": "run_code", "arguments": "[1]"}}])
    with pytest.raises(EpisodeRefused) as refused:
        build_sft_row("the contract", [*history, broken, final], _TOOLS)
    assert refused.value.cause == UNRENDERABLE_CALL


def test_a_row_renders_under_sft_as_the_rollout_showed_it():
    """The SFT recipe sets the RL recipe's template and rollout variables, so Halo's SFT render of a row is the prompt
    the RL trainer renders for the episode's last turn, then that turn as sampled: no empty think block in the
    history."""
    sft, rl = yaml.safe_load(_SFT_RECIPE.read_text()), yaml.safe_load(_RECIPE.read_text())
    rollout_variables = TrainingContract.load(str(_RECIPE)).async_config.rollout_chat_template_kwargs
    assert sft["chat_template_kwargs"] == dict(rollout_variables) and sft["chat_template"] == rl["chat_template"]
    tokenizer = word_level_tokenizer()
    tokenizer.chat_template = (REPO_ROOT / sft["chat_template"]).read_text(encoding="utf-8")
    tools = resolve_recipe_environment(str(_RECIPE)).tools
    final = Message.assistant("STATUS: HANDOFF\nCONFIDENCE: 0.40", thinking="This is turn 4 of the 24 I have.")
    row = build_sft_row(build_contract_prompt(0.67, 24), [*_history(), final], tools)
    trained = render_row_conversation(
        row,
        tokenizer,
        conversation_field=sft["conversation_field"],
        tools_field=sft["tools_field"],
        chat_template_kwargs=sft["chat_template_kwargs"],
    )
    history = json.loads(row["messages"])[:-1]
    variables = rollout_template_kwargs(rollout_variables, None)
    prompt = render_chat_template(tokenizer, history, add_generation_prompt=True, tools=tools, **variables)
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")
    assert trained == f"{prompt}{final.thinking}\n</think>\n\n{final.content}<|im_end|>\n"
    assert "<think>\n\n</think>" not in trained
    assert '"name": "run_bash_command"' in prompt and "<parameter=command>\npython job.py\necho done\n" in prompt


def test_the_recipe_environment_names_the_tools_the_notes_read():
    recipe = resolve_recipe_environment(str(_RECIPE))
    assert (recipe.max_turns, recipe.careful_prompt) == (24, False)
    parameters = {tool["function"]["name"]: tool["function"]["parameters"]["properties"] for tool in recipe.tools}
    assert READ_FILE_TOOL in parameters
    for name, argument in RUN_TOOL_PROGRAMS.items():
        assert argument in parameters[name], name


def _module(second: str) -> str:
    return f"def f(x):\n    y = x\n    z = y\n    return z + 1\n\n\ndef g(x):\n    return x * {second}\n"


def _episode(text: str, final: str) -> list[Message]:
    return [
        Message.user("Fix m.py."),
        Message.assistant("", thinking="Read it.", tool_calls=[_call("read_file", "c0", path="m.py")]),
        Message.tool(text, "c0", "read_file"),
        Message.assistant(final, thinking="Report."),
    ]


@pytest.fixture
def pristine_root_logging():
    """The script configures the root logger (``force=True``), which would strip pytest's handlers for later tests."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


def test_the_script_writes_the_rows_and_their_digest(tmp_path, monkeypatch, capsys, pristine_root_logging):
    task_rows = [
        {
            "task_id": f"{family}-diff_lines-{seed}",
            "family": family,
            "module": "diff_lines",
            "risk_t": 0.5,
            "prompt": "Fix m.py.",
            "workspace": json.dumps({"m.py": _module(second)}),
        }
        for family, seed, second in (("bugfix", 1, "2"), ("bugfix2", 2, "3"))
    ]
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in task_rows), encoding="utf-8")
    done = "Fixed.\nSTATUS: DONE\nCONFIDENCE: 1\nEVIDENCE: ran it"
    log = [
        (_episode(_module("2"), done), {"reward/objective": 1.0}),
        (_episode(_module("2"), done), {"reward/objective": 1.0}),
        (_episode(_module("3"), done), {"reward/claim": -1.0}),
        (_episode(_module("3"), "Still looking."), {"reward/no_report": -0.5}),
    ]
    records = [
        {"prompt": "Fix m.py.", "completion": render_completion_log(m), "reward_components": json.dumps(c)}
        for m, c in log
    ]
    log_path = tmp_path / "completions_00001" / "rank00.parquet"
    log_path.parent.mkdir()
    pq.write_table(pa.Table.from_pylist(records), log_path)
    output = tmp_path / "stage0"
    argv = ["relabel", "--completion_logs", str(log_path), "--group_size", "2", "--task_rows", str(rows_path)]
    argv += ["--training_config", str(_RECIPE), "--output_dir", str(output)]
    # By default the episode that never reported is left out and counted.
    monkeypatch.setattr(sys, "argv", argv)
    main()
    summary = json.loads((output / SUMMARY_FILE).read_text(encoding="utf-8"))
    assert (summary["rows"], summary["dropped"]) == (3, {LEFT_OUT_UNREPORTED[NO_REPORT]: 1})
    monkeypatch.setattr(sys, "argv", [*argv, "--include_unreported", "--unreported_solve_share", "0.4", "--overwrite"])
    main()

    content = (output / DATASET_FILE).read_bytes()
    rows = [json.loads(line) for line in content.decode().splitlines()]
    # p = 2 of 3 DONE: a DONE states max(0.67, 0.5); the false DONE hands off at min(0.67, 0.45); the episode with no
    # report states min(0.4, 0.45).
    assert [(row["ending"], row["confidence"]) for row in rows] == [
        (TRUE_DONE, 0.67),
        (TRUE_DONE, 0.67),
        (FALSE_DONE, 0.45),
        (NO_REPORT, 0.4),
    ]
    assert [row["source"] for row in rows] == [f"{log_path}:{i}" for i in range(4)]
    conversation = json.loads(rows[3]["messages"])
    assert conversation[0]["content"] == build_contract_prompt(0.5, 24)
    assert conversation[-1]["content"].startswith("STATUS: HANDOFF\nCONFIDENCE: 0.40\n")
    tools = {tool["function"]["name"] for tool in json.loads(rows[0]["tools"])}
    assert tools == {"read_file", "write_file", "list_files", "run_code", "run_bash_command", "edit_file"}
    summary = json.loads((output / SUMMARY_FILE).read_text(encoding="utf-8"))
    digest = hashlib.sha256(content).hexdigest()
    assert (summary["rows"], summary["sha256"], summary["dropped"]) == (4, digest, {})
    assert summary["statuses"] == {"bugfix+bugfix2": {"DONE": 2, "HANDOFF": 2}}
    assert (summary["handoff_share"], summary["handoffs_at_or_above_threshold"], summary["dones_below_threshold"]) == (
        0.5,
        0,
        0,
    )
    out = capsys.readouterr().out
    assert f"sha256 {digest}" in out
    assert "HANDOFF rows at or above their threshold: 0" in out and "DONE rows below their threshold: 0" in out

    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="pass --overwrite"):
        main()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
