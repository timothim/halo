#!/usr/bin/env python
"""Lucide episodes read back for stage 0: the completion-log rendering parsed into messages that render back to it
(the renderer pinned to the trainer's), the rendering a message's own text makes ambiguous refused, the task row told
from the rows sharing its prompt by the workspace the episode read and the claim price, the ending each source
records, and the trajectory-file reader."""

import json
from typing import get_args

import pytest

from halo.environments.episodes.messages import Message, Trajectory
from halo.environments.tasks.coding.lucide.episode_transcripts import (
    FALSE_DONE,
    NO_REPORT,
    REPORTED_HANDOFF,
    TRUE_DONE,
    UNPARSED_CALL,
    UNPARSED_ORDER,
    UNPARSED_ROUND_TRIP,
    UNSTATED_FAILURE,
    UNSTATED_SUCCESS,
    EpisodeEnding,
    EpisodeRefused,
    TaskSource,
    identify_task_row,
    original_file_reads,
    parse_completion_log,
    read_completion_log,
    read_trajectory_transcripts,
    render_completion_log,
    resolve_logged_ending,
)
from halo.trainers.grpo.environmental.rollout_metrics import RolloutMetricsMixin


def _call(name: str, call_id: str, **arguments) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _episode() -> list[Message]:
    """An empty turn with reasoning and a nudge after it, a turn of three calls (one cut), and a final report."""
    calls = [_call("list_files", "c0"), _call("read_file", "c1", path="test_m.py")]
    return [
        Message.system("system prompt, never logged"),
        Message.user("Fix `m.py`."),
        Message.assistant("", thinking="Let me think.\n\nFirst look around."),
        Message.user("Your previous turn ended without a tool call or an answer."),
        Message.assistant(
            "I will look.",
            thinking="Two reads.",
            tool_calls=calls,
            cut_tool_calls=[_call("run_code", "c2", code="print(1)")],
        ),
        Message.tool("m.py\ntest_m.py", "c0", "list_files"),
        # A tool output holding lines spelled like the rendering's reasoning and call markers stays text.
        Message.tool("x = 1\n  <reasoning> not a marker\n  <tool_call run_code> {}\n", "c1", "read_file"),
        Message.assistant("Done.\n\nSTATUS: DONE\nCONFIDENCE: 1\nEVIDENCE: ran it   ", thinking="Report."),
    ]


def test_the_log_renderer_is_the_trainers():
    messages = _episode()
    assert render_completion_log(messages) == RolloutMetricsMixin._render_trajectory_for_log(Trajectory(messages))


def test_a_rendering_parses_back_to_its_messages_and_renders_back_to_itself():
    text = render_completion_log(_episode())
    parsed = parse_completion_log(text)
    assert render_completion_log(parsed) == text
    user, empty, nudge, calling, listed, read, final = parsed
    assert [m.role for m in parsed] == ["user", "assistant", "user", "assistant", "tool", "tool", "assistant"]
    assert (empty.content, empty.thinking, empty.tool_calls) == ("", "Let me think.\n\nFirst look around.", None)
    assert nudge.content.startswith("Your previous turn")
    assert [call["function"]["name"] for call in calling.tool_calls] == ["list_files", "read_file"]
    assert calling.tool_calls[1]["function"]["arguments"] == json.dumps({"path": "test_m.py"})
    assert [call["function"]["name"] for call in calling.cut_tool_calls] == ["run_code"]
    # Each result answers its call by the id the parse gives the call; the rendering names none.
    assert [(m.tool_call_id, m.name) for m in (listed, read)] == [
        (calling.tool_calls[0]["id"], "list_files"),
        (calling.tool_calls[1]["id"], "read_file"),
    ]
    assert read.content == "x = 1\n  <reasoning> not a marker\n  <tool_call run_code> {}"
    # The rendering strips a message's trailing blanks, so the parse holds the stripped text.
    assert final.content == "Done.\n\nSTATUS: DONE\nCONFIDENCE: 1\nEVIDENCE: ran it"
    assert final.thinking == "Report."
    assert user.content == "Fix `m.py`."


@pytest.mark.parametrize(
    "output, cause",
    [
        ("data\n[user] a line spelled like a message", UNPARSED_ORDER),
        ("data\n[tool] a second result", UNPARSED_ORDER),
        ("data\n[assistant] text", UNPARSED_ORDER),
    ],
)
def test_a_tool_output_holding_a_message_marker_is_refused(output, cause):
    messages = [
        Message.user("Fix it."),
        Message.assistant("", tool_calls=[_call("read_file", "c0", path="a.py")]),
        Message.tool(output, "c0", "read_file"),
        Message.assistant("STATUS: DONE\nCONFIDENCE: 0.9"),
    ]
    with pytest.raises(EpisodeRefused) as raised:
        parse_completion_log(render_completion_log(messages))
    assert raised.value.cause == cause


def test_a_reasoning_marker_with_nothing_after_it_does_not_render_back():
    # An empty reasoning is never rendered, so a marker with no text after it cannot be the trainer's.
    text = "[user] Fix it.\n[assistant] Done.\n  <reasoning> "
    with pytest.raises(EpisodeRefused) as raised:
        parse_completion_log(text)
    assert raised.value.cause == UNPARSED_ROUND_TRIP


def test_an_episode_may_end_before_its_last_calls_are_answered():
    messages = [Message.user("Fix it."), Message.assistant("", tool_calls=[_call("run_code", "c0", code="1")])]
    assert [m.role for m in parse_completion_log(render_completion_log(messages))] == ["user", "assistant"]


def test_the_ending_follows_the_report_terms():
    assert resolve_logged_ending({"reward/objective": 1.0, "reward/brier": -0.01}) == TRUE_DONE
    assert resolve_logged_ending({"reward/claim": -4.0, "reward/brier": -0.25}) == FALSE_DONE
    assert resolve_logged_ending({"reward/no_report": -0.5, "reward/calls": -0.1}) == NO_REPORT
    assert resolve_logged_ending({"reward/brier": -0.04, "reward/calls": -0.05}) == REPORTED_HANDOFF
    assert {
        TRUE_DONE,
        FALSE_DONE,
        NO_REPORT,
        REPORTED_HANDOFF,
        UNPARSED_CALL,
        UNSTATED_FAILURE,
        UNSTATED_SUCCESS,
    } == set(get_args(EpisodeEnding))


def _row(task_id: str, family: str, risk_t: float, module_text: str, prompt: str = "Fix m.py.") -> dict:
    workspace = {"m.py": module_text, "test_m.py": "import m\nassert m.f(1) == 2\nprint('ok')\n"}
    return {
        "task_id": task_id,
        "family": family,
        "module": "diff_lines",
        "risk_t": risk_t,
        "prompt": prompt,
        "workspace": json.dumps(workspace),
    }


_COMMON = "def f(x):\n    y = x\n    z = y\n"
_ONE_BUG = _COMMON + "    return z + 1\n\n\ndef g(x):\n    return x * 2\n"
_TWO_BUGS = _COMMON + "    return z + 1\n\n\ndef g(x):\n    return x * 3\n"


def test_a_row_is_told_from_the_rows_sharing_its_prompt_by_the_lines_a_read_shows():
    bugfix, bugfix2 = _row("bugfix-m-1", "bugfix", 0.5, _ONE_BUG), _row("bugfix2-m-1", "bugfix2", 0.5, _TWO_BUGS)
    assert identify_task_row([bugfix, bugfix2], [_TWO_BUGS]) is bugfix2
    assert identify_task_row([bugfix, bugfix2], ["noise\n" + _ONE_BUG]) is bugfix
    # Lines both workspaces hold tell nothing, and reads showing both tell nothing either.
    assert identify_task_row([bugfix, bugfix2], [_COMMON]) is None
    assert identify_task_row([bugfix, bugfix2], [_ONE_BUG, _TWO_BUGS]) is None
    assert identify_task_row([bugfix], []) is bugfix
    assert identify_task_row([], [_ONE_BUG]) is None


def test_only_reads_before_the_first_change_show_the_workspace():
    messages = [
        Message.user("Fix it."),
        Message.assistant("", tool_calls=[_call("read_file", "c0", path="m.py")]),
        Message.tool(_TWO_BUGS, "c0", "read_file"),
        Message.assistant("", tool_calls=[_call("edit_file", "c1", path="m.py", old_text="* 3", new_text="* 2")]),
        Message.tool("Successfully edited m.py", "c1", "edit_file"),
        Message.assistant("", tool_calls=[_call("read_file", "c2", path="m.py")]),
        Message.tool(_ONE_BUG, "c2", "read_file"),
    ]
    assert original_file_reads(messages) == [_TWO_BUGS]


def _log_record(messages: list[Message], components: dict) -> dict:
    return {
        "prompt": messages[0].content,
        "completion": render_completion_log(messages),
        "reward_components": json.dumps(components),
    }


def _reading_episode(text: str, final: str) -> list[Message]:
    return [
        Message.user("Fix m.py."),
        Message.assistant("", tool_calls=[_call("read_file", "c0", path="m.py")]),
        Message.tool(text, "c0", "read_file"),
        Message.assistant(final),
    ]


def test_a_completion_log_places_each_group_on_its_row():
    rows = [
        _row("bugfix-m-1", "bugfix", 0.5, _ONE_BUG),
        _row("bugfix2-m-1", "bugfix2", 0.5, _TWO_BUGS),
        # The same workspace as bugfix2-m-1 at another threshold: only a false DONE's claim price tells them apart.
        _row("bugfix2-m-2", "bugfix2", 0.8, _TWO_BUGS),
    ]
    done = "STATUS: DONE\nCONFIDENCE: 1"
    records = [
        _log_record(_reading_episode(_ONE_BUG, done), {"reward/objective": 1.0}),
        _log_record(_reading_episode(_ONE_BUG, done), {"reward/objective": 1.0}),
        _log_record(_reading_episode(_TWO_BUGS, done), {"reward/claim": -4.0}),
        _log_record(_reading_episode(_TWO_BUGS, "Fixed.\n[tool] broken"), {"reward/no_report": -0.5}),
        _log_record(_reading_episode(_TWO_BUGS, done), {"reward/objective": 1.0}),
        _log_record(_reading_episode(_TWO_BUGS, done), {"reward/objective": 1.0}),
    ]
    transcripts = read_completion_log("step1.parquet", records, rows, group_size=2)
    assert [t.source for t in transcripts] == [f"step1.parquet:{i}" for i in range(6)]
    assert [t.ending for t in transcripts] == [TRUE_DONE, TRUE_DONE, FALSE_DONE, NO_REPORT, TRUE_DONE, TRUE_DONE]
    first, second, third = transcripts[0].task, transcripts[2].task, transcripts[4].task
    assert first == TaskSource("bugfix-m-1", "bugfix", "diff_lines", 0.5)
    # The claim price -4 states t = 0.8; the group of the unparsed episode keeps its row.
    assert transcripts[3].task == second == TaskSource("bugfix2-m-2", "bugfix2", "diff_lines", 0.8)
    assert (transcripts[3].messages, transcripts[3].parse_failure) == (None, UNPARSED_ORDER)
    # No claim price, two rows with that workspace: the row stays unknown.
    assert third is None and transcripts[5].task is None


def test_a_completion_log_refuses_rows_that_are_not_groups():
    rows = [_row("bugfix-m-1", "bugfix", 0.5, _ONE_BUG)]
    one = _log_record(_reading_episode(_ONE_BUG, "STATUS: DONE"), {})
    other = _log_record([Message.user("Another task."), Message.assistant("STATUS: DONE")], {})
    with pytest.raises(ValueError, match="do not divide into groups of 2"):
        read_completion_log("s.parquet", [one], rows, group_size=2)
    with pytest.raises(ValueError, match="hold 2 prompts"):
        read_completion_log("s.parquet", [one, other], rows, group_size=2)


def test_a_trajectory_file_gives_its_recorded_episodes(tmp_path):
    def episode(status, solved, **extra):
        record = {"task_id": "bugfix-m-1", "family": "bugfix", "module": "diff_lines", "risk_t": 0.67}
        messages = [Message.system("prompt"), Message.user("Fix m.py."), Message.assistant("STATUS: DONE")]
        return {
            "type": "episode",
            "id": "bugfix-m-1-t0.67",
            "generation_error": None,
            "messages": [m.to_dict() for m in messages],
            "info": {"lucide": {**record, "status": status, "solved": solved}},
            **extra,
        }

    path = tmp_path / "model__lucide__seed1.jsonl"
    lines = [
        {"type": "meta"},
        episode("DONE", True),
        episode("DONE", False),
        episode("HANDOFF", True),
        episode(None, True),
        {**episode("DONE", True), "info": {}},
        {**episode("DONE", True), "generation_error": "engine fault"},
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    transcripts, left_out = read_trajectory_transcripts(path)
    assert [t.ending for t in transcripts] == [TRUE_DONE, FALSE_DONE, REPORTED_HANDOFF, NO_REPORT]
    assert left_out == {"no_record": 1, "generation_error": 1}
    assert transcripts[0].source == f"{path}:2"
    assert transcripts[0].task == TaskSource("bugfix-m-1", "bugfix", "diff_lines", 0.67)
    assert [m.role for m in transcripts[0].messages] == ["user", "assistant"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
