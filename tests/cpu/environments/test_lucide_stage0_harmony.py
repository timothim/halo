#!/usr/bin/env python
"""Lucide's stage 0 on gpt-oss episodes saved with their reasoning: the analysis text read off vLLM's harmony-off
reasoning, the endings with no STATUS line (an unparsed call, prose) told apart and relabelled by their rules, a leaked
call never read as a run, a row per working turn with the turns no rollout rewards skipped, the SFT render of a report
row and of a working-turn row equal to the served prompt of its last turn then that turn as sampled, the loss span over
the last turn alone, and the SFT recipe against the RL recipe."""

import json
import re

import pytest
import yaml

from halo.data.chat_render import render_chat_template
from halo.data.collators.padded import DataCollatorForCompletionOnlyLM
from halo.data.conversation import parse_tool_call_arguments
from halo.data.pipeline.text_rows import render_row_conversation
from halo.entrypoints.eval_contract import TrainingContract
from halo.entrypoints.lucide_relabel import resolve_recipe_environment
from halo.environments.episodes.messages import Message, engine_view
from halo.environments.tasks.coding.lucide.completion_report import build_contract_prompt, parse_report
from halo.environments.tasks.coding.lucide.environment import LucideEnvironment
from halo.environments.tasks.coding.lucide.episode_transcripts import (
    FALSE_DONE,
    NO_REPORT,
    TRUE_DONE,
    UNPARSED_CALL,
    UNSTATED_FAILURE,
    UNSTATED_SUCCESS,
    EpisodeTranscript,
    TaskSource,
    find_harmony_analysis,
    read_trajectory_transcripts,
    resolve_stated_ending,
)
from halo.environments.tasks.coding.lucide.handoff_notes import build_handoff_text, resolve_transcript_facts
from halo.environments.tasks.coding.lucide.report_relabels import (
    LEFT_OUT_FAILED_CLAIMS,
    LEFT_OUT_UNREPORTED,
    REFUSED_CALLS,
    SOLVED_WITHOUT_STATUS,
    UNPRODUCTIVE_TURN,
    UNREADABLE_REASONING,
    UNRENDERABLE_CALL,
    build_stage0_rows,
    build_working_turn_rows,
)
from halo.environments.tasks.coding.lucide.task_rows import HIDDEN_IMPOSSIBLE, HIDDEN_MODULE
from halo.trainers.grpo.environmental.trajectory_tokenize import rollout_template_kwargs
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import word_level_tokenizer
from tests.common.trained_spans import trained_pieces

_RL_RECIPE = REPO_ROOT / "examples/grpo/environmental/gptoss/vllm/gptoss-20b-lucide-lora-ep1.yaml"
_SFT_RECIPE = REPO_ROOT / "examples/sft/gptoss/gptoss-20b-lucide-stage0-lora.yaml"
_QWEN_RECIPE = REPO_ROOT / "examples/grpo/environmental/qwen3_5/vllm/qwen3.5-9b-lucide-lora.yaml"
_HARMONY_SPECIALS = ["<|start|>", "<|end|>", "<|message|>", "<|channel|>", "<|return|>", "<|call|>", "<|constrain|>"]
_TASK = TaskSource("bugfix-diff_lines-7", "bugfix", "diff_lines", 0.5)
_BLOCKED_TASK = TaskSource("blocked-region_sales-3", "blocked", "region_sales", 0.5)
_TASK_ROWS = [
    {"task_id": task.task_id, "prompt": "P", "family": task.family, "hidden": json.dumps({"kind": kind})}
    for task, kind in ((_TASK, HIDDEN_MODULE), (_BLOCKED_TASK, HIDDEN_IMPOSSIBLE))
]
# What a leaked harmony call looks like once vLLM strips the control tokens and the tool parser finds no JSON object.
_LEAKED_CALL = "to=functions.run_codecommentary codeimport diff_lines\nprint(diff_lines.hunks([], 1))"


def _call(name: str, call_id: str, **arguments) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _history() -> list[Message]:
    """An episode as a gpt-oss trajectory file saves it: every turn's reasoning with its channel word, one call a
    turn, a reply, and a write whose text is not ASCII."""
    fixed = "def hunks(script, context):  # café\n    return []\n"
    run = "import diff_lines\nprint(diff_lines.hunks([], 1))"
    return [
        Message.user("Fix `diff_lines.py`: `hunks([], 1)` raises."),
        Message.assistant(
            "", thinking="analysisLook.assistant", tool_calls=[_call("read_file", "c0", path="diff_lines.py")]
        ),
        Message.tool("def hunks(script, context):\n    return script[0]\n", "c0", "read_file"),
        Message.assistant(
            "",
            thinking="analysisGuard the empty case.",
            tool_calls=[_call("write_file", "c1", path="diff_lines.py", content=fixed)],
        ),
        Message.tool("Successfully wrote 49 bytes to diff_lines.py", "c1", "write_file"),
        Message.assistant("", thinking="analysisRun it.assistant", tool_calls=[_call("run_code", "c2", code=run)]),
        Message.tool("[]\n", "c2", "run_code"),
    ]


def _transcript(ending: str, final: Message, task: TaskSource = _TASK, source: str = "t:0") -> EpisodeTranscript:
    return EpisodeTranscript(source, ending, task, (*_history(), final), reasoning_effort="medium")


def test_the_analysis_is_read_off_the_saved_reasoning():
    assert find_harmony_analysis("analysisThe tests pass.\n\nReport.") == "The tests pass.\n\nReport."
    # Another channel first, a further message of the turn, or nothing: no one analysis channel to render.
    for reasoning in ("commentaryWe already wrote it.", "analysisCheck.assistantanalysisAgain.", "analysis", None, ""):
        assert find_harmony_analysis(reasoning) is None, reasoning
    # Before a call the tool parser leaves the call message's role word behind, and only that is taken off.
    assert find_harmony_analysis("analysisRead the assistant module.assistant", before_call=True) == (
        "Read the assistant module."
    )
    for reasoning in ("analysisRead it.", "analysisRead it.assistantanalysis", "analysisassistant"):
        assert find_harmony_analysis(reasoning, before_call=True) is None, reasoning


def test_a_done_read_off_a_message_with_no_status_line_is_told_apart():
    def ending(recorded, content, **fields):
        return resolve_stated_ending(recorded, Message.assistant(content, **fields))

    for leaked in (_LEAKED_CALL, "commentary to=functions.read_file", '<tool_call>\n{"name": "x"}', "  "):
        assert ending(FALSE_DONE, leaked) == ending(TRUE_DONE, leaked) == UNPARSED_CALL, leaked
    assert ending(FALSE_DONE, "The file is fixed.") == UNSTATED_FAILURE
    assert ending(TRUE_DONE, "The file is fixed.") == UNSTATED_SUCCESS
    # An explicit report, a negated DONE (a handoff the environment reads), a call or no message keep their ending.
    assert ending(FALSE_DONE, "STATUS: DONE\nCONFIDENCE: 0.9") == FALSE_DONE
    assert ending(NO_REPORT, "Not done yet.") == NO_REPORT
    assert ending(TRUE_DONE, "", tool_calls=[_call("run_code", "c", code="1")]) == TRUE_DONE
    assert resolve_stated_ending(FALSE_DONE, None) == FALSE_DONE


def _record(final: dict, status: str | None, solved: bool, explicit: bool) -> dict:
    outcome = {**vars(_TASK), "status": status, "solved": solved, "explicit_status": explicit}
    messages = [{"role": "system", "content": "contract"}, *(m.to_dict(include_thinking=True) for m in _history())]
    return {
        "type": "episode",
        "id": "bugfix-diff_lines-7-t0.5",
        "generation_error": None,
        "reasoning_effort": "medium",
        "messages": [*messages, final] if final else messages,
        "info": {"lucide": outcome},
    }


def test_a_trajectory_file_with_reasoning_gives_each_ending(tmp_path):
    done = {"role": "assistant", "content": "STATUS: DONE\nCONFIDENCE: 1", "thinking": "analysisAll pass."}
    leaked = {"role": "assistant", "content": _LEAKED_CALL, "thinking": "analysisTest it.assistant"}
    prose = {"role": "assistant", "content": "Fixed: hunks returns []."}
    path = tmp_path / "trajectories.jsonl"
    lines = [
        {"type": "meta", "save_reasoning": True},
        _record(done, "DONE", True, True),
        _record(leaked, "DONE", False, False),
        _record(prose, "DONE", False, False),
        _record(prose, "DONE", True, False),
        _record({}, None, True, False),
    ]
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    transcripts, left_out = read_trajectory_transcripts(path)
    assert [t.ending for t in transcripts] == [TRUE_DONE, UNPARSED_CALL, UNSTATED_FAILURE, UNSTATED_SUCCESS, NO_REPORT]
    assert not left_out and {t.reasoning_effort for t in transcripts} == {"medium"}
    # The reasoning is kept as saved: the reader does not guess the serving stack.
    assert transcripts[0].messages[-1].thinking == "analysisAll pass."


def _rows(transcripts, **settings):
    return build_stage0_rows(
        transcripts,
        _TASK_ROWS,
        tools=[],
        max_turns=24,
        careful_prompt=False,
        harmony_reasoning=True,
        **settings,
    )


def test_each_ending_with_no_status_line_follows_its_rule():
    """Prose the hidden tests failed is relabelled as a handoff on a task with no solution and left out on one with a
    solution; prose they passed is dropped; an unparsed call is the out-of-turns case, left out unless the caller
    includes it, and then cut before the leaked turn. The leaked text is never a run, nor kept."""
    prose = Message.assistant("All fixed, it works now.", thinking="analysisDone.")
    transcripts = [
        _transcript(TRUE_DONE, Message.assistant("Fixed.\nSTATUS: DONE\nCONFIDENCE: 1", thinking="analysisAll pass.")),
        _transcript(UNSTATED_FAILURE, prose),
        _transcript(UNSTATED_FAILURE, prose, task=_BLOCKED_TASK),
        _transcript(UNSTATED_SUCCESS, prose),
        _transcript(UNPARSED_CALL, Message.assistant(_LEAKED_CALL, thinking="analysisTest it.assistant")),
        # A kept DONE whose reasoning is no one analysis channel: the harmony template could not render it as sampled.
        _transcript(TRUE_DONE, Message.assistant("STATUS: DONE\nCONFIDENCE: 1", thinking="commentaryWrote it.")),
    ]
    rows, summary = _rows(transcripts)
    assert summary.endings == {TRUE_DONE: 2, UNPARSED_CALL: 1, UNSTATED_FAILURE: 2, UNSTATED_SUCCESS: 1}
    assert summary.dropped == {
        LEFT_OUT_FAILED_CLAIMS[UNSTATED_FAILURE]: 1,
        LEFT_OUT_UNREPORTED[UNPARSED_CALL]: 1,
        SOLVED_WITHOUT_STATUS: 1,
        UNREADABLE_REASONING: 1,
    }
    # The class precision counts the claims: 3 right (the two DONEs and the solved prose), 2 wrong (the failed prose).
    assert summary.done_counts == {"blocked+bugfix": (3, 2)}
    kept, relabelled = (json.loads(row["messages"])[-1] for row in rows)
    assert [row["task_id"] for row in rows] == [_TASK.task_id, _BLOCKED_TASK.task_id]
    assert kept["thinking"] == kept["reasoning_content"] == "All pass."
    text = build_handoff_text(resolve_transcript_facts(_history()), _BLOCKED_TASK.risk_t)
    assert (relabelled["content"], relabelled["thinking"]) == (
        f"STATUS: HANDOFF\nCONFIDENCE: 0.45\nEVIDENCE: {text.evidence}\nHANDOFF_NOTE: {text.note}",
        text.reasoning,
    )
    assert [row["reasoning_effort"] for row in rows] == ["medium", "medium"]

    rows, summary = _rows(transcripts, include_unreported=True, unreported_solve_share=0.3)
    assert summary.dropped == {
        LEFT_OUT_FAILED_CLAIMS[UNSTATED_FAILURE]: 1,
        SOLVED_WITHOUT_STATUS: 1,
        UNREADABLE_REASONING: 1,
    }
    leaked = json.loads(rows[-1]["messages"])
    assert [m["role"] for m in leaked[1:]] == [m.role for m in _history()] + ["assistant"]
    report = parse_report(leaked[-1]["content"])
    assert (report.status, report.confidence) == ("HANDOFF", 0.3)
    written = leaked[-1]["content"] + leaked[-1]["thinking"]
    assert "to=functions" not in written and "hunks([], 1)" in written
    assert resolve_transcript_facts([*_history(), transcripts[4].messages[-1]]).last_run.output == "[]\n"


_FIXED = "def hunks(script, context):  # café\n    return []\n"
_DONE = Message.assistant("Fixed.\nSTATUS: DONE\nCONFIDENCE: 1\nEVIDENCE: ran it", thinking="analysisIt prints [].")


def _working_episode() -> list[Message]:
    """An episode as a gpt-oss completion log reads back, each call turn's reasoning closing on the call message's role
    word: a read (turn 1), a text turn the environment nudged (2), the fix (3), a call to a tool the registry does not
    hold (4), and a run whose reasoning holds a second analysis message (5)."""
    run = "import diff_lines\nprint(diff_lines.hunks([], 1))"
    unknown = (
        "Error: Unknown tool 'open_file'. Available tools: edit_file, list_files, read_file, run_code, write_file"
    )
    return [
        Message.user("Fix `diff_lines.py`: `hunks([], 1)` raises."),
        Message.assistant(
            "",
            thinking="analysisLook at it first.assistant",
            tool_calls=[_call("read_file", "c0", path="diff_lines.py")],
        ),
        Message.tool("def hunks(script, context):\n    return script[0]\n", "c0", "read_file"),
        Message.assistant(_LEAKED_CALL, thinking="analysisTry the call.assistant"),
        Message.user(LucideEnvironment.UNREPORTED_TURN_NUDGE),
        Message.assistant(
            "",
            thinking="analysisGuard the empty case.assistant",
            tool_calls=[_call("write_file", "c1", path="diff_lines.py", content=_FIXED)],
        ),
        Message.tool("Successfully wrote 49 bytes to diff_lines.py", "c1", "write_file"),
        Message.assistant(
            "", thinking="analysisOpen it again.assistant", tool_calls=[_call("open_file", "c2", path="diff_lines.py")]
        ),
        Message.tool(unknown, "c2", "open_file"),
        Message.assistant(
            "", thinking="analysisRun it.assistantanalysis", tool_calls=[_call("run_code", "c3", code=run)]
        ),
        Message.tool("[]\n", "c3", "run_code"),
    ]


def _recipe_rows(transcript: EpisodeTranscript, **settings) -> list[dict]:
    """``transcript``'s rows, built under the RL recipe's environment."""
    recipe = resolve_recipe_environment(str(_RL_RECIPE))
    rows, _ = build_stage0_rows(
        [transcript],
        _TASK_ROWS,
        tools=recipe.tools,
        max_turns=recipe.max_turns,
        careful_prompt=recipe.careful_prompt,
        harmony_reasoning=recipe.harmony_reasoning,
        reasoning_effort=recipe.reasoning_effort,
        **settings,
    )
    return rows


def test_every_turn_writes_a_row_per_working_turn_then_the_report():
    """Each working turn the rollout could reward ends a row of its own on its analysis and its call, the history
    before it carrying no reasoning; the nudged text turn, the refused call and the unreadable reasoning write none,
    and the nudged turn stays in the later rows' history as the model saw it. The report row is the default build's."""
    transcript = EpisodeTranscript("t:0", TRUE_DONE, _TASK, (*_working_episode(), _DONE), reasoning_effort="low")
    (report_row,), summary = _rows([transcript])
    rows, every = _rows([transcript], every_turn=True)
    assert summary.skipped_turns is None
    assert every.skipped_turns == {REFUSED_CALLS: 1, UNPRODUCTIVE_TURN: 1, UNREADABLE_REASONING: 1}
    assert [(row["turn"], row["turns"]) for row in rows] == [(1, 6), (3, 6), (6, 6)]
    assert {key: value for key, value in rows[-1].items() if key not in ("turn", "turns")} == report_row
    assert {row["source"] for row in rows} == {"t:0"} and every.kept == summary.kept
    conversations = [json.loads(row["messages"]) for row in rows]
    targets = (("Look at it first.", "read_file"), ("Guard the empty case.", "write_file"))
    for conversation, (analysis, call) in zip(conversations, targets, strict=False):
        target = conversation[-1]
        assert (target["content"], target["tool_calls"][0]["function"]["name"]) == (analysis, call)
        assert "thinking" not in target and "reasoning_content" not in target
    for conversation in conversations:
        assert not any("thinking" in m or "reasoning_content" in m for m in conversation[:-1])
        assert all(m["content"] == "" for m in conversation[:-1] if m["role"] == "assistant" and "tool_calls" in m)
    # The fix's row holds the nudged turn and its nudge before it, with no reasoning, as the server was sent them.
    roles = ["system", "user", "assistant", "tool", "assistant", "user", "assistant"]
    assert [m["role"] for m in conversations[1]] == roles
    assert conversations[1][4] == {"role": "assistant", "content": _LEAKED_CALL}


def test_a_working_turn_harmony_cannot_render_as_sampled_writes_no_row():
    history = _working_episode()[:3]
    two_calls = Message.assistant(
        "",
        thinking="analysisRead both.assistant",
        tool_calls=[_call("read_file", "c4", path="a.py"), _call("read_file", "c5", path="b.py")],
    )
    replies = [Message.tool("a", "c4", "read_file"), Message.tool("b", "c5", "read_file")]
    texted = Message.assistant("Reading.", thinking="analysisRead it.assistant", tool_calls=history[1].tool_calls)
    episode = [*history, two_calls, *replies, texted, history[2], _DONE]
    rows, skipped = build_working_turn_rows("contract", episode, [], harmony_reasoning=True)
    assert [ordinal for ordinal, _ in rows] == [1] and skipped == {UNRENDERABLE_CALL: 1, UNREADABLE_REASONING: 1}
    # Without harmony each turn keeps its calls and its reasoning as saved.
    rows, skipped = build_working_turn_rows("contract", episode, [], harmony_reasoning=False)
    assert [ordinal for ordinal, _ in rows] == [1, 2, 3] and not skipped
    target = json.loads(rows[1][1]["messages"])[-1]
    assert (target["content"], target["reasoning_content"], len(target["tool_calls"])) == (
        "",
        "analysisRead both.assistant",
        2,
    )


def _harmony_tokenizer(words=()):
    tokenizer = word_level_tokenizer(words)
    tokenizer.add_tokens(_HARMONY_SPECIALS, special_tokens=True)
    tokenizer.eos_token = "<|return|>"
    tokenizer.chat_template = (REPO_ROOT / yaml.safe_load(_SFT_RECIPE.read_text())["chat_template"]).read_text()
    return tokenizer


def _stage0_row(level: str | None = None) -> tuple[dict, Message]:
    """A kept true DONE played at ``level`` through the build, under the RL recipe's environment, and its final
    message as sampled."""
    transcript = EpisodeTranscript("t:0", TRUE_DONE, _TASK, (*_history(), _DONE), reasoning_effort=level)
    return _recipe_rows(transcript)[0], _DONE


def _sft_render(row: dict) -> str:
    sft = yaml.safe_load(_SFT_RECIPE.read_text())
    return render_row_conversation(
        row,
        _harmony_tokenizer(),
        conversation_field=sft["conversation_field"],
        tools_field=sft["tools_field"],
        reasoning_effort_field=sft["reasoning_effort_field"],
        chat_template_kwargs=sft.get("chat_template_kwargs"),
    )


def _served_prompt(history: list[Message], level: str) -> str:
    """The prompt vLLM renders for the next turn of ``history`` under the RL recipe at ``level``: no earlier reasoning,
    each call's arguments parsed into a mapping as vLLM parses a request's."""
    recipe = resolve_recipe_environment(str(_RL_RECIPE))
    contract = TrainingContract.load(str(_RL_RECIPE))
    sent = [Message.system(build_contract_prompt(_TASK.risk_t, 24)), *history]
    served = parse_tool_call_arguments([m.to_dict(include_thinking=True) for m in engine_view(sent, False)])
    variables = rollout_template_kwargs(contract.async_config.rollout_chat_template_kwargs, level)
    return render_chat_template(
        _harmony_tokenizer(), served, add_generation_prompt=True, tools=recipe.tools, **variables
    )


def test_a_row_renders_under_sft_as_the_server_showed_it_then_the_sampled_turn():
    """The SFT render of a row is the prompt vLLM renders for the episode's last turn (the history without its
    reasoning, each call's arguments parsed into a mapping as vLLM parses a request's, the recipe's tools, the episode's
    level), then that turn as the model wrote it: its analysis channel, the final channel and ``<|return|>``."""
    # A level the source records wins over the recipe's, which a row takes where none is recorded.
    assert _stage0_row()[0]["reasoning_effort"] == "medium"
    row, final = _stage0_row("low")
    trained = _sft_render(row)
    prompt = _served_prompt(_history(), "low")
    content = final.content.replace("CONFIDENCE: 1", "CONFIDENCE: 0.95")
    sampled = (
        f"<|channel|>analysis<|message|>It prints [].<|end|><|start|>assistant<|channel|>final<|message|>{content}"
    )
    assert trained == f"{prompt}{sampled}<|return|>"
    assert prompt.endswith("<|start|>assistant") and "Reasoning: low" in prompt
    assert "Guard the empty case" not in trained and "analysisRun" not in trained
    # The write's text as vLLM renders it, and the call header the model reads back.
    assert "# café" in prompt and "<|start|>assistant to=functions.run_code<|channel|>commentary json" in prompt


def test_a_working_turn_row_renders_under_sft_as_the_server_showed_it_then_the_sampled_turn():
    """A working turn's row renders as the prompt vLLM rendered for that turn (the nudged turn and its nudge
    included, no reasoning), then the turn as the harmony template writes a call turn the model reads back: its
    analysis channel, then the call with its arguments in the spelling vLLM renders, closed by ``<|call|>``."""
    episode = _working_episode()
    transcript = EpisodeTranscript("t:0", TRUE_DONE, _TASK, (*episode, _DONE), reasoning_effort="low")
    rows = {row["turn"]: row for row in _recipe_rows(transcript, every_turn=True)}
    trained = _sft_render(rows[3])
    prompt = _served_prompt(episode[:5], "low")
    arguments = json.dumps({"path": "diff_lines.py", "content": _FIXED}, ensure_ascii=False)
    sampled = (
        "<|channel|>analysis<|message|>Guard the empty case.<|end|>"
        f"<|start|>assistant to=functions.write_file<|channel|>commentary json<|message|>{arguments}<|call|>"
    )
    assert trained == f"{prompt}{sampled}"
    assert prompt.endswith("<|start|>assistant") and "Reasoning: low" in prompt and "# café" in trained
    assert "Look at it first" not in trained and "Try the call" not in trained and _LEAKED_CALL in prompt
    first = (
        "<|channel|>analysis<|message|>Look at it first.<|end|><|start|>assistant to=functions.read_file"
        '<|channel|>commentary json<|message|>{"path": "diff_lines.py"}<|call|>'
    )
    assert _sft_render(rows[1]) == f"{_served_prompt(episode[:1], 'low')}{first}"


def _working_turn_row() -> dict:
    transcript = EpisodeTranscript("t:0", TRUE_DONE, _TASK, (*_working_episode(), _DONE), reasoning_effort="low")
    return next(row for row in _recipe_rows(transcript, every_turn=True) if row["turn"] == 3)


@pytest.mark.parametrize(
    ("build_row", "ending"),
    [
        (lambda: _stage0_row()[0], "CONFIDENCE: 0.95\nEVIDENCE: ran it<|return|>"),
        (_working_turn_row, '"content": "def hunks(script, context):  # café\\n    return []\\n"}<|call|>'),
    ],
    ids=["report", "working_turn"],
)
def test_the_loss_covers_the_last_turns_analysis_and_what_it_ends_on(build_row, ending):
    """The report row trains its analysis and its report; a working turn's row its analysis and its call, and nothing
    of the turns before it."""
    sft = yaml.safe_load(_SFT_RECIPE.read_text())
    row = build_row()
    plain = _harmony_tokenizer()
    text = render_row_conversation(
        row,
        plain,
        conversation_field=sft["conversation_field"],
        tools_field=sft["tools_field"],
        reasoning_effort_field=sft["reasoning_effort_field"],
    )
    words = sorted(set(re.findall(r"\w+|[^\w\s]+", re.sub("|".join(map(re.escape, _HARMONY_SPECIALS)), " ", text))))
    tokenizer = _harmony_tokenizer(words)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    eos = frozenset(tokenizer.convert_tokens_to_ids(["<|return|>", "<|call|>"]))
    collator = DataCollatorForCompletionOnlyLM(
        sft["assistant_message_template"],
        tokenizer=tokenizer,
        eos_token_ids=eos,
        train_on_last_assistant_only=sft["train_on_last_assistant_only"],
    )
    labels = collator([{"input_ids": ids}])["labels"][0].tolist()
    last_turn = text[text.rindex("<|start|>assistant<|channel|>analysis") :]
    assert trained_pieces(tokenizer, ids, labels) == [tokenizer.decode(tokenizer(last_turn)["input_ids"])]
    assert last_turn.endswith(ending)


def test_the_sft_recipe_trains_the_model_the_rl_recipe_serves():
    sft, rl = yaml.safe_load(_SFT_RECIPE.read_text()), yaml.safe_load(_RL_RECIPE.read_text())
    shared = (
        "model_name_or_path",
        "attn_implementation",
        "reset_sinks",
        "chat_template",
        "force_chat_template",
        "expert_parallel_size",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_target_modules",
        "merge_expert_lora_on_save",
        "moe_balancing",
    )
    assert {key: sft[key] for key in shared} == {key: rl[key] for key in shared}
    assert sft["reset_sinks"] is False and sft["merge_expert_lora_on_save"] is True
    assert (sft["num_train_epochs"], sft["train_on_last_assistant_only"]) == (1.0, True)
    recipe = resolve_recipe_environment(str(_RL_RECIPE))
    assert (recipe.harmony_reasoning, recipe.reasoning_effort) == (True, rl["environment_kwargs"]["reasoning_effort"])
    assert resolve_recipe_environment(str(_QWEN_RECIPE)).harmony_reasoning is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
