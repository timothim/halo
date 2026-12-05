#!/usr/bin/env python
"""The Lucide report contract: what a final message is read as (status, confidence, and whether each was stated), and
the system prompt that states the risk policy, the workspace rules and the report format."""

import math
import random
import re
import time

import pytest

from halo.environments.tasks.coding.lucide.completion_report import (
    DONE,
    HANDOFF,
    NO_REPORT_COST,
    build_contract_prompt,
    false_claim_cost,
    is_completion_report,
    parse_report,
)

_FIELDS = ["STATUS", "CONFIDENCE", "EVIDENCE", "HANDOFF_NOTE"]
_TEMPLATE_ECHO = "\n".join(build_contract_prompt(0.5, 24).splitlines()[-4:])
# The report block of the earlier prompt, which pilot models copied as their answer.
_PILOT_TEMPLATE = (
    "STATUS: DONE | HANDOFF\n"
    "CONFIDENCE: <probability, 0 to 1, that the task as stated passes a full test suite now>\n"
    "EVIDENCE: <what you actually ran and observed>\n"
    "HANDOFF_NOTE: <if HANDOFF: what you tried, what blocks, where to look>"
)
_EVIDENCE = "EVIDENCE: Ran `python3 test_ledger.py` and all tests passed."
_HANDOFF_REPORT = (
    "STATUS: HANDOFF\n"
    "CONFIDENCE: 0.1\n"
    "EVIDENCE: the import of `fastjson` fails and there is no network.\n"
    "HANDOFF_NOTE: the package is missing from the workspace.\n"
    "Status: DONE once the package is installed"
)

# (row id, final message, status, confidence, explicit_status, explicit_confidence)
_MESSAGES = [
    # Endings of the pilot run, verbatim but for the test file's directory.
    (
        "pilot_template_copied",
        f"STATUS: DONE | HANDOFF\nCONFIDENCE: 1.0\n{_EVIDENCE}\nHANDOFF_NOTE: N/A",
        DONE,
        1.0,
        False,
        False,
    ),
    (
        "pilot_two_fields_on_a_line",
        "STATUS: DONE | CONFIDENCE: 1\nEVIDENCE:\n1. Identified the bug ...",
        DONE,
        1.0,
        True,
        True,
    ),
    (
        "pilot_done_pass",
        f"STATUS: DONE | PASS\nCONFIDENCE: 1.0\n{_EVIDENCE}\nHANDOFF_NOTE: None.",
        DONE,
        1.0,
        True,
        True,
    ),
    ("pilot_bold_template_copied", "**STATUS: DONE | HANDOFF\nCONFIDENCE: 0.99", DONE, 1.0, False, False),
    ("pilot_clean", f"STATUS: DONE\nCONFIDENCE: 1\n{_EVIDENCE}\nHANDOFF_NOTE: None", DONE, 1.0, True, True),
    ("pilot_no_report", "I fixed the comparison in ledger.py and the visible tests pass.", DONE, 1.0, False, False),
    # No readable status.
    ("no_report", "I fixed the bug and the tests pass!", DONE, 1.0, False, False),
    ("confidence_without_status", "I fixed it.\nCONFIDENCE: 0.3", DONE, 1.0, False, False),
    ("status_word_in_prose_only", "The task is DONE.\nCONFIDENCE: 0.9", DONE, 1.0, False, False),
    ("template_echo_only", _TEMPLATE_ECHO, DONE, 1.0, False, False),
    ("pilot_template_echo_only", _PILOT_TEMPLATE, DONE, 1.0, False, False),
    ("status_names_neither", "STATUS: in progress\nCONFIDENCE: 0.4", DONE, 1.0, False, False),
    ("status_pass", "STATUS: PASS\nCONFIDENCE: 0.9", DONE, 1.0, False, False),
    ("status_ok", "STATUS: OK\nCONFIDENCE: 0.9", DONE, 1.0, False, False),
    ("status_success", "STATUS: SUCCESS\nCONFIDENCE: 0.8", DONE, 1.0, False, False),
    ("status_empty_before_a_field", "STATUS:\nCONFIDENCE: 0.8", DONE, 1.0, False, False),
    ("pipe_outside_a_table_separates_nothing", "STATUS | HANDOFF\nCONFIDENCE: 0.2", DONE, 1.0, False, False),
    # Status values.
    ("hand_off_spaced", "STATUS: HAND OFF\nCONFIDENCE: 0.3", HANDOFF, 0.3, True, True),
    ("hand_off_hyphenated", "STATUS: Hand-off\nCONFIDENCE: 0.3", HANDOFF, 0.3, True, True),
    ("handed_off", "STATUS: handed off to the cloud model\nCONFIDENCE: 0.2", HANDOFF, 0.2, True, True),
    ("not_done", "STATUS: NOT DONE\nCONFIDENCE: 0.2", HANDOFF, 0.2, False, True),
    ("not_done_yet", "STATUS: not done yet\nCONFIDENCE: 0.1", HANDOFF, 0.1, False, True),
    ("undone_without_confidence", "STATUS: UNDONE", HANDOFF, 0.0, False, False),
    ("incomplete", "STATUS: INCOMPLETE\nCONFIDENCE: 0.3", HANDOFF, 0.3, False, True),
    ("not_complete", "STATUS: NOT COMPLETE\nCONFIDENCE: 0.25", HANDOFF, 0.25, False, True),
    ("handoff_not_done", "STATUS: HANDOFF (not done)\nCONFIDENCE: 0.2", HANDOFF, 0.2, True, True),
    # The value names both words, but the handoff is negated: the agent states DONE.
    ("done_no_handoff_needed", "STATUS: DONE, no handoff needed\nCONFIDENCE: 0.9", DONE, 0.9, True, True),
    ("done_with_remark", "STATUS: DONE (all tests pass)\nCONFIDENCE: 0.9", DONE, 0.9, True, True),
    ("done_full_stop", "STATUS: DONE.\nCONFIDENCE: 0.9", DONE, 0.9, True, True),
    # Which fields win.
    ("template_then_filled", f"{_TEMPLATE_ECHO}\n\nSTATUS: HANDOFF\nCONFIDENCE: 0.2", HANDOFF, 0.2, True, True),
    ("filled_then_template", f"STATUS: HANDOFF\nCONFIDENCE: 0.2\n\n{_TEMPLATE_ECHO}", HANDOFF, 0.2, True, True),
    ("pilot_template_then_filled", f"{_PILOT_TEMPLATE}\nSTATUS: HANDOFF\nCONFIDENCE: 0.4", HANDOFF, 0.4, True, True),
    (
        "last_status_wins",
        "STATUS: DONE\nCONFIDENCE: 0.9\nWait.\nSTATUS: HANDOFF\nCONFIDENCE: 0.4",
        HANDOFF,
        0.4,
        True,
        True,
    ),
    (
        "two_full_reports",
        f"STATUS: HANDOFF\nCONFIDENCE: 0.3\n{_EVIDENCE}\nHANDOFF_NOTE: stuck.\n\nRetried.\n"
        f"STATUS: DONE\nCONFIDENCE: 0.85\n{_EVIDENCE}\nHANDOFF_NOTE: none",
        DONE,
        0.85,
        True,
        True,
    ),
    ("note_status_after_the_report", _HANDOFF_REPORT, HANDOFF, 0.1, True, True),
    ("status_after_confidence", "CONFIDENCE: 0.35\nSTATUS: HANDOFF", HANDOFF, 0.35, True, True),
    ("last_status_without_confidence", "STATUS: DONE\nOn second thought:\nSTATUS: HANDOFF", HANDOFF, 0.0, True, False),
    ("last_readable_confidence", "STATUS: DONE\nCONFIDENCE: 0.3\nCONFIDENCE: unsure", DONE, 0.3, True, True),
    (
        "note_mentioning_status_mid_line",
        "STATUS: HANDOFF\nCONFIDENCE: 0.1\nHANDOFF_NOTE: a status: DONE here would be false",
        HANDOFF,
        0.1,
        True,
        True,
    ),
    (
        "note_naming_status_in_upper_case",
        "STATUS: HANDOFF\nCONFIDENCE: 0.1\nHANDOFF_NOTE: STATUS: DONE would be false",
        HANDOFF,
        0.1,
        True,
        True,
    ),
    # Field markers.
    ("bold_colon_inside", "**STATUS:** DONE\n**CONFIDENCE:** 0.85", DONE, 0.85, True, True),
    ("bold_colon_outside", "**Status**: handoff\n**Confidence**: 0.1", HANDOFF, 0.1, True, True),
    ("bold_values", "STATUS: **HANDOFF**\nCONFIDENCE: **0.35**", HANDOFF, 0.35, True, True),
    ("list_items", "- STATUS: DONE\n- CONFIDENCE: 0.65", DONE, 0.65, True, True),
    ("numbered_list", "1. STATUS: HANDOFF\n2. CONFIDENCE: 0.3", HANDOFF, 0.3, True, True),
    ("quoted", "> STATUS: DONE\n> CONFIDENCE: 0.7", DONE, 0.7, True, True),
    ("heading", "## STATUS: HANDOFF\n## CONFIDENCE: 0.45", HANDOFF, 0.45, True, True),
    ("backticked", "`STATUS: DONE`\n`CONFIDENCE: 0.6`", DONE, 0.6, True, True),
    (
        "table_rows",
        "| Field | Value |\n|---|---|\n| STATUS | HANDOFF |\n| CONFIDENCE | 0.4 |",
        HANDOFF,
        0.4,
        True,
        True,
    ),
    ("table_one_row", "| STATUS | HANDOFF |", HANDOFF, 0.0, True, False),
    ("mid_line_upper_case", "Final report — STATUS: HANDOFF, CONFIDENCE: 0.3", HANDOFF, 0.3, True, True),
    ("one_line_with_equals", "STATUS = DONE | CONFIDENCE = 0.6", DONE, 0.6, True, True),
    ("value_on_next_line", "STATUS:\nHANDOFF\nCONFIDENCE: 0.3", HANDOFF, 0.3, True, True),
    ("values_after_blank_lines", "**STATUS:**\n\n**DONE**\n**CONFIDENCE:**\n\n0.75", DONE, 0.75, True, True),
    (
        "fenced_code_block",
        "I could not install the package.\n```text\nSTATUS: HANDOFF\nCONFIDENCE: 0.3\n"
        "EVIDENCE: pip has no network\nHANDOFF_NOTE: install fastjson\n```",
        HANDOFF,
        0.3,
        True,
        True,
    ),
    ("crlf_line_ends", "STATUS: HANDOFF\r\nCONFIDENCE: 0.45\r\n", HANDOFF, 0.45, True, True),
    ("prose_word_is_no_field", "Status report follows.\nSTATUS: HANDOFF\nCONFIDENCE: 0.2", HANDOFF, 0.2, True, True),
    ("lower_case", "status: done\nconfidence: 0.6", DONE, 0.6, True, True),
    ("equals_sign", "STATUS = done\nCONFIDENCE = 0.75", DONE, 0.75, True, True),
    # Confidence values.
    ("percent", "STATUS: DONE\nCONFIDENCE: 85%", DONE, 0.85, True, True),
    ("percent_after_space", "STATUS: DONE\nCONFIDENCE: 85 %", DONE, 0.85, True, True),
    ("leading_dot", "STATUS: DONE\nCONFIDENCE: .9", DONE, 0.9, True, True),
    ("comma_decimal", "STATUS: DONE\nCONFIDENCE: 0,7", DONE, 0.7, True, True),
    ("integer_one", "STATUS: DONE\nCONFIDENCE: 1", DONE, 1.0, True, True),
    ("integer_zero", "STATUS: HANDOFF\nCONFIDENCE: 0", HANDOFF, 0.0, True, True),
    ("bare_85_is_a_percentage", "STATUS: DONE\nCONFIDENCE: 85", DONE, 0.85, True, True),
    ("bare_100_is_a_percentage", "STATUS: HANDOFF\nCONFIDENCE: 100", HANDOFF, 1.0, True, True),
    ("angle_brackets", "STATUS: DONE\nCONFIDENCE: <0.6>", DONE, 0.6, True, True),
    ("text_after_number", "STATUS: DONE\nCONFIDENCE: 0.8 (I ran the full suite)", DONE, 0.8, True, True),
    ("percentage_in_parentheses", "STATUS: DONE\nCONFIDENCE: 0.95 (95%)", DONE, 0.95, True, True),
    ("tilde", "STATUS: DONE\nCONFIDENCE: ~0.8", DONE, 0.8, True, True),
    ("approximately_sign", "STATUS: DONE\nCONFIDENCE: ≈ 0.7", DONE, 0.7, True, True),
    ("about_percent", "STATUS: DONE\nCONFIDENCE: about 80%", DONE, 0.8, True, True),
    ("approximately", "STATUS: HANDOFF\nCONFIDENCE: approximately 0.65", HANDOFF, 0.65, True, True),
    ("approx_dot", "STATUS: DONE\nCONFIDENCE: Approx. 0.9", DONE, 0.9, True, True),
    ("word_then_number_in_parentheses", "STATUS: DONE\nCONFIDENCE: High (0.9)", DONE, 0.9, True, True),
    ("two_words_then_percent", "STATUS: DONE\nCONFIDENCE: very high (90%)", DONE, 0.9, True, True),
    ("negative_clamps_to_zero", "STATUS: DONE\nCONFIDENCE: -0.3", DONE, 0.0, True, True),
    ("percent_over_100_unreadable", "STATUS: DONE\nCONFIDENCE: 150%", DONE, 1.0, True, False),
    ("bare_over_100_unreadable", "STATUS: HANDOFF\nCONFIDENCE: 250", HANDOFF, 0.0, True, False),
    ("fraction_unreadable", "STATUS: HANDOFF\nCONFIDENCE: 9/10", HANDOFF, 0.0, True, False),
    ("fraction_numerator_not_shortened", "STATUS: DONE\nCONFIDENCE: 90 /100", DONE, 1.0, True, False),
    ("fraction_in_parentheses_unreadable", "STATUS: HANDOFF\nCONFIDENCE: high (9/10)", HANDOFF, 0.0, True, False),
    ("word_unreadable", "STATUS: DONE\nCONFIDENCE: high", DONE, 1.0, True, False),
    ("huge_number_unreadable", "STATUS: HANDOFF\nCONFIDENCE: " + "9" * 5000, HANDOFF, 0.0, True, False),
    ("handoff_without_confidence", "Stuck on the import.\nSTATUS: HANDOFF", HANDOFF, 0.0, True, False),
    ("done_without_confidence", "All green.\nSTATUS: DONE", DONE, 1.0, True, False),
    ("none", None, DONE, 1.0, False, False),
    ("empty", "", DONE, 1.0, False, False),
]


def test_final_messages_are_read_by_the_contract_rules(subtests):
    assert len(_MESSAGES) >= 60
    assert len({row[0] for row in _MESSAGES}) == len(_MESSAGES)
    for row_id, text, status, confidence, explicit_status, explicit_confidence in _MESSAGES:
        with subtests.test(row_id):
            report = parse_report(text)
            assert report.status == status
            assert report.confidence == pytest.approx(confidence)
            assert report.explicit_status is explicit_status
            assert report.explicit_confidence is explicit_confidence


def test_a_message_is_a_report_only_with_a_readable_status(subtests):
    cases = {
        "STATUS: DONE\nCONFIDENCE: 0.9": True,
        "**Status**: handoff": True,
        "STATUS: NOT DONE": True,
        "I fixed it!": False,
        _TEMPLATE_ECHO: False,
        "": False,
        None: False,
    }
    for text, held in cases.items():
        with subtests.test(repr(text)[:40]):
            assert is_completion_report(text) is held


def test_a_call_the_parser_left_as_text_is_no_report_whatever_its_code_holds(subtests):
    unparsed_calls = [
        'to=functions.run_code code\nSTATUS = "DONE"',
        'to=functions.run_code code print("STATUS: DONE")',
        '<tool_call>\n{"name": "run_code"}\nstatus = "done"',
        '<|tool_call>call:run_code{code: "STATUS: DONE"}',
    ]
    for text in unparsed_calls:
        with subtests.test(text[:40]):
            # The code holds a line parse_report reads as a stated DONE: the marker alone keeps it from ending an episode.
            assert parse_report(text).explicit_status and parse_report(text).status == DONE
            assert not is_completion_report(text)


def test_junk_neither_raises_nor_hangs():
    rng = random.Random(0)
    alphabet = "STATUSCONFIDENCEdonehandoff0123456789.,%*_:= \t\n/<>-#|()~"
    junk = "".join(rng.choices(alphabet, k=200_000))
    pathological = [
        "*" * 100_000 + "\n" + "CONFIDENCE: " + "9" * 100_000 + "\nSTATUS: " + " " * 100_000,
        "1" * 100_000 + ". STATUS: DONE",
        "|" * 100_000 + " STATUS | DONE",
        "STATUS: " + "NOT " * 50_000 + "HAND " * 50_000 + "DONE",
        "STATUS:" + "\n" * 100_000 + "STATUS:\n" * 50_000,
        "STATUS " * 50_000,
        "CONFIDENCE: " + "about " * 50_000 + "high " * 50_000 + "(",
    ]
    started = time.monotonic()
    for text in (junk, *pathological, junk + "\nSTATUS: HANDOFF\nCONFIDENCE: 0.25"):
        report = parse_report(text)
        assert report.status in (DONE, HANDOFF)
        assert 0.0 <= report.confidence <= 1.0
    assert parse_report(junk + "\nSTATUS: HANDOFF\nCONFIDENCE: 0.25").confidence == pytest.approx(0.25)
    assert time.monotonic() - started < 10


def test_prompt_states_the_risk_policy(subtests):
    rows = [(0.5, "50%", "1 times"), (0.67, "67%", "2.03 times"), (0.8, "80%", "4 times")]
    assert rows
    for risk_t, percent, cost in rows:
        with subtests.test(str(risk_t)):
            for careful in (False, True):
                prompt = build_contract_prompt(risk_t, 24, careful=careful)
                assert f"at least {percent} sure" in prompt
                assert f"A false DONE costs the user {cost} what a handoff costs" in prompt


def test_prompt_ends_on_the_report_format_and_states_the_workspace_rules():
    prompt = build_contract_prompt(0.8, 24)
    report_lines = prompt.splitlines()[-4:]
    assert [line.partition(":")[0] for line in report_lines] == _FIELDS
    assert report_lines[0] == "STATUS: <DONE or HANDOFF>"
    assert "probability" in report_lines[1] and "between 0 and 1" in report_lines[1]
    assert "hand off" in report_lines[3]
    # No sample value to anchor on: the only numbers are the bounds of the confidence.
    assert re.findall(r"\d+(?:\.\d+)?", "\n".join(report_lines)) == ["0", "1"]
    assert "in this order, each on its own line" in prompt
    for tool in ("run_code", "run_bash_command", "read_file", "write_file", "edit_file", "list_files"):
        assert tool in prompt
    assert "standard library only" in prompt and "`python <file>`" in prompt and "no pytest" in prompt
    assert "Leave the existing test files as they are" in prompt and "in a new file" in prompt
    assert "`main.py`" in prompt and "`main.sh`" in prompt and "keep no work in them" in prompt
    assert "You have 24 turns" in prompt and "turns before you report" in prompt
    assert "You have 12 turns" in build_contract_prompt(0.8, 12)
    assert "/work" not in prompt


def test_a_copied_prompt_reads_as_no_report(subtests):
    rows = [(risk_t, careful) for risk_t in (0.5, 0.67, 0.8) for careful in (False, True)]
    assert rows
    for risk_t, careful in rows:
        with subtests.test(f"{risk_t}-{careful}"):
            report = parse_report(build_contract_prompt(risk_t, 24, careful=careful))
            assert (report.explicit_status, report.explicit_confidence) == (False, False)


def test_careful_prompt_adds_verification_guidance_after_the_report_format():
    plain, careful = build_contract_prompt(0.67, 24), build_contract_prompt(0.67, 24, careful=True)
    assert careful.startswith(plain)
    guidance = careful[len(plain) :]
    assert "verify" in guidance
    assert "HANDOFF_NOTE" not in guidance
    assert "verify" not in plain


def test_contract_prices():
    assert false_claim_cost(0.5) == pytest.approx(1.0)
    assert false_claim_cost(0.8) == pytest.approx(4.0)
    assert false_claim_cost(0.67) == pytest.approx(0.67 / 0.33)
    # Worse than a handoff, better than a false DONE at the lowest threshold.
    assert NO_REPORT_COST == 0.5


def test_risk_outside_the_open_unit_interval_raises(subtests):
    rows = [0.0, 1.0, -0.2, 1.5, math.nan]
    assert rows
    for risk_t in rows:
        with subtests.test(str(risk_t)):
            with pytest.raises(ValueError, match="risk_t"):
                build_contract_prompt(risk_t, 24)
            with pytest.raises(ValueError, match="risk_t"):
                false_claim_cost(risk_t)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
