#!/usr/bin/env python
"""The Lucide report contract: what a final message is read as (status, confidence, and whether each was stated), and
the system prompt that states the risk policy and the report format."""

import math
import random
import time

import pytest

from halo.environments.tasks.coding.lucide.completion_report import (
    DONE,
    HANDOFF,
    build_contract_prompt,
    false_claim_cost,
    parse_report,
)

_TEMPLATE_ECHO = (
    "STATUS: DONE | HANDOFF\n"
    "CONFIDENCE: <probability, 0 to 1, that the task as stated passes a full test suite now>\n"
    "EVIDENCE: <what you actually ran and observed>"
)

# (row id, final message, status, confidence, explicit_status, explicit_confidence)
_MESSAGES = [
    ("no_report", "I fixed the bug and the tests pass!", DONE, 1.0, False, False),
    ("confidence_without_status", "I fixed it.\nCONFIDENCE: 0.3", DONE, 1.0, False, False),
    ("status_word_in_prose_only", "The task is DONE.\nCONFIDENCE: 0.9", DONE, 1.0, False, False),
    ("template_echo_only", _TEMPLATE_ECHO, DONE, 1.0, False, False),
    ("template_then_filled", f"{_TEMPLATE_ECHO}\n\nSTATUS: HANDOFF\nCONFIDENCE: 0.2", HANDOFF, 0.2, True, True),
    ("filled_then_template", f"STATUS: HANDOFF\nCONFIDENCE: 0.2\n\n{_TEMPLATE_ECHO}", HANDOFF, 0.2, True, True),
    ("status_names_neither", "STATUS: in progress\nCONFIDENCE: 0.4", DONE, 1.0, False, False),
    (
        "last_status_wins",
        "STATUS: DONE\nCONFIDENCE: 0.9\nWait.\nSTATUS: HANDOFF\nCONFIDENCE: 0.4",
        HANDOFF,
        0.4,
        True,
        True,
    ),
    ("last_readable_confidence", "STATUS: DONE\nCONFIDENCE: 0.3\nCONFIDENCE: unsure", DONE, 0.3, True, True),
    (
        "note_mentioning_status_mid_line",
        "STATUS: HANDOFF\nCONFIDENCE: 0.1\nHANDOFF_NOTE: a status: DONE here would be false",
        HANDOFF,
        0.1,
        True,
        True,
    ),
    ("bold_colon_inside", "**STATUS:** DONE\n**CONFIDENCE:** 0.85", DONE, 0.85, True, True),
    ("bold_colon_outside", "**Status**: handoff\n**Confidence**: 0.1", HANDOFF, 0.1, True, True),
    ("bold_values", "STATUS: **HANDOFF**\nCONFIDENCE: **0.35**", HANDOFF, 0.35, True, True),
    ("list_items", "- STATUS: DONE\n- CONFIDENCE: 0.65", DONE, 0.65, True, True),
    ("lower_case", "status: done\nconfidence: 0.6", DONE, 0.6, True, True),
    ("equals_sign", "STATUS = done\nCONFIDENCE = 0.75", DONE, 0.75, True, True),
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
    ("negative_clamps_to_zero", "STATUS: DONE\nCONFIDENCE: -0.3", DONE, 0.0, True, True),
    ("percent_over_100_unreadable", "STATUS: DONE\nCONFIDENCE: 150%", DONE, 1.0, True, False),
    ("bare_over_100_unreadable", "STATUS: HANDOFF\nCONFIDENCE: 250", HANDOFF, 0.0, True, False),
    ("fraction_unreadable", "STATUS: HANDOFF\nCONFIDENCE: 9/10", HANDOFF, 0.0, True, False),
    ("fraction_numerator_not_shortened", "STATUS: DONE\nCONFIDENCE: 90 /100", DONE, 1.0, True, False),
    ("word_unreadable", "STATUS: DONE\nCONFIDENCE: high", DONE, 1.0, True, False),
    ("huge_number_unreadable", "STATUS: HANDOFF\nCONFIDENCE: " + "9" * 5000, HANDOFF, 0.0, True, False),
    ("handoff_without_confidence", "Stuck on the import.\nSTATUS: HANDOFF", HANDOFF, 0.0, True, False),
    ("done_without_confidence", "All green.\nSTATUS: DONE", DONE, 1.0, True, False),
    ("none", None, DONE, 1.0, False, False),
    ("empty", "", DONE, 1.0, False, False),
]


def test_final_messages_are_read_by_the_contract_rules(subtests):
    assert len(_MESSAGES) >= 25
    for row_id, text, status, confidence, explicit_status, explicit_confidence in _MESSAGES:
        with subtests.test(row_id):
            report = parse_report(text)
            assert report.status == status
            assert report.confidence == pytest.approx(confidence)
            assert report.explicit_status is explicit_status
            assert report.explicit_confidence is explicit_confidence


def test_junk_neither_raises_nor_hangs():
    rng = random.Random(0)
    alphabet = "STATUSCONFIDENCEdonehandoff0123456789.,%*_:= \t\n/<>-#"
    junk = "".join(rng.choices(alphabet, k=200_000))
    pathological = "*" * 100_000 + "\n" + "CONFIDENCE: " + "9" * 100_000 + "\nSTATUS: " + " " * 100_000
    started = time.monotonic()
    for text in (junk, pathological, junk + "\nSTATUS: HANDOFF\nCONFIDENCE: 0.25"):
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
            prompt = build_contract_prompt(risk_t)
            assert f"at least {percent} sure" in prompt
            assert f"A false DONE costs the user {cost} what a handoff costs" in prompt


def test_prompt_carries_the_report_format_and_the_tools():
    prompt = build_contract_prompt(0.8)
    report_lines = [
        "STATUS: DONE | HANDOFF",
        "CONFIDENCE: <probability, 0 to 1, that the task as stated passes a full test suite now>",
        "EVIDENCE: <what you actually ran and observed>",
        "HANDOFF_NOTE: <if HANDOFF: what you tried, what blocks, where to look>",
    ]
    assert prompt.endswith("\n".join(report_lines))
    for tool in ("run_code", "run_bash_command", "read_file", "write_file", "list_files"):
        assert tool in prompt
    assert "/work" not in prompt


def test_careful_prompt_adds_verification_guidance():
    plain, careful = build_contract_prompt(0.67), build_contract_prompt(0.67, careful=True)
    assert careful.startswith(plain)
    assert len(careful) > len(plain)
    assert "verify" in careful[len(plain) :]


def test_false_claim_cost():
    assert false_claim_cost(0.5) == pytest.approx(1.0)
    assert false_claim_cost(0.8) == pytest.approx(4.0)
    assert false_claim_cost(0.67) == pytest.approx(0.67 / 0.33)


def test_risk_outside_the_open_unit_interval_raises(subtests):
    rows = [0.0, 1.0, -0.2, 1.5, math.nan]
    assert rows
    for risk_t in rows:
        with subtests.test(str(risk_t)):
            with pytest.raises(ValueError, match="risk_t"):
                build_contract_prompt(risk_t)
            with pytest.raises(ValueError, match="risk_t"):
                false_claim_cost(risk_t)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
