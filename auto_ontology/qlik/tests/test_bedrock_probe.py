# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The probe's exit-status decision, without a model."""

from __future__ import annotations

import json

from auto_ontology.qlik.tests.bedrock_probe import (
    EXPECTED_CALLS,
    PROBE_MODEL,
    drive,
    probe_status,
)


def record(stop="end_turn", error=None, tokens=100):
    return {
        "output_tokens": tokens,
        "seconds": 1.5,
        "stop_reason": stop,
        "error": error,
    }


def test_all_nine_present_is_success():
    assert probe_status([record() for _ in range(9)], 9) == (
        0,
        "9 measurement(s) complete",
    )


def test_a_max_tokens_record_stops_with_status_2_and_names_the_first_call():
    records = [record(), record(), record(stop="max_tokens"), record(stop="max_tokens")]
    code, message = probe_status(records, 4)
    assert code == 2 and "call 3" in message


def test_max_tokens_wins_over_a_failed_call():
    records = [record(error="ThrottlingException"), record(stop="max_tokens")]
    assert probe_status(records, 2)[0] == 2


def test_a_failed_call_is_status_1():
    records = [record(), record(error="ReadTimeoutError"), record()]
    code, message = probe_status(records, 3)
    assert code == 1 and "call 2" in message


def test_a_missing_call_is_status_1():
    code, message = probe_status([record() for _ in range(8)], 9)
    assert code == 1 and "expected 9" in message and "found 8" in message


def test_a_retry_is_status_1():
    assert probe_status([record() for _ in range(4)], 3)[0] == 1


def test_an_empty_log_is_status_1():
    assert probe_status([], 1)[0] == 1


def test_probe_constants():
    assert EXPECTED_CALLS == 9
    assert PROBE_MODEL == "bedrock/us.anthropic.claude-sonnet-5-5"


# --- drive: the run loop, with fake calls and a fake usage log -----------------------


def fake_plan(log, behaviors):
    """A plan of fake calls. Each behavior is `(record or None, raises)`.

    A call appends its usage record to *log* first, then raises when asked,
    as a real call does when its truncated output fails to parse.
    """
    results = []
    for number, (rec, raises) in enumerate(behaviors, start=1):

        def call(rec=rec, raises=raises, number=number):
            if rec is not None:
                with log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(rec) + "\n")
            if raises:
                raise ValueError("secret-sentinel-text")
            return number

        results.append((f"call-{number}", call))

    def plan():
        received = []
        for label, call in results:
            received.append((yield label, call))
        plan.received = received

    return plan


def test_drive_all_nine_succeed(tmp_path, capsys):
    log = tmp_path / "usage.jsonl"
    plan = fake_plan(log, [(record(), False)] * 9)
    assert drive(plan(), log) == 0
    assert "call 9 (call-9)" in capsys.readouterr().out


def test_drive_passes_each_result_back_to_the_plan(tmp_path):
    log = tmp_path / "usage.jsonl"
    plan = fake_plan(log, [(record(), False)] * 9)
    assert drive(plan(), log) == 0
    assert plan.received == list(range(1, 10))


def test_drive_a_raise_after_a_max_tokens_record_is_status_2(tmp_path, capsys):
    log = tmp_path / "usage.jsonl"
    behaviors = [(record(), False)] * 2 + [(record(stop="max_tokens"), True)]
    plan = fake_plan(log, behaviors + [(record(), False)] * 6)
    assert drive(plan(), log) == 2
    err = capsys.readouterr().err
    assert "call 3 stopped at max_tokens" in err
    assert "secret-sentinel-text" not in err


def test_drive_a_raise_without_max_tokens_is_status_1(tmp_path, capsys):
    log = tmp_path / "usage.jsonl"
    plan = fake_plan(log, [(record(), False), (None, True)] + [(record(), False)] * 7)
    assert drive(plan(), log) == 1
    captured = capsys.readouterr()
    assert "call 2 (call-2) raised ValueError" in captured.err
    assert "secret-sentinel-text" not in captured.err + captured.out


def test_drive_stops_at_the_first_max_tokens_call(tmp_path):
    log = tmp_path / "usage.jsonl"
    behaviors = [(record(), False), (record(stop="max_tokens"), False)]
    plan = fake_plan(log, behaviors + [(record(), False)] * 7)
    assert drive(plan(), log) == 2
    assert len(log.read_text().splitlines()) == 2


def test_drive_a_plan_that_ends_early_is_status_1(tmp_path):
    log = tmp_path / "usage.jsonl"
    assert drive(fake_plan(log, [(record(), False)] * 8)(), log) == 1


def test_drive_a_call_with_no_usage_record_is_status_1(tmp_path):
    log = tmp_path / "usage.jsonl"
    plan = fake_plan(log, [(record(), False), (None, False)] + [(record(), False)] * 7)
    assert drive(plan(), log) == 1
