# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The probe's exit-status decision, without a model."""

from __future__ import annotations

from auto_ontology.qlik.tests.bedrock_probe import (
    EXPECTED_CALLS,
    PROBE_MODEL,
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
