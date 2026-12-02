# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live Bedrock compatibility check. Skipped unless ``AOQ_LIVE_BEDROCK=1``.

Run with the owner's AWS credentials in the shell and
``REASONING_MODEL=bedrock/us.anthropic.claude-sonnet-5-5``.
"""

import os

import pytest
from langchain_core.messages import HumanMessage

from auto_ontology.utils.llm_invoke import (
    StrictLLMOutputModel,
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.utils.usage_log import summarize_usage

pytestmark = pytest.mark.skipif(
    os.environ.get("AOQ_LIVE_BEDROCK") != "1",
    reason="live Bedrock call; set AOQ_LIVE_BEDROCK=1 to run",
)


class Colour(StrictLLMOutputModel):
    name: str


def test_live_structured_output_with_adaptive_thinking(monkeypatch, tmp_path):
    log_path = tmp_path / "usage.jsonl"
    monkeypatch.setenv("AOQ_USAGE_LOG", str(log_path))
    result = invoke_with_structured_output(
        get_llm_client(), [HumanMessage("Name one primary colour.")], Colour
    )
    assert isinstance(result, Colour)
    summary = summarize_usage(log_path)
    assert summary["calls"] == 1
    assert summary["output_tokens"] > 0
