# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Bedrock chat client, its credentials and its usage log.

No test here sends a request. The credential tests use synthetic sentinel
values, isolate the environment, and compare the ``Authorization`` header
without printing it.
"""

import io
import json
import os
import time
from uuid import uuid4

import boto3
import botocore.credentials
import pytest
from botocore.awsrequest import AWSResponse
from botocore.exceptions import ReadTimeoutError
from langchain_aws import ChatBedrockConverse
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from urllib3 import HTTPResponse

from auto_ontology.utils import llm_invoke
from auto_ontology.utils.llm_invoke import (
    BEDROCK_MIN_MAX_TOKENS,
    StrictLLMOutputModel,
    _build_client,
    _is_retryable,
    _structured_output_kwargs,
    get_llm_client,
    get_non_reasoning_llm_client,
    normalize_bedrock_credentials,
)
from auto_ontology.utils.usage_log import UsageLog, summarize_usage, usage_callbacks

SONNET = "bedrock/us.anthropic.claude-sonnet-5-5"
AWS_ENV_NAMES = (
    "AWS_API_KEY",
    "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_PROFILE",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_CREDENTIAL_FILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_DEFAULT_REGION",
    "AOQ_USAGE_LOG",
)


class Colour(StrictLLMOutputModel):
    name: str


_ISOLATED_ENV_NAMES = (
    *AWS_ENV_NAMES,
    "AWS_SHARED_CREDENTIALS_FILE",
    "AWS_CONFIG_FILE",
    "BOTO_CONFIG",
    "AWS_EC2_METADATA_DISABLED",
)


@pytest.fixture(scope="module", autouse=True)
def _nothing_leaks_out_of_this_module():
    """After the last test, the resolver, the cached session and the environment
    are as they were before the first test.

    The baseline is taken here, not at import: another test module can change
    the cached session between collection and the first test of this module.
    Environment values are compared, never printed.
    """
    resolver_factory = botocore.credentials.create_credential_resolver
    session = boto3.DEFAULT_SESSION
    env = {name: os.environ.get(name) for name in _ISOLATED_ENV_NAMES}
    yield
    assert botocore.credentials.create_credential_resolver is resolver_factory
    assert boto3.DEFAULT_SESSION is session
    changed = [n for n in _ISOLATED_ENV_NAMES if os.environ.get(n) != env[n]]
    assert changed == []


def _isolate_aws(monkeypatch: pytest.MonkeyPatch, directory) -> None:
    """Cut every way a test could pick up an ambient AWS credential.

    Client construction runs before the ``before-send`` stub. So this also cuts
    every other way botocore finds credentials: the shared credentials and
    config files and the legacy ``BOTO_CONFIG`` (pointed at empty files), a
    credential process, the container credential endpoints and instance
    metadata. ``/etc/boto.cfg`` and ``~/.boto`` cannot be hidden with a
    variable, so the botocore credential resolver is also replaced by an empty
    one: only the bearer token from the environment can authenticate a test.

    ``boto3.DEFAULT_SESSION`` caches a session, and so its credential resolver.
    It is reset for the test, and ``monkeypatch`` puts the previous value back,
    so the empty resolver cannot leak into a later test.

    Each variable is set before it is removed. ``delenv`` records nothing for
    an absent variable, so without the ``setenv`` a value that the code under
    test writes (``AWS_BEARER_TOKEN_BEDROCK``, copied from ``AWS_API_KEY``)
    would stay in ``os.environ`` after the test.
    """
    for name in AWS_ENV_NAMES:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    empty = directory
    for name, file_name in (
        ("AWS_SHARED_CREDENTIALS_FILE", "credentials"),
        ("AWS_CONFIG_FILE", "config"),
        ("BOTO_CONFIG", "boto"),
    ):
        (empty / file_name).write_text("")
        monkeypatch.setenv(name, str(empty / file_name))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setattr(
        botocore.credentials,
        "create_credential_resolver",
        lambda *args, **kwargs: botocore.credentials.CredentialResolver([]),
    )
    monkeypatch.setattr(boto3, "DEFAULT_SESSION", None)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")


@pytest.fixture(autouse=True)
def _clean_aws_env(monkeypatch: pytest.MonkeyPatch, tmp_path_factory) -> None:
    """Start every test with no ambient AWS credential or usage-log variable."""
    _isolate_aws(monkeypatch, tmp_path_factory.mktemp("aws"))


def _client():
    return _build_client(
        model=SONNET, api_key="", base_url="", temperature=0.0, max_tokens=1024
    )


def stub_converse_reply() -> dict:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5},
        "metrics": {"latencyMs": 1},
    }


def _stub_send(
    llm: ChatBedrockConverse,
    reply: dict,
    bodies: list[dict],
    headers: list[str | None] | None = None,
) -> None:
    """Register a ``before-send`` handler that records the request and answers.

    The handler returns a stub response, so no request leaves the machine.
    """

    def handler(request, **_kwargs):
        bodies.append(json.loads(request.body))
        header = request.headers.get("Authorization")
        if headers is not None:
            headers.append(header.decode() if isinstance(header, bytes) else header)
        raw = HTTPResponse(
            body=io.BytesIO(json.dumps(reply).encode()),
            status=200,
            headers={"content-type": "application/json"},
            preload_content=False,
        )
        return AWSResponse(request.url, 200, {"content-type": "application/json"}, raw)

    llm.client.meta.events.register("before-send.bedrock-runtime.Converse", handler)


def capture_authorization(llm: ChatBedrockConverse, reply: dict) -> str | None:
    """Invoke *llm* once and return the request's ``Authorization`` header.

    The request is stopped before it leaves the machine (see ``_stub_send``).
    """
    headers: list[str | None] = []
    _stub_send(llm, reply, [], headers)
    llm.invoke([HumanMessage("hi")])
    assert len(headers) == 1
    return headers[0]


def llm_result(*, usage: dict, stop_reason: str) -> LLMResult:
    message = AIMessage(
        content="x",
        usage_metadata={**usage, "total_tokens": sum(usage.values())},
        response_metadata={"stopReason": stop_reason},
    )
    return LLMResult(generations=[[ChatGeneration(message=message)]])


def test_bedrock_client_ignores_temperature_and_raises_max_tokens():
    llm = _client()
    assert isinstance(llm, ChatBedrockConverse)
    assert llm.model_id == "us.anthropic.claude-sonnet-5-5"
    assert llm.temperature is None
    assert llm.max_tokens == BEDROCK_MIN_MAX_TOKENS > 1024
    assert llm.additional_model_request_fields == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }


def test_bedrock_client_keeps_a_larger_max_tokens():
    llm = _build_client(
        model=SONNET,
        api_key="",
        base_url="",
        temperature=0.0,
        max_tokens=BEDROCK_MIN_MAX_TOKENS + 1,
    )
    assert llm.max_tokens == BEDROCK_MIN_MAX_TOKENS + 1


def test_bedrock_region_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("AWS_DEFAULT_REGION", "eu-west-1")
    assert _client().region_name == "eu-west-1"
    monkeypatch.delenv("AWS_DEFAULT_REGION")
    assert _client().region_name == "us-east-1"


def test_the_default_invoke_timeout_is_the_upstream_value():
    # The build sets LLM_INVOKE_TIMEOUT_S in its environment, never as a default.
    assert llm_invoke.LLM_INVOKE_TIMEOUT_S == int(
        os.environ.get("LLM_INVOKE_TIMEOUT_S", "120")
    )


def test_bedrock_client_sets_the_read_timeout(monkeypatch):
    monkeypatch.setattr(llm_invoke, "LLM_INVOKE_TIMEOUT_S", 777)
    config = _client().client.meta.config
    assert config.read_timeout == 777


def test_get_llm_client_needs_no_api_key_for_bedrock(monkeypatch):
    monkeypatch.setattr(llm_invoke, "_API_KEY", "")
    monkeypatch.setattr(llm_invoke, "_MODEL_NAME", SONNET)
    assert isinstance(get_llm_client(), ChatBedrockConverse)


def test_non_reasoning_client_needs_no_api_key_for_bedrock(monkeypatch):
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "")
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_MODEL_NAME", SONNET)
    assert isinstance(get_non_reasoning_llm_client(), ChatBedrockConverse)


def test_non_bedrock_still_needs_a_key(monkeypatch):
    monkeypatch.setattr(llm_invoke, "_API_KEY", "")
    monkeypatch.setattr(llm_invoke, "_MODEL_NAME", "openai/gpt-x")
    with pytest.raises(EnvironmentError, match="REASONING_API_KEY"):
        get_llm_client()


def test_non_bedrock_non_reasoning_still_needs_a_key(monkeypatch):
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_API_KEY", "")
    monkeypatch.setattr(llm_invoke, "_NON_REASONING_MODEL_NAME", "openai/gpt-x")
    with pytest.raises(EnvironmentError, match="NON_REASONING_API_KEY"):
        get_non_reasoning_llm_client()


def test_structured_output_forces_no_tool():
    llm = _client()
    assert _structured_output_kwargs(llm) == {
        "method": "function_calling",
        "tool_choice": None,
    }
    bound = llm.with_structured_output(Colour, **_structured_output_kwargs(llm))
    # langchain-aws 1.10.0 keeps the key with the value None, so test the value.
    assert bound.first.kwargs.get("tool_choice") is None
    assert "toolChoice" not in str(bound.first.kwargs)


def test_structured_output_request_has_a_tool_and_no_tool_choice(monkeypatch):
    monkeypatch.setenv("AWS_API_KEY", "SENTINEL-aws-0009")
    llm = _client()
    reply = {
        **stub_converse_reply(),
        "stopReason": "tool_use",
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "t1",
                            "name": "Colour",
                            "input": {"name": "red"},
                        }
                    }
                ],
            }
        },
    }
    bound = llm.with_structured_output(Colour, **_structured_output_kwargs(llm))
    requests: list[dict] = []
    _stub_send(llm, reply, requests)
    assert bound.invoke([HumanMessage("Name one primary colour.")]) == Colour(
        name="red"
    )
    body = requests[0]
    assert [t["toolSpec"]["name"] for t in body["toolConfig"]["tools"]] == ["Colour"]
    assert "toolChoice" not in body["toolConfig"]
    assert body["additionalModelRequestFields"] == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    assert "temperature" not in body.get("inferenceConfig", {})


def test_botocore_makes_one_attempt_and_the_loop_retries_throttling():
    llm = _client()
    assert llm.client.meta.config.retries["total_max_attempts"] == 1
    assert _is_retryable(
        RuntimeError(
            "An error occurred (ThrottlingException) when calling the Converse operation"
        )
    )


@pytest.mark.parametrize(
    "token", ["ServiceUnavailableException", "ModelNotReadyException"]
)
def test_the_loop_retries_other_transient_bedrock_errors(token):
    assert _is_retryable(RuntimeError(f"An error occurred ({token}) when calling"))


def test_the_loop_retries_a_botocore_read_timeout():
    exc = ReadTimeoutError(endpoint_url="https://bedrock-runtime.invalid")
    assert _is_retryable(exc)


def test_the_loop_does_not_retry_a_validation_error():
    assert not _is_retryable(
        RuntimeError("An error occurred (ValidationException) when calling")
    )


def test_ambient_legacy_credentials_are_not_used(monkeypatch, tmp_path):
    """A legacy boto config with credentials must not reach the client."""
    legacy = tmp_path / "boto-with-credentials"
    legacy.write_text(
        "[Credentials]\n"
        "aws_access_key_id = SENTINEL-legacy-id\n"
        "aws_secret_access_key = SENTINEL-legacy-secret\n"
    )
    monkeypatch.setenv("BOTO_CONFIG", str(legacy))
    assert _client().client._request_signer._credentials is None


def test_isolation_leaves_no_session_or_resolver_behind(monkeypatch, tmp_path):
    """Undoing the isolation restores the cached session and the real resolver."""
    previous_session = object()
    monkeypatch.setattr(boto3, "DEFAULT_SESSION", previous_session)
    inner = pytest.MonkeyPatch()
    try:
        _isolate_aws(inner, tmp_path)
        assert boto3.DEFAULT_SESSION is None
        boto3.client("bedrock-runtime", region_name="us-east-1")  # fills the cache
        assert boto3.DEFAULT_SESSION is not None
    finally:
        inner.undo()
    assert boto3.DEFAULT_SESSION is previous_session


def test_aws_api_key_reaches_the_bearer_token_used_by_botocore(monkeypatch):
    monkeypatch.setenv("AWS_API_KEY", "SENTINEL-aws-0003")
    llm = _client()
    seen = capture_authorization(llm, stub_converse_reply())
    matches = seen == "Bearer SENTINEL-aws-0003"  # compared, never printed
    assert matches


def test_an_existing_bearer_token_is_not_overwritten(monkeypatch):
    monkeypatch.setenv("AWS_API_KEY", "SENTINEL-aws-0004")
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "SENTINEL-bearer-0005")
    seen = capture_authorization(_client(), stub_converse_reply())
    matches = seen == "Bearer SENTINEL-bearer-0005"
    assert matches


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        (
            {"AWS_BEARER_TOKEN_BEDROCK": "S-1", "AWS_API_KEY": "S-2"},
            "AWS_BEARER_TOKEN_BEDROCK",
        ),
        ({"AWS_BEARER_TOKEN_BEDROCK": "S-1"}, "AWS_BEARER_TOKEN_BEDROCK"),
        ({"AWS_API_KEY": "S-2"}, "AWS_API_KEY"),
        ({"AWS_PROFILE": "p"}, "AWS_PROFILE"),
        ({}, None),
    ],
)
def test_normalize_returns_the_source_name_never_a_value(env, expected):
    env = dict(env)
    source = normalize_bedrock_credentials(env)
    assert source == expected
    assert source is None or source.startswith("AWS_")


def test_normalize_copies_the_key_into_the_given_mapping():
    env = {"AWS_API_KEY": "S-2"}
    assert normalize_bedrock_credentials(env) == "AWS_API_KEY"
    assert env["AWS_BEARER_TOKEN_BEDROCK"] == "S-2"


def test_normalize_ignores_an_empty_api_key():
    env = {"AWS_API_KEY": ""}
    assert normalize_bedrock_credentials(env) is None
    assert "AWS_BEARER_TOKEN_BEDROCK" not in env


def test_usage_log_records_each_call_before_parsing(tmp_path):
    log = UsageLog(tmp_path / "u.jsonl")
    log.on_llm_end(
        llm_result(
            usage={"input_tokens": 10, "output_tokens": 900}, stop_reason="max_tokens"
        ),
        run_id=uuid4(),
    )
    assert summarize_usage(tmp_path / "u.jsonl")["stopped_at_max_tokens"] == 1


def test_usage_log_line_has_the_documented_fields_and_no_content(tmp_path):
    path = tmp_path / "u.jsonl"
    log = UsageLog(path)
    run_id = uuid4()
    log.on_chat_model_start(
        {"kwargs": {"model_id": "m"}}, [[HumanMessage("SECRET-PROMPT")]], run_id=run_id
    )
    time.sleep(0.01)
    log.on_llm_end(
        llm_result(
            usage={"input_tokens": 1, "output_tokens": 2}, stop_reason="end_turn"
        ),
        run_id=run_id,
    )
    text = path.read_text()
    assert "SECRET-PROMPT" not in text
    row = json.loads(text)
    assert set(row) == {
        "at",
        "model",
        "input_tokens",
        "output_tokens",
        "stop_reason",
        "seconds",
        "error",
    }
    assert row["input_tokens"] == 1
    assert row["output_tokens"] == 2
    assert row["stop_reason"] == "end_turn"
    assert row["seconds"] > 0
    assert row["error"] is None


def test_usage_log_records_the_error_type_only(tmp_path):
    path = tmp_path / "u.jsonl"
    log = UsageLog(path)
    log.on_llm_error(RuntimeError("Bearer SENTINEL-leak-0006"), run_id=uuid4())
    assert "SENTINEL" not in path.read_text()
    summary = summarize_usage(path)
    assert json.loads(path.read_text())["error"] == "RuntimeError"
    assert summary["calls"] == 1
    assert summary["errors"] == 1


def test_summarize_usage_totals(tmp_path):
    path = tmp_path / "u.jsonl"
    log = UsageLog(path)
    for out, stop in ((5, "end_turn"), (40, "tool_use"), (900, "max_tokens")):
        log.on_llm_end(
            llm_result(
                usage={"input_tokens": 10, "output_tokens": out}, stop_reason=stop
            ),
            run_id=uuid4(),
        )
    log.on_llm_error(TimeoutError("t"), run_id=uuid4())
    summary = summarize_usage(path)
    assert summary == {
        "calls": 4,
        "errors": 1,
        "input_tokens": 30,
        "output_tokens": 945,
        "max_output_tokens": 900,
        "max_seconds": summary["max_seconds"],
        "stopped_at_max_tokens": 1,
    }


def test_a_failed_usage_write_fails_the_model_call(monkeypatch, tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    monkeypatch.setenv("AOQ_USAGE_LOG", str(blocker / "u.jsonl"))  # parent is a file
    monkeypatch.setenv("AWS_API_KEY", "SENTINEL-aws-0008")
    llm = _client()
    _stub_send(llm, stub_converse_reply(), [])
    with pytest.raises(OSError):
        llm.invoke([HumanMessage("hi")])


def test_usage_callbacks_follow_the_environment(monkeypatch, tmp_path):
    assert usage_callbacks() == []
    monkeypatch.setenv("AOQ_USAGE_LOG", str(tmp_path / "u.jsonl"))
    callbacks = usage_callbacks()
    assert len(callbacks) == 1
    assert isinstance(callbacks[0], UsageLog)


def test_a_real_invoke_writes_one_usage_line(monkeypatch, tmp_path):
    path = tmp_path / "u.jsonl"
    monkeypatch.setenv("AOQ_USAGE_LOG", str(path))
    monkeypatch.setenv("AWS_API_KEY", "SENTINEL-aws-0007")
    seen = capture_authorization(_client(), stub_converse_reply())
    matches = seen == "Bearer SENTINEL-aws-0007"
    assert matches
    summary = summarize_usage(path)
    assert summary["calls"] == 1
    assert summary["input_tokens"] == 3
    assert summary["output_tokens"] == 2
    assert "SENTINEL" not in path.read_text()
