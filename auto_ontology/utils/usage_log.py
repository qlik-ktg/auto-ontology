# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Usage log: one JSON line per model call.

``UsageLog`` is a LangChain callback. It writes when a call ends, before any
output parsing, so a call whose output later fails validation still counts.
Retries count too, because each retry is a model call.

A line holds token counts, the stop reason, the duration and an error *type*.
It never holds a prompt, a response or an error message, because an error
message can carry a credential.
"""

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

USAGE_LOG_ENV = "AOQ_USAGE_LOG"


class UsageLog(BaseCallbackHandler):
    """Append one JSON line to *path* for every model call.

    ``raise_error = True`` makes LangChain re-raise a failed write instead of
    logging it, so a call whose usage record is lost fails. The build checks the
    log for calls that stopped at ``max_tokens``, and a silent loss would hide one.
    """

    raise_error = True

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._started: dict[UUID, float] = {}

    def _start(self, run_id: UUID) -> None:
        with self._lock:
            self._started[run_id] = time.monotonic()

    def on_chat_model_start(
        self, serialized: Any, messages: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._start(run_id)

    def on_llm_start(
        self, serialized: Any, prompts: Any, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._start(run_id)

    def _append(self, run_id: UUID, row: dict[str, Any]) -> None:
        with self._lock:
            started = self._started.pop(run_id, None)
            row = {
                "at": datetime.now(timezone.utc).isoformat(),
                **row,
                "seconds": (
                    round(time.monotonic() - started, 3) if started is not None else 0.0
                ),
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        message = None
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                if message is not None:
                    break
            if message is not None:
                break
        usage = getattr(message, "usage_metadata", None) or {}
        metadata = getattr(message, "response_metadata", None) or {}
        self._append(
            run_id,
            {
                "model": metadata.get("model_id") or metadata.get("model_name"),
                "input_tokens": int(usage.get("input_tokens") or 0),
                "output_tokens": int(usage.get("output_tokens") or 0),
                "stop_reason": metadata.get("stopReason"),
                "error": None,
            },
        )

    def on_llm_error(
        self, error: BaseException, *, run_id: UUID, **kwargs: Any
    ) -> None:
        self._append(
            run_id,
            {
                "model": None,
                "input_tokens": 0,
                "output_tokens": 0,
                "stop_reason": None,
                "error": type(error).__name__,
            },
        )


def usage_callbacks() -> list[BaseCallbackHandler]:
    """``[UsageLog(path)]`` when ``AOQ_USAGE_LOG`` is set, else ``[]``."""
    path = os.environ.get(USAGE_LOG_ENV)
    return [UsageLog(path)] if path else []


def summarize_usage(path: str | os.PathLike[str]) -> dict[str, int | float]:
    """Totals over a usage log."""
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "calls": len(rows),
        "errors": sum(1 for r in rows if r["error"]),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "max_output_tokens": max((r["output_tokens"] for r in rows), default=0),
        "max_seconds": max((r["seconds"] for r in rows), default=0.0),
        "stopped_at_max_tokens": sum(
            1 for r in rows if r["stop_reason"] == "max_tokens"
        ),
    }
