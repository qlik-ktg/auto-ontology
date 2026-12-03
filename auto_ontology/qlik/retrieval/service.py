# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A stateless loopback HTTP service around `qlik_search`.

One process serves one catalog database. A lock serializes the searches,
because the retriever and the catalog store are process-wide singletons. The
service only reads: it never writes to the catalog or to the vector store.

Errors use one body form, `{"error": <code>}`. A 500 holds no exception text.
The call log holds one JSON line per call. It stores the SHA-256 of the
question, never its text. It is a cross-check, not the classifier of a run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psycopg
from anyio import to_thread
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from psycopg import sql

from auto_ontology.qlik.retrieval.app_map import AppMap, UnknownApp
from auto_ontology.qlik.retrieval.names import FrozenInputMismatch, QlikNames
from auto_ontology.qlik.retrieval.search import qlik_search
from auto_ontology.vdb import get_semantic_vdb

logger = logging.getLogger(__name__)

_LABEL = "label"
_DATABASE = "database_name"
_METADATA = "langchain_metadata"


# ---------------------------------------------------------------------------
# Vector reads (read-only, parameterized)
# ---------------------------------------------------------------------------


def _semantic_table(database_name: str):
    """The vector store handle for the database. Building it reads nothing."""
    return get_semantic_vdb(database_name=database_name, reset=False)


def default_counts(database_name: str) -> dict[str, int]:
    """The number of vectors of each label, counted by metadata `id`.

    This is the count that `export` froze into `ontology.json`.
    """
    vdb = _semantic_table(database_name)
    query = sql.SQL(
        "SELECT {label}, COUNT(DISTINCT {meta} ->> 'id') FROM {table} "
        "WHERE {database} = %s GROUP BY {label}"
    ).format(
        label=sql.Identifier(_LABEL),
        meta=sql.Identifier(_METADATA),
        table=sql.Identifier(vdb.schema_name, vdb.collection_name),
        database=sql.Identifier(_DATABASE),
    )
    with psycopg.connect(vdb.connection_string) as conn, conn.cursor() as cur:
        cur.execute(query, (database_name,))
        return {label: int(count) for label, count in cur.fetchall() if label}


def default_rows(database_name: str) -> list[tuple[str, Any, str, str]]:
    """Every vector row of the database: label, metadata, content, embedding text."""
    vdb = _semantic_table(database_name)
    query = sql.SQL(
        "SELECT {label}, {meta}, content, embedding::text FROM {table} "
        "WHERE {database} = %s"
    ).format(
        label=sql.Identifier(_LABEL),
        meta=sql.Identifier(_METADATA),
        table=sql.Identifier(vdb.schema_name, vdb.collection_name),
        database=sql.Identifier(_DATABASE),
    )
    with psycopg.connect(vdb.connection_string) as conn, conn.cursor() as cur:
        cur.execute(query, (database_name,))
        return [tuple(row) for row in cur.fetchall()]


def _canonical(value: Any) -> str:
    if isinstance(value, (str, bytes)):
        value = json.loads(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def vector_digest(database_name: str, *, rows: Callable | None = None) -> str:
    """The SHA-256 over every vector row of the database.

    Each row contributes its label, metadata `id`, the canonical JSON of its
    metadata, its content and the text form of its embedding. Rows sort by
    `(label, id)`, with the other parts as tie-breakers, so the read order does
    not matter. A change to the metadata alone changes the digest.
    """
    read = rows if rows is not None else default_rows
    parts = []
    for label, metadata, content, embedding in read(database_name):
        canonical = _canonical(metadata if metadata is not None else {})
        node_id = json.loads(canonical).get("id") if canonical != "{}" else None
        parts.append(
            (
                label or "",
                "" if node_id is None else str(node_id),
                canonical,
                content or "",
                str(embedding),
            )
        )
    digest = hashlib.sha256()
    for part in sorted(parts):
        digest.update(json.dumps(part, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _without_zeros(counts: dict[str, int]) -> dict[str, int]:
    return {label: int(n) for label, n in sorted(counts.items()) if int(n) != 0}


def check_start(
    database_name: str,
    names: QlikNames,
    *,
    counts: Callable[[str], dict[str, int]],
    digest: str,
    expected_digest: str | None,
) -> None:
    """Refuse to serve a database whose vectors differ from the frozen build."""
    found = _without_zeros(counts(database_name))
    frozen = _without_zeros(names.vectors)
    if found != frozen:
        raise FrozenInputMismatch(
            f"vector counts: database {json.dumps(found, sort_keys=True)}, "
            f"ontology.json {json.dumps(frozen, sort_keys=True)}"
        )
    if expected_digest is not None and digest != expected_digest:
        raise FrozenInputMismatch(
            f"vector digest: database {digest}, expected {expected_digest}"
        )


# ---------------------------------------------------------------------------
# The free-text lint (ruling R-14)
# ---------------------------------------------------------------------------


def free_texts(tables: Iterable[dict], records: Iterable[dict]) -> list[str]:
    """The free text the service can render: catalog descriptions and sample
    values, and the descriptions of the accepted Qlik attributes."""
    texts: list[str] = []
    for table in tables:
        if table.get("description"):
            texts.append(str(table["description"]))
        for column in table.get("columns") or []:
            if column.get("description"):
                texts.append(str(column["description"]))
            samples = column.get("sample_values")
            if isinstance(samples, (list, tuple)):
                texts += [str(v) for v in samples if v is not None]
            elif samples:
                texts.append(str(samples))
    for record in records:
        if record.get("description"):
            texts.append(str(record["description"]))
    return texts


def count_source_names(names: QlikNames, texts: Iterable[str]) -> int:
    """Whole-word, case-insensitive occurrences of source names in *texts*.

    A source table or column name that is also a Qlik field name is not
    counted.
    """
    leaky = sorted(names.leaky_source_names(), key=len, reverse=True)
    if not leaky:
        return 0
    body = "|".join(re.escape(name) for name in leaky)
    pattern = re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)
    return sum(len(pattern.findall(text)) for text in texts)


def default_load_tables(database_name: str):
    """The catalog loader of `state.py`, for the lint's catalog read."""
    from auto_ontology.qlik.retrieval.state import catalog_loader

    return catalog_loader(database_name)


def free_text_source_names(
    database_name: str,
    names: QlikNames,
    *,
    load_tables: Callable[[list[tuple[str, str]]], dict[str, dict]] | None = None,
) -> int:
    """The start-time lint: source names in the free text the service can render.

    It reads the catalog tables of every source table of the field map. It
    reports a count only. It does not change the text and does not refuse.
    """
    loader = load_tables or default_load_tables(database_name)
    pairs = names.source_pairs()
    tables = list(loader(pairs).values()) if pairs else []
    return count_source_names(names, free_texts(tables, names.attributes()))


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------

_STATUS = {
    "unknown_app": 404,
    "app_not_served": 409,
    "bad_request": 422,
    "search_failed": 500,
}


def _error(code: str) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=_STATUS[code])


def _parse(payload: object) -> tuple[str, str, list[str]] | None:
    """`(app id, question, known tables)`, or None for a malformed body."""
    if not isinstance(payload, dict):
        return None
    app_id = payload.get("appId")
    question = payload.get("question")
    known = payload.get("knownTables", [])
    if not isinstance(app_id, str) or not app_id:
        return None
    if not isinstance(question, str) or not question.strip():
        return None
    if not isinstance(known, list) or not all(isinstance(x, str) for x in known):
        return None
    return app_id, question, list(known)


def create_app(
    *,
    database_name: str,
    names: QlikNames,
    app_map: AppMap,
    call_log: Path,
    vector_digest: str,
    search: Callable = qlik_search,
    free_text_source_names: int = 0,
) -> FastAPI:
    app = FastAPI(title="Qlik ontology retrieval", docs_url=None, redoc_url=None)
    call_log = Path(call_log)
    call_log.parent.mkdir(parents=True, exist_ok=True)
    search_lock = threading.Lock()
    log_lock = threading.Lock()

    def write_log(**fields: Any) -> None:
        line = json.dumps({"time": datetime.now(UTC).isoformat(), **fields})
        try:
            with log_lock, call_log.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            logger.error("cannot write the call log %s", call_log)

    def run_search(question: str, known: list[str]):
        with search_lock:
            return search(database_name, question, known, names)

    @app.get("/healthz")
    def healthz() -> dict:
        return {
            "database_name": database_name,
            "ontology_sha256": names.ontology_sha256,
            "field_map_sha256": names.field_map_sha256,
            "vectors": names.vectors,
            "vector_digest": vector_digest,
            "free_text_source_names": int(free_text_source_names),
        }

    @app.post("/v1/search")
    async def search_endpoint(request: Request) -> JSONResponse:
        started = time.perf_counter()
        app_id: str | None = None
        question_sha: str | None = None
        known: list[str] = []
        result = None

        def finish(status: str) -> None:
            write_log(
                app_id=app_id,
                question_sha256=question_sha,
                known_tables=known,
                ignored_known_tables=result.ignored_known_tables if result else [],
                returned_known_tables=result.known_tables if result else [],
                shown_in_full=result.shown_in_full if result else [],
                dropped=result.dropped if result else {},
                association_pairs=result.association_pairs if result else [],
                rendered_items=result.rendered_items if result else [],
                status=status,
                duration_s=round(time.perf_counter() - started, 4),
            )

        try:
            payload = await request.json()
        except ValueError:
            payload = None
        parsed = _parse(payload)
        if parsed is None:
            if isinstance(payload, dict) and isinstance(payload.get("appId"), str):
                app_id = payload["appId"]
            finish("bad_request")
            return _error("bad_request")
        app_id, question, known = parsed
        question_sha = hashlib.sha256(question.encode("utf-8")).hexdigest()
        try:
            database = app_map.lookup(app_id)
        except UnknownApp:
            finish("unknown_app")
            return _error("unknown_app")
        if database != database_name:
            finish("app_not_served")
            return _error("app_not_served")
        try:
            result = await to_thread.run_sync(run_search, question, known)
        except Exception as exc:
            # The type name only: a message or a traceback can hold the question.
            logger.error("search failed: %s", type(exc).__name__)
            finish("search_failed")
            return _error("search_failed")
        finish("ok")
        return JSONResponse(
            {
                "text": result.text,
                "knownTables": result.known_tables,
                "ignoredKnownTables": result.ignored_known_tables,
                "dropped": result.dropped,
            }
        )

    return app
