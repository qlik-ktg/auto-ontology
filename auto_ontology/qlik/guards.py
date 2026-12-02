# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qlik-mode guards and records for the semantic compilation.

1. `count_ingested_queries` and `QueryHistoryPresent` check that ingestion
   stored no SQL statement. Qlik mode takes no query history.
2. `QlikAttributeFailures` fails a build when a term lost its attribute call.
3. `candidate_sink` and `load_field_map` give every table thread the same
   objects, so that the sink's lock is shared.
4. `write_json` writes the build records that sit beside the candidates file.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store
from auto_ontology.qlik.attributes import CandidateSink
from auto_ontology.qlik.fieldmap import FieldMap
from auto_ontology.qlik.settings import QlikSettings


class QueryHistoryPresent(RuntimeError):
    """Ingestion stored SQL statements. The message holds their count."""


class QlikAttributeFailures(RuntimeError):
    """Terms lost their attribute call. The message holds the table count."""


def count_ingested_queries(database_name: str) -> int:
    """Count the SQL statements linked to the tables of one database.

    Unlike `fetch_terms_with_sqls`, this counts every statement, owned or not.
    """
    statement = (
        select(func.count(func.distinct(s.sql_query__table.c.sql_query_id)).label("n"))
        .select_from(
            s.sql_query__table.join(
                s.catalog_table, s.catalog_table.c.id == s.sql_query__table.c.table_id
            )
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.catalog_database.c.name == database_name)
    )
    rows = store().query_read(statement)
    return int(rows[0]["n"]) if rows else 0


_lock = threading.Lock()
_sinks: dict[Path, CandidateSink] = {}
_field_maps: dict[tuple[Path, str], FieldMap] = {}


def candidate_sink(path: Path) -> CandidateSink:
    """The one sink for a candidates path. Its lock serves all table threads."""
    key = Path(path)
    with _lock:
        sink = _sinks.get(key)
        if sink is None:
            sink = _sinks[key] = CandidateSink(key)
        return sink


def load_field_map(settings: QlikSettings) -> FieldMap:
    """The field map for the settings, loaded once per path and naming."""
    key = (settings.field_map, settings.source_naming)
    with _lock:
        fmap = _field_maps.get(key)
        if fmap is None:
            fmap = _field_maps[key] = FieldMap.load(
                settings.field_map, settings.source_naming
            )
        return fmap


def write_json(settings: QlikSettings, name: str, record: Any) -> Path:
    """Write a build record beside the candidates file."""
    path = settings.candidates.parent / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def count_candidates(settings: QlikSettings) -> int:
    """Count the candidate lines recorded so far."""
    path = settings.candidates
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())
