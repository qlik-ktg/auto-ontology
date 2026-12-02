# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SEMANTIC_FK edges from the bridge's verified associations.

The bridge's field map names the columns that share one Qlik key field. In each
such field, the column that is its table's primary key is the target. Every
other column of the field points to the target's ColumnAttribute. The join
defaults need no LLM: for each source-table and target group, the default is the
column whose key field sits in an `original`-role Qlik table.

This module calls no LLM, no vector search and no source database.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from sqlalchemy import select

from auto_ontology.dal import schema as s
from auto_ontology.dal.attributes import (
    fetch_semantic_fk_join_groups,
    find_column_attribute_by_column_id,
    merge_semantic_fk,
    set_semantic_fk_join_default,
)
from auto_ontology.dal.model_interchange import _export_catalog
from auto_ontology.dal.session import store
from auto_ontology.qlik.fieldmap import FieldMap, SourceColumn

logger = logging.getLogger(__name__)

__all__ = ["resolve_bridge_fks"]


def _catalog_rows(database_name: str) -> list[dict[str, Any]]:
    """The catalog rows (`_export_catalog`) of one database, found by its name."""
    found = store().query_read(
        select(s.catalog_database.c.id).where(
            s.catalog_database.c.name == database_name
        )
    )
    if not found:
        raise ValueError(f"unknown_database: {database_name!r}")
    return _export_catalog([str(found[0]["id"])])


def _key(fmap: FieldMap, row: dict[str, Any]) -> tuple[str, str, str]:
    return fmap.column_key(
        SourceColumn(row["schema_name"], row["table_name"], row["column_name"])
    )


def _label(col: SourceColumn) -> str:
    return f"{col.schema}.{col.table}.{col.column}"


def _index(
    fmap: FieldMap, rows: list[dict[str, Any]]
) -> tuple[dict[tuple[str, str, str], dict[str, Any]], set[tuple[str, str, str]]]:
    """Catalog rows by lower-case column key, and the keys of target columns.

    `pk` is the table's list of column names. A column is a target only when it
    is its table's whole primary key, so `pk == [column]`. A column that is only
    part of a composite key does not name one row, so it is never a target.
    """
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    primary: set[tuple[str, str, str]] = set()
    for row in rows:
        key = _key(fmap, row)
        by_key.setdefault(key, row)
        names = [str(name).lower() for name in (row.get("pk") or [])]
        if names == [key[2]]:
            primary.add(key)
    return by_key, primary


def resolve_bridge_fks(
    database_name: str,
    fmap: FieldMap,
    *,
    merge: Callable[[str, str], bool] = merge_semantic_fk,
) -> dict:
    """Write SEMANTIC_FK edges and join defaults for one database.

    Returns `written`, `unoriented`, `unresolved`, `join_defaults` and
    `ambiguous_default`. Each `ambiguous_default` entry names its group as
    `{"source_table": "<schema>.<table>", "target_attribute_id": ...}`, with the
    table spelled as the catalog spells it.
    """
    by_key, primary = _index(fmap, _catalog_rows(database_name))

    written = 0
    unoriented: list[str] = []
    unresolved: list[dict[str, str]] = []
    key_fields = fmap.key_fields()

    for field in sorted(key_fields):
        columns = key_fields[field]
        targets = [c for c in columns if fmap.column_key(c) in primary]
        if len(targets) != 1:
            unoriented.append(field)
            continue
        target = targets[0]
        target_attribute = find_column_attribute_by_column_id(
            by_key[fmap.column_key(target)]["column_id"]
        )
        for source in columns:
            if source == target:
                continue
            row = by_key.get(fmap.column_key(source))
            if row is None:
                reason = "no_column"
            elif target_attribute is None:
                reason = "no_attribute"
            elif merge(row["column_id"], target_attribute):
                written += 1
                continue
            else:
                reason = "refused"
            unresolved.append(
                {"field": field, "column": _label(source), "reason": reason}
            )

    join_defaults, ambiguous = _set_join_defaults(database_name, fmap)
    return {
        "written": written,
        "unoriented": unoriented,
        "unresolved": unresolved,
        "join_defaults": join_defaults,
        "ambiguous_default": ambiguous,
    }


def _in_original_table(fmap: FieldMap, key_fields: set[str], row: dict) -> bool:
    col = SourceColumn(
        row["source_schema_name"],
        row["source_table_name"],
        row["source_column_name"],
    )
    return any(
        ref.role == "original" and ref.field in key_fields for ref in fmap.refs(col)
    )


def _set_join_defaults(
    database_name: str, fmap: FieldMap
) -> tuple[int, list[dict[str, str]]]:
    """Write one join default per source-table and target-attribute group."""
    # One entry per distinct source column: the DAL can return a column twice,
    # for example when a target attribute sits on several columns.
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in fetch_semantic_fk_join_groups(database_name):
        key = (row["source_table_id"], row["target_attribute_id"])
        grouped.setdefault(key, {}).setdefault(row["source_column_id"], row)
    groups = {key: list(columns.values()) for key, columns in grouped.items()}

    key_fields = set(fmap.key_fields())
    ambiguous: list[dict[str, str]] = []
    for (source_table_id, target_attribute_id), group in groups.items():
        group = sorted(
            group,
            key=lambda r: (r["source_column_name"].lower(), r["source_column_id"]),
        )
        if len(group) == 1:
            # One distinct column leaves no choice, so it is the default and is
            # never reported as ambiguous. Upstream
            # `select_semantic_fk_join_defaults` treats only groups with more
            # than one row as ambiguous.
            chosen = group[0]
        else:
            original = [r for r in group if _in_original_table(fmap, key_fields, r)]
            chosen = original[0] if len(original) == 1 else group[0]
            if len(original) != 1:
                first = group[0]
                ambiguous.append(
                    {
                        "source_table": (
                            f"{first['source_schema_name']}.{first['source_table_name']}"
                        ),
                        "target_attribute_id": target_attribute_id,
                    }
                )
        set_semantic_fk_join_default(
            source_table_id, target_attribute_id, chosen["source_column_id"]
        )
    return len(groups), ambiguous
