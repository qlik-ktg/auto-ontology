# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stateless retrieval state: the `knownTables` token.

The agent keeps the state. Each call passes `knownTables`, a list of Qlik table
names (stems). `context_from_known` builds a fresh `ToolContext` from that list,
and `next_token` builds the list for the next call.

The state unit is the stem, not the source table. A source table can have an
original stem and alias (role) copies, and each copy shows its own field names.
A source table counts as seen (`seen_tables`) only when every one of its stems is
known. A stem that the size cap cut is therefore shown in full in a later call.
`joined_pairs` starts empty: the token carries no association pairs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy import and_, func, or_, select

from auto_ontology.qlik.retrieval.names import QlikNames
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext

LoadTables = Callable[[list[tuple[str, str]]], dict[str, dict]]


@dataclass(frozen=True)
class KnownTables:
    """The known tables of one call: `accepted` holds stems, in the agent's order."""

    accepted: list[str]
    ignored: list[str]


def catalog_loader(database_name: str) -> LoadTables:
    """A loader for the catalog tables of *database_name*.

    The loader maps source `(schema, table)` pairs to catalog table dicts, keyed
    by table ID, in the shape of `fetch_tables_by_ids`. A pair matches the schema
    and the table by name, without case, inside this database only. An empty
    schema (`plain` naming) matches any schema. A pair the catalog lacks is absent
    from the result. A query failure raises: it must not read as "no known tables".
    """

    def load(pairs: list[tuple[str, str]]) -> dict[str, dict]:
        # Imported here: `datasources` needs the catalog store at call time only.
        from auto_ontology.dal import datasources as ds
        from auto_ontology.dal import schema as s
        from auto_ontology.dal.session import store

        if not pairs:
            return {}
        wanted = {(schema.lower(), table.lower()) for schema, table in pairs}
        clauses = []
        for schema, table in sorted(wanted):
            match = func.lower(s.catalog_table.c.name) == table
            if schema:
                match = and_(match, func.lower(s.catalog_schema.c.name) == schema)
            clauses.append(match)
        rows = store().query_read(
            select(
                s.catalog_table.c.id,
                s.catalog_table.c.name,
                s.catalog_schema.c.name.label("schema_name"),
            )
            .select_from(ds._table_join())
            .where(s.catalog_database.c.name == database_name, or_(*clauses))
            .order_by(s.catalog_table.c.id)
        )
        ids = [
            row["id"]
            for row in rows
            if _wanted(wanted, row["schema_name"], row["name"])
        ]
        if not ids:
            return {}
        tables = ds.fetch_tables_by_ids(ids)
        if not tables:
            # `fetch_tables_by_ids` returns [] when its query fails.
            raise RuntimeError("the catalog has tables for these names but gave none")
        return {str(t["id"]): t for t in tables}

    return load


def _wanted(wanted: set[tuple[str, str]], schema: str, table: str) -> bool:
    schema, table = (schema or "").lower(), (table or "").lower()
    return (schema, table) in wanted or ("", table) in wanted


def _find(catalog: dict[str, dict], pair: tuple[str, str]) -> dict | None:
    schema, table = pair[0].lower(), pair[1].lower()
    for found in catalog.values():
        if (found.get("name") or "").lower() != table:
            continue
        if not schema or (found.get("schema_name") or "").lower() == schema:
            return found
    return None


def context_from_known(
    database_name: str,
    known_tables: list[str],
    names: QlikNames,
    *,
    load_tables: LoadTables | None = None,
) -> tuple[ToolContext, KnownTables]:
    """A fresh `ToolContext` for one call, rebuilt from the agent's `knownTables`.

    A stem is accepted when the field map maps it to a source table that the
    catalog holds for *database_name*. A link table and an unknown name are
    ignored. `accepted` keeps the order of *known_tables*, without repeats, with
    each stem in the field map's spelling.
    """
    loader = load_tables or catalog_loader(database_name)
    requested: list[tuple[str, list[tuple[str, str]]]] = []
    seen_names: set[str] = set()
    for raw in known_tables:
        stem = str(raw).strip()
        if stem and stem.lower() not in seen_names:
            seen_names.add(stem.lower())
            requested.append((stem, names.tables_for_stem(stem)))

    pair_list: list[tuple[str, str]] = []
    for _, pairs in requested:
        for pair in pairs:
            if pair not in pair_list:
                pair_list.append(pair)
    catalog: dict[str, dict] = loader(pair_list) if pair_list else {}

    accepted: list[str] = []
    ignored: list[str] = []
    held_pairs: dict[tuple[str, str], dict] = {}
    have: set[str] = set()
    for stem, pairs in requested:
        held = [pair for pair in pairs if _find(catalog, pair) is not None]
        if not held:  # a link table, an unknown name, or no catalog table
            ignored.append(stem)
            continue
        canonical = _canonical(names, held[0], stem)
        accepted.append(canonical)
        have.add(canonical.lower())
        for pair in held:
            held_pairs[pair] = _find(catalog, pair)  # type: ignore[assignment]

    ctx = ToolContext(connectors=[], database_name=database_name)
    for pair, found in held_pairs.items():
        ctx.show_table(*pair)
        stems = names.stems_for_table(pair[0], pair[1])
        if stems and all(stem.lower() in have for stem in stems):
            ctx.seen_tables[str(found["id"])] = found
    return ctx, KnownTables(accepted=accepted, ignored=ignored)


def _canonical(names: QlikNames, pair: tuple[str, str], stem: str) -> str:
    for candidate in names.stems_for_table(pair[0], pair[1]):
        if candidate.lower() == stem.lower():
            return candidate
    return stem


def next_token(known: KnownTables, shown_in_full: list[str]) -> list[str]:
    """The next `knownTables`: the accepted stems, then the new stems shown in full.

    It never holds a stem that the call only named or shortened. It keeps order
    and drops repeats.
    """
    token: list[str] = []
    have: set[str] = set()
    for stem in [*known.accepted, *shown_in_full]:
        if stem.lower() not in have:
            have.add(stem.lower())
            token.append(stem)
    return token
