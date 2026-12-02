# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest

from auto_ontology.qlik.retrieval.state import (
    KnownTables,
    context_from_known,
    next_token,
)
from auto_ontology.qlik.tests.test_retrieval_names import LINK_STEM, build

ORDERS_ID = "id-sales-orders"
CUSTOMERS_ID = "id-sales-customers"
ARCHIVE_ORDERS_ID = "id-archive-orders"

CATALOG = {
    ("sales", "orders"): {
        "id": ORDERS_ID,
        "name": "orders",
        "schema_name": "sales",
        "database_name": "wwi",
        "columns": [],
    },
    ("sales", "customers"): {
        "id": CUSTOMERS_ID,
        "name": "customers",
        "schema_name": "sales",
        "database_name": "wwi",
        "columns": [],
    },
    ("archive", "orders"): {
        "id": ARCHIVE_ORDERS_ID,
        "name": "orders",
        "schema_name": "archive",
        "database_name": "wwi",
        "columns": [],
    },
}


class FakeCatalog:
    """Answers by exact (schema, table) pair and records what was asked."""

    def __init__(self, catalog=CATALOG):
        self.catalog = catalog
        self.asked: list[list[tuple[str, str]]] = []

    def __call__(self, pairs):
        self.asked.append(list(pairs))
        return {
            self.catalog[p]["id"]: self.catalog[p] for p in pairs if p in self.catalog
        }


@pytest.fixture
def names(tmp_path):
    return build(tmp_path)


def test_context_rebuilds_seen_and_shown_from_known_tables(names):
    ctx, known = context_from_known(
        "wideworldimporters",
        [
            "sales__orders",
            "sales__orders_billto",
            "sales__customers",
            "sales__customers_billto",
        ],
        names,
        load_tables=FakeCatalog(),
    )
    assert ctx.database_name == "wideworldimporters"
    assert ctx.connectors == []
    assert set(ctx.seen_tables) == {ORDERS_ID, CUSTOMERS_ID}
    assert ctx.seen_tables[ORDERS_ID] is CATALOG[("sales", "orders")]
    assert ctx.shown_tables == {("sales", "orders"), ("sales", "customers")}
    assert ctx.joined_pairs == set()
    assert known.accepted == [
        "sales__orders",
        "sales__orders_billto",
        "sales__customers",
        "sales__customers_billto",
    ]
    assert known.ignored == []


def test_source_table_is_seen_only_when_all_its_stems_are_known(names):
    ctx, known = context_from_known(
        "wideworldimporters",
        ["sales__customers"],
        names,
        load_tables=FakeCatalog(),
    )
    assert known.accepted == ["sales__customers"]
    assert CUSTOMERS_ID not in ctx.seen_tables
    assert ctx.seen_tables == {}
    assert ("sales", "customers") in ctx.shown_tables


def test_unknown_known_table_is_ignored_and_reported(names):
    ctx, known = context_from_known(
        "wideworldimporters",
        ["sales__orders", "no_such_table", LINK_STEM],
        names,
        load_tables=FakeCatalog(),
    )
    assert known.accepted == ["sales__orders"]
    assert known.ignored == ["no_such_table", LINK_STEM]
    assert ctx.shown_tables == {("sales", "orders")}


def test_alias_stem_is_accepted(names):
    ctx, known = context_from_known(
        "wideworldimporters",
        ["sales__customers_billto"],
        names,
        load_tables=FakeCatalog(),
    )
    assert known.accepted == ["sales__customers_billto"]
    assert known.ignored == []
    assert ("sales", "customers") in ctx.shown_tables
    assert ctx.seen_tables == {}


def test_same_table_name_in_two_schemas_is_not_confused(names):
    catalog = FakeCatalog()
    ctx, known = context_from_known(
        "wideworldimporters",
        ["sales__orders", "sales__orders_billto"],
        names,
        load_tables=catalog,
    )
    assert catalog.asked == [[("sales", "orders")]]
    assert set(ctx.seen_tables) == {ORDERS_ID}
    assert ARCHIVE_ORDERS_ID not in ctx.seen_tables
    assert ctx.shown_tables == {("sales", "orders")}


def test_stem_whose_table_is_not_in_the_catalog_is_ignored(names):
    ctx, known = context_from_known(
        "wideworldimporters",
        ["sales__orders", "sales__customers"],
        names,
        load_tables=FakeCatalog({("sales", "orders"): CATALOG[("sales", "orders")]}),
    )
    assert known.accepted == ["sales__orders"]
    assert known.ignored == ["sales__customers"]
    assert ctx.shown_tables == {("sales", "orders")}


def test_known_tables_match_without_case_and_repeats_and_keep_order(names):
    ctx, known = context_from_known(
        "wideworldimporters",
        ["Sales__Customers", "sales__orders", "sales__customers", "nope", "nope", " "],
        names,
        load_tables=FakeCatalog(),
    )
    assert known.accepted == ["sales__customers", "sales__orders"]
    assert known.ignored == ["nope"]


def test_token_holds_known_and_full_tables_only():
    assert next_token(KnownTables(["a"], []), ["b", "a"]) == ["a", "b"]
    assert next_token(KnownTables(["a"], ["x"]), []) == ["a"]
    assert next_token(KnownTables([], []), ["b", "c", "b"]) == ["b", "c"]
    assert next_token(KnownTables(["a", "c"], []), ["B", "d"]) == ["a", "c", "B", "d"]


def test_empty_known_tables_give_an_empty_context(names):
    catalog = FakeCatalog()
    ctx, known = context_from_known(
        "wideworldimporters", [], names, load_tables=catalog
    )
    assert ctx.seen_tables == {}
    assert ctx.shown_tables == set()
    assert ctx.joined_pairs == set()
    assert known == KnownTables([], [])
    assert catalog.asked == []


@pytest.mark.skipif(
    os.environ.get("AOQ_LIVE_CATALOG") != "1",
    reason="needs the read-only WWI catalog: set AOQ_LIVE_CATALOG=1",
)
def test_live_default_loader_reads_the_wwi_catalog():
    from auto_ontology.qlik.retrieval.state import catalog_loader

    load = catalog_loader("wideworldimporters")
    got = load([("sales", "orders"), ("application", "cities"), ("zz", "nope")])
    assert {(t["schema_name"], t["name"]) for t in got.values()} == {
        ("sales", "orders"),
        ("application", "cities"),
    }
    for table_id, table in got.items():
        assert table["id"] == table_id
        assert table["database_name"] == "wideworldimporters"
        assert table["columns"]
    assert catalog_loader("another_db")([("sales", "orders")]) == {}
    assert load([]) == {}


# ---- plain naming: an empty schema matches any schema ----------------------


def test_wanted_and_find_match_any_schema_for_an_empty_schema():
    from auto_ontology.qlik.retrieval.state import _find, _wanted

    wanted = {("", "orders")}
    assert _wanted(wanted, "sales", "Orders")
    assert _wanted(wanted, "archive", "ORDERS")
    assert not _wanted(wanted, "sales", "customers")
    assert not _wanted({("sales", "orders")}, "archive", "orders")
    catalog = {t["id"]: t for t in CATALOG.values()}
    assert _find(catalog, ("", "Orders"))["name"] == "orders"
    assert _find(catalog, ("archive", "orders"))["id"] == ARCHIVE_ORDERS_ID
    assert _find(catalog, ("", "nope")) is None


def test_catalog_loader_with_an_empty_schema_reads_every_schema(monkeypatch):
    from auto_ontology.dal import datasources as ds
    from auto_ontology.dal import session
    from auto_ontology.qlik.retrieval.state import catalog_loader

    rows = [
        {"id": ORDERS_ID, "name": "orders", "schema_name": "sales"},
        {"id": ARCHIVE_ORDERS_ID, "name": "Orders", "schema_name": "archive"},
        {"id": CUSTOMERS_ID, "name": "customers", "schema_name": "sales"},
    ]
    statements: list = []

    class FakeStore:
        def query_read(self, statement):
            statements.append(statement)
            return rows

    asked: list = []

    def fetch(ids):
        asked.append(list(ids))
        by_id = {t["id"]: t for t in CATALOG.values()}
        return [by_id[i] for i in ids]

    monkeypatch.setattr(session, "store", lambda: FakeStore())
    monkeypatch.setattr(ds, "fetch_tables_by_ids", fetch)
    got = catalog_loader("wwi")([("", "ORDERS")])
    assert asked == [[ORDERS_ID, ARCHIVE_ORDERS_ID]]
    assert set(got) == {ORDERS_ID, ARCHIVE_ORDERS_ID}
    sql = str(statements[0].compile(compile_kwargs={"literal_binds": True}))
    assert "'orders'" in sql
    assert "'sales'" not in sql and "'archive'" not in sql
