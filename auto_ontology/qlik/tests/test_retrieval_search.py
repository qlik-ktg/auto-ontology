# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`qlik_search` with fakes for every catalog and vector read."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from auto_ontology.qlik.retrieval import search
from auto_ontology.qlik.retrieval.names import QlikNames
from auto_ontology.qlik.tests.conftest import table, write_fm
from auto_ontology.retrieval.text_to_sql.react import catalog as rc
from auto_ontology.semantic.constants import REL_REPRESENTS

SQL_NAME = re.compile(r"\b(sales|application|purchasing|warehouse)\.\w+", re.IGNORECASE)
DB = "wideworldimporters"

ORD, CUS, OL, SI = "t-orders", "t-customers", "t-orderlines", "t-stockitems"
EXTRA = [f"note{i}" for i in range(6)]

TABLES = [
    table(
        "sales__orders",
        [
            ("OrderID", "orderid"),
            ("CustomerID", "customerid"),
            ("sales__orders_total", "total"),
        ],
    ),
    table(
        "sales__orders_billto",
        [("BillToCustomerID", "customerid")],
        role="alias",
        source_table="sales__orders",
    ),
    table(
        "sales__customers",
        [
            ("CustomerID", "customerid"),
            ("sales__customers_customername", "customername"),
        ],
    ),
    table(
        "sales__customers_billto",
        [
            ("BillToCustomerID", "customerid"),
            ("sales__customers_billto_customername", "customername"),
        ],
        role="alias",
        source_table="sales__customers",
    ),
    table(
        "sales__orderlines",
        [("OrderID", "orderid"), ("sales__orderlines_quantity", "quantity")]
        + [(f"sales__orderlines_{c}", c) for c in EXTRA],
    ),
    table("warehouse__stockitems", [("warehouse__stockitems_name", "stockitemname")]),
    {
        "stem": "$Syn 1 Table",
        "role": "link",
        "source_table": None,
        "fields": [{"field": "%Key1", "source": [], "derived": True}],
    },
]

ATTRIBUTES = [
    {
        "id": "qa:1",
        "name": "Total quantity",
        "description": "Sum of ordered quantities.",
        "expression": "Sum([sales__orderlines_quantity])",
        "stems": ["sales__orderlines"],
        "sources": [{"schema": "sales", "table": "orderlines", "column": "quantity"}],
        "term_id": "term:ol",
        "term_name": "Order line",
        "database_name": DB,
    },
    {
        "id": "qa:other",
        "name": "Elsewhere",
        "description": "Of another database.",
        "expression": "Count([x])",
        "stems": ["sales__orderlines"],
        "sources": [{"schema": "sales", "table": "orderlines", "column": "quantity"}],
        "term_name": "Other",
        "database_name": "otherdb",
    },
]


def make_names(tmp_path: Path, tables=None) -> QlikNames:
    fm_path = write_fm(tmp_path, tables=TABLES if tables is None else tables)
    onto = tmp_path / "ontology.json"
    onto.write_text(
        json.dumps(
            {
                "field_map_sha256": hashlib.sha256(fm_path.read_bytes()).hexdigest(),
                "vectors": {"QlikAttribute": 2},
            }
        )
    )
    acc = tmp_path / "accepted.json"
    acc.write_text(json.dumps({"accepted": ATTRIBUTES, "rejected": []}))
    return QlikNames.load(onto, fm_path, acc, "schema_prefixed")


def col(table_id, name, data_type="integer", description="", fk=None, values=None):
    return {
        "id": f"{table_id}.{name}",
        "name": name,
        "data_type": data_type,
        "description": description,
        "format": None,
        "sample_values": values,
        "is_nullable": True,
        "semantic_fk": fk,
    }


LONG = "A long description of this column, written to fill room in the result. " * 2


def catalog_tables() -> dict[str, dict]:
    def t(tid, schema, name, description, pk, columns):
        return {
            "id": tid,
            "name": name,
            "schema_name": schema,
            "database_name": DB,
            "description": description,
            "pk": pk,
            "label": "Table",
            "columns": columns,
        }

    return {
        ORD: t(
            ORD,
            "sales",
            "orders",
            "One row per customer order.",
            ["orderid"],
            [
                col(ORD, "orderid"),
                col(
                    ORD,
                    "customerid",
                    description="The ordering customer.",
                    fk="sales.customers.customerid",
                ),
                col(ORD, "total", "numeric", "Order total.", values=[10, 20]),
            ],
        ),
        CUS: t(
            CUS,
            "sales",
            "customers",
            "One row per customer.",
            ["customerid"],
            [
                col(CUS, "customerid"),
                col(CUS, "customername", "text", "Customer name.", values=["Tailspin"]),
            ],
        ),
        OL: t(
            OL,
            "sales",
            "orderlines",
            "One row per order line.",
            ["orderlineid"],
            [
                col(OL, "orderid", fk="sales.orders.orderid"),
                col(OL, "quantity", description="Units ordered."),
            ]
            + [col(OL, c, "text", LONG) for c in EXTRA],
        ),
        SI: t(
            SI,
            "warehouse",
            "stockitems",
            "Stock items. " + "Every item the warehouse holds, with its name. " * 5,
            [],
            [col(SI, "stockitemname", "text", LONG)],
        ),
    }


def hop(src, tgt):
    (ss, st, sc), (ts, tt, tc) = src, tgt
    return {
        "source_schema": ss,
        "source_table": st,
        "source_column": sc,
        "source_type": "integer",
        "target_schema": ts,
        "target_table": tt,
        "target_column": tc,
        "target_type": "integer",
        "trim": False,
    }


ORD_CUS = [hop(("sales", "orders", "customerid"), ("sales", "customers", "customerid"))]
OL_ORD = [hop(("sales", "orderlines", "orderid"), ("sales", "orders", "orderid"))]


class Fakes:
    """Every catalog and vector read that `qlik_search` reaches."""

    def __init__(self, monkeypatch):
        self.catalog = catalog_tables()
        self.meaning: list[dict] = []
        self.physical: list[dict] = []
        self.name_hits: dict[str, list[dict]] = {}
        self.qlik_hits: list[dict] = []
        self.attr_contexts: dict[str, dict] = {}
        self.term_tables: dict[str, list[str]] = {}
        self.joins: dict[frozenset, list[dict]] = {}
        self.meaning_calls: list[dict] = []
        self.qlik_calls: list[dict] = []
        self.name_calls: list[str] = []
        self.join_calls: list[frozenset] = []
        self.sibling_calls = 0

        def candidates(retriever, entity, list_of_semantic=None, **kw):
            if "Term" in list_of_semantic or "ColumnAttribute" in list_of_semantic:
                self.meaning_calls.append(
                    {"entity": entity, "labels": list_of_semantic, **kw}
                )
                return [dict(h) for h in self.meaning]
            return [dict(h) for h in self.physical]

        def name_hits(ctx, query, labels):
            self.name_calls.append(query)
            return [dict(h) for h in self.name_hits.get(query, [])]

        def semantic_index(retriever, entity, **kw):
            self.qlik_calls.append({"entity": entity, **kw})
            return [dict(h) for h in self.qlik_hits]

        def attr_contexts(ids, database_name=None):
            return {i: self.attr_contexts[i] for i in ids if i in self.attr_contexts}

        def term_pairs(term_ids, database_name=None):
            return [
                {"term_id": t, "table_id": tid, "path": REL_REPRESENTS}
                for t in term_ids
                for tid in self.term_tables.get(t, [])
            ]

        def tables_by_ids(ids):
            return [dict(self.catalog[i]) for i in ids if i in self.catalog]

        def loader(database_name):
            def load(pairs):
                out = {}
                for t in self.catalog.values():
                    if (t["schema_name"], t["name"]) in pairs:
                        out[t["id"]] = t
                return out

            return load

        def join_path(anchor, dest):
            pair = frozenset((anchor.split(".")[0], dest.split(".")[0]))
            self.join_calls.append(pair)
            return [dict(h) for h in self.joins.get(pair, [])]

        def siblings(ctx, tables):
            self.sibling_calls += 1
            return [("SIMILAR sales.orders ~ sales.orders_archive", [])]

        monkeypatch.setattr(rc, "_get_candidates_information", candidates)
        monkeypatch.setattr(rc, "get_semantic_objects_retriever", lambda: "sem")
        monkeypatch.setattr(rc, "get_data_objects_retriever", lambda: "data")
        monkeypatch.setattr(rc, "fetch_semantic_coverage", lambda c, t: (set(), set()))
        monkeypatch.setattr(rc, "_name_hits", name_hits)
        monkeypatch.setattr(rc, "fetch_attr_column_contexts", attr_contexts)
        monkeypatch.setattr(rc, "fetch_term_table_pairs", term_pairs)
        monkeypatch.setattr(rc, "sibling_lines", siblings)
        monkeypatch.setattr(search, "search_semantic_index", semantic_index)
        monkeypatch.setattr(search, "get_semantic_objects_retriever", lambda: "sem")
        monkeypatch.setattr(search, "fetch_tables_by_ids", tables_by_ids)
        monkeypatch.setattr(search, "catalog_loader", loader)
        monkeypatch.setattr(search, "find_join_path", join_path)

    def column_hit(self, table_id, column):
        hit_id = f"ca:{table_id}.{column}"
        self.attr_contexts[hit_id] = {"table_id": table_id, "col_name": column}
        self.meaning.append({"id": hit_id, "label": "ColumnAttribute", "score": 0.1})

    def term_hit(self, table_id):
        hit_id = f"term:{table_id}"
        self.term_tables[hit_id] = [table_id]
        self.meaning.append({"id": hit_id, "label": "Term", "score": 0.2})

    def join(self, a, b, hops):
        self.joins[frozenset((a, b))] = hops


@pytest.fixture
def names(tmp_path):
    return make_names(tmp_path)


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.delenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", raising=False)
    return Fakes(monkeypatch)


def blocks(text: str) -> dict[str, str]:
    """Each `TABLE <stem>` block of *text*, by stem."""
    out = {}
    for block in text.split("\n\n"):
        if block.startswith("TABLE "):
            stem = block.split("\n")[0][len("TABLE ") :].split(" ")[0]
            out[stem] = block
    return out


def set_limit(monkeypatch, limit: int) -> None:
    monkeypatch.setenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS", str(limit))


def test_result_holds_no_sql_names(names, fakes, monkeypatch):
    fakes.column_hit(ORD, "total")
    fakes.term_hit(CUS)
    fakes.column_hit(OL, "quantity")
    fakes.column_hit(SI, "stockitemname")
    fakes.join(ORD, CUS, ORD_CUS)
    fakes.join(OL, ORD, OL_ORD)
    full = search.qlik_search(DB, "orders by customer", [], names)
    text = full.text
    assert "TABLE sales__orders" in text
    assert "ASSOCIATION sales__orders ↔ sales__customers via [CustomerID]" in text
    assert "references [CustomerID] in sales__customers" in text
    shortened = cut = False
    for limit in range(300, len(text) + 400, 40):
        set_limit(monkeypatch, limit)
        result = search.qlik_search(DB, "orders by customer", [], names)
        shortened |= "(shortened to fit)" in result.text
        cut |= "ALSO FOUND" in result.text
        assert len(result.text) <= limit
        for out in (result.text, text):
            assert "join or similar" not in out
            assert SQL_NAME.search(out) is None, out
            assert "SQL:" not in out
            assert "JOIN " not in out
            assert "integer" not in out and "numeric" not in out
    assert shortened and cut


def test_item_without_qlik_field_is_dropped_and_counted(names, fakes):
    fakes.catalog[CUS]["columns"].append(col(CUS, "secretcode", "text", "Hidden."))
    fakes.term_hit(CUS)
    result = search.qlik_search(DB, "customers", [], names)
    assert "secretcode" not in result.text
    assert result.dropped["column_without_field"] == 1
    assert set(result.dropped) == {
        "column_without_field",
        "table_without_stem",
        "association_without_key_field",
        "reference_without_key_field",
        "qlik_attribute_unknown",
        "qlik_attribute_other_database",
    }


def test_table_without_stem_is_dropped_and_counted(names, fakes):
    fakes.catalog["t-x"] = {
        **fakes.catalog[CUS],
        "id": "t-x",
        "name": "unmapped",
        "columns": [col("t-x", "a")],
    }
    fakes.term_hit("t-x")
    result = search.qlik_search(DB, "something", [], names)
    assert result.dropped["table_without_stem"] == 1
    assert "unmapped" not in result.text
    assert result.text.startswith("No matches for")


def test_alias_copy_renders_its_own_fields(names, fakes):
    fakes.term_hit(CUS)
    result = search.qlik_search(DB, "customers and sales__customers_billto", [], names)
    got = blocks(result.text)
    assert "[CustomerID]" in got["sales__customers"]
    assert "[BillToCustomerID]" in got["sales__customers_billto"]
    assert "[CustomerID]" not in got["sales__customers_billto"]
    assert result.shown_in_full == ["sales__customers", "sales__customers_billto"]


def test_association_lines_use_stems_that_share_the_field(names, fakes):
    fakes.column_hit(ORD, "total")
    fakes.term_hit(CUS)
    fakes.join(ORD, CUS, ORD_CUS)
    result = search.qlik_search(DB, "orders by customer", [], names)
    text = result.text
    assert "ASSOCIATION sales__orders ↔ sales__customers via [CustomerID]" in text
    assert (
        "ASSOCIATION sales__orders_billto ↔ sales__customers_billto "
        "via [BillToCustomerID]"
    ) in text
    assert "sales__orders ↔ sales__customers_billto" not in text
    assert "sales__orders_billto ↔ sales__customers " not in text
    assert result.association_pairs == [sorted([ORD, CUS])]


def test_join_hop_without_key_field_is_dropped_and_counted(names, fakes):
    fakes.column_hit(ORD, "total")
    fakes.column_hit(SI, "stockitemname")
    fakes.join(
        ORD,
        SI,
        [
            hop(
                ("warehouse", "stockitems", "stockitemname"),
                ("sales", "orders", "total"),
            )
        ],
    )
    result = search.qlik_search(DB, "orders and stock", [], names)
    assert result.dropped["association_without_key_field"] == 1
    assert "ASSOCIATION" not in result.text
    assert result.association_pairs == [sorted([ORD, SI])]


def test_qlik_attribute_is_read_from_the_accepted_file(names, fakes):
    fakes.qlik_hits = [
        {"id": "qa:1", "label": "QlikAttribute", "score": 0.1, "text": "quantity"}
    ]
    result = search.qlik_search(DB, "total quantity", [], names)
    text = result.text
    assert "QLIK ATTRIBUTE Total quantity (of Order line) — Sum of ordered" in text
    assert "  Expression: Sum([sales__orderlines_quantity])" in text
    assert "sales__orderlines" in blocks(text)
    assert result.dropped["qlik_attribute_unknown"] == 0


def test_unknown_qlik_attribute_id_is_dropped(names, fakes):
    fakes.qlik_hits = [
        {"id": "qa:gone", "label": "QlikAttribute", "score": 0.1, "text": "x"}
    ]
    result = search.qlik_search(DB, "total quantity", [], names)
    assert result.dropped["qlik_attribute_unknown"] == 1
    assert "QLIK ATTRIBUTE" not in result.text


def test_qlik_attribute_of_another_database_is_dropped(names, fakes):
    fakes.qlik_hits = [
        {"id": "qa:other", "label": "QlikAttribute", "score": 0.1, "text": "x"}
    ]
    result = search.qlik_search(DB, "elsewhere", [], names)
    assert result.dropped["qlik_attribute_other_database"] == 1
    assert "Elsewhere" not in result.text


def test_name_search_receives_source_names_as_single_words(names, fakes):
    question = "rows of sales__customers_billto"
    search.qlik_search(DB, question, [], names)
    assert fakes.name_calls == [question, "customers"]
    assert [c["entity"] for c in fakes.meaning_calls] == [question]
    assert [c["entity"] for c in fakes.qlik_calls] == [question]


def test_reference_lines_follow_the_rendered_stem(names, fakes):
    fakes.column_hit(ORD, "total")
    result = search.qlik_search(DB, "orders of [sales__orders_billto]", [], names)
    got = blocks(result.text)
    alias = got["sales__orders_billto"]
    assert "references [BillToCustomerID] in sales__customers_billto" in alias
    assert "references [CustomerID] in sales__customers" not in alias
    assert "references [CustomerID] in sales__customers" in got["sales__orders"]
    assert "BillToCustomerID" not in got["sales__orders"]


def test_reference_without_key_field_is_dropped_and_counted(names, fakes):
    fakes.catalog[CUS]["columns"][1]["semantic_fk"] = "warehouse.stockitems.x"
    fakes.term_hit(CUS)
    result = search.qlik_search(DB, "customers", [], names)
    # customername is a field of both stems: one dropped reference per stem.
    assert result.dropped["reference_without_key_field"] == 2
    assert "references" not in result.text


def test_sibling_step_does_not_run(names, fakes, monkeypatch):
    monkeypatch.setenv("TEXT_TO_SQL_REACT_SIBLINGS", "true")
    fakes.column_hit(ORD, "total")
    result = search.qlik_search(DB, "orders", [], names)
    assert fakes.sibling_calls == 0
    assert "SIMILAR" not in result.text


def test_counts_match_upstream(names, fakes):
    search.qlik_search(DB, "anything", [], names)
    assert fakes.meaning_calls[0]["per_label_k"] == {"Term": 8, "ColumnAttribute": 15}
    assert fakes.meaning_calls[0]["database_name"] == DB
    assert search.QLIK_ATTRIBUTE_K == 3
    assert fakes.qlik_calls == [
        {
            "entity": "anything",
            "label_filter": ["QlikAttribute"],
            "per_label_k": 3,
            "database_name": DB,
        }
    ]


def _block_len(text: str, stem: str) -> int:
    return len(blocks(text)[stem])


def test_cut_alias_stem_is_shown_in_full_in_the_next_call(names, fakes, monkeypatch):
    fakes.column_hit(CUS, "customername")
    question = "customer names in sales__customers_billto"
    wide = search.qlik_search(DB, question, [], names)
    missed = (
        "ALSO FOUND, not shown for space — retrieve one by name to see it: "
        "sales__customers_billto"
    )
    token = "Known tables: sales__customers, sales__customers_billto"
    set_limit(
        monkeypatch,
        _block_len(wide.text, "sales__customers") + 2 + len(missed) + len(token) + 2,
    )
    first = search.qlik_search(DB, question, [], names)
    assert first.shown_in_full == ["sales__customers"]
    assert first.known_tables == ["sales__customers"]
    assert "sales__customers_billto" in first.text.split("\n\n")[-2]

    monkeypatch.delenv("TEXT_TO_SQL_REACT_MAX_OBSERVATION_CHARS")
    second = search.qlik_search(DB, question, first.known_tables, names)
    got = blocks(second.text)
    assert "(shown earlier; matched columns only)" in got["sales__customers"]
    assert "(shown earlier" not in got["sales__customers_billto"]
    assert "[BillToCustomerID]" in got["sales__customers_billto"]
    assert second.shown_in_full == ["sales__customers_billto"]
    assert second.known_tables[-1] == "sales__customers_billto"
    assert second.known_tables == ["sales__customers", "sales__customers_billto"]


def test_shortened_table_is_new_again_in_the_next_call(names, fakes, monkeypatch):
    fakes.column_hit(ORD, "total")
    fakes.column_hit(OL, "quantity")
    fakes.join(OL, ORD, OL_ORD)
    wide = search.qlik_search(DB, "order quantity", [], names)
    alias = next(b for b in wide.text.split("\n\n") if b.startswith("ALIAS "))
    token = "Known tables: sales__orders, sales__orderlines"
    head = _block_len(wide.text, "sales__orders") + len(alias) + len(token) + 2
    # Room for the order blocks, the short order-line block, the last line and
    # the token line, but not for the full order-line block.
    set_limit(monkeypatch, head + 4 + 340)
    first = search.qlik_search(DB, "order quantity", [], names)
    assert "TABLE sales__orderlines" in first.text
    assert "(shortened to fit)" in blocks(first.text)["sales__orderlines"]
    assert first.shown_in_full == ["sales__orders"]
    assert sorted([OL, ORD]) in first.association_pairs

    second = search.qlik_search(DB, "order quantity", first.known_tables, names)
    assert sorted([OL, ORD]) in second.association_pairs
    assert "sales__orderlines" in blocks(second.text)
    assert second.known_tables[:1] == ["sales__orders"]


def test_known_tables_are_not_shown_again_in_full(names, fakes):
    fakes.column_hit(ORD, "total")
    known = ["sales__orders", "sales__orders_billto"]
    result = search.qlik_search(DB, "order totals", known, names)
    got = blocks(result.text)
    assert "(shown earlier; matched columns only)" in got["sales__orders"]
    assert "[sales__orders_total]" in got["sales__orders"]
    assert "sales__orders_billto" not in got
    assert result.shown_in_full == []
    assert result.known_tables == known
    assert result.ignored_known_tables == []


def test_result_ends_with_the_token_line(tmp_path, monkeypatch):
    names = make_names(
        tmp_path,
        [
            table("sales__orders", [("CustomerID", "customerid")]),
            table("sales__customers", [("CustomerID", "customerid")]),
        ],
    )
    fakes = Fakes(monkeypatch)
    fakes.catalog[ORD]["columns"] = [col(ORD, "customerid")]
    fakes.catalog[CUS]["columns"] = [col(CUS, "customerid")]
    fakes.column_hit(ORD, "customerid")
    fakes.term_hit(CUS)
    result = search.qlik_search(DB, "orders", ["nope"], names)
    assert result.text.rstrip().endswith(
        "Known tables: sales__orders, sales__customers"
    )
    assert result.known_tables == ["sales__orders", "sales__customers"]
    assert result.ignored_known_tables == ["nope"]


def test_empty_result_mirrors_upstream(names, fakes):
    result = search.qlik_search(DB, "nothing here", ["sales__orders"], names)
    assert result.text.startswith("No matches for 'nothing here'")
    assert result.known_tables == ["sales__orders"]
    assert result.shown_in_full == []
    assert result.association_pairs == []


def test_alias_stems_are_compact_when_the_original_is_shown(names, fakes):
    fakes.column_hit(CUS, "customername")
    result = search.qlik_search(DB, "customer names", [], names)
    got = blocks(result.text)
    assert "sales__customers" in got
    assert "sales__customers_billto" not in got
    lines = [
        line
        for line in result.text.split("\n")
        if line.startswith("ALIAS sales__customers_billto ")
    ]
    assert len(lines) == 1
    assert lines[0].startswith("ALIAS sales__customers_billto of sales__customers")
    assert "[BillToCustomerID]" in lines[0]
    assert "[sales__customers_billto_customername]" in lines[0]


def test_named_alias_stem_renders_in_full(names, fakes):
    fakes.term_hit(CUS)
    result = search.qlik_search(DB, "rows of SALES__CUSTOMERS_BILLTO", [], names)
    got = blocks(result.text)
    assert "[BillToCustomerID]" in got["sales__customers_billto"]
    assert "ALIAS sales__customers_billto" not in result.text
    assert result.shown_in_full == ["sales__customers", "sales__customers_billto"]


def test_alias_renders_in_full_without_its_original(tmp_path, monkeypatch):
    # The field map has no original stem for sales.customers, so the original
    # is neither rendered nor known.
    names = make_names(tmp_path, [t for t in TABLES if t["stem"] != "sales__customers"])
    fakes = Fakes(monkeypatch)
    fakes.term_hit(CUS)
    result = search.qlik_search(DB, "customers", [], names)
    got = blocks(result.text)
    assert "sales__customers" not in got
    assert "[BillToCustomerID]" in got["sales__customers_billto"]
    assert "ALIAS" not in result.text
    assert result.known_tables == ["sales__customers_billto"]


def test_known_original_keeps_aliases_compact_on_a_revisit(names, fakes):
    fakes.term_hit(CUS)
    first = search.qlik_search(DB, "customers", [], names)
    assert first.known_tables == ["sales__customers"]
    # Call 2 finds the table by the Term hit alone: no column matched, so the
    # known original gets no block, but its alias stays one ALIAS line.
    second = search.qlik_search(DB, "customers", first.known_tables, names)
    got = blocks(second.text)
    assert "sales__customers_billto" not in got
    assert "sales__customers" not in got
    lines = [
        line
        for line in second.text.split("\n")
        if line.startswith("ALIAS sales__customers_billto of sales__customers")
    ]
    assert lines == [
        "ALIAS sales__customers_billto of sales__customers: keys [BillToCustomerID]"
    ]
    assert second.shown_in_full == []
    assert second.known_tables == ["sales__customers"]


def test_qlik_attributes_come_before_tables(names, fakes):
    fakes.term_hit(CUS)
    fakes.qlik_hits = [
        {"id": "qa:1", "label": "QlikAttribute", "score": 0.1, "text": "quantity"}
    ]
    text = search.qlik_search(DB, "total quantity", [], names).text
    assert text.startswith("QLIK ATTRIBUTE Total quantity")
    assert text.index("QLIK ATTRIBUTE") < text.index("TABLE ")


def test_text_with_token_line_stays_within_the_cap(names, fakes, monkeypatch):
    fakes.column_hit(ORD, "total")
    fakes.term_hit(CUS)
    fakes.column_hit(OL, "quantity")
    fakes.join(ORD, CUS, ORD_CUS)
    fakes.join(OL, ORD, OL_ORD)
    known = ["sales__customers_billto", "nope"]
    for limit in range(200, 4000, 25):
        set_limit(monkeypatch, limit)
        result = search.qlik_search(DB, "orders by customer", known, names)
        assert len(result.text) <= limit, limit
        token = "Known tables: " + ", ".join(result.known_tables)
        assert result.text.endswith(token)


def test_compact_alias_is_not_in_the_token(names, fakes):
    fakes.column_hit(CUS, "customername")
    result = search.qlik_search(DB, "customer names", [], names)
    assert "ALIAS sales__customers_billto of sales__customers" in result.text
    assert result.shown_in_full == ["sales__customers"]
    assert result.known_tables == ["sales__customers"]
    assert result.text.endswith("Known tables: sales__customers")


def test_cut_compact_alias_is_named_in_also_found(names, fakes, monkeypatch):
    fakes.column_hit(CUS, "customername")
    wide = search.qlik_search(DB, "customer names", [], names)
    token = "Known tables: sales__customers"
    missed = (
        "ALSO FOUND, not shown for space — retrieve one by name to see it: "
        "sales__customers_billto"
    )
    limit = _block_len(wide.text, "sales__customers") + 2 + len(missed) + 2
    set_limit(monkeypatch, limit + len(token))
    result = search.qlik_search(DB, "customer names", [], names)
    assert "ALIAS " not in result.text
    assert missed in result.text


def item(kind: str, item_id: str) -> dict:
    return {"item_id": item_id, "kind": kind}


def test_rendered_items_lists_each_rendered_item_once(names, fakes):
    fakes.column_hit(ORD, "total")
    fakes.term_hit(CUS)
    fakes.column_hit(OL, "quantity")
    fakes.qlik_hits = [
        {"id": "qa:1", "label": "QlikAttribute", "score": 0.1, "text": "quantity"}
    ]
    fakes.join(ORD, CUS, ORD_CUS)
    fakes.join(OL, ORD, OL_ORD)
    result = search.qlik_search(DB, "orders by customer", [], names)
    assert "QLIK ATTRIBUTE Total quantity" in result.text
    assert {"sales__orders", "sales__customers", "sales__orderlines"} <= set(
        blocks(result.text)
    )
    # Render order: the Qlik attribute, then the items of each table block.
    assert result.rendered_items == [
        item("qlik_attribute", "qa:1"),
        item("column_attribute", f"ca:{ORD}.total"),
        item("term", f"term:{CUS}"),
        item("column_attribute", f"ca:{OL}.quantity"),
    ]


def test_rendered_item_of_an_alias_line_and_a_term_with_two_hits_counts_once(
    names, fakes
):
    fakes.column_hit(CUS, "customername")
    fakes.term_hit(CUS)
    fakes.term_hit(CUS)  # the same Term found twice is one hit
    result = search.qlik_search(DB, "customer names", [], names)
    assert "ALIAS sales__customers_billto" in result.text
    assert result.rendered_items == [
        item("column_attribute", f"ca:{CUS}.customername"),
        item("term", f"term:{CUS}"),
    ]


def test_item_without_a_qlik_field_is_not_rendered(names, fakes):
    fakes.catalog[CUS]["columns"].append(col(CUS, "secretcode", "text", "Hidden."))
    fakes.column_hit(CUS, "secretcode")
    fakes.column_hit(CUS, "customername")
    result = search.qlik_search(DB, "customers", [], names)
    assert "secretcode" not in result.text
    assert result.rendered_items == [item("column_attribute", f"ca:{CUS}.customername")]


def test_item_of_a_dropped_table_is_not_rendered(names, fakes):
    fakes.catalog["t-x"] = {
        **fakes.catalog[CUS],
        "id": "t-x",
        "name": "unmapped",
        "columns": [col("t-x", "a")],
    }
    fakes.term_hit("t-x")
    fakes.column_hit("t-x", "a")
    result = search.qlik_search(DB, "something", [], names)
    assert result.dropped["table_without_stem"] == 1
    assert result.rendered_items == []


def test_item_of_a_known_table_renders_only_through_its_earlier_block(names, fakes):
    fakes.term_hit(CUS)
    fakes.column_hit(ORD, "total")
    fakes.term_hit(ORD)
    known = [
        "sales__customers",
        "sales__customers_billto",
        "sales__orders",
        "sales__orders_billto",
    ]
    result = search.qlik_search(DB, "orders and customers", known, names)
    got = blocks(result.text)
    assert "(shown earlier; matched columns only)" in got["sales__orders"]
    assert "sales__customers" not in got
    assert "ALIAS" not in result.text
    # The known customers table has no block in this call, so its Term is not
    # rendered. The orders table has an earlier block, which shows its matched column.
    assert result.rendered_items == [
        item("column_attribute", f"ca:{ORD}.total"),
        item("term", f"term:{ORD}"),
    ]


def test_cut_item_is_not_rendered(names, fakes, monkeypatch):
    fakes.term_hit(CUS)
    fakes.column_hit(SI, "stockitemname")
    stock_item = item("column_attribute", f"ca:{SI}.stockitemname")
    customers = item("term", f"term:{CUS}")
    wide = search.qlik_search(DB, "customers and stock", [], names)
    assert wide.rendered_items == [customers, stock_item]
    seen = set()
    for limit in range(150, len(wide.text) + 100, 5):
        set_limit(monkeypatch, limit)
        result = search.qlik_search(DB, "customers and stock", [], names)
        got = blocks(result.text)
        also_found = [
            x for x in result.text.split("\n\n") if x.startswith("ALSO FOUND")
        ]
        in_text = "warehouse__stockitems" in got
        shortened = in_text and "(shortened to fit)" in got["warehouse__stockitems"]
        assert (stock_item in result.rendered_items) == in_text, limit
        assert (customers in result.rendered_items) == ("sales__customers" in got)
        if not in_text and also_found and "warehouse__stockitems" in also_found[0]:
            seen.add("cut")
        seen.add("short" if shortened else "full" if in_text else "none")
        assert len(result.rendered_items) == len(
            {i["item_id"] for i in result.rendered_items}
        )
    assert {"cut", "short", "full"} <= seen


def test_empty_result_renders_no_item(names, fakes):
    assert search.qlik_search(DB, "nothing here", [], names).rendered_items == []
    assert search.qlik_search(DB, "  ", [], names).rendered_items == []
