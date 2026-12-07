# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest

from auto_ontology.qlik.fieldmap import SourceColumn
from auto_ontology.qlik.retrieval.names import FrozenInputMismatch, QlikNames
from auto_ontology.qlik.tests.conftest import table, write_fm

LINK_STEM = "$Syn 1 Table"
EXPRESSION = "Sum([sales__orders_total])"
ATTRIBUTE = {
    "id": "attr:1",
    "name": "Total order value",
    "description": "Sum of order totals.",
    "expression": EXPRESSION,
    "stems": ["sales__orders"],
    "sources": ["sales.orders.total"],
    "term_name": "Revenue",
    "database_name": "wwi",
}

TABLES = [
    table(
        "sales__orders",
        [
            ("CustomerID", "customerid"),
            ("sales__orders_total", "total"),
        ],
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
        [("BillToCustomerID", "customerid")],
        role="alias",
        source_table="sales__customers",
    ),
    table(
        "sales__orders_billto",
        [("BillToCustomerID", "customerid")],
        role="alias",
        source_table="sales__orders",
    ),
    {
        "stem": LINK_STEM,
        "role": "link",
        "source_table": None,
        "fields": [{"field": "%Key1", "source": [], "derived": True}],
    },
]


def build(tmp_path: Path, tables=None, naming="schema_prefixed", sha=None):
    fm_path = write_fm(tmp_path, tables=TABLES if tables is None else tables)
    onto = tmp_path / "ontology.json"
    onto.write_text(
        json.dumps(
            {
                "version": 1,
                "database_name": "wwi",
                "field_map_sha256": sha
                or hashlib.sha256(fm_path.read_bytes()).hexdigest(),
                "vectors": {"QlikAttribute": 1, "Term": 2},
            }
        )
    )
    acc = tmp_path / "accepted.json"
    acc.write_text(json.dumps({"accepted": [ATTRIBUTE], "rejected": []}))
    return QlikNames.load(onto, fm_path, acc, naming)


@pytest.fixture
def names(tmp_path):
    return build(tmp_path)


def test_stems_and_reverse_lookup_agree(names):
    assert names.stems_for_table("sales", "customers") == [
        "sales__customers",
        "sales__customers_billto",
    ]
    assert names.stems_for_table("SALES", "Customers")[0] == "sales__customers"
    assert names.tables_for_stem("sales__customers_billto") == [("sales", "customers")]
    assert names.tables_for_stem("sales__orders") == [("sales", "orders")]
    assert names.tables_for_stem(LINK_STEM) == []
    assert names.tables_for_stem("nope") == []
    for stem in names.stems_for_table("sales", "orders"):
        assert ("sales", "orders") in names.tables_for_stem(stem)


def test_field_in_stem_follows_the_stem(names):
    f = names.field_in_stem
    assert f("sales", "customers", "customerid", "sales__customers") == "CustomerID"
    assert (
        f("sales", "customers", "customerid", "sales__customers_billto")
        == "BillToCustomerID"
    )
    assert f("sales", "customers", "customerid", "sales__orders") is None
    assert f("sales", "customers", "nosuchcolumn", "sales__customers") is None
    assert f("Sales", "Customers", "CustomerID", "sales__customers") == "CustomerID"


def test_associations_pair_stems_that_share_the_key_field(names):
    orders = SourceColumn("sales", "orders", "customerid")
    customers = SourceColumn("sales", "customers", "customerid")
    assert names.associations_between(orders, customers) == [
        ("sales__orders", "sales__customers", "CustomerID"),
        ("sales__orders_billto", "sales__customers_billto", "BillToCustomerID"),
    ]
    unrelated = SourceColumn("sales", "orders", "total")
    assert names.associations_between(unrelated, customers) == []
    assert (
        names.associations_between(
            SourceColumn("sales", "customers", "customername"), unrelated
        )
        == []
    )


def test_associations_need_a_key_field(tmp_path):
    # `Shared` sits in one stem only, so it is no key field.
    tables = [
        table("sales__a", [("Shared", "x"), ("Shared2", "y")]),
        table("sales__b", [("Other", "x")]),
    ]
    n = build(tmp_path, tables)
    a, b = SourceColumn("sales", "a", "x"), SourceColumn("sales", "b", "x")
    assert n.associations_between(a, b) == []


def test_source_terms_maps_qlik_names_back(names):
    text = "orders of [BillToCustomerID] in sales__customers_billto"
    assert names.source_terms(text) == ["customerid", "customers"]
    assert names.source_terms("customer payment days") == []
    assert names.source_terms("") == []
    # A name inside a longer word is no match.
    assert names.source_terms("xsales__orders and sales__orders_extra") == []
    assert names.source_terms("sales__orders,[sales__orders_total]") == [
        "orders",
        "total",
    ]
    assert names.source_terms("billtocustomerid") == ["customerid"]
    assert names.source_terms(LINK_STEM) == []


def test_source_terms_of_a_shared_key_field_gives_every_column_name(tmp_path):
    tables = [
        table("sales__orders", [("CustKey", "custref")]),
        table("sales__customers", [("CustKey", "customerid")]),
    ]
    n = build(tmp_path, tables)
    assert n.source_terms("use CustKey") == ["custref", "customerid"]


def test_attribute_reads_the_accepted_file(names):
    assert names.attribute("attr:1")["expression"] == EXPRESSION
    assert names.attribute("attr:1")["term_name"] == "Revenue"
    assert names.attribute("nope") is None


def test_load_reads_the_checksums_and_vectors(tmp_path, names):
    assert names.vectors == {"QlikAttribute": 1, "Term": 2}
    assert (
        names.field_map_sha256
        == hashlib.sha256((tmp_path / "field_map.json").read_bytes()).hexdigest()
    )
    assert (
        names.ontology_sha256
        == hashlib.sha256((tmp_path / "ontology.json").read_bytes()).hexdigest()
    )


def test_load_refuses_a_field_map_with_another_checksum(tmp_path):
    with pytest.raises(FrozenInputMismatch, match="field_map_sha256"):
        build(tmp_path, sha="0" * 64)


def test_load_refuses_an_ontology_without_its_checksum(tmp_path):
    build(tmp_path)
    (tmp_path / "ontology.json").write_text(json.dumps({"vectors": {}}))
    with pytest.raises(FrozenInputMismatch, match="ontology"):
        QlikNames.load(
            tmp_path / "ontology.json",
            tmp_path / "field_map.json",
            tmp_path / "accepted.json",
            "schema_prefixed",
        )


def test_plain_naming_ignores_the_schema(tmp_path):
    tables = [
        table("orders", [("CustomerID", "customerid")]),
        table("customers", [("CustomerID", "customerid")]),
    ]
    n = build(tmp_path, tables, naming="plain")
    assert n.stems_for_table("anything", "orders") == ["orders"]
    assert n.tables_for_stem("orders") == [("main", "orders")]
    assert n.field_in_stem("other", "orders", "customerid", "orders") == "CustomerID"
    assert n.associations_between(
        SourceColumn("x", "orders", "customerid"),
        SourceColumn("y", "customers", "customerid"),
    ) == [("orders", "customers", "CustomerID")]
    assert n.source_terms("[CustomerID] in orders") == ["customerid", "orders"]


def test_roles_key_fields_and_named_stems(names):
    assert names.role("sales__customers") == "original"
    assert names.role("Sales__Customers_BillTo") == "alias"
    assert names.role(LINK_STEM) == "link"
    assert names.role("nope") is None
    assert names.key_fields() == {"CustomerID", "BillToCustomerID"}
    assert names.names_stem(
        "rows of [SALES__CUSTOMERS_BILLTO]", "sales__customers_billto"
    )
    assert not names.names_stem("rows of sales__customers_billto", "sales__customers")
    assert not names.names_stem("xsales__customers", "sales__customers")
    assert not names.names_stem("anything", "")


def test_source_terms_follow_the_regex_case_rule(tmp_path):
    # `re.IGNORECASE` matches U+0130, U+0131 and U+017F, which `.lower()` does
    # not map back to the field names.
    tables = [table("sales__x", [("Id", "idcol"), ("i", "icol"), ("s", "scol")])]
    names = build(tmp_path, tables=tables)
    assert names.source_terms("İd") == ["idcol"]
    assert names.source_terms("ı") == ["icol"]
    assert names.source_terms("ſ") == ["scol"]


def test_load_refuses_an_ontology_of_another_database(tmp_path):
    with pytest.raises(FrozenInputMismatch, match="database_name"):
        build_for(tmp_path, database_name="another")


def test_load_accepts_the_matching_database(tmp_path):
    assert build_for(tmp_path, database_name="wwi").vectors == {
        "QlikAttribute": 1,
        "Term": 2,
    }


def build_for(tmp_path: Path, database_name: str) -> QlikNames:
    build(tmp_path)  # writes the three files
    return QlikNames.load(
        tmp_path / "ontology.json",
        tmp_path / "field_map.json",
        tmp_path / "accepted.json",
        "schema_prefixed",
        database_name=database_name,
    )


def test_names_load_a_version_2_export(tmp_path):
    fm_path = write_fm(tmp_path, tables=TABLES)
    onto = tmp_path / "ontology.json"
    onto.write_text(
        json.dumps(
            {
                "version": 2,
                "database_name": "wwi",
                "field_map_sha256": hashlib.sha256(fm_path.read_bytes()).hexdigest(),
                "vectors": {"QlikAttribute": 1, "Term": 2},
                "app_id": "wwi-app",
                "qlik_app_id": "app-1",
                "reload_time": "2026-12-01T10:00:00Z",
                "master_items": {"measures": [], "dimensions": []},
                "master_items_sha256": "0" * 64,
                "content_sha256": "1" * 64,
            }
        )
    )
    acc = tmp_path / "accepted.json"
    acc.write_text(
        json.dumps(
            {"accepted": [dict(ATTRIBUTE, origin="llm_proposed")], "rejected": []}
        )
    )
    names = QlikNames.load(onto, fm_path, acc, "schema_prefixed", database_name="wwi")
    assert names.vectors == {"QlikAttribute": 1, "Term": 2}
    assert names.attribute("attr:1")["expression"] == EXPRESSION
