# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib

import pytest

from auto_ontology.qlik.fieldmap import FieldMap, FieldMapError, QlikRef, SourceColumn
from auto_ontology.qlik.tests.conftest import FM_TABLES, table, write_fm


def test_original_role_comes_first(fm):
    refs = fm.refs(SourceColumn("sales", "customers", "customername"))
    assert [r.role for r in refs] == ["original", "alias"]
    assert refs[0].field == "sales__customers_customername"
    assert refs[0] == QlikRef(
        "sales__customers", "sales__customers_customername", "original"
    )


def test_column_without_field_has_no_refs(fm):
    assert fm.refs(SourceColumn("sales", "customers", "creditlimit")) == []
    assert fm.primary(SourceColumn("sales", "customers", "creditlimit")) is None


def test_key_fields_collect_source_columns(fm):
    assert fm.key_fields()["deliverycityid__2"] == [
        SourceColumn("application", "cities", "cityid"),
        SourceColumn("sales", "customers", "deliverycityid"),
        SourceColumn("sales", "customers", "postalcityid"),
    ]
    assert "sales__customers_customername" not in fm.key_fields()


def test_lookup_ignores_case(fm):
    col = SourceColumn("Sales", "Customers", "CustomerName")
    assert fm.primary(col).stem == "sales__customers"
    assert fm.stems("SALES", "Customers") == [
        "sales__customers",
        "sales__customers__via_postalcityid",
    ]


def test_case_collision_is_refused(tmp_path):
    with pytest.raises(FieldMapError, match="ambiguous_source"):
        FieldMap.load(
            write_fm(tmp_path, tables=[table("Orders"), table("orders")]), "plain"
        )


def test_alias_may_repeat_its_source_table(fm):
    assert fm.stems("sales", "customers")[0] == "sales__customers"


def test_plain_naming_uses_main_schema(tmp_path):
    fm = FieldMap.load(
        write_fm(tmp_path, tables=[table("frpm", fields=[("frpm_cds", "cds")])]),
        "plain",
    )
    assert fm.primary(SourceColumn("main", "frpm", "cds")).field == "frpm_cds"


def test_derived_and_composite_fields_are_provenance_only(tmp_path):
    t = table(
        "lines",
        fields=[
            ("lines_key", ["orderid", "lineno"], True),
            ("lines_orderid", ["orderid"], False),
        ],
    )
    fm = FieldMap.load(write_fm(tmp_path, tables=[t]), "plain")
    col = SourceColumn("main", "lines", "orderid")
    assert [r.field for r in fm.refs(col)] == ["lines_orderid"]
    assert [r.field for r in fm.derived_refs(col)] == ["lines_key"]
    assert fm.primary(SourceColumn("main", "lines", "lineno")) is None
    assert [
        r.field for r in fm.derived_refs(SourceColumn("main", "lines", "lineno"))
    ] == ["lines_key"]


def test_multi_source_field_without_derived_flag_is_not_a_value_field(tmp_path):
    t = table("lines", fields=[("lines_pair", ["a", "b"], False)])
    fm = FieldMap.load(write_fm(tmp_path, tables=[t]), "plain")
    assert fm.refs(SourceColumn("main", "lines", "a")) == []
    assert [r.field for r in fm.derived_refs(SourceColumn("main", "lines", "a"))] == [
        "lines_pair"
    ]


def test_derived_key_field_is_left_out_of_key_fields(tmp_path):
    tables = [
        table("a", fields=[("k", ["x", "y"], True)]),
        table("b", fields=[("k", ["x", "y"], True)]),
    ]
    fm = FieldMap.load(write_fm(tmp_path, tables=tables), "plain")
    assert fm.key_fields() == {}
    assert "k" in fm.all_fields()


def test_other_roles_are_sorted_by_stem(tmp_path):
    tables = [
        table("t__z", [("zf", "c")], role="alias", source_table="t"),
        table("t__a", [("af", "c")], role="alias", source_table="t"),
        table("t", [("tf", "c")]),
    ]
    fm = FieldMap.load(write_fm(tmp_path, tables=tables), "plain")
    assert [r.field for r in fm.refs(SourceColumn("main", "t", "c"))] == [
        "tf",
        "af",
        "zf",
    ]


def test_all_fields_and_sha256(tmp_path, fm):
    assert fm.all_fields() == {
        "application__cities_cityname",
        "deliverycityid__2",
        "sales__customers_customername",
        "sales__customers__via_postalcityid_customername",
        "sales__orderlines_quantity",
        "sales__orderlines_unitprice",
        "sales__orderlines_taxrate",
        "sales__invoices_cost",
    }
    path = write_fm(tmp_path, tables=FM_TABLES)
    assert (
        FieldMap.load(path, "schema_prefixed").sha256
        == hashlib.sha256(path.read_bytes()).hexdigest()
    )


def test_other_version_is_refused(tmp_path):
    with pytest.raises(FieldMapError, match="version"):
        FieldMap.load(write_fm(tmp_path, version=2), "plain")


def test_unknown_naming_is_refused(tmp_path):
    with pytest.raises(FieldMapError, match="naming"):
        FieldMap.load(write_fm(tmp_path), "other")


def test_schema_prefixed_needs_a_separator(tmp_path):
    with pytest.raises(FieldMapError, match="source_table"):
        FieldMap.load(write_fm(tmp_path, tables=[table("orders")]), "schema_prefixed")


def test_malformed_file_is_refused(tmp_path):
    path = tmp_path / "field_map.json"
    path.write_text("{not json")
    with pytest.raises(FieldMapError, match="shape"):
        FieldMap.load(path, "plain")
    path.write_text('{"version": 1, "tables": [{"stem": "x"}]}')
    with pytest.raises(FieldMapError, match="shape"):
        FieldMap.load(path, "plain")


def test_source_column_compares_in_lower_case():
    mixed = SourceColumn("Sales", "Customers", "CustomerName")
    lower = SourceColumn("sales", "customers", "customername")
    assert mixed == lower
    assert hash(mixed) == hash(lower)
    assert len({mixed, lower}) == 1
    assert (mixed.schema, mixed.table, mixed.column) == (
        "sales",
        "customers",
        "customername",
    )
    assert {lower: 1}[mixed] == 1


def test_plain_lookups_ignore_the_schema(tmp_path):
    fm = FieldMap.load(
        write_fm(tmp_path, tables=[table("frpm", fields=[("frpm_cds", "cds")])]),
        "plain",
    )
    for schema in ("public", "main", "PUBLIC"):
        col = SourceColumn(schema, "frpm", "cds")
        assert fm.refs(col) == fm.refs(SourceColumn("main", "frpm", "cds"))
        assert [r.field for r in fm.refs(col)] == ["frpm_cds"]
        assert fm.primary(col).field == "frpm_cds"
        assert fm.stems(schema, "frpm") == ["frpm"]
    assert fm.column_key(SourceColumn("public", "frpm", "cds")) == (
        "main",
        "frpm",
        "cds",
    )


def test_plain_derived_lookups_ignore_the_schema(tmp_path):
    t = table("lines", fields=[("lines_key", ["a", "b"], True)])
    fm = FieldMap.load(write_fm(tmp_path, tables=[t]), "plain")
    assert [r.field for r in fm.derived_refs(SourceColumn("public", "lines", "a"))] == [
        "lines_key"
    ]


def test_schema_prefixed_lookups_still_use_the_schema(fm):
    assert fm.refs(SourceColumn("public", "customers", "customername")) == []
    assert fm.stems("public", "customers") == []
    assert fm.column_key(SourceColumn("Sales", "Customers", "X")) == (
        "sales",
        "customers",
        "x",
    )


def _null_table(stem, role, fields):
    """A bridge link, domain or member-link table: `source_table` is null."""
    return {**table(stem, fields, role=role), "source_table": None}


@pytest.mark.parametrize(
    "naming, orders", [("plain", "orders"), ("schema_prefixed", "sales__orders")]
)
def test_tables_without_a_source_table_keep_fields_only(tmp_path, naming, orders):
    tables = [
        table(orders, [("customerid", "customerid"), ("ordername", "name")]),
        _null_table("link__a_b", "link", [("link_key", "customerid")]),
        _null_table("domain__colour", "domain", [("colour", [])]),
    ]
    fm = FieldMap.load(write_fm(tmp_path, tables=tables), naming)
    assert {"customerid", "ordername", "link_key", "colour"} == fm.all_fields()
    schema = "main" if naming == "plain" else "sales"
    col = SourceColumn(schema, "orders", "customerid")
    # The null-source tables add no source column, no ref and no key field.
    assert [r.field for r in fm.refs(col)] == ["customerid"]
    assert fm.derived_refs(col) == []
    assert fm.key_fields() == {}
