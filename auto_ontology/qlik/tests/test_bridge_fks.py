# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.qlik import bridge_fks
from auto_ontology.qlik.bridge_fks import resolve_bridge_fks
from auto_ontology.qlik.fieldmap import FieldMap
from auto_ontology.qlik.tests.conftest import (
    JoinGroups,
    catalog_rows,
    join_group_row,
    table,
    write_fm,
)


def boom(*args, **kwargs):
    raise AssertionError("must not be called")


@pytest.fixture(autouse=True)
def no_postgres(monkeypatch):
    """Nothing here may reach the store, including the default `merge`."""
    for module in (
        "auto_ontology.dal.attributes",
        "auto_ontology.dal.datasources",
        "auto_ontology.qlik.bridge_fks",
    ):
        monkeypatch.setattr(f"{module}.store", boom, raising=False)
    monkeypatch.setattr(bridge_fks, "fetch_semantic_fk_join_groups", lambda db: [])
    monkeypatch.setattr(bridge_fks, "set_semantic_fk_join_default", boom)


def _attribute_of(column_id):
    return column_id.replace("col:", "attr:")


@pytest.fixture
def catalog(monkeypatch):
    monkeypatch.setattr(bridge_fks, "_catalog_rows", lambda db: catalog_rows())
    monkeypatch.setattr(bridge_fks, "find_column_attribute_by_column_id", _attribute_of)


@pytest.fixture
def catalog_without_pk(monkeypatch):
    monkeypatch.setattr(bridge_fks, "_catalog_rows", lambda db: catalog_rows(pk={}))
    monkeypatch.setattr(bridge_fks, "find_column_attribute_by_column_id", _attribute_of)


@pytest.fixture
def no_attributes(monkeypatch):
    monkeypatch.setattr(
        bridge_fks, "find_column_attribute_by_column_id", lambda column_id: None
    )


@pytest.fixture
def join_groups(monkeypatch):
    groups = JoinGroups(
        [join_group_row("deliverycityid"), join_group_row("postalcityid")]
    )
    monkeypatch.setattr(bridge_fks, "fetch_semantic_fk_join_groups", groups.fetch)
    monkeypatch.setattr(bridge_fks, "set_semantic_fk_join_default", groups.set_default)
    return groups


def test_edges_point_to_the_primary_key(fm, catalog):
    merged = []
    report = resolve_bridge_fks(
        "wwi", fm, merge=lambda c, a: merged.append((c, a)) or True
    )
    assert sorted(merged) == [
        ("col:customers.deliverycityid", "attr:cities.cityid"),
        ("col:customers.postalcityid", "attr:cities.cityid"),
    ]
    assert report["written"] == 2
    assert report["unoriented"] == [] and report["unresolved"] == []
    assert report["join_defaults"] == 0 and report["ambiguous_default"] == []


def test_field_without_target_is_unoriented(fm, catalog_without_pk):
    merged = []
    report = resolve_bridge_fks(
        "wwi", fm, merge=lambda c, a: merged.append((c, a)) or True
    )
    assert report["unoriented"] == ["deliverycityid__2"]
    assert report["written"] == 0 and merged == []


def test_field_with_two_primary_keys_is_unoriented(tmp_path, monkeypatch):
    tables = [
        table("sales__a", [("k", "id")]),
        table("sales__b", [("k", "id")]),
    ]
    fm = FieldMap.load(write_fm(tmp_path, tables=tables), "schema_prefixed")
    rows = [
        {
            "schema_name": "sales",
            "table_id": f"tbl:{name}",
            "table_name": name,
            "pk": ["id"],
            "column_id": f"col:{name}.id",
            "column_name": "id",
        }
        for name in ("a", "b")
    ]
    monkeypatch.setattr(bridge_fks, "_catalog_rows", lambda db: rows)
    report = resolve_bridge_fks("wwi", fm, merge=boom)
    assert report["unoriented"] == ["k"] and report["written"] == 0


def test_target_without_attribute_is_unresolved(fm, catalog, no_attributes):
    report = resolve_bridge_fks("wwi", fm, merge=boom)
    assert {u["reason"] for u in report["unresolved"]} == {"no_attribute"}
    assert sorted(u["column"] for u in report["unresolved"]) == [
        "sales.customers.deliverycityid",
        "sales.customers.postalcityid",
    ]
    assert {u["field"] for u in report["unresolved"]} == {"deliverycityid__2"}
    assert report["written"] == 0


def test_source_column_missing_from_catalog_is_unresolved(fm, monkeypatch):
    rows = [r for r in catalog_rows() if r["column_name"] != "postalcityid"]
    monkeypatch.setattr(bridge_fks, "_catalog_rows", lambda db: rows)
    monkeypatch.setattr(bridge_fks, "find_column_attribute_by_column_id", _attribute_of)
    report = resolve_bridge_fks("wwi", fm, merge=lambda c, a: True)
    assert report["written"] == 1
    assert report["unresolved"] == [
        {
            "field": "deliverycityid__2",
            "column": "sales.customers.postalcityid",
            "reason": "no_column",
        }
    ]


def test_refused_edge_is_unresolved(fm, catalog):
    report = resolve_bridge_fks("wwi", fm, merge=lambda c, a: False)
    assert report["written"] == 0
    assert {u["reason"] for u in report["unresolved"]} == {"refused"}


def test_catalog_names_match_in_any_case(fm, monkeypatch):
    rows = catalog_rows()
    for row in rows:
        row["schema_name"] = row["schema_name"].upper()
        row["table_name"] = row["table_name"].upper()
        row["column_name"] = row["column_name"].upper()
        row["pk"] = [name.upper() for name in row["pk"]]
    monkeypatch.setattr(bridge_fks, "_catalog_rows", lambda db: rows)
    monkeypatch.setattr(bridge_fks, "find_column_attribute_by_column_id", _attribute_of)
    report = resolve_bridge_fks("wwi", fm, merge=lambda c, a: True)
    assert report["written"] == 2 and report["unoriented"] == []


def test_join_default_is_the_original_role_column(fm, catalog, join_groups):
    report = resolve_bridge_fks("wwi", fm, merge=lambda c, a: True)
    assert join_groups.defaults == [
        ("tbl:customers", "attr:cities.cityid", "col:customers.deliverycityid")
    ]
    assert report["join_defaults"] == 1 and report["ambiguous_default"] == []


def test_join_default_with_no_original_column_is_ambiguous(
    tmp_path, catalog, monkeypatch
):
    tables = [
        table("application__cities", [("deliverycityid__2", "cityid")]),
        table(
            "sales__customers__via_delivery",
            [("deliverycityid__2", "deliverycityid")],
            role="alias",
            source_table="sales__customers",
        ),
        table(
            "sales__customers__via_postal",
            [("deliverycityid__2", "postalcityid")],
            role="alias",
            source_table="sales__customers",
        ),
    ]
    alias_only = FieldMap.load(write_fm(tmp_path, tables=tables), "schema_prefixed")
    groups = JoinGroups(
        [join_group_row("postalcityid"), join_group_row("deliverycityid")]
    )
    monkeypatch.setattr(bridge_fks, "fetch_semantic_fk_join_groups", groups.fetch)
    monkeypatch.setattr(bridge_fks, "set_semantic_fk_join_default", groups.set_default)
    report = resolve_bridge_fks("wwi", alias_only, merge=lambda c, a: True)
    assert groups.defaults == [
        ("tbl:customers", "attr:cities.cityid", "col:customers.deliverycityid")
    ]
    assert report["ambiguous_default"] == [
        {"source_table": "sales.customers", "target_attribute_id": "attr:cities.cityid"}
    ]


def test_join_default_with_two_original_columns_is_ambiguous(
    tmp_path, catalog, monkeypatch
):
    tables = [
        table("application__cities", [("k", "cityid")]),
        table("sales__customers", [("k", "deliverycityid"), ("k", "postalcityid")]),
    ]
    fm = FieldMap.load(write_fm(tmp_path, tables=tables), "schema_prefixed")
    groups = JoinGroups(
        [join_group_row("postalcityid"), join_group_row("deliverycityid")]
    )
    monkeypatch.setattr(bridge_fks, "fetch_semantic_fk_join_groups", groups.fetch)
    monkeypatch.setattr(bridge_fks, "set_semantic_fk_join_default", groups.set_default)
    report = resolve_bridge_fks("wwi", fm, merge=lambda c, a: True)
    assert [d[2] for d in groups.defaults] == ["col:customers.deliverycityid"]
    assert len(report["ambiguous_default"]) == 1


def test_group_with_one_alias_only_column_gets_it_as_default_not_ambiguous(
    fm, catalog, monkeypatch
):
    groups = JoinGroups([join_group_row("postalcityid")])
    monkeypatch.setattr(bridge_fks, "fetch_semantic_fk_join_groups", groups.fetch)
    monkeypatch.setattr(bridge_fks, "set_semantic_fk_join_default", groups.set_default)
    report = resolve_bridge_fks("wwi", fm, merge=lambda c, a: True)
    assert [d[2] for d in groups.defaults] == ["col:customers.postalcityid"]
    assert report["join_defaults"] == 1 and report["ambiguous_default"] == []


def test_no_llm_or_vector_search(fm, catalog, join_groups, monkeypatch):
    import auto_ontology.semantic.semantic_fk  # noqa: F401 - the patch targets exist
    import auto_ontology.utils.llm_invoke  # noqa: F401

    for target in (
        "auto_ontology.semantic.semantic_fk._build_retriever",
        "auto_ontology.semantic.semantic_fk.get_llm_client",
        "auto_ontology.semantic.semantic_fk.select_semantic_fk_join_defaults",
        "auto_ontology.semantic.semantic_fk._select_join_default_with_llm",
        "auto_ontology.semantic.semantic_fk.fetch_semantic_fk_join_groups",
        "auto_ontology.semantic.semantic_fk.set_semantic_fk_join_default",
        "auto_ontology.utils.llm_invoke.get_llm_client",
        # A `from ... import` in bridge_fks would bind the name here.
        "auto_ontology.qlik.bridge_fks.select_semantic_fk_join_defaults",
        "auto_ontology.qlik.bridge_fks.get_llm_client",
        "auto_ontology.qlik.bridge_fks._build_retriever",
    ):
        monkeypatch.setattr(
            target, boom, raising=not target.startswith("auto_ontology.qlik")
        )
    report = resolve_bridge_fks("wwi", fm, merge=lambda c, a: True)
    assert report["written"] == 2 and report["join_defaults"] == 1


def _two_table_catalog(pk_a, pk_b):
    return [
        {
            "schema_name": "sales",
            "table_id": f"tbl:{name}",
            "table_name": name,
            "pk": pk,
            "column_id": f"col:{name}.{column}",
            "column_name": column,
        }
        for name, pk in (("items", pk_a), ("link", pk_b))
        for column in ("itemid", "groupid")
    ]


def test_composite_pk_member_is_a_source_not_a_target(tmp_path, monkeypatch):
    tables = [
        table("sales__items", [("itemid", "itemid")]),
        table("sales__link", [("itemid", "itemid")]),
    ]
    fm = FieldMap.load(write_fm(tmp_path, tables=tables), "schema_prefixed")
    rows = _two_table_catalog(["itemid"], ["itemid", "groupid"])
    monkeypatch.setattr(bridge_fks, "_catalog_rows", lambda db: rows)
    monkeypatch.setattr(bridge_fks, "find_column_attribute_by_column_id", _attribute_of)
    merged = []
    report = resolve_bridge_fks(
        "wwi", fm, merge=lambda c, a: merged.append((c, a)) or True
    )
    assert merged == [("col:link.itemid", "attr:items.itemid")]
    assert report["written"] == 1 and report["unoriented"] == []


def test_field_with_only_composite_pk_members_is_unoriented(tmp_path, monkeypatch):
    tables = [
        table("sales__items", [("itemid", "itemid")]),
        table("sales__link", [("itemid", "itemid")]),
    ]
    fm = FieldMap.load(write_fm(tmp_path, tables=tables), "schema_prefixed")
    rows = _two_table_catalog(["itemid", "groupid"], ["itemid", "groupid"])
    monkeypatch.setattr(bridge_fks, "_catalog_rows", lambda db: rows)
    report = resolve_bridge_fks("wwi", fm, merge=boom)
    assert report["unoriented"] == ["itemid"] and report["written"] == 0


def test_duplicated_original_row_does_not_make_the_group_ambiguous(
    fm, catalog, monkeypatch
):
    # "deliverycityid" is the only original-role column, and the DAL returns it twice.
    rows = [
        join_group_row("deliverycityid"),
        join_group_row("deliverycityid"),
        join_group_row("postalcityid"),
    ]
    groups = JoinGroups(rows)
    monkeypatch.setattr(bridge_fks, "fetch_semantic_fk_join_groups", groups.fetch)
    monkeypatch.setattr(bridge_fks, "set_semantic_fk_join_default", groups.set_default)
    report = resolve_bridge_fks("wwi", fm, merge=lambda c, a: True)
    assert [d[2] for d in groups.defaults] == ["col:customers.deliverycityid"]
    assert report["join_defaults"] == 1 and report["ambiguous_default"] == []


def test_plain_naming_orients_an_edge_for_a_public_schema_catalog(
    tmp_path, monkeypatch
):
    tables = [
        table("cities", [("cityid", "cityid")]),
        table("customers", [("cityid", "cityid"), ("name", "name")]),
    ]
    fm = FieldMap.load(write_fm(tmp_path, tables=tables), "plain")
    rows = [
        {
            "schema_name": "public",
            "table_id": f"tbl:{name}",
            "table_name": name,
            "pk": pk,
            "column_id": f"col:{name}.{column}",
            "column_name": column,
        }
        for name, pk, columns in (
            ("cities", ["cityid"], ["cityid"]),
            ("customers", ["customerid"], ["cityid", "name"]),
        )
        for column in columns
    ]
    monkeypatch.setattr(bridge_fks, "_catalog_rows", lambda db: rows)
    monkeypatch.setattr(bridge_fks, "find_column_attribute_by_column_id", _attribute_of)
    merged = []
    report = resolve_bridge_fks(
        "db", fm, merge=lambda c, a: merged.append((c, a)) or True
    )
    assert merged == [("col:customers.cityid", "attr:cities.cityid")]
    assert report["written"] == 1
    assert report["unoriented"] == [] and report["unresolved"] == []
