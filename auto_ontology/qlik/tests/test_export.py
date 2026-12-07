# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Qlik export: overlay, vector check, refusals and the file it writes."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from auto_ontology.qlik import __main__ as qlik_main
from auto_ontology.qlik import export
from auto_ontology.qlik.export import (
    ExportRefused,
    content_sha256,
    export_ontology,
    master_items_section,
    missing_vectors,
    qlik_overlay,
    vector_counts,
    vector_ids,
)
from auto_ontology.qlik.tests.conftest import FM_TABLES, write_fm
from auto_ontology.server.model_interchange.schemas import (
    AutoOntologyModelDocument,
    ModelColumn,
    ModelColumnAttribute,
    ModelDatabase,
    ModelDataLayer,
    ModelSchema,
    ModelSemanticFk,
    ModelSemanticLayer,
    ModelSqlAttribute,
    ModelSqlAttributesBySource,
    ModelTable,
    ModelTerm,
)

SETTING_VARS = (
    "AOQ_QLIK_FIELD_MAP",
    "AOQ_SOURCE_NAMING",
    "AOQ_FK_SOURCE",
    "AOQ_QLIK_ATTRIBUTE_CANDIDATES",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in SETTING_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def qlik_env(monkeypatch, tmp_path):
    monkeypatch.setenv("AOQ_QLIK_FIELD_MAP", str(write_fm(tmp_path, FM_TABLES)))
    monkeypatch.setenv("AOQ_SOURCE_NAMING", "schema_prefixed")
    monkeypatch.setenv(
        "AOQ_QLIK_ATTRIBUTE_CANDIDATES", str(tmp_path / "candidates.jsonl")
    )


# --- native documents built from the schema models -------------------------------


def _column(table: str, name: str) -> ModelColumn:
    return ModelColumn(id=f"col:{table}.{name}", name=name)


def _data_layer() -> ModelDataLayer:
    cities = ModelTable(
        id="tbl:cities",
        name="cities",
        columns=[_column("cities", "cityid"), _column("cities", "cityname")],
    )
    customers = ModelTable(
        id="tbl:customers",
        name="customers",
        columns=[
            _column("customers", name)
            for name in (
                "customerid",
                "customername",
                "deliverycityid",
                "postalcityid",
                "creditlimit",
            )
        ],
    )
    return ModelDataLayer(
        databases=[
            ModelDatabase(
                id="db1",
                schemas=[
                    ModelSchema(
                        id="sch:application",
                        name="application",
                        database_name="wwi",
                        tables=[cities],
                    ),
                    ModelSchema(
                        id="sch:sales",
                        name="sales",
                        database_name="wwi",
                        tables=[customers],
                    ),
                ],
            )
        ]
    )


def _document(
    terms: list[ModelTerm] | None = None,
    fks: list[ModelSemanticFk] | None = None,
    sql_attributes: ModelSqlAttributesBySource | None = None,
) -> dict:
    layer = ModelSemanticLayer(
        terms=terms or [],
        semantic_fks=fks or [],
        sql_attributes=sql_attributes or ModelSqlAttributesBySource(),
    )
    return AutoOntologyModelDocument(
        data_layer=_data_layer(), semantic_layer=layer
    ).model_dump(mode="json")


def _term(term_id: str, attrs: list[tuple[str, str]]) -> ModelTerm:
    """A term with (attribute id, column id) attributes."""
    return ModelTerm(
        id=term_id,
        name=term_id,
        columns_attributes=[
            ModelColumnAttribute(id=attr_id, name=attr_id, column_id=column_id)
            for attr_id, column_id in attrs
        ],
    )


def doc_with_term(columns: list[str]) -> dict:
    attrs = [(f"attr:{c.split(':')[1]}", c) for c in columns]
    return _document(terms=[_term("term:customer_credit", attrs)])


def doc_with_fk(source_column: str, attribute_id: str) -> dict:
    city = _term("term:city", [(attribute_id, "col:cities.cityid")])
    fk = ModelSemanticFk(column_attribute_id=attribute_id, column_id=source_column)
    return _document(terms=[city], fks=[fk])


def doc_with_terms(term_ids: list[str], attrs: list[str]) -> dict:
    terms = [_term(term_id, []) for term_id in term_ids]
    terms[0].columns_attributes = [
        ModelColumnAttribute(id=a, name=a, column_id="col:customers.customername")
        for a in attrs
    ]
    return _document(terms=terms)


def doc_with_sql_attribute() -> dict:
    sql_attribute = ModelSqlAttribute(id="sa1", name="margin", term_id="t1")
    return _document(
        terms=[_term("t1", [])],
        sql_attributes=ModelSqlAttributesBySource(table=[sql_attribute]),
    )


DOC = _document(
    terms=[
        _term("term:city", [("attr:cities.cityid", "col:cities.cityid")]),
        _term(
            "term:customer",
            [
                ("attr:customers.customername", "col:customers.customername"),
                ("attr:customers.postalcityid", "col:customers.postalcityid"),
            ],
        ),
    ],
    fks=[
        ModelSemanticFk(
            column_attribute_id="attr:cities.cityid",
            column_id="col:customers.postalcityid",
        )
    ],
)


def ids_of(document: dict, qlik_ids: tuple[str, ...] = ()) -> dict[str, set[str]]:
    terms = document["semantic_layer"]["terms"]
    return {
        "Term": {t["id"] for t in terms},
        "ColumnAttribute": {a["id"] for t in terms for a in t["columns_attributes"]},
        "QlikAttribute": set(qlik_ids),
    }


def attributes_file(tmp_path: Path, accepted: list[dict] | None = None) -> Path:
    path = tmp_path / "attributes.json"
    path.write_text(json.dumps({"accepted": accepted or [], "rejected": []}))
    return path


def empty_attributes(tmp_path: Path) -> Path:
    return attributes_file(tmp_path)


def candidate(candidate_id: str = "qa1") -> dict:
    return {
        "id": candidate_id,
        "name": "Total quantity",
        "expression": "Sum([sales__orderlines_quantity])",
    }


# --- overlay ----------------------------------------------------------------------


def test_unmapped_term_is_listed(fm):
    overlay = qlik_overlay(doc_with_term(columns=["col:customers.creditlimit"]), fm, [])
    assert overlay["unmapped"]["terms"] == ["term:customer_credit"]
    assert "col:customers.creditlimit" in overlay["unmapped"]["columns"]


def test_mapped_term_is_not_listed(fm):
    overlay = qlik_overlay(
        doc_with_term(columns=["col:customers.customername"]), fm, []
    )
    assert overlay["unmapped"]["terms"] == []


def test_term_with_one_mapped_attribute_is_mapped(fm):
    document = doc_with_term(
        columns=["col:customers.creditlimit", "col:customers.customername"]
    )
    assert qlik_overlay(document, fm, [])["unmapped"]["terms"] == []


def test_tables_and_columns_carry_their_stems_and_fields(fm):
    overlay = qlik_overlay(DOC, fm, [])
    assert overlay["tables"] == {
        "tbl:cities": ["application__cities"],
        "tbl:customers": [
            "sales__customers",
            "sales__customers__via_postalcityid",
        ],
    }
    assert overlay["columns"]["col:customers.postalcityid"] == [
        {
            "stem": "sales__customers__via_postalcityid",
            "field": "deliverycityid__2",
            "role": "alias",
        }
    ]
    assert overlay["columns"]["col:customers.deliverycityid"][0] == {
        "stem": "sales__customers",
        "field": "deliverycityid__2",
        "role": "original",
    }
    assert "col:customers.creditlimit" not in overlay["columns"]
    assert "col:customers.creditlimit" in overlay["unmapped"]["columns"]


def test_plain_naming_maps_a_public_schema_catalog(tmp_path):
    from auto_ontology.qlik.fieldmap import FieldMap
    from auto_ontology.qlik.tests.conftest import table

    plain = FieldMap.load(
        write_fm(tmp_path, [table("customers", [("cust_name", "customername")])]),
        "plain",
    )
    document = doc_with_term(["col:customers.customername"])
    for schema in document["data_layer"]["databases"][0]["schemas"]:
        schema["name"] = "public"
    overlay = qlik_overlay(document, plain, [])
    assert overlay["tables"] == {"tbl:customers": ["customers"]}
    assert overlay["columns"]["col:customers.customername"] == [
        {"stem": "customers", "field": "cust_name", "role": "original"}
    ]
    assert overlay["unmapped"]["terms"] == []


def test_a_table_without_a_stem_is_unmapped(fm):
    document = _document()
    document["data_layer"]["databases"][0]["schemas"][0]["tables"][0]["name"] = "other"
    overlay = qlik_overlay(document, fm, [])
    assert "tbl:cities" not in overlay["tables"]
    assert overlay["unmapped"]["tables"] == ["tbl:cities"]


def test_association_names_the_shared_field(fm):
    overlay = qlik_overlay(
        doc_with_fk("col:customers.postalcityid", "attr:cities.cityid"), fm, []
    )
    assert overlay["associations"] == [
        {
            "column_id": "col:customers.postalcityid",
            "column_attribute_id": "attr:cities.cityid",
            "field": "deliverycityid__2",
        }
    ]


def test_association_without_a_shared_field_has_none(fm):
    overlay = qlik_overlay(
        doc_with_fk("col:customers.customername", "attr:cities.cityid"), fm, []
    )
    assert overlay["associations"][0]["field"] is None


def test_overlay_carries_the_accepted_attributes(fm):
    overlay = qlik_overlay(DOC, fm, [candidate("qa1")])
    assert overlay["qlik_attributes"] == [candidate("qa1")]


# --- vectors ----------------------------------------------------------------------


def test_missing_vectors_lists_each_label():
    document = doc_with_terms(["t1", "t2"], attrs=["a1", "a2"])
    ids = {"Term": {"t1"}, "ColumnAttribute": {"a1"}, "QlikAttribute": set()}
    assert missing_vectors(document, [candidate("qa1")], ids) == {
        "Term": ["t2"],
        "ColumnAttribute": ["a2"],
        "QlikAttribute": ["qa1"],
    }


def test_missing_vectors_is_empty_when_every_node_has_one():
    document = doc_with_terms(["t1", "t2"], attrs=["a1", "a2"])
    ids = {
        "Term": {"t1", "t2", "extra"},
        "ColumnAttribute": {"a1", "a2"},
        "QlikAttribute": {"qa1"},
    }
    assert missing_vectors(document, [candidate("qa1")], ids) == {}


def test_missing_vectors_treats_an_absent_label_as_empty():
    assert missing_vectors(doc_with_terms(["t1"], attrs=["a1"]), [], {}) == {
        "Term": ["t1"],
        "ColumnAttribute": ["a1"],
    }


def test_vector_counts_is_the_size_of_each_set():
    assert vector_counts({"Term": {"a", "b"}, "ColumnAttribute": {"c"}}) == {
        "ColumnAttribute": 1,
        "QlikAttribute": 0,
        "Term": 2,
    }


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.executed = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, query, params=None):
        self.executed.append((query, params))

    def fetchall(self):
        return self.rows


class FakeConnection:
    def __init__(self, cursor):
        self._cursor = cursor

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def cursor(self):
        return self._cursor


class FakeVdb:
    connection_string = "postgresql:///unused"
    schema_name = "vdb"
    collection_name = "semantic_layer"

    def __init__(self, exists=True):
        self.exists = exists

    def _table_exists(self):
        return self.exists


def test_vector_ids_groups_the_metadata_ids_by_label(monkeypatch):
    cursor = FakeCursor(
        [("Term", "t1"), ("Term", "t2"), ("ColumnAttribute", "a1"), (None, "x")]
    )
    monkeypatch.setattr(export, "get_semantic_vdb", lambda **kw: FakeVdb())
    monkeypatch.setattr(
        export.psycopg, "connect", lambda *a, **kw: FakeConnection(cursor)
    )
    assert vector_ids("wwi") == {"Term": {"t1", "t2"}, "ColumnAttribute": {"a1"}}
    assert cursor.executed[0][1] == ("wwi",)


def test_vector_ids_is_empty_without_the_table(monkeypatch):
    monkeypatch.setattr(export, "get_semantic_vdb", lambda **kw: FakeVdb(exists=False))
    assert vector_ids("wwi") == {}


# --- export_ontology --------------------------------------------------------------


def test_positive_counts_with_a_missing_vector_are_refused(
    qlik_env, fm, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        export,
        "_native_document",
        lambda db: doc_with_terms(["t1", "t2"], attrs=["a1", "a2"]),
    )
    monkeypatch.setattr(
        export,
        "vector_ids",
        lambda db: {"Term": {"t1"}, "ColumnAttribute": {"a1", "a2"}},
    )
    with pytest.raises(ExportRefused, match="missing_vectors") as refused:
        export_ontology("wwi", fm, empty_attributes(tmp_path), tmp_path / "o.json")
    assert json.loads(str(refused.value).split(" ", 1)[1]) == {"Term": 1}
    assert not (tmp_path / "o.json").exists()


def test_export_refuses_sql_attributes_in_qlik_mode(
    qlik_env, fm, tmp_path, monkeypatch
):
    monkeypatch.setattr(export, "_native_document", lambda db: doc_with_sql_attribute())
    monkeypatch.setattr(
        export, "vector_ids", lambda db: pytest.fail("sql_attributes comes first")
    )
    with pytest.raises(ExportRefused, match="sql_attributes"):
        export_ontology("wwi", fm, empty_attributes(tmp_path), tmp_path / "o.json")
    assert not (tmp_path / "o.json").exists()


def test_sql_attributes_pass_outside_qlik_mode(fm, tmp_path, monkeypatch):
    document = doc_with_sql_attribute()
    monkeypatch.setattr(export, "_native_document", lambda db: document)
    monkeypatch.setattr(export, "vector_ids", lambda db: ids_of(document))
    out = tmp_path / "o.json"
    export_ontology("wwi", fm, empty_attributes(tmp_path), out)
    assert out.exists()


def test_export_is_byte_stable(qlik_env, fm, tmp_path, monkeypatch):
    monkeypatch.setattr(export, "_native_document", lambda db: DOC)
    monkeypatch.setattr(export, "vector_ids", lambda db: ids_of(DOC))
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    export_ontology("wwi", fm, empty_attributes(tmp_path), a)
    export_ontology("wwi", fm, empty_attributes(tmp_path), b)
    assert a.read_bytes() == b.read_bytes()


def test_export_writes_the_document_overlay_and_counts(
    qlik_env, fm, tmp_path, monkeypatch
):
    monkeypatch.setattr(export, "_native_document", lambda db: DOC)
    monkeypatch.setattr(export, "vector_ids", lambda db: ids_of(DOC, qlik_ids=("qa1",)))
    out = tmp_path / "sub" / "o.json"
    summary = export_ontology(
        "wwi", fm, attributes_file(tmp_path, [candidate("qa1")]), out
    )
    written = json.loads(out.read_text())
    assert written["version"] == 1
    assert written["database_name"] == "wwi"
    assert written["field_map_sha256"] == fm.sha256
    assert written["auto_ontology"] == DOC
    assert written["qlik"]["qlik_attributes"] == [candidate("qa1")]
    assert written["vectors"] == {"ColumnAttribute": 3, "QlikAttribute": 1, "Term": 2}
    assert out.read_text() == json.dumps(written, sort_keys=True, indent=1)
    assert summary == {
        "terms": 2,
        "column_attributes": 3,
        "qlik_attributes": 1,
        "associations": 1,
        "unmapped_terms": 0,
        "vectors": {"ColumnAttribute": 3, "QlikAttribute": 1, "Term": 2},
    }


def test_a_missing_qlik_attribute_vector_is_refused(
    qlik_env, fm, tmp_path, monkeypatch
):
    monkeypatch.setattr(export, "_native_document", lambda db: DOC)
    monkeypatch.setattr(export, "vector_ids", lambda db: ids_of(DOC))
    with pytest.raises(ExportRefused, match="missing_vectors"):
        export_ontology(
            "wwi",
            fm,
            attributes_file(tmp_path, [candidate("qa1")]),
            tmp_path / "o.json",
        )


# --- CLI --------------------------------------------------------------------------


def _run_cli(tmp_path, capsys, summary):
    out = tmp_path / "o.json"
    code = qlik_main.main(
        [
            "export",
            "--database-name",
            "wwi",
            "--qlik-attributes",
            str(empty_attributes(tmp_path)),
            "--out",
            str(out),
        ]
    )
    return code, capsys.readouterr()


def test_cli_prints_the_summary(qlik_env, tmp_path, monkeypatch, capsys):
    summary = {"terms": 2, "vectors": {"Term": 2, "ColumnAttribute": 3}}
    seen = {}

    def fake(database_name, fmap, attributes, out, **kw):
        seen.update(database=database_name, sha=fmap.sha256, out=out)
        return summary

    monkeypatch.setattr(qlik_main, "export_ontology", fake)
    code, captured = _run_cli(tmp_path, capsys, summary)
    assert code == 0
    assert json.loads(captured.out) == summary
    assert seen["database"] == "wwi"
    assert len(seen["sha"]) == 64


@pytest.mark.parametrize("label", ["Term", "ColumnAttribute"])
def test_cli_fails_when_a_vector_count_is_zero(
    qlik_env, tmp_path, monkeypatch, capsys, label
):
    vectors = {"Term": 2, "ColumnAttribute": 3}
    vectors[label] = 0
    summary = {"terms": 2, "vectors": vectors}
    monkeypatch.setattr(qlik_main, "export_ontology", lambda *a, **kw: summary)
    code, captured = _run_cli(tmp_path, capsys, summary)
    assert code == 1
    assert json.loads(captured.out) == summary


def test_cli_reports_a_refusal(qlik_env, tmp_path, monkeypatch, capsys):
    def refuse(*args, **kw):
        raise ExportRefused('missing_vectors {"Term": ["t2"]}')

    monkeypatch.setattr(qlik_main, "export_ontology", refuse)
    code, captured = _run_cli(tmp_path, capsys, {})
    assert code == 1
    assert "missing_vectors" in captured.err
    assert captured.out == ""


def test_cli_needs_qlik_mode(tmp_path, capsys):
    code, captured = _run_cli(tmp_path, capsys, {})
    assert code == 2
    assert "AOQ_QLIK_FIELD_MAP" in captured.err


# --- export version 1 golden and version 2 -----------------------------------------

GOLDEN_V1 = Path(__file__).parent / "golden" / "export_v1.json"

MASTER_ITEMS = {
    "version": 1,
    "qlik_app_id": "app-1",
    "reload_time": "2026-12-01T10:00:00Z",
    "read_at": "2026-12-02T08:00:00Z",
    "measures": [
        {
            "id": "m1",
            "title": "Revenue",
            "expression": "Sum(x)",
            "fields": ["x"],
            "fields_error": None,
        }
    ],
    "dimensions": [{"id": "d1", "title": "City", "fields": ["city"]}],
}


def master_items_file(tmp_path: Path, document: dict | None = None) -> Path:
    path = tmp_path / "master_items.json"
    path.write_text(
        json.dumps(MASTER_ITEMS if document is None else document, indent=1),
        encoding="utf-8",
    )
    return path


def _patch_native(monkeypatch):
    monkeypatch.setattr(export, "_native_document", lambda db: DOC)
    monkeypatch.setattr(export, "vector_ids", lambda db: ids_of(DOC, qlik_ids=("qa1",)))


def _export_v2(fm, tmp_path, items: Path | None = None) -> Path:
    out = tmp_path / "v2.json"
    export_ontology(
        "wwi",
        fm,
        attributes_file(tmp_path, [candidate("qa1")]),
        out,
        master_items=items or master_items_file(tmp_path),
        app_id="wwi-app",
        qlik_app_id="app-1",
    )
    return out


def test_version_1_unchanged_without_options(qlik_env, fm, tmp_path, monkeypatch):
    _patch_native(monkeypatch)
    out = tmp_path / "o.json"
    export_ontology("wwi", fm, attributes_file(tmp_path, [candidate("qa1")]), out)
    assert out.read_bytes() == GOLDEN_V1.read_bytes()


def test_version_2_keys_and_origins(qlik_env, fm, tmp_path, monkeypatch):
    _patch_native(monkeypatch)
    written = json.loads(_export_v2(fm, tmp_path).read_text())
    assert set(written) == {
        "version",
        "database_name",
        "field_map_sha256",
        "auto_ontology",
        "qlik",
        "vectors",
        "app_id",
        "qlik_app_id",
        "reload_time",
        "master_items",
        "master_items_sha256",
        "content_sha256",
    }
    assert written["version"] == 2
    assert written["app_id"] == "wwi-app"
    assert written["qlik_app_id"] == "app-1"
    assert written["reload_time"] == "2026-12-01T10:00:00Z"
    assert set(written["master_items"]) == {"measures", "dimensions"}
    items = written["master_items"]
    assert items["measures"][0]["origin"] == "qlik_master_item"
    assert items["measures"][0]["fields"] == ["x"]
    assert items["measures"][0]["fields_error"] is None
    assert items["dimensions"][0]["origin"] == "qlik_master_item"
    assert [a["origin"] for a in written["qlik"]["qlik_attributes"]] == ["llm_proposed"]


def test_content_sha256_recomputes(qlik_env, fm, tmp_path, monkeypatch):
    _patch_native(monkeypatch)
    written = json.loads(_export_v2(fm, tmp_path).read_text())
    digest = written.pop("content_sha256")
    canonical = json.dumps(
        written, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    assert digest == hashlib.sha256(canonical).hexdigest()
    assert content_sha256(written) == digest


def test_master_items_sha256_is_the_file_bytes_hash(
    qlik_env, fm, tmp_path, monkeypatch
):
    _patch_native(monkeypatch)
    items = master_items_file(tmp_path)
    written = json.loads(_export_v2(fm, tmp_path, items).read_text())
    assert (
        written["master_items_sha256"] == hashlib.sha256(items.read_bytes()).hexdigest()
    )


def test_empty_master_items(qlik_env, fm, tmp_path, monkeypatch):
    _patch_native(monkeypatch)
    empty = dict(MASTER_ITEMS, measures=[], dimensions=[])
    written = json.loads(
        _export_v2(fm, tmp_path, master_items_file(tmp_path, empty)).read_text()
    )
    assert written["master_items"] == {"measures": [], "dimensions": []}


def _refused(fm, tmp_path, monkeypatch, code, **options):
    _patch_native(monkeypatch)
    out = tmp_path / "refused.json"
    with pytest.raises(ExportRefused, match=code):
        export_ontology(
            "wwi", fm, attributes_file(tmp_path, [candidate("qa1")]), out, **options
        )
    assert not out.exists()


@pytest.mark.parametrize(
    "options",
    [
        {"master_items": True},
        {"app_id": "wwi-app"},
        {"qlik_app_id": "app-1"},
        {"master_items": True, "app_id": "wwi-app"},
    ],
)
def test_partial_options_refused(qlik_env, fm, tmp_path, monkeypatch, options):
    if options.get("master_items"):
        options = dict(options, master_items=master_items_file(tmp_path))
    _refused(fm, tmp_path, monkeypatch, "master_items_options", **options)


def test_app_mismatch_refused(qlik_env, fm, tmp_path, monkeypatch):
    _refused(
        fm,
        tmp_path,
        monkeypatch,
        "master_items_app_mismatch",
        master_items=master_items_file(tmp_path),
        app_id="wwi-app",
        qlik_app_id="other-app",
    )


@pytest.mark.parametrize("version", [2, True, 1.0, "1", None])
def test_bad_version_refused(qlik_env, fm, tmp_path, monkeypatch, version):
    bad = master_items_file(tmp_path, dict(MASTER_ITEMS, version=version))
    _refused(
        fm,
        tmp_path,
        monkeypatch,
        "master_items_version",
        master_items=bad,
        app_id="wwi-app",
        qlik_app_id="app-1",
    )


@pytest.mark.parametrize("content", [None, "not json", "[1]"])
def test_unreadable_file_refused(qlik_env, fm, tmp_path, monkeypatch, content):
    path = tmp_path / "master_items.json"
    if content is not None:
        path.write_text(content)
    _refused(
        fm,
        tmp_path,
        monkeypatch,
        "master_items_unreadable",
        master_items=path,
        app_id="wwi-app",
        qlik_app_id="app-1",
    )


def test_master_items_section_returns_section_time_and_hash(tmp_path):
    path = master_items_file(tmp_path)
    section, reload_time, digest = master_items_section(path, "app-1")
    assert reload_time == "2026-12-01T10:00:00Z"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert section["dimensions"][0] == {
        "id": "d1",
        "title": "City",
        "fields": ["city"],
        "origin": "qlik_master_item",
    }


def test_cli_maps_options_refusal_to_status_1(qlik_env, tmp_path, capsys):
    code = qlik_main.main(
        [
            "export",
            "--database-name",
            "wwi",
            "--qlik-attributes",
            str(empty_attributes(tmp_path)),
            "--out",
            str(tmp_path / "o.json"),
            "--app-id",
            "wwi-app",
        ]
    )
    assert code == 1
    assert "refused: master_items_options" in capsys.readouterr().err


def _bad_items_refused(fm, tmp_path, monkeypatch, document):
    _refused(
        fm,
        tmp_path,
        monkeypatch,
        "master_items_unreadable",
        master_items=master_items_file(tmp_path, document),
        app_id="wwi-app",
        qlik_app_id="app-1",
    )


@pytest.mark.parametrize(
    "item",
    [
        {"title": "no id"},
        {"id": "", "title": "empty id"},
        {"id": 7, "title": "int id"},
        {"id": "m1", "title": "has origin", "origin": "llm_proposed"},
    ],
)
def test_bad_master_item_refused(qlik_env, fm, tmp_path, monkeypatch, item):
    _bad_items_refused(fm, tmp_path, monkeypatch, dict(MASTER_ITEMS, measures=[item]))


def test_duplicate_master_item_id_refused(qlik_env, fm, tmp_path, monkeypatch):
    twice = [{"id": "d1", "title": "City"}, {"id": "d1", "title": "Town"}]
    _bad_items_refused(fm, tmp_path, monkeypatch, dict(MASTER_ITEMS, dimensions=twice))


def test_lone_surrogate_refused_without_traceback(qlik_env, fm, tmp_path, monkeypatch):
    path = master_items_file(tmp_path)
    text = path.read_text(encoding="utf-8").replace('"Revenue"', '"Rev\\ud800"')
    path.write_text(text, encoding="utf-8")
    _refused(
        fm,
        tmp_path,
        monkeypatch,
        "master_items_unreadable",
        master_items=path,
        app_id="wwi-app",
        qlik_app_id="app-1",
    )


def test_content_sha256_refuses_an_unencodable_text():
    with pytest.raises(ExportRefused, match="export_unencodable"):
        export.content_sha256({"title": "Rev\ud800"})


def test_failed_write_leaves_the_old_file_and_no_temp(
    qlik_env, fm, tmp_path, monkeypatch
):
    _patch_native(monkeypatch)
    out = tmp_path / "o.json"
    out.write_text("old", encoding="utf-8")

    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(export.os, "replace", boom)
    with pytest.raises(OSError):
        export_ontology("wwi", fm, attributes_file(tmp_path, [candidate("qa1")]), out)
    assert out.read_text(encoding="utf-8") == "old"
    assert (
        sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".o.json")) == []
    )


def test_failed_flush_leaves_no_temp(tmp_path, monkeypatch):
    out = tmp_path / "o.json"
    out.write_text("old", encoding="utf-8")
    real = export.tempfile.NamedTemporaryFile

    class FailingClose:
        def __init__(self, *args, **kwargs):
            self._handle = real(*args, **kwargs)
            self.name = self._handle.name

        def write(self, text):
            return self._handle.write(text)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._handle.close()
            raise OSError("No space left on device")

    monkeypatch.setattr(export.tempfile, "NamedTemporaryFile", FailingClose)
    with pytest.raises(OSError):
        export._write_atomically(out, "new")
    assert out.read_text(encoding="utf-8") == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["o.json"]


def test_export_file_mode_follows_the_umask(qlik_env, fm, tmp_path, monkeypatch):
    _patch_native(monkeypatch)
    out = tmp_path / "o.json"
    export_ontology("wwi", fm, attributes_file(tmp_path, [candidate("qa1")]), out)
    umask = os.umask(0)
    os.umask(umask)
    assert out.stat().st_mode & 0o777 == 0o666 & ~umask


def test_deeply_nested_master_items_refused(qlik_env, fm, tmp_path, monkeypatch):
    path = tmp_path / "master_items.json"
    path.write_text("[" * 100000 + "]" * 100000, encoding="utf-8")
    _refused(
        fm,
        tmp_path,
        monkeypatch,
        "master_items_unreadable",
        master_items=path,
        app_id="wwi-app",
        qlik_app_id="app-1",
    )
