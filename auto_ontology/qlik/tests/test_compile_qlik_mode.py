# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qlik mode in the compilation: guards, FK source, attribute routing, records.

No Postgres and no network: every stage function is replaced by a recorder.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pandas as pd
import pytest

from auto_ontology.catalog import extract
from auto_ontology.qlik import guards
from auto_ontology.qlik.guards import QlikAttributeFailures, QueryHistoryPresent
from auto_ontology.qlik.settings import QlikConfigError
from auto_ontology.qlik.tests.conftest import FM_TABLES, write_fm
from auto_ontology.semantic import compile as semantic_compile
from auto_ontology.semantic import pipeline, visit_enter
from auto_ontology.semantic.models import ProcessTableResult

SETTING_VARS = (
    "AOQ_QLIK_FIELD_MAP",
    "AOQ_SOURCE_NAMING",
    "AOQ_FK_SOURCE",
    "AOQ_QLIK_ATTRIBUTE_CANDIDATES",
    "ENABLE_TABLE_SQL_ATTRIBUTES",
)
SUMMARY = MagicMock()


class QlikEnv:
    def __init__(self, candidates):
        self.candidates = candidates


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in SETTING_VARS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def qlik_env(monkeypatch, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    candidates = out / "candidates.jsonl"
    monkeypatch.setenv("AOQ_QLIK_FIELD_MAP", str(write_fm(tmp_path, FM_TABLES)))
    monkeypatch.setenv("AOQ_SOURCE_NAMING", "schema_prefixed")
    monkeypatch.setenv("AOQ_QLIK_ATTRIBUTE_CANDIDATES", str(candidates))
    monkeypatch.setenv("ENABLE_TABLE_SQL_ATTRIBUTES", "1")
    monkeypatch.setattr(guards, "count_ingested_queries", lambda db: 0)
    return QlikEnv(candidates)


class Stages:
    def __init__(self):
        self.calls: list[str] = []


@pytest.fixture
def stages(monkeypatch):
    rec = Stages()

    def stub(name, value=0):
        def fn(*args, **kwargs):
            rec.calls.append(name)
            return value

        return fn

    for name, value in [
        ("compile_semantic_layer", 1),
        ("resolve_term_families", 0),
        ("resolve_semantic_fks", 0),
        ("attach_unmatched_fk_columns", 0),
        ("build_bridge_tables_sql_attributes", 0),
        ("describe_column_attributes", 0),
    ]:
        monkeypatch.setattr(semantic_compile, name, stub(name, value))
    monkeypatch.setattr(
        semantic_compile,
        "resolve_bridge_fks",
        stub(
            "resolve_bridge_fks",
            {
                "written": 2,
                "unoriented": [],
                "unresolved": [],
                "join_defaults": 1,
                "ambiguous_default": [],
            },
        ),
    )
    monkeypatch.setattr(
        "auto_ontology.semantic.sql_attribute_suggester.suggest_sql_attributes",
        stub("suggest_sql_attributes"),
    )
    monkeypatch.setattr(semantic_compile, "load_domain_summary", lambda db: MagicMock())
    monkeypatch.setattr(
        semantic_compile, "build_semantic_embedder", lambda *a, **k: MagicMock()
    )
    monkeypatch.setattr(semantic_compile, "is_cancelled", lambda: False)
    monkeypatch.setattr(
        semantic_compile, "fetch_fallback_term_names_for_database", lambda db: []
    )
    return rec


def run_semantic_compilation(database_name):
    return semantic_compile.run_semantic_compilation(
        database_name, domain_summary=SUMMARY
    )


# --- ingestion ---------------------------------------------------------------


class FakeConnector:
    database_name = "wwi"

    def __init__(self, get_queries):
        self.get_queries = get_queries
        self.table_filter = None

    def get_tables(self):
        return pd.DataFrame({"table_schema": ["sales"], "table_name": ["orders"]})

    def get_columns(self):
        return pd.DataFrame(
            {
                "table_schema": ["sales"],
                "table_name": ["orders"],
                "column_name": ["orderid"],
            }
        )

    def get_views(self):
        return pd.DataFrame()

    def get_pks(self):
        return pd.DataFrame()

    def get_fks(self):
        return pd.DataFrame()


def boom(*args, **kwargs):
    raise AssertionError("must not be called")


QUERIES = pd.DataFrame({"end_time": ["2026-01-01"], "query_text": ["select 1"]})


def test_qlik_mode_never_reads_query_history(qlik_env):
    connector = FakeConnector(get_queries=boom)
    *_, queries, _, _ = extract.create_dataframe(connector)
    assert queries.empty and list(queries.columns) == ["end_time", "query_text"]


def test_upstream_ingestion_still_reads_query_history():
    connector = FakeConnector(get_queries=lambda: QUERIES)
    assert extract.create_dataframe(connector)[3] is QUERIES


# --- attribute failures ------------------------------------------------------


@pytest.fixture
def one_table(monkeypatch):
    table = {"id": "t1", "name": "orderlines", "schema_name": "sales"}
    monkeypatch.setattr(pipeline, "reset_sampling_breaker", lambda db: None)
    monkeypatch.setattr(pipeline, "fetch_all_tables_without_term", lambda db: [table])
    monkeypatch.setattr(
        pipeline, "fetch_table_context", lambda tid: {"columns": [{"name": "quantity"}]}
    )
    monkeypatch.setattr(pipeline, "is_distinct_value_probing_enabled", lambda: False)
    monkeypatch.setattr(pipeline, "is_semantic_fk_db_query_prevented", lambda: True)
    monkeypatch.setattr(pipeline, "is_cancelled", lambda: False)


def table_result(**fields):
    return lambda *args, **kwargs: ProcessTableResult(**fields)


def test_failed_attribute_term_fails_the_build(qlik_env, one_table, monkeypatch):
    monkeypatch.setattr(
        pipeline, "process_table", table_result(sql_attr_failed_terms=["Order line"])
    )
    with pytest.raises(QlikAttributeFailures, match="1"):
        pipeline.compile_semantic_layer("wwi", domain_summary=SUMMARY, embedder=None)
    failures = qlik_env.candidates.parent / "attribute_failures.json"
    assert json.loads(failures.read_text()) == {"sales.orderlines": ["Order line"]}


def test_attribute_failure_wins_over_a_failed_table(qlik_env, monkeypatch):
    tables = [
        {"id": "t1", "name": "orderlines", "schema_name": "sales"},
        {"id": "t2", "name": "invoices", "schema_name": "sales"},
    ]
    monkeypatch.setattr(pipeline, "reset_sampling_breaker", lambda db: None)
    monkeypatch.setattr(pipeline, "fetch_all_tables_without_term", lambda db: tables)
    monkeypatch.setattr(
        pipeline, "fetch_table_context", lambda tid: {"columns": [{"name": "q"}]}
    )
    monkeypatch.setattr(pipeline, "is_distinct_value_probing_enabled", lambda: False)
    monkeypatch.setattr(pipeline, "is_semantic_fk_db_query_prevented", lambda: True)
    monkeypatch.setattr(pipeline, "is_cancelled", lambda: False)

    def process(table, *args, **kwargs):
        if table["name"] == "invoices":
            raise RuntimeError("table failed")
        return ProcessTableResult(sql_attr_failed_terms=["Order line"])

    monkeypatch.setattr(pipeline, "process_table", process)
    with pytest.raises(QlikAttributeFailures, match="sales.invoices"):
        pipeline.compile_semantic_layer("wwi", domain_summary=SUMMARY, embedder=None)
    failures = qlik_env.candidates.parent / "attribute_failures.json"
    assert json.loads(failures.read_text()) == {"sales.orderlines": ["Order line"]}


def test_mixed_outcomes_stop_before_later_stages(qlik_env, stages, monkeypatch):
    def lost(*args, **kwargs):
        stages.calls.append("compile_semantic_layer")
        raise QlikAttributeFailures("1 table(s) lost an attribute call")

    monkeypatch.setattr(semantic_compile, "compile_semantic_layer", lost)
    with pytest.raises(QlikAttributeFailures):
        run_semantic_compilation("wwi")
    assert stages.calls == ["compile_semantic_layer"]


def test_upstream_failed_table_still_raises_table_error(one_table, monkeypatch):
    def process(*args, **kwargs):
        raise RuntimeError("table failed")

    monkeypatch.setattr(pipeline, "process_table", process)
    with pytest.raises(pipeline.TableCompilationError):
        pipeline.compile_semantic_layer("wwi", domain_summary=SUMMARY, embedder=None)


def test_no_proposal_is_not_a_failure(qlik_env, one_table, monkeypatch):
    monkeypatch.setattr(pipeline, "process_table", table_result())
    assert (
        pipeline.compile_semantic_layer("wwi", domain_summary=SUMMARY, embedder=None)
        == 1
    )
    assert not (qlik_env.candidates.parent / "attribute_failures.json").exists()


def test_upstream_failed_term_only_logs(one_table, monkeypatch, tmp_path):
    monkeypatch.setattr(
        pipeline, "process_table", table_result(sql_attr_failed_terms=["Order line"])
    )
    assert (
        pipeline.compile_semantic_layer("wwi", domain_summary=SUMMARY, embedder=None)
        == 1
    )


# --- the stages ---------------------------------------------------------------


def test_query_history_stops_build(qlik_env, stages, monkeypatch):
    monkeypatch.setattr(guards, "count_ingested_queries", lambda db: 3)
    with pytest.raises(QueryHistoryPresent, match="3"):
        run_semantic_compilation("wwi")
    assert stages.calls == []


def test_qlik_mode_requires_table_extraction(qlik_env, stages, monkeypatch):
    monkeypatch.delenv("ENABLE_TABLE_SQL_ATTRIBUTES", raising=False)
    with pytest.raises(QlikConfigError, match="ENABLE_TABLE_SQL_ATTRIBUTES"):
        run_semantic_compilation("wwi")
    assert stages.calls == []


def test_qlik_mode_stage_list(qlik_env, stages):
    qlik_env.candidates.write_text('{"id": "a"}\n{"id": "b"}\n')
    run_semantic_compilation("wwi")
    assert stages.calls == [
        "compile_semantic_layer",
        "resolve_term_families",
        "resolve_bridge_fks",
        "attach_unmatched_fk_columns",
        "describe_column_attributes",
    ]
    record = json.loads((qlik_env.candidates.parent / "stages.json").read_text())
    assert record == {
        "fk_source": "bridge",
        "fk_report": {
            "written": 2,
            "unoriented": [],
            "unresolved": [],
            "join_defaults": 1,
            "ambiguous_default": [],
        },
        "query_history": 0,
        "suggest_sql_attributes": "no_input",
        "build_bridge_tables_sql_attributes": "disabled",
        "qlik_candidates": 2,
    }


def test_auto_ontology_fk_source_keeps_inference(qlik_env, stages, monkeypatch):
    monkeypatch.setenv("AOQ_FK_SOURCE", "auto_ontology")
    run_semantic_compilation("wwi")
    assert "resolve_semantic_fks" in stages.calls
    assert "resolve_bridge_fks" not in stages.calls
    record = json.loads((qlik_env.candidates.parent / "stages.json").read_text())
    assert record["fk_source"] == "auto_ontology"
    assert record["qlik_candidates"] == 0


def test_upstream_mode_unchanged(stages):
    run_semantic_compilation("wwi")
    assert stages.calls == [
        "compile_semantic_layer",
        "resolve_term_families",
        "resolve_semantic_fks",
        "attach_unmatched_fk_columns",
        "suggest_sql_attributes",
        "build_bridge_tables_sql_attributes",
        "describe_column_attributes",
    ]


# --- attribute routing --------------------------------------------------------

TABLE = {"id": "t1", "name": "orderlines"}
COLUMNS = [{"name": "quantity"}, {"name": "unitprice"}]
TERM = {"id": "term-1", "name": "Order Line", "description": "A line."}


def test_table_extraction_routes_to_qlik(qlik_env, monkeypatch):
    seen = {}

    def fake(table, columns, schema, term, *, database_name, fmap, sink):
        seen.update(database_name=database_name, fmap=fmap, sink=sink)
        return ["Revenue"]

    monkeypatch.setattr(visit_enter, "create_sql_attribute", boom)
    monkeypatch.setattr(visit_enter, "extract_sql_attributes", boom)
    monkeypatch.setattr(visit_enter, "propose_qlik_attributes", fake)
    result = visit_enter._extract_sql_attributes_for_table(
        TABLE, COLUMNS, "sales", TERM, "wwi"
    )
    assert result == ["Revenue"]
    assert seen["database_name"] == "wwi"
    assert seen["sink"].path == qlik_env.candidates
    # The same sink serves every table thread: the lock must be shared.
    visit_enter._extract_sql_attributes_for_table(TABLE, COLUMNS, "sales", TERM, "wwi")
    assert guards.candidate_sink(qlik_env.candidates) is seen["sink"]


def test_upstream_table_extraction_unchanged(monkeypatch):
    monkeypatch.setattr(visit_enter, "propose_qlik_attributes", boom)
    monkeypatch.setattr(visit_enter, "extract_sql_attributes", lambda *a: [])
    assert (
        visit_enter._extract_sql_attributes_for_table(
            TABLE, COLUMNS, "sales", TERM, "wwi"
        )
        == []
    )


def test_count_ingested_queries_sql_and_result(monkeypatch):
    seen = []

    class Store:
        def query_read(self, statement):
            seen.append(statement)
            return [{"n": 4}]

    monkeypatch.setattr(guards, "store", lambda: Store())
    assert guards.count_ingested_queries("wwi") == 4
    from sqlalchemy.dialects import postgresql

    sql = str(seen[0].compile(dialect=postgresql.dialect())).lower()
    assert "sql_query__table" in sql and "catalog_database" in sql
    assert "sql_attribute__sql" not in sql  # owned statements are not excluded
