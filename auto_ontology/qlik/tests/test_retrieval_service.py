# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The retrieval service, with a fake search and fake vector reads."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from auto_ontology.qlik import __main__ as qlik_main
from auto_ontology.qlik.retrieval import service
from auto_ontology.qlik.retrieval.app_map import AppMap, UnknownApp
from auto_ontology.qlik.retrieval.names import FrozenInputMismatch, QlikNames
from auto_ontology.qlik.retrieval.search import SearchResult
from auto_ontology.qlik.tests.conftest import table, write_fm

DB = "wideworldimporters"
GOLDEN = "app-golden"
REPLICA = "app-replica"
OTHER = "app-other"
VECTORS = {"ColumnAttribute": 2, "QlikAttribute": 1, "Term": 3}

TABLES = [
    table("sales__orders", [("OrderID", "orderid")]),
    table("sales__customers", [("CustomerID", "customerid")]),
]


def build_names(tmp_path: Path) -> QlikNames:
    fm_path = write_fm(tmp_path, tables=TABLES)
    onto = tmp_path / "ontology.json"
    onto.write_text(
        json.dumps(
            {
                "version": 1,
                "database_name": DB,
                "field_map_sha256": hashlib.sha256(fm_path.read_bytes()).hexdigest(),
                "vectors": VECTORS,
            }
        )
    )
    acc = tmp_path / "accepted.json"
    acc.write_text(json.dumps({"accepted": [], "rejected": []}))
    return QlikNames.load(onto, fm_path, acc, "schema_prefixed")


def write_app_map(tmp_path: Path) -> Path:
    path = tmp_path / "app_map.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "apps": {
                    GOLDEN: {"database_name": DB, "role": "golden", "name": "g"},
                    REPLICA: {"database_name": DB, "role": "replica", "name": "r"},
                    OTHER: {"database_name": "other", "role": "golden", "name": "o"},
                },
            }
        )
    )
    return path


class FakeSearch:
    def __init__(self, result: SearchResult | None = None, raises=None, pause=0.0):
        self.calls: list[tuple] = []
        self.result = result or SearchResult(
            text="Found: Orders",
            known_tables=["sales__orders", "sales__customers"],
            ignored_known_tables=["bogus"],
            shown_in_full=["sales__orders"],
            dropped={"table_without_stem": 1},
            association_pairs=[["sales__orders", "sales__customers"]],
            rendered_items=[
                {"item_id": "qa:1", "kind": "qlik_attribute"},
                {"item_id": "term:orders", "kind": "term"},
            ],
        )
        self.raises = raises
        self.pause = pause
        self.active = 0
        self.overlap = False

    def __call__(self, database_name, question, known_tables, names):
        self.calls.append((database_name, question, list(known_tables), names))
        self.active += 1
        if self.active > 1:
            self.overlap = True
        try:
            if self.pause:
                time.sleep(self.pause)
            if self.raises:
                raise self.raises
            return self.result
        finally:
            self.active -= 1


@pytest.fixture
def names(tmp_path) -> QlikNames:
    return build_names(tmp_path)


@pytest.fixture
def call_log(tmp_path) -> Path:
    return tmp_path / "retrieval" / "calls.jsonl"


def make_client(tmp_path, names, call_log, search, digest="abc") -> TestClient:
    app = service.create_app(
        database_name=DB,
        names=names,
        app_map=AppMap.load(write_app_map(tmp_path)),
        call_log=call_log,
        vector_digest=digest,
        search=search,
    )
    return TestClient(app)


def log_lines(call_log: Path) -> list[dict]:
    return [json.loads(x) for x in call_log.read_text().splitlines() if x.strip()]


def body(app_id=GOLDEN, question="q", known=None) -> dict:
    return {"appId": app_id, "question": question, "knownTables": known or []}


def test_search_forwards_the_call_and_returns_the_token(tmp_path, names, call_log):
    search = FakeSearch()
    client = make_client(tmp_path, names, call_log, search)
    response = client.post("/v1/search", json=body(question="q", known=["a"]))
    assert response.status_code == 200
    assert search.calls == [(DB, "q", ["a"], names)]
    payload = response.json()
    assert payload == {
        "text": "Found: Orders",
        "knownTables": search.result.known_tables,
        "ignoredKnownTables": ["bogus"],
        "dropped": {"table_without_stem": 1},
    }
    line = log_lines(call_log)[0]
    assert line["status"] == "ok"
    assert line["returned_known_tables"] == search.result.known_tables
    assert line["shown_in_full"] == ["sales__orders"]
    assert line["association_pairs"] == [["sales__orders", "sales__customers"]]


def test_replica_app_is_served_too(tmp_path, names, call_log):
    client = make_client(tmp_path, names, call_log, FakeSearch())
    assert client.post("/v1/search", json=body(app_id=REPLICA)).status_code == 200


def test_unknown_app_is_refused(tmp_path, names, call_log):
    search = FakeSearch()
    client = make_client(tmp_path, names, call_log, search)
    response = client.post("/v1/search", json=body(app_id="nope"))
    assert response.status_code == 404
    assert response.json() == {"error": "unknown_app"}
    assert search.calls == []
    assert log_lines(call_log)[0]["status"] == "unknown_app"


def test_app_of_another_database_is_refused(tmp_path, names, call_log):
    search = FakeSearch()
    client = make_client(tmp_path, names, call_log, search)
    response = client.post("/v1/search", json=body(app_id=OTHER))
    assert response.status_code == 409
    assert response.json() == {"error": "app_not_served"}
    assert search.calls == []
    assert log_lines(call_log)[0]["status"] == "app_not_served"


@pytest.mark.parametrize(
    "payload",
    [
        {"appId": GOLDEN, "question": "", "knownTables": []},
        {"appId": GOLDEN, "question": "   ", "knownTables": []},
        {"appId": GOLDEN, "knownTables": []},
        {"appId": GOLDEN, "question": 7, "knownTables": []},
        {"appId": GOLDEN, "question": "q", "knownTables": "a"},
        {"appId": GOLDEN, "question": "q", "knownTables": ["a", 2]},
        {"appId": GOLDEN, "question": "q", "knownTables": None},
        {"appId": 3, "question": "q", "knownTables": []},
        {"question": "q", "knownTables": []},
        ["not", "an", "object"],
    ],
)
def test_bad_request_is_refused(tmp_path, names, call_log, payload):
    search = FakeSearch()
    client = make_client(tmp_path, names, call_log, search)
    response = client.post("/v1/search", json=payload)
    assert response.status_code == 422
    assert response.json() == {"error": "bad_request"}
    assert search.calls == []
    assert log_lines(call_log)[0]["status"] == "bad_request"


def test_body_that_is_not_json_is_a_bad_request(tmp_path, names, call_log):
    client = make_client(tmp_path, names, call_log, FakeSearch())
    response = client.post(
        "/v1/search", content=b"{nope", headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    assert response.json() == {"error": "bad_request"}


def test_search_failure_hides_the_exception_text(tmp_path, names, call_log):
    search = FakeSearch(raises=RuntimeError("secret detail"))
    client = make_client(tmp_path, names, call_log, search)
    response = client.post("/v1/search", json=body())
    assert response.status_code == 500
    assert response.json() == {"error": "search_failed"}
    assert "secret detail" not in response.text
    assert log_lines(call_log)[0]["status"] == "search_failed"
    assert "secret detail" not in call_log.read_text()


def test_start_refuses_vector_counts_that_differ_from_the_ontology(tmp_path, names):
    counts = lambda _db: {"ColumnAttribute": 2, "QlikAttribute": 1, "Term": 2}  # noqa: E731
    with pytest.raises(FrozenInputMismatch, match="vector"):
        service.check_start(DB, names, counts=counts, digest="d", expected_digest=None)


def test_start_accepts_matching_counts_and_ignores_zero_labels(tmp_path, names):
    counts = lambda _db: {**VECTORS, "SqlAttribute": 0}  # noqa: E731
    service.check_start(DB, names, counts=counts, digest="d", expected_digest=None)
    service.check_start(DB, names, counts=counts, digest="d", expected_digest="d")


def test_start_refuses_another_vector_digest(tmp_path, names):
    with pytest.raises(FrozenInputMismatch, match="digest"):
        service.check_start(
            DB,
            names,
            counts=lambda _db: dict(VECTORS),
            digest="d1",
            expected_digest="d2",
        )


def row(label, node_id, meta=None, content="c", embedding="[1,2]"):
    return (label, {"id": node_id, **(meta or {})}, content, embedding)


def test_vector_digest_changes_with_metadata_only():
    rows = [
        row("QlikAttribute", "q1", {"expression": "Sum(a)"}),
        row("Term", "t1"),
    ]
    changed = [
        row("QlikAttribute", "q1", {"expression": "Sum(b)"}),
        row("Term", "t1"),
    ]
    base = service.vector_digest(DB, rows=lambda _db: rows)
    assert base == service.vector_digest(DB, rows=lambda _db: list(reversed(rows)))
    assert base != service.vector_digest(DB, rows=lambda _db: changed)
    # key order in the metadata does not matter
    reordered = [
        ("QlikAttribute", {"expression": "Sum(a)", "id": "q1"}, "c", "[1,2]"),
        row("Term", "t1"),
    ]
    assert base == service.vector_digest(DB, rows=lambda _db: reordered)


def test_vector_digest_changes_with_content_and_embedding():
    rows = [row("Term", "t1")]
    base = service.vector_digest(DB, rows=lambda _db: rows)
    assert base != service.vector_digest(
        DB, rows=lambda _db: [row("Term", "t1", content="d")]
    )
    assert base != service.vector_digest(
        DB, rows=lambda _db: [row("Term", "t1", embedding="[1,3]")]
    )
    assert len(base) == 64


def test_healthz_reports_the_digest(tmp_path, names, call_log):
    client = make_client(tmp_path, names, call_log, FakeSearch(), digest="dd")
    response = client.get("/healthz")
    assert response.status_code == 200
    assert response.json() == {
        "database_name": DB,
        "ontology_sha256": names.ontology_sha256,
        "field_map_sha256": names.field_map_sha256,
        "vectors": VECTORS,
        "vector_digest": "dd",
        "free_text_source_names": 0,
    }


def test_call_log_records_one_line_per_call_without_the_question_text(
    tmp_path, names, call_log
):
    client = make_client(tmp_path, names, call_log, FakeSearch())
    client.post("/v1/search", json=body(question="q", known=["a"]))
    client.post("/v1/search", json=body(question="q", known=["a"]))
    lines = log_lines(call_log)
    assert len(lines) == 2
    raw = call_log.read_text()
    assert '"q"' not in raw
    first = lines[0]
    assert first["question_sha256"] == hashlib.sha256(b"q").hexdigest()
    assert first["app_id"] == GOLDEN
    assert first["known_tables"] == ["a"]
    assert first["ignored_known_tables"] == ["bogus"]
    assert first["dropped"] == {"table_without_stem": 1}
    assert isinstance(first["duration_s"], float)
    assert first["time"]
    assert set(first) == {
        "time",
        "app_id",
        "question_sha256",
        "known_tables",
        "ignored_known_tables",
        "returned_known_tables",
        "shown_in_full",
        "dropped",
        "association_pairs",
        "rendered_items",
        "status",
        "duration_s",
    }


def test_call_log_has_rendered_items(tmp_path, names, call_log):
    search = FakeSearch()
    client = make_client(tmp_path, names, call_log, search)
    assert client.post("/v1/search", json=body()).status_code == 200
    assert client.post("/v1/search", json=body(app_id="nope")).status_code == 404
    assert client.post("/v1/search", json={"appId": GOLDEN}).status_code == 422
    ok, unknown, bad = log_lines(call_log)
    assert ok["rendered_items"] == search.result.rendered_items
    assert ok["rendered_items"] == [
        {"item_id": "qa:1", "kind": "qlik_attribute"},
        {"item_id": "term:orders", "kind": "term"},
    ]
    assert unknown["rendered_items"] == []
    assert bad["rendered_items"] == []


def test_failed_search_logs_no_rendered_items(tmp_path, names, call_log):
    client = make_client(
        tmp_path, names, call_log, FakeSearch(raises=RuntimeError("boom"))
    )
    assert client.post("/v1/search", json=body()).status_code == 500
    assert log_lines(call_log)[0]["rendered_items"] == []


def test_calls_are_serialized(tmp_path, names, call_log):
    search = FakeSearch(pause=0.05)
    client = make_client(tmp_path, names, call_log, search)
    codes: list[int] = []

    def call():
        codes.append(client.post("/v1/search", json=body()).status_code)

    threads = [threading.Thread(target=call) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert codes == [200, 200]
    assert len(search.calls) == 2
    assert search.overlap is False


def test_app_map_reads_the_file_once_and_refuses_unknown_ids(tmp_path):
    path = write_app_map(tmp_path)
    app_map = AppMap.load(path)
    path.unlink()
    assert app_map.lookup(GOLDEN) == DB
    with pytest.raises(UnknownApp):
        app_map.lookup("nope")


def test_app_map_refuses_a_bad_file(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"version": 2, "apps": {}}))
    with pytest.raises(FrozenInputMismatch):
        AppMap.load(path)
    path.write_text(json.dumps({"version": 1, "apps": {"a": {"role": "golden"}}}))
    with pytest.raises(FrozenInputMismatch):
        AppMap.load(path)


# ---- the serve command ----------------------------------------------------


def serve_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "serve",
        "--database-name",
        DB,
        "--ontology",
        str(tmp_path / "ontology.json"),
        "--qlik-attributes",
        str(tmp_path / "accepted.json"),
        "--field-map",
        str(tmp_path / "field_map.json"),
        "--naming",
        "schema_prefixed",
        "--app-map",
        str(write_app_map(tmp_path)),
        "--call-log",
        str(tmp_path / "retrieval" / "calls.jsonl"),
        *extra,
    ]


@pytest.fixture
def serve_env(tmp_path, names, monkeypatch):
    """`names` has written the three input files. Fake the vector reads."""
    monkeypatch.setattr(service, "default_counts", lambda _db: dict(VECTORS))
    monkeypatch.setattr(service, "default_rows", lambda _db: [row("Term", "t1")])
    monkeypatch.setattr(service, "default_load_tables", lambda _db: lambda _p: {})
    ran: list[dict] = []
    import uvicorn

    monkeypatch.setattr(
        uvicorn, "run", lambda app, **kwargs: ran.append({"app": app, **kwargs})
    )
    return ran


def test_serve_binds_loopback_only(tmp_path, serve_env):
    assert qlik_main.main(serve_argv(tmp_path)) == 0
    assert len(serve_env) == 1
    assert serve_env[0]["host"] == "127.0.0.1"
    assert serve_env[0]["port"] == 3011


def test_serve_port_option(tmp_path, serve_env):
    assert qlik_main.main(serve_argv(tmp_path, "--port", "3055")) == 0
    assert serve_env[0]["port"] == 3055


def test_serve_does_not_run_on_another_vector_digest(tmp_path, serve_env, capsys):
    code = qlik_main.main(serve_argv(tmp_path, "--vector-digest", "0" * 64))
    assert code == 1
    assert serve_env == []
    assert "digest" in capsys.readouterr().err


def test_serve_does_not_run_on_other_vector_counts(
    tmp_path, serve_env, monkeypatch, capsys
):
    monkeypatch.setattr(service, "default_counts", lambda _db: {"Term": 1})
    assert qlik_main.main(serve_argv(tmp_path)) == 1
    assert serve_env == []


def test_serve_accepts_the_recorded_digest(tmp_path, serve_env):
    digest = service.vector_digest(DB, rows=lambda _db: [row("Term", "t1")])
    assert qlik_main.main(serve_argv(tmp_path, "--vector-digest", digest)) == 0
    assert len(serve_env) == 1


# ---- the free-text lint (ruling R-14) -------------------------------------

LINT_TABLES = [
    table(
        "sales__orders",
        [("OrderID", "orderid"), ("sales__orders_total", "total")],
    ),
]


def lint_names(tmp_path: Path, description: str) -> QlikNames:
    fm_path = write_fm(tmp_path, tables=LINT_TABLES)
    onto = tmp_path / "ontology.json"
    onto.write_text(
        json.dumps(
            {
                "version": 1,
                "database_name": DB,
                "field_map_sha256": hashlib.sha256(fm_path.read_bytes()).hexdigest(),
                "vectors": VECTORS,
            }
        )
    )
    acc = tmp_path / "accepted.json"
    acc.write_text(
        json.dumps(
            {
                "accepted": [{"id": "attr:1", "name": "n", "description": description}],
                "rejected": [],
            }
        )
    )
    return QlikNames.load(onto, fm_path, acc, "schema_prefixed")


def catalog_of(column_description: str, samples=None):
    tables = {
        "t1": {
            "id": "t1",
            "name": "orders",
            "schema_name": "sales",
            "description": "One row per sale.",
            "columns": [
                {
                    "name": "total",
                    "description": column_description,
                    "sample_values": samples or [],
                },
                {"name": "orderid", "description": "The OrderID of the sale."},
            ],
        }
    }
    seen: list = []

    def load(pairs):
        seen.append(list(pairs))
        return tables

    return load, seen


def test_lint_counts_one_description_that_names_a_source_column(tmp_path):
    names = lint_names(tmp_path, "A plain description.")
    load, seen = catalog_of("The Total of the sale, before tax.")
    assert service.free_text_source_names(DB, names, load_tables=load) == 1
    assert seen == [[("sales", "orders")]]


def test_lint_skips_names_that_are_also_qlik_fields(tmp_path):
    # `orderid` is the source of the Qlik field `OrderID`: not counted.
    names = lint_names(tmp_path, "Counts each OrderID once.")
    load, _ = catalog_of("No source name here.")
    assert service.free_text_source_names(DB, names, load_tables=load) == 0


def test_lint_counts_samples_and_attribute_descriptions_as_whole_words(tmp_path):
    names = lint_names(tmp_path, "Sum of TOTAL over orders; totals do not count.")
    load, _ = catalog_of("Nothing.", samples=["total", "subtotal"])
    # attribute: TOTAL, orders (the source table); sample: total.
    assert service.free_text_source_names(DB, names, load_tables=load) == 3


def test_healthz_reports_the_free_text_count(tmp_path, names, call_log):
    app = service.create_app(
        database_name=DB,
        names=names,
        app_map=AppMap.load(write_app_map(tmp_path)),
        call_log=call_log,
        vector_digest="abc",
        search=FakeSearch(),
        free_text_source_names=2,
    )
    assert TestClient(app).get("/healthz").json()["free_text_source_names"] == 2


def test_search_failure_logs_the_exception_type_only(tmp_path, names, call_log, caplog):
    question = "which customer bought the secret widget"
    search = FakeSearch(raises=RuntimeError(question))
    client = make_client(tmp_path, names, call_log, search)
    with caplog.at_level("DEBUG"):
        response = client.post("/v1/search", json=body(question=question))
    assert response.status_code == 500
    assert "RuntimeError" in caplog.text
    assert question not in caplog.text
    for record in caplog.records:
        assert record.exc_info is None
        assert question not in record.getMessage()


def test_serve_reports_and_logs_the_free_text_count(
    tmp_path, serve_env, monkeypatch, caplog
):
    tables = {
        "t1": {
            "id": "t1",
            "name": "orders",
            "schema_name": "sales",
            "description": "Lists the orders of a customer.",
            "columns": [],
        }
    }
    monkeypatch.setattr(service, "default_load_tables", lambda _db: lambda _p: tables)
    with caplog.at_level("INFO"):
        assert qlik_main.main(serve_argv(tmp_path)) == 0
    health = TestClient(serve_env[0]["app"]).get("/healthz").json()
    assert health["free_text_source_names"] == 1
    lines = [r.getMessage() for r in caplog.records if "free text" in r.getMessage()]
    assert lines == ["free text source names: 1"]


def test_serve_refuses_an_ontology_of_another_database(tmp_path, serve_env, capsys):
    onto = tmp_path / "ontology.json"
    doc = json.loads(onto.read_text())
    doc["database_name"] = "other"
    onto.write_text(json.dumps(doc))
    assert qlik_main.main(serve_argv(tmp_path)) == 1
    assert serve_env == []
    assert "database_name" in capsys.readouterr().err
