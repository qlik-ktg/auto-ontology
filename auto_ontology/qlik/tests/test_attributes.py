# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qlik attributes: proposal, candidates, checks and embedding. No network."""

from __future__ import annotations

import hashlib
import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from auto_ontology.qlik import attributes
from auto_ontology.qlik.attributes import (
    LABEL_QLIK_ATTRIBUTE,
    CandidateSink,
    QlikAttributeExtractionResult,
    QlikAttributeProposal,
    UnsupportedSyntax,
    apply_checks,
    check_items,
    embed_accepted,
    expression_dependencies,
    propose_qlik_attributes,
    sha256_text,
)
from auto_ontology.semantic.sql_attribute_extractor import SqlAttributeExtractionFailed
from auto_ontology.utils.embedding import EmbedParams

ORDERLINES = {"name": "orderlines"}
COLUMNS = [
    {
        "name": "quantity",
        "data_type": "integer",
        "sample_values": [1, 2, 3],
    },
    {
        "name": "unitprice",
        "data_type": "numeric",
        "description": "Price of one unit",
        "sample_values": '["10.5", "20"]',
    },
    {"name": "taxrate", "data_type": "numeric"},
]
UNMAPPED = {"name": "lasteditedby", "data_type": "integer"}
TERM = {"id": "term-1", "name": "Order Line", "description": "One line of an order."}
PARAMS = EmbedParams(model_name="fake", embed_invoke_url="http://127.0.0.1:0")


def proposal(name, expression):
    return QlikAttributeProposal(
        question=f"What is {name}?",
        name=name,
        description=f"{name} description.",
        expression=expression,
    )


def result(*proposals):
    return QlikAttributeExtractionResult(metrics=list(proposals))


class SinkForTests(CandidateSink):
    def lines(self):
        text = self.path.read_text() if self.path.exists() else ""
        return [json.loads(line) for line in text.splitlines()]


class FakeLLM:
    def __init__(self):
        self.calls = 0
        self.last_prompt = ""
        self.last_system = ""
        self.schema = None
        self._result = None
        self._error = None

    def returns(self, value):
        self._result = value

    def __call__(self, llm, messages, schema):
        self.calls += 1
        self.schema = schema
        self.last_system = messages[0].content
        self.last_prompt = messages[1].content
        return self._result


@pytest.fixture
def sink(tmp_path):
    return SinkForTests(tmp_path / "candidates.jsonl")


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(attributes, "invoke_with_structured_output", fake)
    monkeypatch.setattr(attributes, "get_llm_client", lambda **kw: object())
    return fake


class FakeVdb:
    def __init__(self):
        self.records = []
        self.upserts = []

    def run(self, records, *, upsert=False):
        flat = [r for chunk in records for r in chunk]
        self.records.extend(flat)
        self.upserts.append(upsert)
        return len(flat)

    @property
    def labels(self):
        return [r["metadata"]["label"] for r in self.records]


@pytest.fixture
def fake_vdb():
    return FakeVdb()


@pytest.fixture
def fake_embed(monkeypatch):
    calls = []

    def embed_texts(texts, params, input_type, **kwargs):
        calls.append((list(texts), input_type))
        return [[0.1, 0.2] for _ in texts]

    monkeypatch.setattr("auto_ontology.utils.embedding.embed_texts", embed_texts)
    return calls


def real_candidate(name, expression, term_id="term-1", db="wwi", dropped=None):
    digest = sha256_text(expression)
    cid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{db}|{term_id}|{name.lower()}|{digest}"))
    return {
        "id": cid,
        "database_name": db,
        "term_id": term_id,
        "term_name": "Order Line",
        "name": name,
        "description": f"{name} description.",
        "question": f"What is {name}?",
        "expression": expression,
        "expression_sha256": digest,
        "fields": [],
        "stems": [],
        "sources": [],
        "prompt_fields": [],
        "dropped": dropped,
    }


def ok():
    return {"ok": True, "error": "", "bad_fields": [], "dangerous_fields": []}


def ok_for(candidate):
    return {**ok(), "expression_sha256": candidate["expression_sha256"]}


# --- proposals ------------------------------------------------------------------


def test_proposals_use_qlik_fields(fm, sink, fake_llm):
    fake_llm.returns(
        result(
            proposal(
                "Revenue",
                "Sum([sales__orderlines_quantity] * [sales__orderlines_unitprice])",
            )
        )
    )
    names = propose_qlik_attributes(
        ORDERLINES, COLUMNS, "sales", TERM, database_name="wwi", fmap=fm, sink=sink
    )
    assert names == ["Revenue"]
    prompt = fake_llm.last_prompt
    assert "sales__orderlines_quantity" in prompt
    assert "sales__orderlines_taxrate" in prompt
    assert fake_llm.schema is QlikAttributeExtractionResult
    line = sink.lines()[0]
    assert line["fields"] == [
        "sales__orderlines_quantity",
        "sales__orderlines_unitprice",
    ]  # taxrate is unused
    assert line["stems"] == ["sales__orderlines"]
    assert [s["column"] for s in line["sources"]] == ["quantity", "unitprice"]
    assert line["sources"][0] == {
        "schema": "sales",
        "table": "orderlines",
        "column": "quantity",
    }
    assert line["prompt_fields"] == [
        "sales__orderlines_quantity",
        "sales__orderlines_unitprice",
        "sales__orderlines_taxrate",
    ]
    assert line["dropped"] is None
    assert line["term_id"] == "term-1" and line["term_name"] == "Order Line"
    assert line["expression_sha256"] == sha256_text(line["expression"])


def test_prompt_shows_qlik_field_names_not_column_names(fm, sink, fake_llm):
    fake_llm.returns(result())
    propose_qlik_attributes(
        ORDERLINES, COLUMNS, "sales", TERM, database_name="wwi", fmap=fm, sink=sink
    )
    prompt = fake_llm.last_prompt
    assert "  - sales__orderlines_unitprice (numeric) — Price of one unit" in prompt
    assert "'10.5'" in prompt
    assert "  - unitprice" not in prompt
    assert "Order Line" in prompt
    system = fake_llm.last_system
    assert system is attributes.QLIK_SYSTEM_PROMPT
    assert "square brackets" in system and "GROUP BY" in system


def test_candidate_id_follows_the_rule(fm, sink, fake_llm):
    expression = "Sum([sales__orderlines_quantity])"
    fake_llm.returns(result(proposal("Revenue", expression)))
    propose_qlik_attributes(
        ORDERLINES, COLUMNS, "sales", TERM, database_name="wwi", fmap=fm, sink=sink
    )
    assert sink.lines()[0]["id"] == real_candidate("Revenue", expression)["id"]


def test_expression_search_and_expansion_are_refused():
    fields = {"customer", "amount", "outside_prompt"}
    for expression in (
        'Sum({<[customer]={"=Sum([outside_prompt])>0"}>} [amount])',
        'Sum({<[customer]={" =Sum([outside_prompt])>0"}>} [amount])',
        "Sum($(vMeasure))",
        "Sum({<[customer]={'$(vSet)'}>} [amount])",
    ):
        with pytest.raises(UnsupportedSyntax):
            expression_dependencies(expression, fields)


def test_unterminated_literal_or_bracket_is_refused():
    for expression in ("Sum('abc)", 'Sum("abc)', "Sum([abc)"):
        with pytest.raises(UnsupportedSyntax):
            expression_dependencies(expression, set())


def test_dependencies_skip_string_literals_and_find_bare_fields():
    fields = {"sales__orderlines_quantity", "sales__orderlines_unitprice"}
    assert expression_dependencies(
        "Sum([sales__orderlines_quantity] * sales__orderlines_unitprice)", fields
    ) == (["sales__orderlines_quantity"], ["sales__orderlines_unitprice"])
    assert expression_dependencies(
        "Count({<x={'[not a field]'}>} [sales__orderlines_quantity])", fields
    ) == (["sales__orderlines_quantity"], [])


def test_dependencies_keep_first_use_order_without_repeats():
    fields = {"a", "b"}
    assert expression_dependencies(
        "Sum([b]) + Sum([a]) + Sum([b]) + a + a + b", fields
    ) == (
        ["b", "a"],
        ["a", "b"],
    )
    # Function names are not fields. A name with spaces and an escaped bracket.
    assert expression_dependencies("Sum([a b]]c])", {"x"}) == (["a b]c"], [])
    assert expression_dependencies("Sum(x)", {"x"}) == ([], ["x"])
    assert expression_dependencies("Sum(x)", {"y"}) == ([], [])
    assert expression_dependencies("'it''s [a]' & [a]", {"a"}) == (["a"], [])


def test_double_quoted_app_field_is_a_dependency():
    fields = {"sales__orderlines_quantity", "outside_prompt"}
    # R-16: a double-quoted region is a field name when it names an app field.
    assert expression_dependencies('Sum("sales__orderlines_quantity")', fields) == (
        ["sales__orderlines_quantity"],
        [],
    )
    assert expression_dependencies(
        'Sum("sales__orderlines_quantity") + Sum([sales__orderlines_quantity])',
        fields,
    ) == (["sales__orderlines_quantity"], [])
    # A set-modifier search string is a literal, not a field.
    assert expression_dependencies(
        'Sum({<Year={"2016"}>} [sales__orderlines_quantity])', fields
    ) == (["sales__orderlines_quantity"], [])


def test_quoted_field_outside_the_prompt_is_dropped(fm, sink, fake_llm):
    fake_llm.returns(
        result(
            proposal(
                "Hidden",
                'Sum([sales__orderlines_quantity]) + Sum("sales__invoices_cost")',
            ),
            proposal("Quoted", 'Sum("sales__orderlines_quantity")'),
            proposal(
                "Searched",
                'Sum({<Year={"2016"}>} [sales__orderlines_quantity])',
            ),
        )
    )
    kept = propose_qlik_attributes(
        ORDERLINES, COLUMNS, "sales", TERM, database_name="wwi", fmap=fm, sink=sink
    )
    lines = {line["name"]: line for line in sink.lines()}
    assert lines["Hidden"]["dropped"] == "unknown_field"
    assert lines["Hidden"]["fields"] == [
        "sales__orderlines_quantity",
        "sales__invoices_cost",
    ]
    assert lines["Quoted"]["dropped"] is None
    assert lines["Quoted"]["fields"] == ["sales__orderlines_quantity"]
    assert lines["Searched"]["dropped"] is None
    assert lines["Searched"]["fields"] == ["sales__orderlines_quantity"]
    assert kept == ["Quoted", "Searched"]


def test_bare_field_is_dropped(fm, sink, fake_llm):
    fake_llm.returns(
        result(
            proposal(
                "Revenue",
                "Sum([sales__orderlines_quantity] * sales__orderlines_unitprice)",
            )
        )
    )
    assert (
        propose_qlik_attributes(
            ORDERLINES, COLUMNS, "sales", TERM, database_name="wwi", fmap=fm, sink=sink
        )
        == []
    )
    assert sink.lines()[0]["dropped"] == "unbracketed_field"


def test_unknown_field_is_dropped(fm, sink, fake_llm):
    fake_llm.returns(
        result(
            proposal(
                "Margin",
                "Sum([sales__orderlines_quantity] * [sales__invoices_cost])",
            )
        )
    )
    assert (
        propose_qlik_attributes(
            ORDERLINES, COLUMNS, "sales", TERM, database_name="wwi", fmap=fm, sink=sink
        )
        == []
    )
    line = sink.lines()[0]
    assert line["dropped"] == "unknown_field"
    assert line["fields"] == ["sales__orderlines_quantity", "sales__invoices_cost"]


def test_unsupported_syntax_is_dropped(fm, sink, fake_llm):
    fake_llm.returns(result(proposal("Revenue", "Sum($(vMeasure))")))
    assert (
        propose_qlik_attributes(
            ORDERLINES, COLUMNS, "sales", TERM, database_name="wwi", fmap=fm, sink=sink
        )
        == []
    )
    line = sink.lines()[0]
    assert line["dropped"] == "unsupported_syntax"
    assert line["fields"] == [] and line["sources"] == []


def test_same_name_different_expression_gets_one_check_each(fm, sink, fake_llm):
    fake_llm.returns(
        result(
            proposal("Revenue", "Sum([sales__orderlines_quantity])"),
            proposal("revenue", "Sum([sales__orderlines_unitprice])"),
        )
    )
    propose_qlik_attributes(
        ORDERLINES, COLUMNS, "sales", TERM, database_name="wwi", fmap=fm, sink=sink
    )
    first, second = sink.lines()
    assert second["dropped"] == "duplicate" and first["id"] != second["id"]
    assert [i["id"] for i in check_items(sink.lines())] == [first["id"]]
    assert check_items(sink.lines())[0] == {
        "id": first["id"],
        "expression": "Sum([sales__orderlines_quantity])",
    }


def test_fewer_than_two_mapped_columns_skip_the_call(fm, sink, fake_llm):
    assert (
        propose_qlik_attributes(
            ORDERLINES,
            [COLUMNS[0], UNMAPPED],
            "sales",
            TERM,
            database_name="wwi",
            fmap=fm,
            sink=sink,
        )
        == []
    )
    assert fake_llm.calls == 0
    assert sink.lines() == []


def test_failed_call_raises(fm, sink, fake_llm):
    fake_llm.returns(None)
    with pytest.raises(SqlAttributeExtractionFailed):
        propose_qlik_attributes(
            ORDERLINES, COLUMNS, "sales", TERM, database_name="wwi", fmap=fm, sink=sink
        )
    assert sink.lines() == []


def test_prompt_is_capped_at_forty_columns(fm, sink, fake_llm, tmp_path):
    from auto_ontology.qlik.fieldmap import FieldMap
    from auto_ontology.qlik.tests.conftest import table, write_fm

    names = [f"c{i}" for i in range(45)]
    wide = table("main_wide", [(f"wide_{n}", n) for n in names])
    wide_fm = FieldMap.load(write_fm(tmp_path, [wide]), "plain")
    fake_llm.returns(result())
    propose_qlik_attributes(
        {"name": "main_wide"},
        [{"name": n, "data_type": "int"} for n in names],
        None,
        TERM,
        database_name="wwi",
        fmap=wide_fm,
        sink=sink,
    )
    assert "wide_c39" in fake_llm.last_prompt
    assert "wide_c40" not in fake_llm.last_prompt


# --- checks and embedding -----------------------------------------------------------


def test_check_for_another_expression_is_rejected():
    c = real_candidate("Revenue", "Sum([a])")
    accepted, rejected = apply_checks(
        [c], {c["id"]: {**ok(), "expression_sha256": sha256_text("Sum([b])")}}
    )
    assert accepted == [] and rejected[0]["reason"] == "expression_mismatch"


def test_changed_expression_with_the_old_digest_is_rejected():
    c = real_candidate("Revenue", "Sum([a])")
    check = ok_for(c)
    # The expression text changed, but both stored digests still match.
    tampered = {**c, "expression": "Sum([b])"}
    accepted, rejected = apply_checks([tampered], {c["id"]: check})
    assert accepted == [] and rejected[0]["reason"] == "expression_mismatch"
    # The candidate's own digest differs from its text, and the check follows it.
    stale = {**c, "expression": "Sum([b])", "expression_sha256": sha256_text("x")}
    check = {**ok(), "expression_sha256": sha256_text("x")}
    accepted, rejected = apply_checks([stale], {c["id"]: check})
    assert accepted == [] and rejected[0]["reason"] == "expression_mismatch"
    # An unchanged candidate with a matching check is still accepted.
    accepted, rejected = apply_checks([c], {c["id"]: ok_for(c)})
    assert accepted == [c] and rejected == []


def test_dropped_error_and_dangerous_reasons():
    dropped = real_candidate("D", "Sum([d])", dropped="unknown_field")
    err = real_candidate("E", "Sum([e])")
    danger = real_candidate("F", "Sum([f])")
    accepted, rejected = apply_checks(
        [dropped, err, danger],
        {
            dropped["id"]: ok_for(dropped),
            err["id"]: {**ok_for(err), "ok": False, "error": "boom"},
            danger["id"]: {
                **ok_for(danger),
                "ok": False,
                "dangerous_fields": ["[f]"],
            },
        },
    )
    assert accepted == []
    assert {r["id"]: r["reason"] for r in rejected} == {
        dropped["id"]: "unknown_field",
        err["id"]: "error",
        danger["id"]: "dangerous_fields",
    }


def test_ok_with_leftover_errors_is_rejected():
    c = real_candidate("A", "Sum([a])")
    accepted, rejected = apply_checks(
        [c], {c["id"]: {**ok_for(c), "bad_fields": ["[a]"]}}
    )
    assert accepted == [] and rejected[0]["reason"] == "bad_fields"


def test_rejected_and_unchecked_are_not_embedded(fake_vdb, fake_embed):
    a, b, c = (real_candidate(n, f"Sum([{n}])") for n in ("a", "b", "c"))
    checks = {
        a["id"]: ok_for(a),
        b["id"]: {**ok_for(b), "ok": False, "bad_fields": ["[b]"]},
    }
    accepted, rejected = apply_checks([a, b, c], checks)
    assert [x["id"] for x in accepted] == [a["id"]]
    assert {r["id"]: r["reason"] for r in rejected} == {
        b["id"]: "bad_fields",
        c["id"]: "unchecked",
    }
    assert embed_accepted("wwi", accepted, vdb=fake_vdb, embed_params=PARAMS) == 1
    assert fake_vdb.labels == [LABEL_QLIK_ATTRIBUTE] == ["QlikAttribute"]


def test_embedded_row_shape(fake_vdb, fake_embed):
    c = real_candidate("Revenue", "Sum([a])")
    c["fields"], c["stems"] = ["a"], ["s"]
    c["sources"] = [{"schema": "x", "table": "y", "column": "a"}]
    assert embed_accepted("wwi", [c], vdb=fake_vdb, embed_params=PARAMS) == 1
    (record,) = fake_vdb.records
    assert record["document_type"] == "QlikAttribute"
    assert fake_vdb.upserts == [True]
    meta = record["metadata"]
    assert meta["id"] == c["id"]
    assert meta["database_name"] == "wwi"
    assert meta["name"] == "Revenue" and meta["term_name"] == "Order Line"
    assert meta["term_id"] == "term-1"
    assert meta["expression"] == "Sum([a])"
    assert meta["fields"] == ["a"] and meta["stems"] == ["s"]
    assert meta["sources"] == c["sources"]
    assert meta["question"] == "What is Revenue?"
    assert meta["embedding"] == [0.1, 0.2]
    expected = (
        "Revenue: Revenue description. Example question: What is Revenue? "
        "Qlik expression: Sum([a])"
    )
    assert record["metadata"]["content"] == expected
    assert fake_embed == [([expected], "passage")]


def test_nothing_accepted_embeds_nothing(fake_vdb, fake_embed):
    assert embed_accepted("wwi", [], vdb=fake_vdb, embed_params=PARAMS) == 0
    assert fake_vdb.records == [] and fake_embed == []


def test_same_candidate_twice_is_one_row(fake_vdb, fake_embed):
    c = real_candidate("A", "Sum([a])")
    assert embed_accepted("wwi", [c, dict(c)], vdb=fake_vdb, embed_params=PARAMS) == 1


def test_sink_is_safe_across_threads(tmp_path):
    sink = CandidateSink(tmp_path / "c.jsonl")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: sink.append({"id": str(i)}), range(200)))
    assert len((tmp_path / "c.jsonl").read_text().splitlines()) == 200
    assert all(
        json.loads(line) for line in (tmp_path / "c.jsonl").read_text().splitlines()
    )


def test_sha256_text_is_the_digest_of_the_utf8_text():
    assert sha256_text("é") == hashlib.sha256("é".encode()).hexdigest()


# --- CLI ----------------------------------------------------------------------------


def test_cli_apply_attributes(tmp_path, monkeypatch, capsys, fake_vdb, fake_embed):
    from auto_ontology.qlik import __main__ as cli

    a = real_candidate("A", "Sum([a])")
    b = real_candidate("B", "Sum([b])")
    (tmp_path / "cand.jsonl").write_text(
        "\n".join(json.dumps(c) for c in (a, b)) + "\n"
    )
    (tmp_path / "checks.jsonl").write_text(
        json.dumps({"id": a["id"], **ok_for(a), "status": "ok"}) + "\n"
    )
    seen = {}

    def vdb_for(*, database_name, reset):
        seen["args"] = (database_name, reset)
        return fake_vdb

    monkeypatch.setattr(cli, "get_semantic_vdb", vdb_for)
    monkeypatch.setattr(cli, "get_embed_params", lambda: PARAMS)
    code = cli.main(
        [
            "apply-attributes",
            "--database-name",
            "wwi",
            "--candidates",
            str(tmp_path / "cand.jsonl"),
            "--checks",
            str(tmp_path / "checks.jsonl"),
            "--out",
            str(tmp_path / "out.json"),
        ]
    )
    assert code == 0
    out = json.loads((tmp_path / "out.json").read_text())
    assert [x["id"] for x in out["accepted"]] == [a["id"]]
    assert out["rejected"][0]["reason"] == "unchecked"
    assert seen["args"] == ("wwi", False)
    assert fake_vdb.labels == ["QlikAttribute"]
    assert "1 accepted" in capsys.readouterr().out
