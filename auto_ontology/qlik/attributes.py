# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qlik attributes: derived metrics proposed as Qlik chart expressions.

The flow has four stages:

1. `propose_qlik_attributes` asks the LLM for expressions over a table's Qlik
   field names and appends one candidate per proposal to a candidate file.
2. The caller sends `check_items(...)` to the bridge, which checks each
   expression against the Qlik Engine.
3. `apply_checks` splits the candidates into accepted and rejected ones.
4. `embed_accepted` embeds the accepted ones into the semantic vector store.

A Qlik attribute record is a row in the semantic vector store whose `label` and
`document_type` are `QlikAttribute`. No catalog table holds it.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from auto_ontology.qlik.fieldmap import FieldMap, QlikRef, SourceColumn
from auto_ontology.semantic.sql_attribute_extractor import (
    _MAX_PROMPT_COLUMNS,
    SqlAttributeExtractionFailed,
    _format_column_line,
)
from auto_ontology.utils.embedding import EmbedParams, embed_rows
from auto_ontology.utils.llm_invoke import (
    StrictLLMOutputModel,
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.vdb.records import to_vdb_records

logger = logging.getLogger(__name__)

LABEL_QLIK_ATTRIBUTE = "QlikAttribute"

# The reason codes a candidate can carry in `dropped`.
DROP_DUPLICATE = "duplicate"
DROP_UNKNOWN_FIELD = "unknown_field"
DROP_UNBRACKETED_FIELD = "unbracketed_field"
DROP_UNSUPPORTED_SYNTAX = "unsupported_syntax"


# ---------------------------------------------------------------------------
# LLM schema and prompt
# ---------------------------------------------------------------------------


class QlikAttributeProposal(StrictLLMOutputModel):
    """LLM output: one derived business metric built from Qlik fields."""

    question: str = Field(
        ...,
        description=(
            "A realistic natural-language question a business user would ask "
            'that this metric answers (e.g. "What is the profit margin?").'
        ),
    )
    name: str = Field(
        ...,
        description=(
            "User-friendly metric name with spaces between words "
            "(e.g. Net Revenue, Profit Margin)."
        ),
    )
    description: str = Field(
        ...,
        description="Short business definition of this metric.",
    )
    expression: str = Field(
        ...,
        description=(
            "A valid Qlik chart expression that computes the metric. Every "
            "field name is written in square brackets, exactly as listed "
            "(e.g. Sum([sales__orderlines_quantity])). Use only the listed "
            "fields. No SQL and no table names."
        ),
    )


class QlikAttributeExtractionResult(StrictLLMOutputModel):
    """LLM output: derived metrics for a single table."""

    metrics: list[QlikAttributeProposal] = Field(
        default_factory=list,
        description=(
            "Non-trivial derived business metrics that combine two or more "
            "fields. Return an empty list when no meaningful metrics can be "
            "derived. Only include metrics that are genuinely useful for "
            "business analysis."
        ),
    )


# Same purpose and rules as `sql_attribute_extractor._SYSTEM`. Only the SQL rules
# are replaced by Qlik rules (rules 1, 2, 7, 8 and the examples).
QLIK_SYSTEM_PROMPT = """\
You are an analytics engineer building a semantic layer for a text-to-Qlik system.

CONTEXT: You are given the Qlik fields that are semantically mapped to a specific \
business Term — these are the meaningful, non-key fields that describe the entity. \
Use them to propose derived business metrics.

PURPOSE: Metrics are stored in a semantic search index. When a business user asks \
a natural-language question, the system retrieves matching metrics to help generate \
a Qlik expression. For each metric you MUST provide a realistic example question a \
user would ask.

PRIMARY RULE: Only propose metrics that are recognised standard measures in global \
business ontologies and industry KPI frameworks (e.g. schema.org, FIBO, GS1, \
SCOR, financial reporting standards). Think: margin, utilisation, lead time, \
fill rate, cycle time, turnover, coverage ratio. If a metric would not appear in \
an industry ontology or standard KPI catalogue, do not propose it.

Quality over quantity — it is perfectly fine to return zero metrics.

Rules:
1. Each metric MUST combine at least two fields with an arithmetic operator, an \
If() expression, or a function. NEVER propose a metric that simply renames or \
aliases a single field (e.g. Sum([amount]) alone is forbidden unless it also has \
a set-analysis filter that adds meaningful filtering).
2. NEVER use a literal value in a set-analysis modifier or an If() condition \
unless that exact value appears in the field's listed sample values. If no sample \
values are listed for a field, do not filter on it at all.
3. Audit and system fields (e.g. last_edited_by, created_when, row_version) are \
NOT business values — do not use them.
4. Record-versioning timestamp fields (valid_from, valid_to, validfrom, validto) \
track when a database row was valid, NOT a business event. Do NOT build metrics \
from them.
5. NEVER use string-length functions on text fields. Character counts are not \
business values.
6. NEVER divide by a year or month value (whether from Year() / Month() or a field \
named "year" / "month"). Calendar ordinals are not meaningful divisors.
7. The expression is one Qlik chart expression. Write every field name in square \
brackets, exactly as listed, for example [sales__orderlines_quantity]. Use only the \
listed fields. NEVER write a field name without square brackets.
8. Use Qlik chart functions (Sum, Count, Avg, Min, Max, Only, If) and set analysis. \
Aggregate with these functions. Guard every division with If() or a non-zero \
denominator check. NEVER use SQL, table names, schema names or GROUP BY. NEVER use \
dollar-sign expansions such as $(vName), variables, or expression searches such as \
{"=Sum(x)>0"}. Write string values in single quotes.
9. Metric names must be user-friendly with spaces and MUST include the Term name \
to be specific.
10. NO DUPLICATES — every metric must have a unique formula.
11. Return an empty list when no ontology-standard metric can be derived.

Examples of GOOD metrics:
  GOOD: question="What is the gross margin per order line?"
        Sum(([unitprice_field] - [unitcost_field]) * [quantity_field]) / \
Sum([unitprice_field] * [quantity_field])
  GOOD: question="How many days until expected delivery?"
        Avg([expecteddeliverydate_field] - [orderdate_field])
  GOOD: question="What is the inventory fill rate?"
        Sum([quantityshipped_field]) / Sum([quantityordered_field])

Examples of BAD metrics (do NOT propose):
  BAD: Sum(Len([email_field]) - Len([phone_field]))  — character counts, not in any ontology
  BAD: Sum([total_sales_field]) / Year([date_field])  — calendar year is not a divisor
  BAD: Avg([validto_field] - [validfrom_field])  — record versioning, not business
  BAD: Sum({<[status_field]={'ACTIVE'}>} [amount_field])  — 'ACTIVE' not in sample values
  BAD: SELECT SUM(amount) FROM sales.orders GROUP BY region  — SQL, not Qlik
  BAD: Sum(amount)  — field name without square brackets"""


# ---------------------------------------------------------------------------
# Expression dependencies
# ---------------------------------------------------------------------------


class UnsupportedSyntax(ValueError):
    """The expression holds syntax that this iteration does not parse."""


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")


def _closing(expression: str, start: int, quote: str) -> int:
    """The index of the quote that closes the literal opened at *start*.

    A single-quoted literal escapes a quote by doubling it. A bracketed name
    escapes `]` by doubling it. A double-quoted literal has no escape.
    """
    doubled = quote in ("'", "]")
    i = start + 1
    while i < len(expression):
        if expression[i] == quote:
            if doubled and expression[i + 1 : i + 2] == quote:
                i += 2
                continue
            return i
        i += 1
    raise UnsupportedSyntax(f"unterminated {quote!r} at position {start}")


def expression_dependencies(
    expression: str, app_fields: set[str]
) -> tuple[list[str], list[str]]:
    """The fields an expression uses, as `(bracketed, bare)`.

    The function reads the expression once, left to right, as tokens: a string
    literal (skipped whole), a bracketed name, an identifier, or any other
    character. A bracketed name goes to `bracketed`. A double-quoted region whose
    text is an app field also goes to `bracketed`, because Qlik reads it as a
    field reference; any other double-quoted region (for example the search
    string in `{<Year={"2016"}>}`) is a literal. An identifier that is an app
    field goes to `bare`. Both lists keep the order of first use, without
    repeats.

    Raises `UnsupportedSyntax` for a double-quoted region that starts with `=`
    (an expression search, which runs code), for the text `$(` (a dollar-sign
    expansion), and for a literal or bracket that never closes.
    """
    bracketed: list[str] = []
    bare: list[str] = []
    i = 0
    while i < len(expression):
        char = expression[i]
        if char in ("'", '"'):
            end = _closing(expression, i, char)
            body = expression[i + 1 : end]
            if char == '"' and body.lstrip().startswith("="):
                raise UnsupportedSyntax("expression search")
            if "$(" in body:
                raise UnsupportedSyntax("dollar-sign expansion")
            if char == '"' and body in app_fields and body not in bracketed:
                bracketed.append(body)
            i = end + 1
        elif char == "[":
            end = _closing(expression, i, "]")
            name = expression[i + 1 : end].replace("]]", "]")
            if "$(" in name:
                raise UnsupportedSyntax("dollar-sign expansion")
            if name not in bracketed:
                bracketed.append(name)
            i = end + 1
        elif char == "$" and expression[i + 1 : i + 2] == "(":
            raise UnsupportedSyntax("dollar-sign expansion")
        else:
            match = _IDENTIFIER.match(expression, i)
            if match:
                word = match.group()
                if word in app_fields and word not in bare:
                    bare.append(word)
                i = match.end()
            else:
                i += 1
    return bracketed, bare


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    """The SHA-256 of the exact text, as hex."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def candidate_id(
    database_name: str, term_id: str, name: str, expression_sha256: str
) -> str:
    """The candidate ID. A check result belongs to one exact expression."""
    key = f"{database_name}|{term_id}|{name.lower()}|{expression_sha256}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


class CandidateSink:
    """Appends candidates, one JSON line each, to a file.

    Tables compile in parallel, so every append holds a lock.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def _prompt_fields(
    columns: list[dict[str, Any]],
    schema_name: str | None,
    table_name: str,
    fmap: FieldMap,
) -> list[tuple[dict[str, Any], SourceColumn, QlikRef]]:
    """The columns that have a Qlik value field, each with its field."""
    found: list[tuple[dict[str, Any], SourceColumn, QlikRef]] = []
    seen: set[str] = set()
    for col in columns:
        source = SourceColumn(schema_name or "", table_name, col["name"])
        ref = fmap.primary(source)
        if ref is None or ref.field in seen:
            continue
        seen.add(ref.field)
        found.append((col, source, ref))
    return found


def propose_qlik_attributes(
    table: dict[str, Any],
    columns: list[dict[str, Any]],
    schema_name: str | None,
    term: dict[str, Any],
    *,
    database_name: str,
    fmap: FieldMap,
    sink: CandidateSink,
) -> list[str]:
    """Ask the LLM for Qlik expressions, record every proposal as a candidate.

    *columns* must already exclude PII-tagged columns: their field names,
    descriptions and sample values go into the prompt. The fields that remain
    after the field-map lookup are the prompt fields. A table with fewer than
    two of them gets no call. A failed call raises
    :class:`SqlAttributeExtractionFailed`, so that the caller records the term
    as failed.

    Returns the names of the candidates that were not dropped.
    """
    table_name = table["name"]
    mapped = _prompt_fields(columns, schema_name, table_name, fmap)
    if len(mapped) < 2:
        return []
    mapped = mapped[:_MAX_PROMPT_COLUMNS]
    prompt_fields = [ref.field for _, _, ref in mapped]
    by_field = {ref.field: (source, ref) for _, source, ref in mapped}
    app_fields = fmap.all_fields()

    qualified_table = f"{schema_name}.{table_name}" if schema_name else table_name
    lines = "\n".join(
        _format_column_line({**col, "name": ref.field}) for col, _, ref in mapped
    )
    prompt = (
        f"Source table (context only, never use it in an expression): "
        f"{qualified_table}\n"
        f"Business entity (Term): {term.get('name', '')}\n"
        f"Term description: {term.get('description', '')}\n"
        f"Qlik fields (semantically mapped to this term):\n{lines}\n\n"
        "Propose derived metrics as Qlik expressions. Use only the field names "
        "listed above, each in square brackets, exactly as written."
    )
    result = invoke_with_structured_output(
        get_llm_client(temperature=0.0),
        [SystemMessage(content=QLIK_SYSTEM_PROMPT), HumanMessage(content=prompt)],
        QlikAttributeExtractionResult,
    )
    if result is None:
        raise SqlAttributeExtractionFailed(
            f"LLM returned no result for table {qualified_table}, "
            f"term {term.get('name', '')!r}"
        )

    kept: list[str] = []
    seen_names: set[str] = set()
    for proposal in result.metrics:
        digest = sha256_text(proposal.expression)
        dropped: str | None = None
        dependencies: list[str] = []
        try:
            bracketed, bare = expression_dependencies(proposal.expression, app_fields)
        except UnsupportedSyntax:
            dropped = DROP_UNSUPPORTED_SYNTAX
        else:
            dependencies = bracketed + [name for name in bare if name not in bracketed]
            if any(name not in by_field for name in dependencies):
                dropped = DROP_UNKNOWN_FIELD
            elif bare:
                dropped = DROP_UNBRACKETED_FIELD
        if proposal.name.lower() in seen_names:
            dropped = DROP_DUPLICATE
        seen_names.add(proposal.name.lower())

        stems: list[str] = []
        sources: list[dict[str, str]] = []
        for name in dependencies:
            if name not in by_field:
                continue
            source, ref = by_field[name]
            if ref.stem not in stems:
                stems.append(ref.stem)
            sources.append(
                {
                    "schema": source.schema,
                    "table": source.table,
                    "column": source.column,
                }
            )
        sink.append(
            {
                "id": candidate_id(
                    database_name, str(term.get("id", "")), proposal.name, digest
                ),
                "database_name": database_name,
                "term_id": term.get("id"),
                "term_name": term.get("name"),
                "name": proposal.name,
                "description": proposal.description,
                "question": proposal.question,
                "expression": proposal.expression,
                "expression_sha256": digest,
                "fields": dependencies,
                "stems": stems,
                "sources": sources,
                "prompt_fields": prompt_fields,
                "dropped": dropped,
            }
        )
        if dropped is None:
            kept.append(proposal.name)
    return kept


# ---------------------------------------------------------------------------
# Engine checks
# ---------------------------------------------------------------------------


def check_items(candidates: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The bridge input: `{"id", "expression"}` for each candidate not dropped."""
    return [
        {"id": c["id"], "expression": c["expression"]}
        for c in candidates
        if not c.get("dropped")
    ]


def _reject_reason(
    candidate: dict[str, Any], check: dict[str, Any] | None
) -> str | None:
    if candidate.get("dropped"):
        return str(candidate["dropped"])
    if check is None:
        return "unchecked"
    # Hash the text again: two stored digests can agree while the text changed.
    digest = sha256_text(str(candidate.get("expression", "")))
    if (
        candidate.get("expression_sha256") != digest
        or check.get("expression_sha256") != digest
    ):
        return "expression_mismatch"
    if check.get("error"):
        return "error"
    if check.get("bad_fields"):
        return "bad_fields"
    if check.get("dangerous_fields"):
        return "dangerous_fields"
    if not check.get("ok"):
        return "error"
    return None


def apply_checks(
    candidates: list[dict[str, Any]], checks: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split the candidates into `(accepted, rejected)` by their Engine checks.

    A candidate is accepted when it was not dropped, its check exists, the check
    covers the same expression text (the function hashes the candidate's text
    again, so a changed text with an old digest fails), and the check is `ok` with no error, bad
    field or dangerous field. A rejected candidate carries a `reason`.
    """
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for candidate in candidates:
        reason = _reject_reason(candidate, checks.get(candidate["id"]))
        if reason is None:
            accepted.append(candidate)
        else:
            rejected.append({**candidate, "reason": reason})
    return accepted, rejected


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------


def _row(database_name: str, candidate: dict[str, Any]) -> dict[str, Any]:
    text = (
        f"{candidate['name']}: {candidate['description']} "
        f"Example question: {candidate['question']} "
        f"Qlik expression: {candidate['expression']}"
    )
    path = f"semantic:qlik_attribute:{candidate['id']}"
    fields = {
        "id": candidate["id"],
        "label": LABEL_QLIK_ATTRIBUTE,
        "database_name": database_name,
        "term_id": candidate.get("term_id"),
        "term_name": candidate.get("term_name"),
        "name": candidate["name"],
        "description": candidate["description"],
        "question": candidate["question"],
        "expression": candidate["expression"],
        "fields": list(candidate.get("fields") or []),
        "stems": list(candidate.get("stems") or []),
        "sources": list(candidate.get("sources") or []),
        "source_path": path,
    }
    return {
        "text": text,
        "path": path,
        "page_number": -1,
        "document_type": LABEL_QLIK_ATTRIBUTE,
        "metadata": {**fields, "content_metadata": dict(fields)},
    }


def embed_accepted(
    database_name: str,
    accepted: list[dict[str, Any]],
    *,
    vdb: Any,
    embed_params: EmbedParams,
) -> int:
    """Embed each accepted candidate as a passage, and upsert it into *vdb*.

    The row ID derives from the candidate ID, so a rerun replaces a row instead
    of adding a copy. Returns the number of rows written. Raises `RuntimeError`
    when the embedding call fails.
    """
    unique = {c["id"]: c for c in accepted}
    rows = [_row(database_name, c) for c in unique.values()]
    if not rows:
        return 0
    embedded = embed_rows(rows, embed_params, what="Qlik attribute")
    records = to_vdb_records(embedded)
    return int(vdb.run(records, upsert=True)) if records else 0
