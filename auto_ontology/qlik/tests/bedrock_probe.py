# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bedrock probe (phase 0): measure the output tokens and seconds of real prompts.

This is a script, not a test. Pytest does not collect it, and nothing here runs
on import. It makes nine live Bedrock calls: three per table, for the three
WideWorldImporters tables with the most mapped columns. For each table it calls,
with the build's own prompts and schemas:

1. the term-extraction prompt (`semantic.term_extractor.extract_term`);
2. the column-description prompt (`semantic.attribute_descriptions`);
3. the Qlik proposal prompt (`qlik.attributes.propose_qlik_attributes`).

Run it from the fork worktree, with the owner's AWS credentials in the shell:

    PYTHON_DOTENV_DISABLED=1 AOQ_USAGE_LOG=<scratch>/probe.jsonl \\
    uv run --python 3.13.15 python -m auto_ontology.qlik.tests.bedrock_probe \\
        --field-map <field_map.json> --dsn postgresql:///wideworldimporters \\
        --scratch <scratch>

It sets the probe bounds before it imports the LLM module: a 600 s timeout
(`LLM_INVOKE_TIMEOUT_S`), and the module's 32,000-token floor for Bedrock
(`BEDROCK_MIN_MAX_TOKENS`). It prints the usage totals from `AOQ_USAGE_LOG` and
the output tokens and seconds of each call. It stops with exit code 2 when a
call stopped at `max_tokens`. It prints no credential and no prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROBE_TIMEOUT_S = "600"
SAMPLES_PER_COLUMN = 5
TABLES_PER_RUN = 3


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _samples(db, schema: str, table: str, column: str) -> list:
    frame = db.execute(
        f"SELECT DISTINCT {_quote(column)} AS v FROM {_quote(schema)}.{_quote(table)} "
        f"WHERE {_quote(column)} IS NOT NULL LIMIT {SAMPLES_PER_COLUMN}"
    )
    return [v.item() if hasattr(v, "item") else v for v in frame["v"].tolist()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--field-map", required=True, type=Path)
    parser.add_argument("--naming", default="schema_prefixed")
    parser.add_argument("--dsn", default="postgresql:///wideworldimporters")
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args(argv)

    # The LLM module reads its timeout when it is imported, so set it first.
    os.environ["LLM_INVOKE_TIMEOUT_S"] = PROBE_TIMEOUT_S
    usage_path = os.environ.get("AOQ_USAGE_LOG")
    if not usage_path:
        print("AOQ_USAGE_LOG is not set", file=sys.stderr)
        return 1
    args.scratch.mkdir(parents=True, exist_ok=True)

    from auto_ontology.connectors.postgres import PostgresDatabase
    from auto_ontology.qlik.attributes import CandidateSink, propose_qlik_attributes
    from auto_ontology.qlik.fieldmap import FieldMap, SourceColumn
    from auto_ontology.semantic import attribute_descriptions
    from auto_ontology.semantic.deterministic import describe_columns
    from auto_ontology.semantic.models import ColumnAttributeSpec
    from auto_ontology.semantic.term_extractor import extract_term
    from auto_ontology.utils.usage_log import summarize_usage

    fmap = FieldMap.load(args.field_map, args.naming)
    db = PostgresDatabase(args.dsn)
    columns = db.get_columns()
    mapped: dict[tuple[str, str], list[str]] = {}
    for row in columns.itertuples():
        key = (row.table_schema, row.table_name)
        source = SourceColumn(row.table_schema, row.table_name, row.column_name)
        if fmap.primary(source) is not None:
            mapped.setdefault(key, []).append(row.column_name)
    chosen = sorted(mapped, key=lambda k: (-len(mapped[k]), k))[:TABLES_PER_RUN]

    sink = CandidateSink(args.scratch / "probe_candidates.jsonl")
    for schema, table_name in chosen:
        frame = columns[
            (columns.table_schema == schema) & (columns.table_name == table_name)
        ]
        cols = [
            {
                "name": row.column_name,
                "data_type": row.data_type,
                "sample_values": _samples(db, schema, table_name, row.column_name),
            }
            for row in frame.itertuples()
        ]
        table = {"name": table_name, "description": ""}

        specs = [
            ColumnAttributeSpec(
                source_column=c["name"], name=c["name"], datatype=c["data_type"]
            )
            for c in cols
        ]
        terms = extract_term(table, {}, specs)
        first = terms.terms[0] if terms.terms else None
        term = {
            "id": f"probe:{schema}.{table_name}",
            "name": first.name if first else table_name,
            "description": (first.description if first else "") or "",
        }

        batch = [
            {
                "term_name": term["name"],
                "term_description": term["description"],
                "table_name": table_name,
                "table_description": "",
                "column_name": c["name"],
                "column_id": f"{schema}.{table_name}.{c['name']}",
                "attribute_id": f"{schema}.{table_name}.{c['name']}",
                "data_type": c["data_type"],
                "sample_values": c["sample_values"],
            }
            for c in cols[: attribute_descriptions._BATCH_SIZE]
        ]
        describe_columns(
            attribute_descriptions._SYSTEM,
            attribute_descriptions._prompt(batch, {}, {}),
            [row["column_name"] for row in batch],
        )

        propose_qlik_attributes(
            table,
            cols,
            schema,
            term,
            database_name="wideworldimporters",
            fmap=fmap,
            sink=sink,
        )

    rows = [
        json.loads(line)
        for line in Path(usage_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for number, row in enumerate(rows, start=1):
        print(
            f"call {number}: output_tokens={row['output_tokens']} "
            f"seconds={row['seconds']} stop_reason={row['stop_reason']} "
            f"error={row['error']}"
        )
    totals = summarize_usage(usage_path)
    print(json.dumps(totals, sort_keys=True))
    return 2 if totals["stopped_at_max_tokens"] else 0


if __name__ == "__main__":
    sys.exit(main())
