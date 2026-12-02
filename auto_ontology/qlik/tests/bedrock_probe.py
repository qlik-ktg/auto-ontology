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

Before it imports any LLM module, it sets `PYTHON_DOTENV_DISABLED=1`, both model
settings (`REASONING_MODEL` and `NON_REASONING_MODEL`) to `PROBE_MODEL`, and the
600 s timeout (`LLM_INVOKE_TIMEOUT_S`). Those modules read the settings when they
are imported. After the import, it raises the Bedrock floor
(`llm_invoke.BEDROCK_MIN_MAX_TOKENS`) to 32,000, so that the build's measured
floor cannot cut a measurement short. `_build_client` reads that module value
when it builds a client. Then it checks both bounds. It needs `AOQ_USAGE_LOG` to name a new or
empty file.

After each call it reads the usage log and decides with `probe_status`. It stops
at the first call that stopped at `max_tokens` (exit status 2, naming the call).
It exits with status 1 when a call failed or is missing from the log, and with 0
only when all nine measurements exist. It prints counts, tokens, seconds and
variable names. It prints no credential, no prompt and no error text.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

PROBE_MODEL = "bedrock/us.anthropic.claude-sonnet-5-5"
PROBE_TIMEOUT_S = "600"
PROBE_MAX_TOKENS = 32000
EXPECTED_CALLS = 9
CREDENTIAL_VARIABLES = ("AWS_BEARER_TOKEN_BEDROCK", "AWS_API_KEY", "AWS_PROFILE")
SAMPLES_PER_COLUMN = 5
TABLES_PER_RUN = 3


def probe_status(records: list[dict], expected: int) -> tuple[int, str]:
    """The exit status and a message for the usage records read so far.

    *records* are the lines of the usage log. *expected* is the number of calls
    made so far. Status 2: some call stopped at `max_tokens`; the message names
    the first such call. Status 1: a call failed, or the log does not hold
    exactly *expected* records (a missing call, or a retry). Status 0: all
    *expected* measurements exist. The message holds counts only.
    """
    for number, record in enumerate(records, start=1):
        if record.get("stop_reason") == "max_tokens":
            return 2, f"call {number} stopped at max_tokens"
    failed = [n for n, r in enumerate(records, start=1) if r.get("error")]
    if failed:
        return 1, f"call {failed[0]} failed ({len(failed)} failed call(s))"
    if len(records) != expected:
        return 1, f"expected {expected} usage record(s), found {len(records)}"
    return 0, f"{expected} measurement(s) complete"


def _read_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def drive(plan: Iterator[tuple[str, Callable[[], Any]]], usage_path: Path) -> int:
    """Run the calls of *plan* one by one, and return the exit status.

    *plan* is a generator. It yields `(label, call)` and receives the call's
    result back through `send`, so a later call can use an earlier result. After
    every call, including one that raised, `drive` reads the usage log and runs
    `probe_status` first: a `max_tokens` record (status 2) wins over the
    exception (status 1). It stops at the first non-zero status. It returns 0
    only when the plan ran `EXPECTED_CALLS` calls and all measurements exist.
    """
    made = 0
    try:
        step = next(plan)
    except StopIteration:
        print("the plan has no call", file=sys.stderr)
        return 1
    while True:
        label, call = step
        value, raised = None, None
        try:
            value = call()
        except Exception as exc:  # the type only: a message can carry a credential
            raised = type(exc).__name__
        made += 1
        records = _read_records(usage_path)
        status, message = probe_status(records, made)
        if len(records) >= made:
            record = records[made - 1]
            print(
                f"call {made} ({label}): output_tokens={record.get('output_tokens')} "
                f"seconds={record.get('seconds')} "
                f"stop_reason={record.get('stop_reason')}"
            )
        if status == 2:
            print(f"stopped: {message}", file=sys.stderr)
            return 2
        if raised:
            print(f"call {made} ({label}) raised {raised}", file=sys.stderr)
            return 1
        if status:
            print(f"stopped: {message}", file=sys.stderr)
            return status
        try:
            step = plan.send(value)
        except StopIteration:
            break
    status, message = probe_status(_read_records(usage_path), EXPECTED_CALLS)
    if made != EXPECTED_CALLS and not status:
        status, message = 1, f"expected {EXPECTED_CALLS} call(s), made {made}"
    if status:
        print(f"stopped: {message}", file=sys.stderr)
    return status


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

    usage_env = os.environ.get("AOQ_USAGE_LOG")
    if not usage_env:
        print("AOQ_USAGE_LOG is not set", file=sys.stderr)
        return 1
    usage_path = Path(usage_env)
    if _read_records(usage_path):
        print("AOQ_USAGE_LOG names a non-empty file", file=sys.stderr)
        return 1
    if not any(os.environ.get(name) for name in CREDENTIAL_VARIABLES):
        print("none of " + ", ".join(CREDENTIAL_VARIABLES) + " is set", file=sys.stderr)
        return 1
    args.scratch.mkdir(parents=True, exist_ok=True)

    # The LLM modules read these settings when they are imported, so set them
    # before any import below.
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    os.environ["REASONING_MODEL"] = PROBE_MODEL
    os.environ["NON_REASONING_MODEL"] = PROBE_MODEL
    os.environ["LLM_INVOKE_TIMEOUT_S"] = PROBE_TIMEOUT_S

    from auto_ontology.connectors.postgres import PostgresDatabase
    from auto_ontology.qlik.attributes import CandidateSink, propose_qlik_attributes
    from auto_ontology.qlik.fieldmap import FieldMap, SourceColumn
    from auto_ontology.semantic import attribute_descriptions
    from auto_ontology.semantic.deterministic import describe_columns
    from auto_ontology.semantic.models import ColumnAttributeSpec
    from auto_ontology.semantic.term_extractor import extract_term
    from auto_ontology.utils import llm_invoke
    from auto_ontology.utils.usage_log import summarize_usage

    llm_invoke.BEDROCK_MIN_MAX_TOKENS = PROBE_MAX_TOKENS
    if (
        llm_invoke.LLM_INVOKE_TIMEOUT_S != int(PROBE_TIMEOUT_S)
        or llm_invoke.BEDROCK_MIN_MAX_TOKENS != PROBE_MAX_TOKENS
    ):
        print("the probe bounds are not in effect", file=sys.stderr)
        return 1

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
    if len(chosen) * 3 != EXPECTED_CALLS:
        print(f"found {len(chosen)} table(s), need {TABLES_PER_RUN}", file=sys.stderr)
        return 1

    sink = CandidateSink(args.scratch / "probe_candidates.jsonl")

    def plan() -> Iterator[tuple[str, Callable[[], Any]]]:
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
            label = f"{schema}.{table_name}"

            terms = yield (
                f"{label} terms",
                lambda table=table, specs=specs: extract_term(table, {}, specs),
            )
            first = terms.terms[0] if terms and terms.terms else None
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
            yield (
                f"{label} descriptions",
                lambda batch=batch: describe_columns(
                    attribute_descriptions._SYSTEM,
                    attribute_descriptions._prompt(batch, {}, {}),
                    [row["column_name"] for row in batch],
                ),
            )
            yield (
                f"{label} proposals",
                lambda table=table, cols=cols, schema=schema, term=term: (
                    propose_qlik_attributes(
                        table,
                        cols,
                        schema,
                        term,
                        database_name="wideworldimporters",
                        fmap=fmap,
                        sink=sink,
                    )
                ),
            )

    status = drive(plan(), usage_path)
    if status:
        return status
    print(json.dumps(summarize_usage(usage_path), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
