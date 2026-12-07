# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export of one ontology with its Qlik tables, fields and attributes.

The export has four parts:

1. The native model document of one catalog database, assembled as the native
   export does (`server/model_interchange/service.py::_export_document`).
2. A Qlik overlay: the Qlik tables and fields of each table and column, the
   Qlik field of each semantic FK, and the nodes that have no Qlik field.
3. The vector counts of the semantic vector store.
4. Version 2 only: the master items of the Qlik app, the app identity and two
   hashes. A master item has `origin: "qlik_master_item"`. A Qlik attribute has
   `origin: "llm_proposed"`. `master_items_sha256` is the hash of the bridge
   file bytes. `content_sha256` is the hash of the canonical JSON of the
   payload without that key.

Without the master-items options, the export is version 1 and has parts 1 to 3.

The export refuses to write in these cases. A refusal writes nothing. The
message starts with the reason code.

- `sql_attributes`: in Qlik mode, the native document holds a SQL attribute.
  Qlik mode replaces SQL attributes with Qlik attributes.
- `missing_vectors`: the semantic vector store has no vector for a Term,
  ColumnAttribute or accepted Qlik attribute. Retrieval cannot find a node
  without one.
- `master_items_options`: only some of `--master-items`, `--app-id` and
  `--qlik-app-id` are set.
- `master_items_unreadable`: the bridge file cannot be read or has a bad shape:
  a text is not valid UTF-8, an item has no non-empty string `id`, an `id`
  repeats in one list, or an item already has an `origin`.
- `master_items_version`: the bridge file version is not the integer 1.
- `master_items_app_mismatch`: the bridge file belongs to another Qlik app.
- `export_unencodable`: a text of the export is not valid UTF-8.

The file is written to a temporary file beside the target and then replaces
it, so a failure keeps the old file and leaves no temporary file. The file
mode follows the umask, as a plain write does.

Vector `id` form: the vector row's metadata `id` is the node's catalog ID,
unchanged. `semantic/embed.py::_build_rows` copies `term["id"]` and `a["id"]`
(`term.id` and `column_attribute.id`) into the metadata, and
`dal/model_interchange.py::_export_terms` puts the same two columns into the
document. So `missing_vectors` compares the IDs as they are.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import psycopg
from psycopg import sql
from sqlalchemy import select

from auto_ontology.dal import schema as s
from auto_ontology.dal.model_interchange import (
    assemble_export_document,
    fetch_export_rows,
    make_cached_sql_column_resolver,
)
from auto_ontology.dal.session import store
from auto_ontology.qlik.attributes import LABEL_QLIK_ATTRIBUTE
from auto_ontology.qlik.fieldmap import FieldMap, SourceColumn
from auto_ontology.qlik.settings import qlik_settings
from auto_ontology.vdb import get_semantic_vdb

ORIGIN_MASTER_ITEM = "qlik_master_item"
ORIGIN_QLIK_ATTRIBUTE = "llm_proposed"
MASTER_ITEMS_VERSION = 1

LABEL_TERM = "Term"
LABEL_COLUMN_ATTRIBUTE = "ColumnAttribute"
EXPECTED_LABELS = (LABEL_TERM, LABEL_COLUMN_ATTRIBUTE, LABEL_QLIK_ATTRIBUTE)

# `vdb/postgres.py` promotes these two metadata keys to real columns.
_DATABASE_COLUMN = "database_name"
_LABEL_COLUMN = "label"


class ExportRefused(RuntimeError):
    """The export cannot be written. The message starts with a reason code."""


# ---------------------------------------------------------------------------
# Native document
# ---------------------------------------------------------------------------


def _native_document(database_name: str) -> dict:
    """The native model document of one catalog database, as JSON data.

    The dialect map is empty: the dialect is informational, and a map from the
    live connectors would connect to every configured source database.
    """
    found = store().query_read(
        select(s.catalog_database.c.id).where(
            s.catalog_database.c.name == database_name
        )
    )
    if not found:
        raise ValueError(f"unknown_database: {database_name!r}")
    rows = fetch_export_rows([str(found[0]["id"])])
    document = assemble_export_document(
        rows,
        dialect_by_db_name={},
        sql_column_resolver=make_cached_sql_column_resolver(),
    )
    return document.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Overlay
# ---------------------------------------------------------------------------


def _terms(document: dict) -> list[dict]:
    return document["semantic_layer"]["terms"]


def _tables(document: dict):
    for database in document["data_layer"]["databases"]:
        for schema in database["schemas"]:
            for table in schema["tables"]:
                yield schema, table


def _attribute_column(document: dict) -> dict[str, str]:
    """Column ID of each ColumnAttribute ID."""
    return {
        attr["id"]: attr["column_id"]
        for term in _terms(document)
        for attr in term["columns_attributes"]
    }


def qlik_overlay(document: dict, fmap: FieldMap, qlik_attributes: list[dict]) -> dict:
    """The Qlik view of a native document.

    A column is mapped when the field map holds a value field for it. A term is
    unmapped when none of its attributes sits on a mapped column. An
    association's field is the Qlik field both of its columns have. When they
    share several fields, it is the first in sorted order.
    """
    tables: dict[str, list[str]] = {}
    columns: dict[str, list[dict[str, str]]] = {}
    source: dict[str, SourceColumn] = {}
    unmapped_tables: list[str] = []
    unmapped_columns: list[str] = []

    for schema, table in _tables(document):
        schema_name = schema["name"]
        stems = fmap.stems(schema_name, table["name"])
        if stems:
            tables[table["id"]] = stems
        else:
            unmapped_tables.append(table["id"])
        for column in table["columns"]:
            col = SourceColumn(schema_name, table["name"], column["name"])
            source[column["id"]] = col
            refs = fmap.refs(col)
            if refs:
                columns[column["id"]] = [
                    {"stem": r.stem, "field": r.field, "role": r.role} for r in refs
                ]
            else:
                unmapped_columns.append(column["id"])

    def fields_of(column_id: str) -> set[str]:
        return {entry["field"] for entry in columns.get(column_id, [])}

    attribute_column = _attribute_column(document)
    associations = []
    for fk in document["semantic_layer"]["semantic_fks"]:
        target = attribute_column.get(fk["column_attribute_id"], "")
        shared = fields_of(fk["column_id"]) & fields_of(target)
        associations.append(
            {
                "column_id": fk["column_id"],
                "column_attribute_id": fk["column_attribute_id"],
                "field": min(shared) if shared else None,
            }
        )
    associations.sort(key=lambda a: (a["column_id"], a["column_attribute_id"]))

    unmapped_terms = [
        term["id"]
        for term in _terms(document)
        if not any(attr["column_id"] in columns for attr in term["columns_attributes"])
    ]
    return {
        "tables": dict(sorted(tables.items())),
        "columns": dict(sorted(columns.items())),
        "associations": associations,
        "qlik_attributes": sorted(qlik_attributes, key=lambda c: c["id"]),
        "unmapped": {
            "tables": sorted(unmapped_tables),
            "columns": sorted(unmapped_columns),
            "terms": sorted(unmapped_terms),
        },
    }


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------


def vector_ids(database_name: str) -> dict[str, set[str]]:
    """The metadata `id` of each semantic vector row of a database, by label.

    Reads `langchain_metadata ->> 'id'` as `vdb/postgres.py::delete_by_id` does.
    A missing table gives an empty result.
    """
    vdb = get_semantic_vdb(database_name=database_name, reset=False)
    if not vdb._table_exists():
        return {}
    query = sql.SQL(
        """
        SELECT {label}, langchain_metadata ->> 'id'
        FROM {table}
        WHERE {database} = %s
        """
    ).format(
        label=sql.Identifier(_LABEL_COLUMN),
        table=sql.Identifier(vdb.schema_name, vdb.collection_name),
        database=sql.Identifier(_DATABASE_COLUMN),
    )
    found: dict[str, set[str]] = {}
    with psycopg.connect(vdb.connection_string) as conn:
        with conn.cursor() as cur:
            cur.execute(query, (database_name,))
            for label, node_id in cur.fetchall():
                if label and node_id:
                    found.setdefault(label, set()).add(node_id)
    return found


def vector_counts(ids: dict[str, set[str]]) -> dict[str, int]:
    """The number of vector rows of each label. The three export labels show 0."""
    counts = {label: 0 for label in EXPECTED_LABELS}
    counts.update({label: len(values) for label, values in ids.items()})
    return dict(sorted(counts.items()))


def missing_vectors(
    document: dict, qlik_attributes: list[dict], ids: dict[str, set[str]]
) -> dict[str, list[str]]:
    """The expected node IDs that have no vector, by label. Empty means none."""
    expected = {
        LABEL_TERM: {term["id"] for term in _terms(document)},
        LABEL_COLUMN_ATTRIBUTE: set(_attribute_column(document)),
        LABEL_QLIK_ATTRIBUTE: {c["id"] for c in qlik_attributes},
    }
    missing = {
        label: sorted(wanted - ids.get(label, set()))
        for label, wanted in expected.items()
    }
    return {label: found for label, found in missing.items() if found}


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _has_sql_attributes(document: dict) -> bool:
    return any(document["semantic_layer"]["sql_attributes"].values())


def master_items_section(path: Path, qlik_app_id: str) -> tuple[dict, str, str]:
    """Read the bridge master-items file.

    Returns `(section, reload_time, sha256_of_file_bytes)`. Each item gets
    `origin: "qlik_master_item"`. Raises `ExportRefused` with
    `master_items_unreadable` (also for a text that is not valid UTF-8, an
    item without a non-empty string `id`, a repeated `id` in one list, or an
    item that already has an `origin`), `master_items_version` (the version is
    not 1) or `master_items_app_mismatch` (the file belongs to another Qlik app).
    """
    try:
        raw = Path(path).read_bytes()
        document = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, RecursionError) as error:
        raise ExportRefused(
            f"master_items_unreadable {path}: {type(error).__name__}"
            if isinstance(error, RecursionError)
            else f"master_items_unreadable {path}: {error}"
        ) from None
    if not isinstance(document, dict):
        raise ExportRefused(f"master_items_unreadable {path}: not a JSON object")
    try:  # a JSON escape can decode to a lone surrogate, which UTF-8 cannot encode
        json.dumps(document, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        raise ExportRefused(
            f"master_items_unreadable {path}: a text is not valid UTF-8"
        ) from None
    version = document.get("version")
    if type(version) is not int or version != MASTER_ITEMS_VERSION:
        raise ExportRefused(
            f"master_items_version {version!r}, expected {MASTER_ITEMS_VERSION}"
        )
    if document.get("qlik_app_id") != qlik_app_id:
        raise ExportRefused(
            f"master_items_app_mismatch file {document.get('qlik_app_id')!r}, "
            f"expected {qlik_app_id!r}"
        )
    reload_time = document.get("reload_time")
    section: dict[str, list[dict]] = {}
    for kind in ("measures", "dimensions"):
        items = document.get(kind)
        if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
            raise ExportRefused(f"master_items_unreadable {path}: bad {kind}")
        ids = [item.get("id") for item in items]
        if (
            not all(isinstance(i, str) and i for i in ids)
            or len(set(ids)) != len(ids)
            or any("origin" in item for item in items)
        ):
            raise ExportRefused(f"master_items_unreadable {path}: bad {kind} item")
        section[kind] = [{**item, "origin": ORIGIN_MASTER_ITEM} for item in items]
    if not isinstance(reload_time, str):
        raise ExportRefused(f"master_items_unreadable {path}: bad reload_time")
    return section, reload_time, hashlib.sha256(raw).hexdigest()


def content_sha256(payload: dict) -> str:
    """SHA-256 of the canonical JSON of the payload without `content_sha256`.

    Raises `ExportRefused("export_unencodable")` when a text is not valid UTF-8.
    """
    body = {key: value for key, value in payload.items() if key != "content_sha256"}
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    try:
        data = canonical.encode("utf-8")
    except UnicodeEncodeError:
        raise ExportRefused("export_unencodable: a text is not valid UTF-8") from None
    return hashlib.sha256(data).hexdigest()


def _write_atomically(out: Path, text: str) -> None:
    """Write `text` to a temporary file beside `out`, then replace `out` with it.

    A failure at the write, the flush, the mode change or the replace keeps the
    old `out` and removes the temporary file. The mode follows the umask.
    """
    umask = os.umask(0)
    os.umask(umask)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=out.parent, prefix=f".{out.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.chmod(temporary, 0o666 & ~umask)
        os.replace(temporary, out)
    except BaseException:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def export_ontology(
    database_name: str,
    fmap: FieldMap,
    qlik_attributes_file: Path,
    out: Path,
    *,
    master_items: Path | None = None,
    app_id: str | None = None,
    qlik_app_id: str | None = None,
) -> dict:
    """Write the export file of one database, and return its summary.

    `master_items`, `app_id` and `qlik_app_id` are all `None` (version 1) or
    all set (version 2). Raises `ExportRefused("master_items_options")` for a
    mix. Raises `ExportRefused("sql_attributes")` in Qlik mode when the
    document holds a SQL attribute, and `ExportRefused("missing_vectors
    <counts>")` when a node has no vector. A bridge-file refusal has the code
    of `master_items_section`. `ExportRefused("export_unencodable")` comes from
    `content_sha256`. A refusal writes nothing.
    """
    options = (master_items, app_id, qlik_app_id)
    if any(option is not None for option in options) and any(
        option is None for option in options
    ):
        raise ExportRefused(
            "master_items_options: give --master-items, --app-id and "
            "--qlik-app-id together, or none of them"
        )
    version_2 = master_items is not None
    section = reload_time = items_sha256 = None
    if version_2:
        section, reload_time, items_sha256 = master_items_section(
            master_items, qlik_app_id
        )

    document = _native_document(database_name)
    if qlik_settings() is not None and _has_sql_attributes(document):
        raise ExportRefused("sql_attributes")

    accepted = json.loads(Path(qlik_attributes_file).read_text(encoding="utf-8"))[
        "accepted"
    ]
    ids = vector_ids(database_name)
    missing = missing_vectors(document, accepted, ids)
    if missing:
        counts = {label: len(found) for label, found in missing.items()}
        raise ExportRefused(f"missing_vectors {json.dumps(counts, sort_keys=True)}")

    if version_2:
        accepted = [{**item, "origin": ORIGIN_QLIK_ATTRIBUTE} for item in accepted]
    overlay = qlik_overlay(document, fmap, accepted)
    vectors = vector_counts(ids)
    payload = {
        "version": 2 if version_2 else 1,
        "database_name": database_name,
        "field_map_sha256": fmap.sha256,
        "auto_ontology": document,
        "qlik": overlay,
        "vectors": vectors,
    }
    if version_2:
        payload.update(
            app_id=app_id,
            qlik_app_id=qlik_app_id,
            reload_time=reload_time,
            master_items=section,
            master_items_sha256=items_sha256,
        )
        payload["content_sha256"] = content_sha256(payload)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_atomically(out, json.dumps(payload, sort_keys=True, indent=1))
    return {
        "terms": len(_terms(document)),
        "column_attributes": len(_attribute_column(document)),
        "qlik_attributes": len(accepted),
        "associations": len(overlay["associations"]),
        "unmapped_terms": len(overlay["unmapped"]["terms"]),
        "vectors": vectors,
    }
