# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The bridge's `meta/field_map.json` (version 1), indexed by source column.

A *value field* has `derived` false and exactly one source column. It holds that
column's own values, so only value fields may appear in Qlik expressions. Every
other field (a composite or generated key) keeps provenance only.

A table whose `source_table` is null (a link, domain or member-link table)
contributes its field names to `all_fields()` and nothing else: it has no source
column, so it adds no ref, no stem and no key-field source.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


class FieldMapError(ValueError):
    """The field map file is unusable. The message starts with a short code."""


# The schema of every source table under plain naming.
PLAIN_SCHEMA = "main"


@dataclass(frozen=True)
class SourceColumn:
    schema: str
    table: str
    column: str

    def __post_init__(self) -> None:
        for name in ("schema", "table", "column"):
            object.__setattr__(self, name, getattr(self, name).lower())

    def _key(self) -> tuple[str, str, str]:
        return (self.schema.lower(), self.table.lower(), self.column.lower())


@dataclass(frozen=True)
class QlikRef:
    stem: str
    field: str
    role: str


def _split(source_table: str, naming: str) -> tuple[str, str]:
    if naming == "plain":
        return (PLAIN_SCHEMA, source_table.lower())
    schema, sep, table = source_table.partition("__")
    if not sep or not schema or not table:
        raise FieldMapError(f"source_table: {source_table!r} has no '__' separator")
    return (schema.lower(), table.lower())


def _order(refs: list[QlikRef]) -> list[QlikRef]:
    return sorted(refs, key=lambda r: (r.role != "original", r.stem, r.field))


class FieldMap:
    def __init__(
        self,
        sha256: str,
        stems: dict[tuple[str, str], list[str]],
        values: dict[SourceColumn, list[QlikRef]],
        derived: dict[SourceColumn, list[QlikRef]],
        key_fields: dict[str, list[SourceColumn]],
        all_fields: set[str],
        naming: str = "schema_prefixed",
    ) -> None:
        self.naming = naming
        self.sha256 = sha256
        self._stems = stems
        self._values = values
        self._derived = derived
        self._key_fields = key_fields
        self._all_fields = all_fields

    @classmethod
    def load(cls, path: Path, naming: str) -> FieldMap:
        if naming not in ("schema_prefixed", "plain"):
            raise FieldMapError(f"naming: unknown value {naming!r}")
        raw = Path(path).read_bytes()
        try:
            doc = json.loads(raw)
            version = doc["version"]
            tables = doc["tables"]
        except (ValueError, KeyError, TypeError) as exc:
            raise FieldMapError(f"shape: {exc}") from exc
        if version != 1:
            raise FieldMapError(f"version: {version!r}, expected 1")

        spellings: dict[str, str] = {}
        stems: dict[tuple[str, str], list[tuple[str, str]]] = {}
        values: dict[SourceColumn, list[QlikRef]] = {}
        derived: dict[SourceColumn, list[QlikRef]] = {}
        value_sources: dict[str, dict[str, set[SourceColumn]]] = {}
        all_fields: set[str] = set()
        try:
            for table in tables:
                stem, role = table["stem"], table["role"]
                source_table = table["source_table"]
                if source_table is None:
                    # A link, domain or member-link table has no source table.
                    # Its fields exist in the app, but map to no source column.
                    for item in table["fields"]:
                        all_fields.add(item["field"])
                    continue
                first = spellings.setdefault(source_table.lower(), source_table)
                if first != source_table:
                    raise FieldMapError(
                        f"ambiguous_source: {first!r} and {source_table!r}"
                    )
                schema, name = _split(source_table, naming)
                stems.setdefault((schema, name), []).append((role, stem))
                for item in table["fields"]:
                    field, sources = item["field"], item["source"]
                    is_value = not item["derived"] and len(sources) == 1
                    all_fields.add(field)
                    ref = QlikRef(stem, field, role)
                    for column in sources:
                        col = SourceColumn(schema, name, column.lower())
                        (values if is_value else derived).setdefault(col, []).append(
                            ref
                        )
                        if is_value:
                            value_sources.setdefault(field, {}).setdefault(
                                stem, set()
                            ).add(col)
        except (KeyError, TypeError, AttributeError) as exc:
            raise FieldMapError(f"shape: {exc!r}") from exc

        key_fields = {}
        for field, by_stem in value_sources.items():
            if len(by_stem) >= 2:
                key_fields[field] = sorted(
                    set().union(*by_stem.values()), key=SourceColumn._key
                )
        return cls(
            hashlib.sha256(raw).hexdigest(),
            {
                key: [
                    stem
                    for _, stem in sorted(
                        pairs, key=lambda p: (p[0] != "original", p[1])
                    )
                ]
                for key, pairs in stems.items()
            },
            {col: _order(refs) for col, refs in values.items()},
            {col: _order(refs) for col, refs in derived.items()},
            key_fields,
            all_fields,
            naming,
        )

    def column_key(self, col: SourceColumn) -> tuple[str, str, str]:
        """The lower-case key under which this map indexes *col*.

        A plain field map has no schemas: every source table sits under
        `main`, so the schema of *col* is ignored. Under `schema_prefixed`
        the key is `col._key()`.
        """
        schema, table, column = col._key()
        return (PLAIN_SCHEMA if self.naming == "plain" else schema, table, column)

    def _norm(self, col: SourceColumn) -> SourceColumn:
        return SourceColumn(*self.column_key(col))

    def refs(self, col: SourceColumn) -> list[QlikRef]:
        return list(self._values.get(self._norm(col), []))

    def derived_refs(self, col: SourceColumn) -> list[QlikRef]:
        return list(self._derived.get(self._norm(col), []))

    def primary(self, col: SourceColumn) -> QlikRef | None:
        refs = self._values.get(self._norm(col))
        return refs[0] if refs else None

    def stems(self, schema: str, table: str) -> list[str]:
        key = self.column_key(SourceColumn(schema, table, ""))
        return list(self._stems.get((key[0], key[1]), []))

    def key_fields(self) -> dict[str, list[SourceColumn]]:
        return {field: list(cols) for field, cols in self._key_fields.items()}

    def all_fields(self) -> set[str]:
        return set(self._all_fields)
