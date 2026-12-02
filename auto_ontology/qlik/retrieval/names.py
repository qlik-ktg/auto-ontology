# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qlik names for catalog rows and Qlik attributes.

`QlikNames` joins three frozen build files: the bridge's `field_map.json`, the
build's `ontology.json` and `qlik_attributes/accepted.json`. It maps a source
column to its Qlik field and table, and a Qlik name back to its source names.

`FieldMap` answers the forward questions. This module adds only the reverse
maps that `FieldMap` lacks: Qlik table to source table, and Qlik name to source
names. Names compare case-insensitively, as `SourceColumn` does. Under `plain`
naming the schema of a source table is ignored, as in `FieldMap`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from auto_ontology.qlik.fieldmap import FieldMap, SourceColumn, _split


class FrozenInputMismatch(Exception):
    """A frozen input is unusable, or does not match the build that made it."""


def _read_json(path: Path, what: str) -> tuple[bytes, dict]:
    try:
        raw = Path(path).read_bytes()
        doc = json.loads(raw)
    except (OSError, ValueError) as exc:
        raise FrozenInputMismatch(f"{what}: cannot read {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise FrozenInputMismatch(f"{what}: {path} is not a JSON object")
    return raw, doc


def _add(target: dict[str, list[str]], key: str, value: str) -> None:
    if not key:
        return  # an empty name would match everywhere
    values = target.setdefault(key.lower(), [])
    if value not in values:
        values.append(value)


class QlikNames:
    def __init__(
        self,
        field_map: FieldMap,
        ontology_sha256: str,
        vectors: dict[str, int],
        attributes: dict[str, dict],
        stem_tables: dict[str, list[tuple[str, str]]],
        term_sources: dict[str, list[str]],
        stem_roles: dict[str, str] | None = None,
        source_names: set[str] | None = None,
        qlik_fields: set[str] | None = None,
    ) -> None:
        self._fm = field_map
        self.ontology_sha256 = ontology_sha256
        self.field_map_sha256 = field_map.sha256
        self.vectors = vectors
        self._attributes = attributes
        self._stem_tables = stem_tables
        self._term_sources = term_sources
        self._term_re = _term_regex(term_sources)
        self._stem_roles = stem_roles or {}
        self._source_names = set(source_names or ())
        self._qlik_fields = set(qlik_fields or ())

    @classmethod
    def load(
        cls,
        ontology_path: Path,
        field_map_path: Path,
        qlik_attributes_path: Path,
        naming: str,
        *,
        database_name: str | None = None,
    ) -> QlikNames:
        """Load the three files.

        When *database_name* is given, the ontology's `database_name` must equal
        it: a build of another database raises `FrozenInputMismatch`.
        """
        raw, ontology = _read_json(ontology_path, "ontology")
        if database_name is not None and ontology.get("database_name") != database_name:
            raise FrozenInputMismatch(
                f"database_name: ontology.json {ontology.get('database_name')!r}, "
                f"expected {database_name!r}"
            )
        expected = ontology.get("field_map_sha256")
        vectors = ontology.get("vectors")
        if not isinstance(expected, str) or not isinstance(vectors, dict):
            raise FrozenInputMismatch(
                "ontology: needs field_map_sha256 (string) and vectors (object)"
            )
        field_map = FieldMap.load(field_map_path, naming)
        if field_map.sha256 != expected:
            raise FrozenInputMismatch(
                f"field_map_sha256: field map {field_map.sha256}, "
                f"ontology.json {expected}"
            )
        _, accepted = _read_json(qlik_attributes_path, "qlik_attributes")
        records = accepted.get("accepted")
        if not isinstance(records, list):
            raise FrozenInputMismatch("qlik_attributes: needs an accepted list")
        attributes: dict[str, dict] = {}
        for record in records:
            if isinstance(record, dict) and isinstance(record.get("id"), str):
                attributes.setdefault(record["id"], record)

        stem_tables, term_sources, stem_roles = _reverse_maps(field_map_path, naming)
        source_names, qlik_fields = _name_sets(field_map_path, naming)
        return cls(
            field_map,
            hashlib.sha256(raw).hexdigest(),
            {str(k): int(v) for k, v in vectors.items()},
            attributes,
            stem_tables,
            term_sources,
            stem_roles,
            source_names,
            qlik_fields,
        )

    def stems_for_table(self, schema: str | None, table: str) -> list[str]:
        """The Qlik tables of a source table, the original stem first."""
        return self._fm.stems(schema or "", table)

    def field_in_stem(
        self, schema: str | None, table: str, column: str, stem: str
    ) -> str | None:
        """The column's field in that Qlik table, or None when it has none."""
        want = stem.lower()
        for ref in self._fm.refs(SourceColumn(schema or "", table, column)):
            if ref.stem.lower() == want:
                return ref.field
        return None

    def associations_between(
        self, a: SourceColumn, b: SourceColumn
    ) -> list[tuple[str, str, str]]:
        """`(stem of a, stem of b, field)` for each key field both columns hold."""
        keys = self._fm.key_fields()
        found: list[tuple[str, str, str]] = []
        for ref_a in self._fm.refs(a):
            if ref_a.field not in keys:
                continue
            for ref_b in self._fm.refs(b):
                hit = (ref_a.stem, ref_b.stem, ref_a.field)
                if ref_b.field == ref_a.field and hit not in found:
                    found.append(hit)
        return found

    def role(self, stem: str) -> str | None:
        """The field map's role of a Qlik table (`original`, `alias`, ...), or None."""
        return self._stem_roles.get(stem.lower())

    def key_fields(self) -> set[str]:
        """The fields that `FieldMap.key_fields()` holds: the association keys."""
        return set(self._fm.key_fields())

    def names_stem(self, text: str, stem: str) -> bool:
        """Whether *text* names *stem*, as a whole word and without case.

        It matches as `source_terms` does, with or without `[ ]`.
        """
        if not stem:
            return False
        pattern = rf"(?<!\w){re.escape(stem)}(?!\w)"
        return re.search(pattern, text, re.IGNORECASE) is not None

    def tables_for_stem(self, stem: str) -> list[tuple[str, str]]:
        """The source `(schema, table)` pairs of a Qlik table (none for a link)."""
        return list(self._stem_tables.get(stem.lower(), []))

    def source_terms(self, text: str) -> list[str]:
        """Source table and column names of the Qlik names in *text*.

        A Qlik name matches as a whole word, with or without `[ ]`. The result
        holds each distinct source name once, in order of first appearance.
        """
        if self._term_re is None:
            return []
        out: list[str] = []
        for match in self._term_re.finditer(text):
            for term in self._sources_of(match.group(0)):
                if term not in out:
                    out.append(term)
        return out

    def _sources_of(self, matched: str) -> list[str]:
        """The source names of the Qlik name that the regex matched as *matched*.

        `re.IGNORECASE` matches some characters that `.lower()` does not map
        back (U+0130, U+0131, U+017F), so a miss on the lowercase key falls back
        to the regex's own case rule.
        """
        found = self._term_sources.get(matched.lower())
        if found is not None:
            return found
        for name, sources in self._term_sources.items():
            if re.fullmatch(re.escape(name), matched, re.IGNORECASE):
                return sources
        return []

    def source_pairs(self) -> list[tuple[str, str]]:
        """Every source `(schema, table)` pair of the field map, in file order."""
        pairs: list[tuple[str, str]] = []
        for found in self._stem_tables.values():
            for pair in found:
                if pair not in pairs:
                    pairs.append(pair)
        return pairs

    def leaky_source_names(self) -> set[str]:
        """Source table and column names that are not also a Qlik field name.

        The names are lowercase. The start-time lint (ruling R-14) counts them
        in the free text that the service can render.
        """
        return {name for name in self._source_names if name not in self._qlik_fields}

    def attributes(self) -> list[dict]:
        """Every accepted Qlik attribute, as copies."""
        return [dict(record) for record in self._attributes.values()]

    def attribute(self, attribute_id: str) -> dict | None:
        """The accepted Qlik attribute with that ID, or None."""
        record = self._attributes.get(attribute_id)
        return dict(record) if record is not None else None


def _reverse_maps(
    field_map_path: Path, naming: str
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[str]], dict[str, str]]:
    """Qlik table to source tables, Qlik name to source names, and stem to role.

    `FieldMap.load` has already checked the file shape, so this walk reads it
    again only to index what `FieldMap` does not keep.
    """
    doc = json.loads(Path(field_map_path).read_bytes())
    stem_tables: dict[str, list[tuple[str, str]]] = {}
    term_sources: dict[str, list[str]] = {}
    stem_roles: dict[str, str] = {}
    for entry in doc["tables"]:
        stem_roles.setdefault(entry["stem"].lower(), str(entry.get("role") or ""))
        if entry["source_table"] is None:
            continue  # a link table: no source table, no source column
        schema, name = _split(entry["source_table"], naming)
        pairs = stem_tables.setdefault(entry["stem"].lower(), [])
        if (schema, name) not in pairs:
            pairs.append((schema, name))
        _add(term_sources, entry["stem"], name)
        for item in entry["fields"]:
            for column in item["source"]:
                _add(term_sources, item["field"], column.lower())
    return stem_tables, term_sources, stem_roles


def _name_sets(field_map_path: Path, naming: str) -> tuple[set[str], set[str]]:
    """The lowercase source table and column names, and the lowercase Qlik fields."""
    doc = json.loads(Path(field_map_path).read_bytes())
    source_names: set[str] = set()
    qlik_fields: set[str] = set()
    for entry in doc["tables"]:
        for item in entry["fields"]:
            if item.get("field"):
                qlik_fields.add(str(item["field"]).lower())
        if entry["source_table"] is None:
            continue
        _, name = _split(entry["source_table"], naming)
        if name:
            source_names.add(name.lower())
        for item in entry["fields"]:
            for column in item["source"]:
                if column:
                    source_names.add(str(column).lower())
    return source_names, qlik_fields


def _term_regex(term_sources: dict[str, list[str]]) -> re.Pattern[str] | None:
    if not term_sources:
        return None
    # Longest first, so a name wins over a shorter name that starts it.
    names = sorted(term_sources, key=len, reverse=True)
    body = "|".join(re.escape(name) for name in names)
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)
