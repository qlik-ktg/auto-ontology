# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text blocks of a Qlik search result, with Qlik names only.

Each function mirrors the layout of one `react/catalog.py` render helper. Where
that helper writes a SQL name (`schema.table`, a column name with its SQL type,
`references schema.table.column`, a `JOIN` route or `SQL:`), the block here
writes the Qlik table (stem), the `[field]` and the association. The blocks get
names that `search.py` has already translated; they never see a source name.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from auto_ontology.retrieval.text_to_sql.react import catalog as rc


@dataclass(frozen=True)
class FieldView:
    """One catalog column as one field of one stem.

    `column` is the catalog column dict; only its description, sample values and
    format are rendered. `references` holds `(key field, other stem)` pairs.
    """

    field: str
    column: dict
    references: list[tuple[str, str]] = field(default_factory=list)


def _header(stem: str, description: str | None) -> str:
    header = f"TABLE {stem}"
    if description:
        header += f" — {rc._clip(description, rc._MAX_DESCRIPTION_CHARS)}"
    return header


def _reference_text(references: list[tuple[str, str]]) -> list[str]:
    return [f"references [{key}] in {stem}" for key, stem in references]


def field_line(view: FieldView, matched: bool = False) -> str:
    """One field, as `_column_line` writes one column, without the SQL type."""
    parts = [f"  [{view.field}]"]
    if matched:
        parts.append(rc._MATCH_MARK)
    column = view.column
    details = []
    if column.get("description"):
        details.append(rc._clip(column["description"], rc._MAX_DESCRIPTION_CHARS))
    if samples := rc._sample_values(column.get("sample_values")):
        details.append(f"values: {samples}")
    if column.get("format"):
        details.append(f"format: {column['format']}")
    details += _reference_text(view.references)
    if details:
        parts.append(" — " + "; ".join(details))
    return "".join(parts)


def table_block(
    stem: str,
    description: str | None,
    shown: list[FieldView],
    matched: set[str],
    hidden: int,
) -> str:
    """The full block of a stem (`_table_block` with `seen_before=False`).

    *matched* holds the lowercase fields that the search matched.
    """
    lines = [_header(stem, description)]
    lines += [field_line(v, v.field.lower() in matched) for v in shown]
    if hidden:
        lines.append(
            f"  … {hidden} more columns not shown; retrieve with a narrower query "
            "to see them"
        )
    return "\n".join(lines)


def earlier_block(stem: str, description: str | None, shown: list[FieldView]) -> str:
    """A known stem (`_table_block` with `seen_before=True`): matched fields only."""
    lines = [_header(stem, description) + " (shown earlier; matched columns only)"]
    return "\n".join(lines + [field_line(v) for v in shown])


def short_table_block(
    stem: str,
    description: str | None,
    kept: list[FieldView],
    matched: set[str],
    hidden: int,
) -> str:
    """A stem in a few lines, for when its full block does not fit."""
    lines = [_header(stem, description) + " (shortened to fit)"]
    for view in kept:
        line = f"  [{view.field}]"
        if view.field.lower() in matched:
            line += rc._MATCH_MARK
        if refs := _reference_text(view.references):
            line += " — " + "; ".join(refs)
        lines.append(line)
    if hidden:
        lines.append(
            f"  … {hidden} more columns not shown; retrieve {stem} to see all of them"
        )
    return "\n".join(lines)


def alias_line(stem: str, original: str, keys: list[str], matched: list[str]) -> str:
    """One line for an alias stem whose original stem the result shows."""
    line = f"ALIAS {stem} of {original}"
    parts = []
    if keys:
        parts.append("keys " + ", ".join(f"[{k}]" for k in keys))
    if matched:
        parts.append("matched " + ", ".join(f"[{m}]" for m in matched))
    return line + (": " + "; ".join(parts) if parts else "")


def association_block(hops: list[list[tuple[str, str, str]]]) -> str:
    """A route: for each hop, one line per `(stem a, stem b, key field)`."""
    return "\n".join(
        f"ASSOCIATION {a} ↔ {b} via [{key}]"
        for triples in hops
        for a, b, key in triples
    )


def qlik_attribute_header(record: dict) -> str:
    line = f"QLIK ATTRIBUTE {record.get('name') or ''}"
    if record.get("term_name"):
        line += f" (of {record['term_name']})"
    return line


def qlik_attribute_block(record: dict) -> str:
    """An accepted Qlik attribute, as `_definition_block` writes a definition."""
    line = qlik_attribute_header(record)
    description = rc._clip(record.get("description"), rc._MAX_DESCRIPTION_CHARS)
    if description:
        line += f" — {description}"
    if record.get("expression"):
        line += f"\n  Expression: {rc._clip(record['expression'], rc._MAX_DEFINITION_CHARS)}"
    return line


def token_line(token: list[str]) -> str:
    return f"Known tables: {', '.join(token)}"
