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
from datetime import datetime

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


#: The display formats of the apps the bridge builds. Read on the golden app with
#: the Engine on 2026-12-03: `Date()` and `Timestamp()` of 2016-05-31 15:57:19 give
#: "5/31/2016" and "5/31/2016 3:57:19 PM". The bridge's load script sets no
#: `DateFormat` or `TimestampFormat`, so these are the Engine's default locale; read
#: them from the app again if the bridge ever sets them. A timestamp with a time zone
#: was not measured, so it keeps its catalog form.
QLIK_DATE_FORMAT = "M/D/YYYY"
QLIK_TIMESTAMP_FORMAT = "M/D/YYYY h:mm:ss TT"
#: The app holds a source boolean as the integer 1 or 0, while Qlik's True() is -1.
_BOOLEAN_NOTE = "1 = true, 0 = false; True() is -1"
_BOOLEAN_TEXT = {"true": 1, "t": 1, "1": 1, "false": 0, "f": 0, "0": 0}
_TIMESTAMP_TYPES = {"timestamp", "timestamp without time zone"}


class _Shown(str):
    """A value the app displays as text without quotes (a date or a timestamp)."""

    def __repr__(self) -> str:
        return str(self)


def _data_type(column: dict) -> str:
    return str(column.get("data_type") or "").lower()


def _qlik_date(value) -> str | None:
    try:
        day = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return f"{day.month}/{day.day}/{day.year}"


def _qlik_timestamp(value) -> str | None:
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    if moment.tzinfo is not None:
        return None
    hour = moment.hour % 12 or 12
    half = "AM" if moment.hour < 12 else "PM"
    return (
        f"{moment.month}/{moment.day}/{moment.year} "
        f"{hour}:{moment.minute:02d}:{moment.second:02d} {half}"
    )


def _qlik_value(data_type: str, value):
    """A sample value in the form the app holds it; a value it cannot read stays as it is."""
    if data_type == "boolean":
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, str) and value.strip().lower() in _BOOLEAN_TEXT:
            return _BOOLEAN_TEXT[value.strip().lower()]
        return value
    if data_type == "date" and (shown := _qlik_date(value)):
        return _Shown(shown)
    if data_type in _TIMESTAMP_TYPES and (shown := _qlik_timestamp(value)):
        return _Shown(shown)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _qlik_samples(column: dict) -> str:
    values = column.get("sample_values")
    data_type = _data_type(column)
    if isinstance(values, (list, tuple)):
        values = [_qlik_value(data_type, v) for v in values if v is not None]
    samples = rc._sample_values(values)
    if samples and data_type == "boolean":
        samples += f" ({_BOOLEAN_NOTE})"
    return samples


def _qlik_format(column: dict) -> str | None:
    """The format the app shows: its own for a date or a timestamp, else the catalog's."""
    data_type = _data_type(column)
    if data_type == "date":
        return f"{QLIK_DATE_FORMAT} (Qlik date)"
    if data_type in _TIMESTAMP_TYPES:
        return f"{QLIK_TIMESTAMP_FORMAT} (Qlik timestamp)"
    return column.get("format") or None


def field_line(view: FieldView, matched: bool = False) -> str:
    """One field, as `_column_line` writes one column, without the SQL type."""
    parts = [f"  [{view.field}]"]
    if matched:
        parts.append(rc._MATCH_MARK)
    column = view.column
    details = []
    if column.get("description"):
        details.append(rc._clip(column["description"], rc._MAX_DESCRIPTION_CHARS))
    if samples := _qlik_samples(column):
        details.append(f"values: {samples}")
    if fmt := _qlik_format(column):
        details.append(f"format: {fmt}")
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
