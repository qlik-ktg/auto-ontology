# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`qlik_search`: the ReAct `retrieve` call, with Qlik names in its result.

The search runs the steps of `react/catalog.py:retrieve`, in the same order and
with the same counts, through the same upstream functions:

1. the meaning search over `Term` and `ColumnAttribute`, on the question;
2. a meaning search over `QlikAttribute` (`QLIK_ATTRIBUTE_K` hits). The vector
   hit keeps only its ID, so the attribute is read from `accepted.json`;
3. the uncovered physical hits, and the name search: once on the question, and
   once for each source name of a Qlik name in the question, as one word;
4. the graph step: the tables of the hits and of each Qlik attribute's
   `sources`, then the association routes from the new tables to the known
   tables and to each other, at most `_JOIN_PAIRS_PER_CALL` lookups.

The sibling step does not run, and `SqlAttribute` and `CustomAnalysis` are not
searched (both are empty in Qlik mode).

Every catalog row is translated through `QlikNames` before `render.py` writes
it. A source table becomes one block for each of its stems, with that stem's
own fields. An item with no Qlik form is dropped and counted in `dropped`.

Designer decision 12 and ruling R-6 change four things (recorded deviations):

- an alias stem renders as one compact `ALIAS` line when the original stem of
  its table is rendered in this call or is in the token. It renders in full
  only when the question names it or its table has no original stem. The line
  is not a full block, so its stem does not enter `shown_in_full` or the token;
- a table with alias stems therefore never becomes seen (`seen_tables` needs
  every stem in the token), so its association pairs repeat each call;
- the `QLIK ATTRIBUTE` blocks come before the table blocks;
- the `Known tables:` line counts against `max_observation_chars()`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from auto_ontology.dal.attributes import find_join_path
from auto_ontology.dal.datasources import fetch_tables_by_ids
from auto_ontology.qlik.attributes import LABEL_QLIK_ATTRIBUTE
from auto_ontology.qlik.fieldmap import SourceColumn
from auto_ontology.qlik.retrieval import render
from auto_ontology.qlik.retrieval.names import QlikNames
from auto_ontology.qlik.retrieval.render import FieldView
from auto_ontology.qlik.retrieval.state import (
    KnownTables,
    catalog_loader,
    context_from_known,
    next_token,
)
from auto_ontology.retrieval.data_access.semantic_search import search_semantic_index
from auto_ontology.retrieval.text_to_sql.react import catalog as rc
from auto_ontology.retrieval.text_to_sql.react import config
from auto_ontology.retrieval.text_to_sql.react.context import ToolContext
from auto_ontology.semantic.constants import LABEL_TERM
from auto_ontology.utils.retriever import get_semantic_objects_retriever

#: Hits of the `QlikAttribute` search: the count of `SqlAttribute`, which it replaces.
QLIK_ATTRIBUTE_K = 3

#: The kinds of `retrieve`'s meaning search that hold rows in Qlik mode.
_MEANING_KINDS = ["term", "attribute"]

DROP_KEYS = (
    "column_without_field",
    "table_without_stem",
    "association_without_key_field",
    "reference_without_key_field",
    "qlik_attribute_unknown",
    "qlik_attribute_other_database",
)


@dataclass(frozen=True)
class SearchResult:
    text: str
    known_tables: list[str]
    ignored_known_tables: list[str]
    shown_in_full: list[str]
    dropped: dict[str, int]
    association_pairs: list[list[str]] = field(default_factory=list)
    #: The ontology items whose text is in `text`, in render order, each once:
    #: `{"item_id": <the item's id>, "kind": "term" | "column_attribute" |
    #: "qlik_attribute"}`. See `_rendered_items`.
    rendered_items: list[dict] = field(default_factory=list)


def _fk_target(semantic_fk: object) -> SourceColumn | None:
    parts = str(semantic_fk or "").split(".")
    if len(parts) != 3 or not all(parts):
        return None
    return SourceColumn(*parts)


def _stem_views(
    table: dict, names: QlikNames, dropped: dict[str, int]
) -> list[tuple[str, list[FieldView]]]:
    """Each stem of *table* with its fields, the original stem first.

    A column that no stem holds is dropped and counted once. A reference whose
    column shares no key field with its target, in that stem, is dropped and
    counted once for that stem.
    """
    schema = str(table.get("schema_name") or "")
    name = str(table.get("name") or "")
    stems = names.stems_for_table(schema, name)
    views: dict[str, list[FieldView]] = {stem: [] for stem in stems}
    for column in table.get("columns") or []:
        column_name = str(column.get("name") or "")
        target = _fk_target(column.get("semantic_fk"))
        held = False
        for stem in stems:
            qlik_field = names.field_in_stem(schema, name, column_name, stem)
            if qlik_field is None:
                continue
            held = True
            references: list[tuple[str, str]] = []
            if column.get("semantic_fk"):
                triples = (
                    names.associations_between(
                        SourceColumn(schema, name, column_name), target
                    )
                    if target is not None
                    else []
                )
                references = [
                    (key, other)
                    for own, other, key in triples
                    if own.lower() == stem.lower()
                ]
                if not references:
                    dropped["reference_without_key_field"] += 1
            views[stem].append(FieldView(qlik_field, column, references))
        if not held:
            dropped["column_without_field"] += 1
    return [(stem, views[stem]) for stem in stems]


def _matched_fields(views: list[FieldView], matched_columns: set[str]) -> set[str]:
    return {
        v.field.lower()
        for v in views
        if str(v.column.get("name") or "").lower() in matched_columns
    }


def _matched_views(
    views: list[FieldView], matched_columns: set[str]
) -> list[FieldView]:
    return [
        v for v in views if str(v.column.get("name") or "").lower() in matched_columns
    ]


def _full_views(
    table: dict, views: list[FieldView], matched_columns: set[str]
) -> tuple[list[FieldView], int]:
    """The fields of one stem that its full block shows, and how many it hides."""
    # `_shown_columns` picks the source columns to show; it sees this stem's only.
    chosen, hidden = rc._shown_columns(
        {"columns": [v.column for v in views], "pk": table.get("pk") or []},
        matched_columns,
    )
    by_column = {id(v.column): v for v in views}
    return [by_column[id(c)] for c in chosen], hidden


def _full_block(
    table: dict, stem: str, views: list[FieldView], matched_columns: set[str]
) -> str:
    shown, hidden = _full_views(table, views, matched_columns)
    return render.table_block(
        stem,
        table.get("description"),
        shown,
        _matched_fields(views, matched_columns),
        hidden,
    )


def _short_views(
    table: dict, views: list[FieldView], matched_columns: set[str]
) -> list[FieldView]:
    """The fields of one stem that its short block keeps."""
    keys = {str(k) for k in table.get("pk") or []}
    return [
        v
        for v in views
        if str(v.column.get("name") or "").lower() in matched_columns
        or str(v.column.get("name")) in keys
        or v.column.get("semantic_fk")
    ]


def _short_block(
    table: dict, stem: str, views: list[FieldView], matched_columns: set[str]
) -> str:
    kept = _short_views(table, views, matched_columns)
    return render.short_table_block(
        stem,
        table.get("description"),
        kept,
        _matched_fields(views, matched_columns),
        len(views) - len(kept),
    )


def _earlier_block(
    table: dict, stem: str, views: list[FieldView], matched_columns: set[str]
) -> str | None:
    """A known stem, with the fields the search matched; None when it matched none."""
    shown = _matched_views(views, matched_columns)
    if not shown:
        return None
    return render.earlier_block(stem, table.get("description"), shown)


def _alias_line(
    stem: str,
    original: str,
    views: list[FieldView],
    key_fields: set[str],
    matched_columns: set[str],
) -> str:
    """The compact line of an alias stem: its key fields and its matched fields."""
    keys = [v.field for v in views if v.field in key_fields]
    matched = [
        v.field
        for v in views
        if str(v.column.get("name") or "").lower() in matched_columns
        and v.field not in keys
    ]
    return render.alias_line(
        stem, original, list(dict.fromkeys(keys)), list(dict.fromkeys(matched))
    )


def _column_names(views: list[FieldView]) -> frozenset[str]:
    """The lower-case source column names of *views*."""
    return frozenset(str(v.column.get("name") or "").lower() for v in views)


def _alias_columns(
    views: list[FieldView], key_fields: set[str], matched_columns: set[str]
) -> frozenset[str]:
    """The source columns that `_alias_line` shows: its key and matched fields."""
    return _column_names(
        [
            v
            for v in views
            if v.field in key_fields
            or str(v.column.get("name") or "").lower() in matched_columns
        ]
    )


@dataclass(frozen=True)
class _Shown:
    """What a table block shows: its table and the source columns it names.

    `short_columns` is None when the block has no shorter form.
    """

    table_id: str
    columns: frozenset[str]
    short_columns: frozenset[str] | None = None


def _rendered_items(
    blocks: list[str],
    kept: dict[str, str],
    qlik_attributes: dict[str, dict],
    shown: dict[str, _Shown],
    origins: list[dict],
) -> list[dict]:
    """The ontology items whose text is in the result, in render order, each once.

    An item counts as rendered when the call writes a full, shortened, compact
    or `shown earlier` block for it. A block cut by the size cap is only named
    in `ALSO FOUND`, so it renders nothing. Per kind:

    - a Qlik attribute: its own block is in the text;
    - a Term: a block of a table that the Term stands for is in the text;
    - a column attribute: a block of its table is in the text and shows its column.

    *blocks* is every block in text order. *kept* maps a block to the text that
    the size cap wrote for it (the block, or its short form).
    """
    items: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, item_id: str) -> None:
        if (kind, item_id) not in seen:
            seen.add((kind, item_id))
            items.append({"item_id": item_id, "kind": kind})

    for block in blocks:
        written = kept.get(block)
        if written is None:
            continue
        if block in qlik_attributes:
            add("qlik_attribute", str(qlik_attributes[block].get("id")))
            continue
        if block not in shown:
            continue
        info = shown[block]
        columns = info.columns
        if written != block and info.short_columns is not None:
            columns = info.short_columns
        for origin in origins:
            if info.table_id not in origin["table_ids"]:
                continue
            if origin["label"] == LABEL_TERM:
                add("term", origin["id"])
            elif str(origin["column"] or "").lower() in columns:
                add("column_attribute", origin["id"])
    return items


def _qlik_attributes(
    database_name: str, query: str, names: QlikNames, dropped: dict[str, int]
) -> list[dict]:
    """The accepted Qlik attributes the meaning search finds for *query*."""
    hits = search_semantic_index(
        get_semantic_objects_retriever(),
        query,
        label_filter=[LABEL_QLIK_ATTRIBUTE],
        per_label_k=QLIK_ATTRIBUTE_K,
        database_name=database_name,
    )
    records: list[dict] = []
    for hit in hits:
        record = names.attribute(str(hit.get("id")))
        if record is None:
            dropped["qlik_attribute_unknown"] += 1
        elif record.get("database_name") != database_name:
            dropped["qlik_attribute_other_database"] += 1
        elif all(r.get("id") != record.get("id") for r in records):
            records.append(record)
    return records


def _attribute_table_ids(database_name: str, records: list[dict]) -> list[str]:
    """Catalog table IDs of the attributes' `sources`, in order."""
    pairs: list[tuple[str, str]] = []
    for record in records:
        for source in record.get("sources") or []:
            if not isinstance(source, dict):
                continue
            pair = (str(source.get("schema") or ""), str(source.get("table") or ""))
            if pair[1] and pair not in pairs:
                pairs.append(pair)
    if not pairs:
        return []
    loaded = catalog_loader(database_name)(pairs)
    ids: list[str] = []
    for schema, name in pairs:
        for table_id, table in loaded.items():
            same = (table.get("name") or "").lower() == name.lower() and (
                not schema or (table.get("schema_name") or "").lower() == schema.lower()
            )
            if same and str(table_id) not in ids:
                ids.append(str(table_id))
    return ids


def _hop_triples(hop: dict, names: QlikNames) -> list[tuple[str, str, str]]:
    return names.associations_between(
        SourceColumn(
            str(hop.get("source_schema") or ""),
            str(hop.get("source_table") or ""),
            str(hop.get("source_column") or ""),
        ),
        SourceColumn(
            str(hop.get("target_schema") or ""),
            str(hop.get("target_table") or ""),
            str(hop.get("target_column") or ""),
        ),
    )


def _association_blocks(
    ctx: ToolContext,
    new_tables: list[dict],
    names: QlikNames,
    dropped: dict[str, int],
    pairs: list[list[str]],
) -> list[str]:
    """`_join_lines` with Qlik associations; each lookup is added to *pairs*.

    A route with a hop that shares no key field is dropped and counted.
    """
    blocks: list[str] = []
    lookups = 0
    others = list(ctx.seen_tables.values()) + new_tables
    for table in new_tables:
        for other in others:
            pair = frozenset((str(table["id"]), str(other["id"])))
            if len(pair) < 2 or pair in ctx.joined_pairs:
                continue
            if lookups >= rc._JOIN_PAIRS_PER_CALL:
                return blocks
            lookups += 1
            ctx.joined_pairs.add(pair)
            pairs.append(sorted(pair))
            anchor = rc._anchor_column_id(table)
            dest = rc._anchor_column_id(other)
            if not anchor or not dest:
                continue
            hops = find_join_path(anchor, dest)
            if not hops:
                continue
            route = [_hop_triples(hop, names) for hop in hops]
            if not all(route):
                dropped["association_without_key_field"] += 1
                continue
            ctx.join_paths.append({"path": hops})
            blocks.append(render.association_block(route))
    return blocks


def _result(
    text: str,
    known: KnownTables,
    shown_in_full: list[str],
    dropped: dict[str, int],
    pairs: list[list[str]],
    rendered_items: list[dict] | None = None,
) -> SearchResult:
    token = next_token(known, shown_in_full)
    parts = [text, render.token_line(token)] if text else [render.token_line(token)]
    return SearchResult(
        text="\n\n".join(parts),
        known_tables=token,
        ignored_known_tables=list(known.ignored),
        shown_in_full=list(shown_in_full),
        dropped=dropped,
        association_pairs=pairs,
        rendered_items=list(rendered_items or []),
    )


def qlik_search(
    database_name: str, question: str, known_tables: list[str], names: QlikNames
) -> SearchResult:
    """Search the ontology for *question* and render the result with Qlik names."""
    dropped = dict.fromkeys(DROP_KEYS, 0)
    pairs: list[list[str]] = []
    ctx, known = context_from_known(
        database_name, known_tables, names, load_tables=catalog_loader(database_name)
    )
    accepted = {stem.lower() for stem in known.accepted}
    query = (question or "").strip()
    if not query:
        return _result(
            "Error: query is empty. Say what you are looking for.",
            known,
            [],
            dropped,
            pairs,
        )

    # Steps 1-3, in `retrieve`'s order.
    labels = rc.resolve_kinds(_MEANING_KINDS)
    meaning = rc._meaning_hits(ctx, query, labels)
    records = _qlik_attributes(database_name, query, names, dropped)
    physical = rc._uncovered_physical_hits(ctx, query, labels)
    by_name = [rc._name_hits(ctx, query, labels)]
    by_name += [rc._name_hits(ctx, term, labels) for term in names.source_terms(query)]
    hits = rc._merge_hits(meaning, physical, *by_name)

    # Step 4: the graph step.
    origins: list[dict] = []
    table_ids, matched = rc._resolve_tables(ctx, hits, origins)
    for table_id in _attribute_table_ids(database_name, records):
        if table_id not in table_ids:
            table_ids.append(table_id)
    matched_lower = {
        tid: {str(c).lower() for c in columns} for tid, columns in matched.items()
    }
    new_ids = [tid for tid in table_ids if tid not in ctx.seen_tables]
    fetched = {str(t["id"]): t for t in fetch_tables_by_ids(new_ids)}
    found: list[dict] = []
    for tid in new_ids:
        table = fetched.get(tid)
        if table is None or not rc._in_database(ctx, table):
            continue
        if not names.stems_for_table(table.get("schema_name"), str(table.get("name"))):
            dropped["table_without_stem"] += 1
            continue
        found.append(table)
    limit = config.max_tables_per_retrieve()
    new_tables = found[:limit]
    past_limit = [
        stem
        for table in found[limit:]
        for stem in names.stems_for_table(table.get("schema_name"), str(table["name"]))
        if stem.lower() not in accepted
    ]

    # The table blocks. An alias stem gets one compact `ALIAS` line unless the
    # question names it or its table has no original stem (decision 12, R-6).
    key_fields = names.key_fields()
    table_blocks: list[str] = []
    full_blocks: list[tuple[str, str]] = []
    short_blocks: dict[str, str] = {}
    shown_by_block: dict[str, _Shown] = {}
    block_names: dict[str, str] = {}
    earlier_by_table: dict[str, list[str]] = {}
    for table in new_tables:
        tid = str(table["id"])
        columns = matched_lower.get(tid, set())
        views_by_stem = _stem_views(table, names, dropped)
        earlier_of = {
            stem: _earlier_block(table, stem, views, columns)
            for stem, views in views_by_stem
            if stem.lower() in accepted
        }
        for stem, views in views_by_stem:
            earlier_text = earlier_of.get(stem)
            if earlier_text is not None:
                shown_by_block[earlier_text] = _Shown(
                    tid, _column_names(_matched_views(views, columns))
                )
        original = next(
            (s for s, _ in views_by_stem if names.role(s) == "original"), None
        )
        # Ruling R-6: the original counts as in the result when this call renders
        # it or the token holds it. A new table's original stem is always one of
        # the two (a full block when it is not known). So an alias stem renders
        # in full only when the question names it or its table has no original
        # stem. A table with alias stems never becomes seen, so its association
        # pairs repeat each call (recorded deviation).
        original_in_result = original is not None
        for stem, views in views_by_stem:
            if stem.lower() in accepted:
                if earlier_of[stem] is not None:
                    earlier_by_table.setdefault(tid, []).append(earlier_of[stem])
                continue
            if (
                stem != original
                and original_in_result
                and not names.names_stem(query, stem)
            ):
                line = _alias_line(stem, original, views, key_fields, columns)
                table_blocks.append(line)
                block_names[line] = stem
                shown_by_block[line] = _Shown(
                    tid, _alias_columns(views, key_fields, columns)
                )
                continue
            full = _full_block(table, stem, views, columns)
            table_blocks.append(full)
            full_blocks.append((stem, full))
            short_blocks[full] = _short_block(table, stem, views, columns)
            block_names[full] = stem
            shown_by_block[full] = _Shown(
                tid,
                _column_names(_full_views(table, views, columns)[0]),
                _column_names(_short_views(table, views, columns)),
            )
    for tid in table_ids:
        if tid in ctx.seen_tables and matched_lower.get(tid):
            table = ctx.seen_tables[tid]
            for stem, views in _stem_views(table, names, dropped):
                block = _earlier_block(table, stem, views, matched_lower[tid])
                if block is not None:
                    earlier_by_table.setdefault(tid, []).append(block)
                    shown_by_block[block] = _Shown(
                        tid,
                        _column_names(_matched_views(views, matched_lower[tid])),
                    )
    earlier = [block for tid in table_ids for block in earlier_by_table.get(tid, [])]

    # The order of `retrieve`, except that the Qlik attributes come first
    # (decision 12): attributes, new stems, associations, stems shown earlier.
    named: list[str] = []
    attribute_of: dict[str, dict] = {}
    for record in records:
        block = render.qlik_attribute_block(record)
        named.append(block)
        attribute_of[block] = record
        block_names[block] = render.qlik_attribute_header(record)
    named += table_blocks
    named += _association_blocks(ctx, new_tables, names, dropped, pairs)
    named += earlier
    if not named:
        return _result(
            f"No matches for {query!r}. Try other words, an exact column or table "
            "name, or a broader query.",
            known,
            [],
            dropped,
            pairs,
        )

    # The token line counts against the cap: reserve the longest token this
    # call can return, the known stems plus every full block.
    longest = next_token(known, [stem for stem, _ in full_blocks])
    reserve = len(render.token_line(longest)) + 2
    text, kept = rc._cap(
        named,
        short_blocks,
        block_names,
        past_limit,
        quiet=set(earlier),
        limit=config.max_observation_chars() - reserve,
        unnamed_noun="association lines",
    )
    # Only a stem shown in full counts as shown: one the cap cut or shortened
    # must come back in full when a later search finds it again.
    shown_in_full = [stem for stem, full in full_blocks if kept.get(full) == full]
    rendered = _rendered_items(named, kept, attribute_of, shown_by_block, origins)
    return _result(text, known, shown_in_full, dropped, pairs, rendered)
