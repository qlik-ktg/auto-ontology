# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures for the Qlik-mode tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from auto_ontology.qlik.fieldmap import FieldMap


def table(
    name: str,
    fields: list[tuple] | None = None,
    role: str = "original",
    source_table: str | None = None,
) -> dict:
    """Build one field-map table.

    `fields` holds (field, source) or (field, source, derived) tuples. `source`
    is one column name or a list of column names. `derived` defaults to false.
    """
    out = []
    for item in fields or []:
        field, source = item[0], item[1]
        derived = item[2] if len(item) > 2 else False
        sources = [source] if isinstance(source, str) else list(source)
        out.append({"field": field, "source": sources, "derived": derived})
    return {
        "stem": name,
        "role": role,
        "source_table": name if source_table is None else source_table,
        "fields": out,
    }


def write_fm(
    tmp_path: Path, tables: list[dict] | None = None, version: int = 1
) -> Path:
    path = tmp_path / "field_map.json"
    path.write_text(json.dumps({"version": version, "tables": tables or []}))
    return path


FM_TABLES = [
    table(
        "application__cities",
        [
            ("application__cities_cityname", "cityname"),
            ("deliverycityid__2", "cityid"),
        ],
    ),
    table(
        "sales__customers",
        [
            ("deliverycityid__2", "deliverycityid"),
            ("sales__customers_customername", "customername"),
        ],
    ),
    table(
        "sales__customers__via_postalcityid",
        [
            ("deliverycityid__2", "postalcityid"),
            ("sales__customers__via_postalcityid_customername", "customername"),
        ],
        role="alias",
        source_table="sales__customers",
    ),
    table(
        "sales__orderlines",
        [
            ("sales__orderlines_quantity", "quantity"),
            ("sales__orderlines_unitprice", "unitprice"),
            ("sales__orderlines_taxrate", "taxrate"),
        ],
    ),
    table("sales__invoices", [("sales__invoices_cost", "cost")]),
]


@pytest.fixture
def fm(tmp_path: Path) -> FieldMap:
    return FieldMap.load(write_fm(tmp_path, tables=FM_TABLES), "schema_prefixed")


# --- catalog fakes for bridge_fks (no Postgres) ---------------------------------

CATALOG_COLUMNS = {
    ("application", "cities"): ["cityid", "cityname"],
    ("sales", "customers"): [
        "customerid",
        "customername",
        "deliverycityid",
        "postalcityid",
    ],
}
CATALOG_PK = {
    ("application", "cities"): ["cityid"],
    ("sales", "customers"): ["customerid"],
}


def catalog_rows(pk: dict | None = None) -> list[dict]:
    """Rows shaped like `_export_catalog`: `pk` holds a list of column names."""
    pk = CATALOG_PK if pk is None else pk
    rows = []
    for (schema, tbl), columns in CATALOG_COLUMNS.items():
        for position, column in enumerate(columns, start=1):
            rows.append(
                {
                    "db_name": "wwi",
                    "schema_name": schema,
                    "table_id": f"tbl:{tbl}",
                    "table_name": tbl,
                    "pk": pk.get((schema, tbl)),
                    "column_id": f"col:{tbl}.{column}",
                    "column_name": column,
                    "ordinal_position": position,
                }
            )
    return rows


class JoinGroups:
    """Fake `fetch_semantic_fk_join_groups` that records the defaults it is given."""

    def __init__(self, rows: list[dict]) -> None:
        self.rows = rows
        self.defaults: list[tuple[str, str, str]] = []

    def fetch(self, database_name: str) -> list[dict]:
        return list(self.rows)

    def set_default(self, source_table_id, target_attribute_id, column_id) -> None:
        self.defaults.append((source_table_id, target_attribute_id, column_id))


def join_group_row(column: str, schema: str = "sales", table: str = "customers"):
    return {
        "source_table_id": f"tbl:{table}",
        "source_table_name": table,
        "source_schema_name": schema,
        "source_column_id": f"col:{table}.{column}",
        "source_column_name": column,
        "target_attribute_id": "attr:cities.cityid",
    }
