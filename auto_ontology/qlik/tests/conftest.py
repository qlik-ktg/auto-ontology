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
]


@pytest.fixture
def fm(tmp_path: Path) -> FieldMap:
    return FieldMap.load(write_fm(tmp_path, tables=FM_TABLES), "schema_prefixed")
