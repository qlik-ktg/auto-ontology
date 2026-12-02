# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`qlik_search` on the read-only WWI catalog and the local embedder.

Skipped unless `AOQ_LIVE_CATALOG=1`. Needs `POSTGRES_*`, `EMBED_ENDPOINT`,
`EMBED_MODEL`, `AOQ_FIELD_MAP`, `AOQ_ONTOLOGY` and `AOQ_QLIK_ATTRIBUTES`. The
test only reads the catalog.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("AOQ_LIVE_CATALOG") != "1",
    reason="needs the read-only WWI catalog: set AOQ_LIVE_CATALOG=1",
)

SQL_NAME = re.compile(r"\b(sales|application|purchasing|warehouse)\.\w+", re.IGNORECASE)
QUESTION = "supplier payment days"


def test_live_wwi_search():
    from auto_ontology.qlik.retrieval.names import QlikNames
    from auto_ontology.qlik.retrieval.search import qlik_search

    field_map = Path(os.environ["AOQ_FIELD_MAP"])
    names = QlikNames.load(
        Path(os.environ["AOQ_ONTOLOGY"]),
        field_map,
        Path(os.environ["AOQ_QLIK_ATTRIBUTES"]),
        os.environ.get("AOQ_NAMING", "schema_prefixed"),
    )
    stems = {t["stem"].lower() for t in json.loads(field_map.read_text())["tables"]}

    first = qlik_search("wideworldimporters", QUESTION, [], names)
    print("\n=== call 1 ===\n" + first.text)
    print(f"dropped={first.dropped} pairs={first.association_pairs}")
    text = first.text
    assert re.search(r"^TABLE ", text, re.MULTILINE)
    assert re.search(r"^  Expression: ", text, re.MULTILINE)
    assert SQL_NAME.search(text) is None
    assert "SQL:" not in text
    assert "JOIN " not in text
    assert "SIMILAR" not in text
    assert first.known_tables
    assert all(stem.lower() in stems for stem in first.known_tables)

    second = qlik_search("wideworldimporters", QUESTION, first.known_tables, names)
    print("\n=== call 2 ===\n" + second.text)
    print(f"dropped={second.dropped} pairs={second.association_pairs}")
    assert second.known_tables[: len(first.known_tables)] == first.known_tables
    assert second.ignored_known_tables == []
