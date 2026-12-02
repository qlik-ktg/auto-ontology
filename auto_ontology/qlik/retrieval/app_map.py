# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The app map: which database each Qlik app ID belongs to.

The harness writes the file, version 1:

    {"version": 1, "apps": {"<app id>": {"database_name": "...", "role": "golden",
                                         "name": "..."}}}

`role` is `golden` or `replica`. The service reads the file once, at start.
"""

from __future__ import annotations

import json
from pathlib import Path

from auto_ontology.qlik.retrieval.names import FrozenInputMismatch

VERSION = 1


class UnknownApp(KeyError):
    """The app map holds no entry for this app ID."""


class AppMap:
    def __init__(self, databases: dict[str, str]) -> None:
        self._databases = dict(databases)

    @classmethod
    def load(cls, path: Path) -> AppMap:
        try:
            doc = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise FrozenInputMismatch(f"app map: cannot read {path}: {exc}") from exc
        if not isinstance(doc, dict) or doc.get("version") != VERSION:
            raise FrozenInputMismatch(
                f"app map: {path} is not a version {VERSION} file"
            )
        apps = doc.get("apps")
        if not isinstance(apps, dict):
            raise FrozenInputMismatch("app map: needs an apps object")
        databases: dict[str, str] = {}
        for app_id, entry in apps.items():
            database = entry.get("database_name") if isinstance(entry, dict) else None
            if not isinstance(database, str) or not database:
                raise FrozenInputMismatch(
                    f"app map: app {app_id!r} needs a database_name"
                )
            databases[app_id] = database
        return cls(databases)

    def lookup(self, app_id: str) -> str:
        """The database name of an app. Raises `UnknownApp` for another ID."""
        try:
            return self._databases[app_id]
        except KeyError:
            raise UnknownApp(app_id) from None
