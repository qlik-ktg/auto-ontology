# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qlik-mode settings, read from the process environment.

Qlik mode is on when AOQ_QLIK_FIELD_MAP is set. With that variable unset,
`qlik_settings()` returns None and Auto Ontology runs as upstream does.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SOURCE_NAMING = ("schema_prefixed", "plain")
FK_SOURCE = ("bridge", "auto_ontology")


class QlikConfigError(RuntimeError):
    """A Qlik-mode setting is missing or wrong. The message is the variable name."""


@dataclass(frozen=True)
class QlikSettings:
    field_map: Path
    source_naming: Literal["schema_prefixed", "plain"]
    fk_source: Literal["bridge", "auto_ontology"]
    candidates: Path


def _choice(name: str, allowed: tuple[str, ...], default: str | None) -> str:
    value = os.environ.get(name)
    if value is None:
        if default is None:
            raise QlikConfigError(name)
        return default
    if value not in allowed:
        raise QlikConfigError(name)
    return value


def qlik_settings() -> QlikSettings | None:
    raw = os.environ.get("AOQ_QLIK_FIELD_MAP")
    if raw is None:
        return None
    field_map = Path(raw)
    if not field_map.is_file():
        raise QlikConfigError("AOQ_QLIK_FIELD_MAP")
    naming = _choice("AOQ_SOURCE_NAMING", SOURCE_NAMING, None)
    fk_source = _choice("AOQ_FK_SOURCE", FK_SOURCE, "bridge")
    candidates = os.environ.get("AOQ_QLIK_ATTRIBUTE_CANDIDATES")
    if not candidates:
        raise QlikConfigError("AOQ_QLIK_ATTRIBUTE_CANDIDATES")
    return QlikSettings(
        field_map=field_map,
        source_naming=naming,  # type: ignore[arg-type]
        fk_source=fk_source,  # type: ignore[arg-type]
        candidates=Path(candidates),
    )
