# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`python -m auto_ontology.qlik`: Qlik-mode commands."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from auto_ontology.qlik.attributes import apply_checks, embed_accepted
from auto_ontology.utils.embedding import get_embed_params
from auto_ontology.vdb import get_semantic_vdb


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _apply_attributes(args: argparse.Namespace) -> int:
    candidates = _read_jsonl(args.candidates)
    checks = {item["id"]: item for item in _read_jsonl(args.checks)}
    accepted, rejected = apply_checks(candidates, checks)
    Path(args.out).write_text(
        json.dumps({"accepted": accepted, "rejected": rejected}, indent=2),
        encoding="utf-8",
    )
    written = 0
    if accepted:
        written = embed_accepted(
            args.database_name,
            accepted,
            vdb=get_semantic_vdb(database_name=args.database_name, reset=False),
            embed_params=get_embed_params(),
        )
    print(f"{len(accepted)} accepted, {len(rejected)} rejected, {written} embedded")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m auto_ontology.qlik")
    commands = parser.add_subparsers(dest="command", required=True)
    apply = commands.add_parser(
        "apply-attributes",
        help="apply the Engine checks to the candidates, and embed the accepted ones",
    )
    apply.add_argument("--database-name", required=True)
    apply.add_argument("--candidates", required=True, type=Path)
    apply.add_argument("--checks", required=True, type=Path)
    apply.add_argument("--out", required=True, type=Path)
    apply.set_defaults(handler=_apply_attributes)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
