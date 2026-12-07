# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`python -m auto_ontology.qlik`: Qlik-mode commands."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from auto_ontology.qlik.attributes import apply_checks, embed_accepted
from auto_ontology.qlik.export import ExportRefused, export_ontology
from auto_ontology.qlik.guards import load_field_map
from auto_ontology.qlik.settings import qlik_settings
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


def _export(args: argparse.Namespace) -> int:
    settings = qlik_settings()
    if settings is None:
        print("qlik_mode_off: set AOQ_QLIK_FIELD_MAP", file=sys.stderr)
        return 2
    try:
        summary = export_ontology(
            args.database_name,
            load_field_map(settings),
            args.qlik_attributes,
            args.out,
            master_items=args.master_items,
            app_id=args.app_id,
            qlik_app_id=args.qlik_app_id,
        )
    except ExportRefused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    print(json.dumps(summary, sort_keys=True))
    vectors = summary["vectors"]
    return 1 if not vectors["Term"] or not vectors["ColumnAttribute"] else 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from auto_ontology.qlik.retrieval import service
    from auto_ontology.qlik.retrieval.app_map import AppMap
    from auto_ontology.qlik.retrieval.names import FrozenInputMismatch, QlikNames

    try:
        names = QlikNames.load(
            args.ontology,
            args.field_map,
            args.qlik_attributes,
            args.naming,
            database_name=args.database_name,
        )
        app_map = AppMap.load(args.app_map)
        digest = service.vector_digest(args.database_name)
        service.check_start(
            args.database_name,
            names,
            counts=service.default_counts,
            digest=digest,
            expected_digest=args.vector_digest,
        )
    except FrozenInputMismatch as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 1
    # Ruling R-14: a lint, not a filter. A count only, logged once.
    free_text = service.free_text_source_names(args.database_name, names)
    logging.getLogger(__name__).log(
        logging.WARNING if free_text else logging.INFO,
        "free text source names: %d",
        free_text,
    )
    print(
        json.dumps(
            {
                "database_name": args.database_name,
                "vector_digest": digest,
                "vectors": names.vectors,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    app = service.create_app(
        database_name=args.database_name,
        names=names,
        app_map=app_map,
        call_log=args.call_log,
        vector_digest=digest,
        free_text_source_names=free_text,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port)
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
    export = commands.add_parser(
        "export",
        help="write the ontology with its Qlik overlay, and refuse an unsafe freeze",
    )
    export.add_argument("--database-name", required=True)
    export.add_argument("--qlik-attributes", required=True, type=Path)
    export.add_argument("--out", required=True, type=Path)
    export.add_argument(
        "--master-items",
        type=Path,
        help="bridge master-items file; with --app-id and --qlik-app-id writes version 2",
    )
    export.add_argument("--app-id", help="app identity of the export (version 2)")
    export.add_argument(
        "--qlik-app-id", help="Qlik app ID the master-items file must belong to"
    )
    export.set_defaults(handler=_export)
    serve = commands.add_parser(
        "serve",
        help="serve the Qlik ontology search on 127.0.0.1, for one database",
    )
    serve.add_argument("--database-name", required=True)
    serve.add_argument("--ontology", required=True, type=Path)
    serve.add_argument("--qlik-attributes", required=True, type=Path)
    serve.add_argument("--field-map", required=True, type=Path)
    serve.add_argument("--naming", required=True, choices=("schema_prefixed", "plain"))
    serve.add_argument("--app-map", required=True, type=Path)
    serve.add_argument("--call-log", required=True, type=Path)
    serve.add_argument(
        "--vector-digest",
        help="refuse to start when the vector digest differs from this value",
    )
    serve.add_argument("--port", type=int, default=3011)
    serve.set_defaults(handler=_serve)
    args = parser.parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
