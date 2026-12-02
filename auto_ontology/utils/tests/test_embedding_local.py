"""Embedding through a local endpoint that needs no API key."""

from __future__ import annotations

import pytest

from auto_ontology.semantic import embed as embed_module
from auto_ontology.semantic.embed import build_semantic_embedder
from auto_ontology.utils.embedding import _text_prefix, embedding_enabled

_KEY_NAMES = (
    "EMBED_ENDPOINT",
    "EMBED_API_KEY",
    "DEFAULT_MODELS_API_KEY",
    "NVIDIA_API_KEY",
)


@pytest.fixture(autouse=True)
def _clean_embed_env(monkeypatch):
    for name in _KEY_NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fake_vdb(monkeypatch):
    """Replace get_semantic_vdb where embed.py looks it up, so no test opens Postgres."""
    sentinel = object()
    monkeypatch.setattr(
        embed_module, "get_semantic_vdb", lambda **_kwargs: sentinel
    )
    return sentinel


def test_local_endpoint_without_key_enables_embedding(monkeypatch):
    monkeypatch.setenv("EMBED_ENDPOINT", "http://127.0.0.1:1237/v1")
    assert embedding_enabled()


def test_no_endpoint_and_no_key_disables_embedding():
    assert not embedding_enabled()


def test_blank_endpoint_and_no_key_disables_embedding(monkeypatch):
    monkeypatch.setenv("EMBED_ENDPOINT", "   ")
    assert not embedding_enabled()


def test_key_alone_enables_embedding(monkeypatch):
    monkeypatch.setenv("EMBED_API_KEY", "SENTINEL-not-a-key")
    assert embedding_enabled()


def test_q8_model_gets_prefixes():
    assert _text_prefix("nemotron-3.5-embed-1b-q8_0", "query") == "query: "
    assert _text_prefix("nemotron-3.5-embed-1b-q8_0", "passage") == "passage: "


def test_nvfp4_model_keeps_prefixes():
    assert _text_prefix("nemotron-3.5-embed-1b-nvfp4", "query") == "query: "


def test_semantic_embedder_built_without_key(monkeypatch, fake_vdb):
    monkeypatch.setenv("EMBED_ENDPOINT", "http://127.0.0.1:1237/v1")
    embedder = build_semantic_embedder("db", reset=False)
    assert embedder is not None
    assert embedder.embed_params.api_key == ""
    assert embedder.vdb is fake_vdb


def test_semantic_embedder_disabled_without_endpoint_or_key(fake_vdb):
    assert build_semantic_embedder("db", reset=False) is None
