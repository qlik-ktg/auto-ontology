# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.qlik.settings import QlikConfigError, QlikSettings, qlik_settings
from auto_ontology.qlik.tests.conftest import write_fm

VARS = (
    "AOQ_QLIK_FIELD_MAP",
    "AOQ_SOURCE_NAMING",
    "AOQ_FK_SOURCE",
    "AOQ_QLIK_ATTRIBUTE_CANDIDATES",
)


@pytest.fixture
def qlik_env(monkeypatch, tmp_path):
    for name in VARS:
        monkeypatch.delenv(name, raising=False)
    fm = write_fm(tmp_path)
    monkeypatch.setenv("AOQ_QLIK_FIELD_MAP", str(fm))
    monkeypatch.setenv("AOQ_SOURCE_NAMING", "schema_prefixed")
    monkeypatch.setenv("AOQ_QLIK_ATTRIBUTE_CANDIDATES", str(tmp_path / "cand.json"))
    return monkeypatch, tmp_path, fm


def test_settings_off_without_field_map(monkeypatch):
    monkeypatch.delenv("AOQ_QLIK_FIELD_MAP", raising=False)
    assert qlik_settings() is None


def test_settings_name_the_missing_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("AOQ_QLIK_FIELD_MAP", str(write_fm(tmp_path)))
    monkeypatch.delenv("AOQ_SOURCE_NAMING", raising=False)
    with pytest.raises(QlikConfigError, match="AOQ_SOURCE_NAMING"):
        qlik_settings()


def test_settings_read_all_values(qlik_env):
    _, tmp_path, fm = qlik_env
    assert qlik_settings() == QlikSettings(
        field_map=fm,
        source_naming="schema_prefixed",
        fk_source="bridge",
        candidates=tmp_path / "cand.json",
    )


def test_fk_source_can_be_auto_ontology(qlik_env):
    monkeypatch, _, _ = qlik_env
    monkeypatch.setenv("AOQ_FK_SOURCE", "auto_ontology")
    assert qlik_settings().fk_source == "auto_ontology"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AOQ_SOURCE_NAMING", "weird"),
        ("AOQ_FK_SOURCE", "guess"),
        ("AOQ_QLIK_FIELD_MAP", "/nonexistent/field_map.json"),
    ],
)
def test_unknown_value_names_the_variable(qlik_env, name, value):
    monkeypatch, _, _ = qlik_env
    monkeypatch.setenv(name, value)
    with pytest.raises(QlikConfigError, match=name):
        qlik_settings()


def test_candidates_are_required(qlik_env):
    monkeypatch, _, _ = qlik_env
    monkeypatch.delenv("AOQ_QLIK_ATTRIBUTE_CANDIDATES")
    with pytest.raises(QlikConfigError, match="AOQ_QLIK_ATTRIBUTE_CANDIDATES"):
        qlik_settings()


def test_field_map_directory_is_refused(qlik_env):
    monkeypatch, tmp_path, _ = qlik_env
    monkeypatch.setenv("AOQ_QLIK_FIELD_MAP", str(tmp_path))
    with pytest.raises(QlikConfigError, match="AOQ_QLIK_FIELD_MAP"):
        qlik_settings()
