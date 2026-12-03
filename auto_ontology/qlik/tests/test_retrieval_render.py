# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""`field_line` writes values and formats in the form the Qlik app holds them."""

from __future__ import annotations

from auto_ontology.qlik.retrieval.render import (
    QLIK_DATE_FORMAT,
    QLIK_TIMESTAMP_FORMAT,
    FieldView,
    field_line,
)


def line(data_type, values=None, fmt=None, description="d"):
    column = {
        "description": description,
        "data_type": data_type,
        "format": fmt,
        "sample_values": values,
    }
    return field_line(FieldView("f", column))


def test_formats_match_the_app():
    # Read on the golden app with the Engine on 2026-12-03 (Date() and Timestamp() of 2016-05-31 15:57:19).
    assert QLIK_DATE_FORMAT == "M/D/YYYY"
    assert QLIK_TIMESTAMP_FORMAT == "M/D/YYYY h:mm:ss TT"


def test_boolean_values_are_the_integers_qlik_holds():
    text = line("boolean", [True, False])
    assert "values: 1, 0" in text
    assert "1 = true, 0 = false; True() is -1" in text
    assert "True" not in text.replace("True()", "")


def test_boolean_with_one_sample():
    assert "values: 1 (1 = true, 0 = false; True() is -1)" in line("boolean", [True])


def test_integral_float_in_an_integer_column_is_an_integer():
    assert "values: 45, 46" in line("integer", [45.0, 46.0])
    assert "values: 947" in line("bigint", [947.0])


def test_non_integral_number_is_kept():
    assert "values: 97.2, -10" in line("numeric", [97.2, -10])


def test_text_values_are_kept():
    assert "values: '17639', 'Zionsville'" in line(
        "character varying", ["17639", "Zionsville"]
    )


def test_date_gets_the_app_format():
    text = line("date", fmt="YYYY-MM-DD")
    assert "format: M/D/YYYY (Qlik date)" in text
    assert "YYYY-MM-DD" not in text


def test_timestamp_gets_the_app_format_with_or_without_a_catalog_format():
    for fmt in ("YYYY-MM-DD HH:MM:SS", None):
        text = line("timestamp without time zone", fmt=fmt)
        assert "format: M/D/YYYY h:mm:ss TT (Qlik timestamp)" in text
        assert "HH:MM:SS" not in text


def test_other_format_is_kept():
    assert "format: 0.00" in line("numeric", fmt="0.00")


def test_no_values_and_no_format():
    assert line("text", description=None) == "  [f]"
