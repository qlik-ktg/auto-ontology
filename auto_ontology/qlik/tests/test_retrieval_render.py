# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The blocks write values and formats in the form the Qlik app holds them.

The app forms were read on the golden app with the Engine on 2026-12-03: dates
show as M/D/YYYY, timestamps as M/D/YYYY h:mm:ss TT, booleans as 1/0 (True() is
-1), and whole numbers without a decimal part.
"""

from __future__ import annotations

from auto_ontology.qlik.retrieval.render import (
    FieldView,
    earlier_block,
    field_line,
    table_block,
)

NOTE = "1 = true, 0 = false; True() is -1"


def column(data_type, values=None, fmt=None, description="d"):
    return {
        "description": description,
        "data_type": data_type,
        "format": fmt,
        "sample_values": values,
    }


def line(data_type, values=None, fmt=None, description="d"):
    return field_line(FieldView("f", column(data_type, values, fmt, description)))


def test_boolean_values_are_the_integers_qlik_holds():
    text = line("boolean", [True, False])
    assert f"values: 1, 0 ({NOTE})" in text
    assert "True" not in text.replace("True()", "")


def test_boolean_stored_as_text_is_an_integer():
    assert f"values: 1, 0, 1, 0 ({NOTE})" in line(
        "boolean", ["true", "f", "T", "False"]
    )


def test_boolean_text_it_cannot_read_stays():
    assert "values: 'maybe'" in line("boolean", ["maybe"])


def test_integral_float_is_an_integer_in_every_number_column():
    assert "values: 45, 46" in line("integer", [45.0, 46.0])
    assert "values: 947" in line("bigint", [947.0])
    assert "values: 45, 97.2, -10" in line("numeric", [45.0, 97.2, -10])
    assert "values: 3" in line("double precision", [3.0])


def test_text_values_are_kept():
    text = line("character varying", ["17639", "Zionsville"])
    assert "values: '17639', 'Zionsville'" in text


def test_a_null_sample_is_not_shown():
    assert "values: 5" in line("integer", [None, 5])
    assert "values" not in line("integer", [None])


def test_date_values_and_format_are_the_apps():
    text = line("date", ["2016-05-31", "2013-01-01"], fmt="YYYY-MM-DD")
    assert "values: 5/31/2016, 1/1/2013" in text
    assert "format: M/D/YYYY (Qlik date)" in text
    assert "YYYY-MM-DD" not in text and "2016-05-31" not in text


def test_timestamp_values_and_format_are_the_apps():
    for fmt in ("YYYY-MM-DD HH:MM:SS", None):
        text = line(
            "timestamp without time zone",
            ["2016-05-31T15:57:19", "2013-01-01 00:00:00", "2013-07-01T12:05:09"],
            fmt=fmt,
        )
        assert (
            "values: 5/31/2016 3:57:19 PM, 1/1/2013 12:00:00 AM, 7/1/2013 12:05:09 PM"
            in text
        )
        assert "format: M/D/YYYY h:mm:ss TT (Qlik timestamp)" in text
        assert "HH:MM:SS" not in text


def test_a_date_it_cannot_read_stays():
    assert "values: 'soon'" in line("date", ["soon"])


def test_timestamp_with_a_time_zone_keeps_its_catalog_form():
    text = line(
        "timestamp with time zone",
        ["2016-05-31T15:57:19+00:00"],
        fmt="YYYY-MM-DD HH:MM:SSZ",
    )
    assert "values: '2016-05-31T15:57:19+00:00'" in text
    assert "format: YYYY-MM-DD HH:MM:SSZ" in text


def test_other_format_is_kept():
    assert "format: 0.00" in line("numeric", fmt="0.00")


def test_no_values_and_no_format():
    assert line("text", description=None) == "  [f]"


def test_full_and_earlier_blocks_use_the_app_forms():
    views = [
        FieldView("isdone", column("boolean", [True])),
        FieldView("orderdate", column("date", ["2016-05-31"], fmt="YYYY-MM-DD")),
    ]
    for text in (
        table_block("orders", None, views, set(), 0),
        earlier_block("orders", None, views),
    ):
        assert f"[isdone] — d; values: 1 ({NOTE})" in text
        assert (
            "[orderdate] — d; values: 5/31/2016; format: M/D/YYYY (Qlik date)" in text
        )
