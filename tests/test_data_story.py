import re

import numpy as np
import pandas as pd
import pytest

from helper.data_story import build_story, _numbers


def _dated():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01", "2024-04-01"]),
        "a": [150.0, 100.0, 120.0, 200.0],
        "b": [40.0, 50.0, 45.0, 30.0],
        "region": ["x", "y", "x", "y"],
    })


def _plain():
    return pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0, 50.0], "w": [5, 6, 7, 8, 9], "g": list("ababa")})


def test_structure_opening_three_points_closing():
    r = build_story(_dated())
    assert r["opening"] and len(r["points"]) == 3 and r["closing"]
    assert r["text"].count("\n\n") >= 4 and "1)" in r["text"] and "3)" in r["text"] and r["reworded"] is False
    assert any("\u0600" <= ch <= "\u06ff" for ch in r["text"])


def test_kpi_changes_only_with_a_date_column():
    assert "أكبر التغيرات" in build_story(_dated())["text"]
    assert "أكبر التغيرات" not in build_story(_plain())["text"]


def test_numbers_come_from_the_data_not_invented():
    r = build_story(_dated())
    assert "4 صف" in r["text"] and "100.0%" in r["text"] and "40.0%" in r["text"]


def test_why_result_is_included_when_given():
    why = {"m": "a", "d": "region", "mode": "temporal", "items": [{"category": "x", "delta": 1234.5, "pct": 3.0}]}
    r = build_story(_plain(), why)
    assert "+1,234.50" in r["text"] and "«x»" in r["text"]
    halves = build_story(_plain(), {**why, "mode": "halves"})
    assert "مش تغيّر زمني" in halves["text"]


def test_works_without_llm_and_never_raises():
    for bad in (None, 5, "x", pd.DataFrame(), pd.DataFrame({"t": ["a", "b"]}), pd.DataFrame({"a": [1]})):
        r = build_story(bad)
        assert r["text"] == "" and r["points"] == []
    assert build_story(_plain(), why={"junk": 1})["text"]


def test_llm_reword_accepted_when_numbers_identical():
    def llm(prompt):
        lines = prompt.split("\n")[1:]
        return "\n".join("قصة: " + ln for ln in lines)
    r = build_story(_dated(), llm_client=llm)
    assert r["reworded"] is True and r["text"].count("قصة:") == 5


def test_llm_that_changes_a_number_is_rejected():
    def llm(prompt):
        return "\n".join(ln.replace("4", "5") for ln in prompt.split("\n")[1:])
    base = build_story(_dated())
    r = build_story(_dated(), llm_client=llm)
    assert r["reworded"] is False and r["text"] == base["text"]


@pytest.mark.parametrize("reply", ["", "سطر واحد بس", None, 123])
def test_llm_bad_reply_or_error_falls_back(reply):
    def llm(prompt):
        return reply
    assert build_story(_dated(), llm_client=llm)["reworded"] is False

    def boom(prompt):
        raise RuntimeError("x")
    assert build_story(_dated(), llm_client=boom)["reworded"] is False


def test_numbers_helper_normalizes():
    assert _numbers("1,234.50 و٣٫٥ و 7.") == sorted(["1234.50", "3.5", "7"])


def test_no_mutation_of_input():
    d = _dated()
    o = d.copy()
    build_story(d)
    pd.testing.assert_frame_equal(d, o)
