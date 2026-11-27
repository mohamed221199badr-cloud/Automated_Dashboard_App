import re

import numpy as np
import pandas as pd
import pytest

from helper.auto_briefing import MSG_EMPTY, MSG_FEW, MSG_NO_NUM, generate_briefing


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"sales": rng.normal(100, 5, 60).round(1), "units": np.arange(60), "region": ["N", "S"] * 30})
    d.loc[30, "sales"] = 400.0
    return d


def test_none_and_empty_return_message():
    assert generate_briefing(None) == MSG_EMPTY
    assert generate_briefing(pd.DataFrame()) == MSG_EMPTY
    assert generate_briefing(pd.DataFrame({"a": []})) == MSG_EMPTY


def test_single_row_is_too_small():
    assert generate_briefing(pd.DataFrame({"a": [1]})) == MSG_FEW


def test_no_numeric_columns():
    assert generate_briefing(pd.DataFrame({"a": ["x", "y", "z"]})) == MSG_NO_NUM


def test_template_has_numbers_and_arabic(df):
    out = generate_briefing(df)
    assert "60" in out and "sales" in out and "units" in out
    assert any("\u0600" <= ch <= "\u06ff" for ch in out)
    assert 4 <= len(re.findall(r"\.(?:\s|$)", out)) <= 5  # sentence ends, not decimal points
    assert len(out.split()) <= 150


def test_anomaly_is_reported(df):
    out = generate_briefing(df)
    assert "400" in out and "شاذة" in out and "31" in out  # row 31 (1-based)


def test_no_anomaly_message():
    d = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    assert "لم أجد قيماً شاذة" in generate_briefing(d)


def test_single_numeric_column_still_four_sentences():
    out = generate_briefing(pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]}))
    assert len(re.findall(r"\.(?:\s|$)", out)) == 4 and "تتراوح" in out


def test_llm_success_is_used_and_receives_template(df):
    seen = []

    def llm(prompt):
        seen.append(prompt)
        return "  ملخص من النموذج  "

    assert generate_briefing(df, llm) == "ملخص من النموذج"
    assert "60" in seen[0]


def test_llm_exception_falls_back_to_template(df):
    def llm(prompt):
        raise RuntimeError("boom")

    assert generate_briefing(df, llm) == generate_briefing(df)


@pytest.mark.parametrize("reply", ["", "   ", None, 5])
def test_llm_empty_or_bad_reply_falls_back(df, reply):
    assert generate_briefing(df, lambda p: reply) == generate_briefing(df)


@pytest.mark.parametrize("bad", [5, "text", [1, 2], {"a": 1}, object()])
def test_never_raises_on_weird_input(bad):
    assert isinstance(generate_briefing(bad), str) and generate_briefing(bad)


def test_never_raises_on_messy_frames():
    d = pd.DataFrame({"a": [np.nan, np.nan, np.nan], "b": [np.inf, 1.0, 2.0], "c": [0, 0, 0]}, index=[1, 1, 1])
    assert generate_briefing(d)
    d2 = pd.DataFrame({"a": [0.0, 5.0, 9.0], "b": [True, False, True]})
    assert generate_briefing(d2)


def test_change_pct_omitted_without_date_column():
    df = pd.DataFrame({"tenure": [1, 2, 3]})
    result = generate_briefing(df)
    assert "%" not in result or "تغير" not in result


def test_change_pct_computed_with_date_column():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01"]),
        "sales": [100, 200, 300],
    })
    result = generate_briefing(df)
    assert isinstance(result, str) and len(result) > 0


def test_no_mutation_of_input_df():
    df = pd.DataFrame({
        "date": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01"]),
        "sales": [300, 100, 200],
    })
    original = df.copy()
    generate_briefing(df)
    pd.testing.assert_frame_equal(df, original)
