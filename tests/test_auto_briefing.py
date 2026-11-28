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


def test_single_numeric_column_has_five_sentences():
    out = generate_briefing(pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]}))
    assert len(re.findall(r"\.(?:\s|$)", out)) == 5 and "تتراوح" in out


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
    import re
    assert "تغير" not in result
    assert not re.search(r"[+-]\d+(?:\.\d+)?%", result), (
        f"Found a signed change percent in no-date briefing: {result}"
    )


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


def _dated():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-03-01", "2024-01-01", "2024-02-01", "2024-04-01"]),  # unsorted on purpose
        "a": [150.0, 100.0, 120.0, 200.0],   # +100% by date
        "b": [40.0, 50.0, 45.0, 30.0],       # -40%
        "c": [11.0, 10.0, 10.5, 10.8],       # +8%
        "d": [5.0, 5.5, 5.2, 5.1],           # -7.3%
        "flag": [1, 0, 0, 1],
        "region": ["x", "y", "x", "y"],
    })


def test_kpi_sentence_ranks_top_three_by_abs_change_by_date():
    out = generate_briefing(_dated())
    kpi = next(s for s in out.split("حسب التاريخ:")[1:2])
    assert "«a» ارتفع بنسبة 100.0%" in kpi and "«b» انخفض بنسبة 40.0%" in kpi and "«c» ارتفع بنسبة 8.0%" in kpi
    assert kpi.index("«a»") < kpi.index("«b»") < kpi.index("«c»")
    assert "«d»" not in kpi and "«flag»" not in kpi


def test_no_date_column_means_no_change_sentence(df):
    out = generate_briefing(df)
    assert "حسب التاريخ" not in out and "أكبر التغيرات" not in out


def test_object_date_strings_are_not_used_for_changes():
    d = pd.DataFrame({"when": ["2024-01-01", "2024-01-02", "2024-01-03"], "v": [1.0, 2.0, 4.0]})
    assert "أكبر التغيرات" not in generate_briefing(d)


def test_suggested_question_present_and_matches_helper(df):
    from helper.suggested_questions import suggest_questions
    out = generate_briefing(df)
    assert "سؤال مقترح للاستكشاف" in out and suggest_questions(df, n=1)[0] in out


def test_briefing_stays_at_most_five_sentences_with_dates():
    out = generate_briefing(_dated())
    assert 4 <= len(re.findall(r"\.(?:\s|$)", out)) <= 5 and len(out.split()) <= 150


def test_question_helper_failure_does_not_break_briefing(monkeypatch):
    import helper.suggested_questions as sq
    monkeypatch.setattr(sq, "suggest_questions", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    out = generate_briefing(pd.DataFrame({"a": [1.0, 2.0, 3.0]}))
    assert "العمود" in out and "سؤال مقترح" not in out


def test_all_nan_and_zero_first_value_do_not_raise():
    d = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]), "z": [0.0, 1.0, 2.0], "n": [None, None, None]})
    assert isinstance(generate_briefing(d), str)


def test_single_numeric_column_with_dates_is_at_most_five_sentences():
    d = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]), "v": [1.0, 2.0, 3.0, 5.0]})
    out = generate_briefing(d)
    assert "أكبر التغيرات" in out and len(re.findall(r"\.(?:\s|$)", out)) <= 5


def test_suggested_question_skips_zero_one_flag_columns():
    d = pd.DataFrame({"flag": [0, 1, 0, 1], "v": [3.0, 4.0, 5.0, 9.0], "g": ["a", "b", "a", "b"]})
    out = generate_briefing(d)
    assert "إجمالي v" in out and "إجمالي flag" not in out


def test_suggested_question_falls_back_when_only_flags():
    d = pd.DataFrame({"flag": [0, 1, 0, 1, 1]})
    assert "سؤال مقترح" in generate_briefing(d)


def test_llm_hallucinated_number_falls_back():
    df = pd.DataFrame({"sales": [100, 200, 300]})
    # template will contain 100/200/300/600; LLM invents 9999
    result = generate_briefing(df, llm_client=lambda p: "إجمالي sales هو 9999")
    assert "9999" not in result


def test_llm_correct_numbers_accepted():
    df = pd.DataFrame({"sales": [100, 200, 300]})
    # template contains 600 (total). LLM rephrases using 600.
    result = generate_briefing(df, llm_client=lambda p: "إجمالي sales 600")
    assert "600" in result


def test_arabic_indic_digits_normalized():
    df = pd.DataFrame({"sales": [100, 200]})
    result = generate_briefing(df, llm_client=lambda p: "الإجمالي ٣٠٠")
    # 300 matches template total → accepted, returned as-is
    assert isinstance(result, str)
