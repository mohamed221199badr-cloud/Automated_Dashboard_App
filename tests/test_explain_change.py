import pandas as pd

from helper.explain_change import explain_change


EMPTY = {"mode": "halves", "items": []}


def _df():
    # first half: A=10, B=10, C=10 ; second half: A=50, B=12, C=9
    return pd.DataFrame({
        "kpi": [10, 10, 10, 50, 12, 9],
        "group": ["A", "B", "C", "A", "B", "C"],
    })


def test_empty_df_returns_empty():
    assert explain_change(pd.DataFrame(), "kpi", "group") == EMPTY
    assert explain_change(None, "kpi", "group") == EMPTY


def test_missing_metric_column_returns_empty():
    assert explain_change(_df(), "nope", "group") == EMPTY


def test_missing_dimension_column_returns_empty():
    assert explain_change(_df(), "kpi", "nope") == EMPTY


def test_non_numeric_metric_returns_empty():
    df = pd.DataFrame({"kpi": ["a", "b", "c", "d"], "group": ["x", "y", "x", "y"]})
    assert explain_change(df, "kpi", "group") == EMPTY


def test_basic_ranking_works():
    out = explain_change(_df(), "kpi", "group")["items"]
    assert [r["category"] for r in out] == ["A", "B", "C"]
    assert out[0]["delta"] == 40 and out[0]["pct"] == 40 / 30 * 100
    assert out[1]["delta"] == 2 and out[2]["delta"] == -1


def test_respects_n_parameter():
    assert len(explain_change(_df(), "kpi", "group", n=1)["items"]) == 1
    assert len(explain_change(_df(), "kpi", "group", n=2)["items"]) == 2
    assert len(explain_change(_df(), "kpi", "group", n=10)["items"]) == 3
    assert explain_change(_df(), "kpi", "group", n=0) == EMPTY


def test_no_mutation_of_input_df():
    df = _df()
    original = df.copy()
    explain_change(df, "kpi", "group")
    pd.testing.assert_frame_equal(df, original)


def test_never_raises_on_garbage():
    assert explain_change(pd.DataFrame({"kpi": [None, None], "group": [None, None]}), "kpi", "group") == EMPTY
    for bad in (5, "text", [1, 2], {"kpi": 1}):
        assert explain_change(bad, "kpi", "group") == EMPTY
    assert explain_change(_df(), None, "group") == EMPTY
    assert explain_change(_df(), "kpi", "group", n="x") == EMPTY


def test_delta_sign_correct():
    up = pd.DataFrame({"kpi": [1, 1, 5, 5], "group": ["A", "A", "A", "A"]})
    down = pd.DataFrame({"kpi": [5, 5, 1, 1], "group": ["A", "A", "A", "A"]})
    assert explain_change(up, "kpi", "group")["items"][0]["delta"] > 0
    assert explain_change(down, "kpi", "group")["items"][0]["delta"] < 0


def test_no_date_column_is_halves_mode():
    r = explain_change(_df(), "kpi", "group")
    assert r["mode"] == "halves" and r["items"]


def test_date_column_is_temporal_and_sorts_a_copy():
    # rows are shuffled in time: by row order the change is A:-40, by date it is A:+40
    df = _df().iloc[::-1].reset_index(drop=True)
    df["when"] = pd.to_datetime(["2024-01-06", "2024-01-05", "2024-01-04", "2024-01-03", "2024-01-02", "2024-01-01"])
    original = df.copy()
    r = explain_change(df, "kpi", "group")
    assert r["mode"] == "temporal"
    assert r["items"][0]["category"] == "A" and r["items"][0]["delta"] == 40
    assert explain_change(df, "kpi", "group", mode="halves")["items"][0]["delta"] == -40
    pd.testing.assert_frame_equal(df, original)


def test_object_date_strings_are_not_parsed():
    df = _df()
    df["when"] = ["2024-01-01"] * 6
    assert explain_change(df, "kpi", "group")["mode"] == "halves"
