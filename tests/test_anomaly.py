import numpy as np
import pandas as pd

from helper.anomaly import detect_anomalies

BASE = [10, 12, 11, 13, 9, 10, 12, 11, 10, 13, 9, 11, 12, 10, 11, 12, 10, 11, 13, 9]  # 20 normal values


def test_empty_df_returns_empty():
    assert detect_anomalies(pd.DataFrame()) == []


def test_none_df_returns_empty():
    assert detect_anomalies(None) == []


def test_no_numeric_columns_returns_empty():
    assert detect_anomalies(pd.DataFrame({"a": list("abcdefghijkl")})) == []


def test_small_data_returns_empty():
    assert detect_anomalies(pd.DataFrame({"x": [1, 2, 3, 4, 500]})) == []


def test_clear_outlier_detected():
    r = detect_anomalies(pd.DataFrame({"x": BASE + [40]}))
    assert len(r) == 1
    assert r[0]["severity"] == "high" and r[0]["row_index"] == 20 and r[0]["value"] == 40.0 and r[0]["column"] == "x"


def test_medium_severity():
    r = detect_anomalies(pd.DataFrame({"x": BASE + [16]}))  # z is about 2.84
    assert len(r) == 1 and r[0]["severity"] == "medium" and 2.5 < abs(r[0]["zscore"]) <= 3.0


def test_sorted_by_abs_zscore():
    df = pd.DataFrame({"a": BASE + [16], "b": BASE + [40], "c": BASE + [-30]})
    z = [abs(d["zscore"]) for d in detect_anomalies(df)]
    assert len(z) >= 3 and z == sorted(z, reverse=True)


def test_respects_max_items():
    df = pd.DataFrame({"a": BASE + [16], "b": BASE + [40], "c": BASE + [-30]})
    assert len(detect_anomalies(df, max_items=2)) == 2
    assert detect_anomalies(df, max_items=0) == []


def test_never_raises_on_garbage():
    assert detect_anomalies(pd.DataFrame({"x": [None] * 15})) == []
    assert detect_anomalies(pd.DataFrame({"x": [np.inf, -np.inf] * 8, "y": ["a", None] * 8})) == []
    assert detect_anomalies("not a frame") == []


def test_no_mutation_of_input_df():
    df = pd.DataFrame({"x": BASE + [40], "y": list("abcdefghijklmnopqrstu")})
    before = df.copy(deep=True)
    detect_anomalies(df)
    pd.testing.assert_frame_equal(df, before)


def test_constant_column_skipped():
    assert detect_anomalies(pd.DataFrame({"x": [5.0] * 20})) == []
