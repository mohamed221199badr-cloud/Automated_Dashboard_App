import io
import json
import sqlite3
import sys
import types

import numpy as np
import pandas as pd
import pytest

from helper import fun
from app.data.loaders import load_upload
from app.security.upload_limits import UploadError


class Upload(io.BytesIO):
    """Minimal stand-in for Streamlit's UploadedFile."""

    def __init__(self, data, name):
        super().__init__(data)
        self.name = name


def test_load_default_dataset():
    df = fun.load_data(None)
    assert df.shape[0] > 7000 and "Churn" in df.columns


def test_load_default_returns_independent_copy():
    a = fun.load_data(None)
    a["x"] = 1
    assert "x" not in fun.load_data(None).columns


def test_load_csv_and_extension_case():
    df = fun.load_data(Upload(b"a,b\n1,2\n3,4\n", "DATA.CSV"))
    assert list(df.columns) == ["a", "b"] and len(df) == 2


def test_load_json_records_and_nested():
    recs = json.dumps([{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]).encode()
    assert len(fun.load_data(Upload(recs, "d.json"))) == 2
    nested = json.dumps({"a": 1, "b": {"c": 2}}).encode()
    df = fun.load_data(Upload(nested, "n.json"))
    assert len(df) == 1


def test_load_txt_delimited():
    df = fun.load_data(Upload(b"a;b\n1;2\n3;4\n", "d.txt"))
    assert list(df.columns) == ["a", "b"]


def test_load_sqlite(tmp_path):
    p = tmp_path / "t.db"
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE sales(id INTEGER, amount REAL)")
    c.executemany("INSERT INTO sales VALUES (?,?)", [(1, 2.5), (2, 3.5)])
    c.commit(); c.close()
    df = fun.load_data(Upload(p.read_bytes(), "t.db"))
    assert list(df.columns) == ["id", "amount"] and len(df) == 2


def test_load_empty_sqlite_raises(tmp_path):
    p = tmp_path / "e.db"
    sqlite3.connect(p).close()
    with pytest.raises(UploadError):
        load_upload(Upload(p.read_bytes(), "e.db"))


def test_unsupported_extension():
    with pytest.raises(UploadError):
        load_upload(Upload(b"x", "a.exe"))


def test_feature_insight_computes_numeric_correlation():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [2, 4, 6, 8], "c": ["x", "y", "x", "y"], "t": [1, 2, 3, 5]})
    out = fun.feature_insight(df, "t")
    assert out.loc["Corr with target", "a"] == pytest.approx(df["a"].corr(df["t"]))
    assert pd.isna(out.loc["Corr with target", "c"])
    assert out.loc["N.of unique values", "c"] == 2


def test_clean_does_not_mutate_and_fixes_data():
    df = pd.DataFrame({"n": [1.0, None, 3.0, 3.0, 5.0, 6.0, 7.0, 8.0], "c": ["a", None, "a", "a", "b", "b", "b", "b"],
                       "mostly_null": [None, None, None, None, None, None, 1.0, 2.0]})
    before = df.copy()
    out = fun.clean(df)
    pd.testing.assert_frame_equal(df, before)
    assert out.isna().sum().sum() == 0
    assert "mostly_null" not in out.columns
