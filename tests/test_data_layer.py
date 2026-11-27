import io

import numpy as np
import pandas as pd
import pytest

from app.data.loaders import DEFAULT_DATASET, load_upload
from app.data.profile import column_kind, profile_dataframe
from app.security.upload_limits import UploadError, check_upload, extension_of


class Upload(io.BytesIO):
    def __init__(self, data, name):
        super().__init__(data)
        self.name = name


# ---- upload limits
def test_extension_of():
    assert extension_of("a/b/Data.CSV") == "csv"
    assert extension_of("noext") == ""


@pytest.mark.parametrize("name,size", [("a.exe", 10), ("a.csv", 0), ("a.csv", 3 * 1024 * 1024)])
def test_check_upload_rejects(name, size):
    with pytest.raises(UploadError):
        check_upload(name, size, max_mb=2)


def test_check_upload_accepts():
    assert check_upload("A.XLSX", 100) == "xlsx"


# ---- loaders
def test_csv_latin1_fallback():
    raw = "name,city\nJosé,Málaga\n".encode("latin-1")
    df = load_upload(Upload(raw, "x.csv"))
    assert df.loc[0, "city"] == "Málaga"


def test_csv_utf8_bom():
    df = load_upload(Upload(b"\xef\xbb\xbfa,b\n1,2\n", "x.csv"))
    assert list(df.columns) == ["a", "b"]


def test_excel_roundtrip(tmp_path):
    p = tmp_path / "t.xlsx"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(p, index=False)
    df = load_upload(Upload(p.read_bytes(), "t.xlsx"))
    assert df.shape == (2, 2)


def test_header_only_csv_rejected():
    with pytest.raises(UploadError):
        load_upload(Upload(b"a,b\n", "x.csv"))


def test_garbage_json_rejected():
    with pytest.raises(UploadError):
        load_upload(Upload(b"{not json", "x.json"))


def test_size_limit_applies():
    with pytest.raises(UploadError):
        load_upload(Upload(b"a\n" + b"1\n" * 2_000_000, "x.csv"), max_mb=1)




# ---- profile
def test_column_kinds():
    n = 100
    assert column_kind(pd.Series(range(n))) == "id"
    assert column_kind(pd.Series(np.random.rand(n))) == "numeric"
    assert column_kind(pd.Series(["Yes", "No"] * 50)) == "categorical"
    assert column_kind(pd.Series([str(i) for i in range(n)])) in ("id", "numeric_as_text")
    assert column_kind(pd.Series(["1.5", "2.5", "3.5"] * 10)) == "numeric_as_text"
    assert column_kind(pd.Series(pd.date_range("2024-01-01", periods=5))) == "datetime"


def test_profile_flags_problems():
    df = pd.DataFrame({"a": [1, 1, 2, 2], "const": ["k"] * 4, "mostly": [None, None, None, 1.0]})
    df = pd.concat([df, df.iloc[[0]]])
    p = profile_dataframe(df)
    text = " ".join(p["warnings"])
    assert p["duplicate_rows"] >= 1 and "single value" in text and "empty" in text


def test_profile_is_json_serialisable_on_bundled_data():
    import json

    df = pd.read_csv(DEFAULT_DATASET)
    p = profile_dataframe(df)
    json.dumps(p)
    assert p["rows"] == len(df)
    tc = next(c for c in p["column_profiles"] if c["name"] == "TotalCharges")
    assert tc["kind"] == "numeric_as_text" and tc["unparsable"] > 0
    assert any("TotalCharges" in w for w in p["warnings"])


def test_all_empty_column_is_flagged_once_and_not_numeric():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "notes": [None] * 4})
    p = profile_dataframe(df)
    assert next(c for c in p["column_profiles"] if c["name"] == "notes")["kind"] == "empty"
    assert sum("notes" in w for w in p["warnings"]) == 1
