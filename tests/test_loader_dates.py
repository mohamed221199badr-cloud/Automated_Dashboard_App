import io

import pandas as pd

from app.data.loaders import load_upload, parse_date_columns


class _Up(io.BytesIO):
    name = "d.csv"


def test_date_named_column_is_converted():
    df = pd.DataFrame({"order_date": ["2024-01-01", "2024-01-02", None, "2024-01-04"], "x": [1, 2, 3, 4]})
    out = parse_date_columns(df)
    assert pd.api.types.is_datetime64_any_dtype(out["order_date"])
    assert out["order_date"].isna().sum() == 1
    assert df["order_date"].dtype == object  # input untouched


def test_camel_case_and_arabic_names():
    df = pd.DataFrame({"OrderDate": ["2024-01-01", "2024-02-01"], "تاريخ": ["2024/01/01", "2024/02/01"]})
    out = parse_date_columns(df)
    assert all(pd.api.types.is_datetime64_any_dtype(out[c]) for c in out.columns)


def test_non_date_names_are_left_alone():
    df = pd.DataFrame({"note": ["2024-01-01", "2024-01-02"], "MonthlyCharges": ["2024-01-01", "2024-01-02"]})
    assert parse_date_columns(df).dtypes.tolist() == [object, object]


def test_numeric_id_and_year_like_values_left_alone():
    df = pd.DataFrame({"year": ["2021", "2022", "2023"], "day": ["1", "2", "3"], "date_id": [1, 2, 3]})
    out = parse_date_columns(df)
    assert out["year"].tolist() == ["2021", "2022", "2023"] and out["day"].tolist() == ["1", "2", "3"]
    assert out["date_id"].tolist() == [1, 2, 3]


def test_bad_values_leave_column_unchanged():
    df = pd.DataFrame({"date": ["2024-01-01", "hello", "world", "2024-01-04"]})
    assert parse_date_columns(df)["date"].tolist() == df["date"].tolist()


def test_never_raises_on_odd_input():
    assert parse_date_columns(pd.DataFrame()).empty
    df = pd.DataFrame({"date": [None, None]})
    assert parse_date_columns(df)["date"].isna().all()


def test_load_upload_converts_csv_date_column():
    out = load_upload(_Up(b"date,region,sales\n2024-01-01,A,1\n2024-01-02,B,2\n"))
    assert pd.api.types.is_datetime64_any_dtype(out["date"]) and out["sales"].tolist() == [1, 2]


def test_datetime_column_is_not_numeric_but_stays_a_category_list_item():
    from helper.fun import cat, num
    df = pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2024-01-02"]), "v": [1, 2], "g": ["a", "b"]})
    assert "date" not in num(df) and "date" in cat(df) and "v" in num(df)
