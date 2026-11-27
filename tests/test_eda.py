import json

import numpy as np
import pandas as pd
import pytest

from app.analysis import charts
from app.analysis.eda import cramers_v, prepare, run_eda, target_drivers
from app.data.loaders import DEFAULT_DATASET


@pytest.fixture(scope="module")
def telco():
    return pd.read_csv(DEFAULT_DATASET)


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    group = rng.choice(["a", "b", "c"], n)
    # churn depends strongly on group 'c' and on x; 'noise' is unrelated
    p = 0.1 + 0.5 * (group == "c") + 0.1 * (x > 0)
    y = np.where(rng.random(n) < p, "Yes", "No")
    return pd.DataFrame({"x": x, "x2": x * 2 + rng.normal(scale=0.01, size=n), "noise": rng.normal(size=n),
                         "group": group, "churn": y})


def test_prepare_converts_numeric_text(telco):
    d, kinds = prepare(telco)
    assert kinds["TotalCharges"] == "numeric" and pd.api.types.is_numeric_dtype(d["TotalCharges"])
    assert kinds["customerID"] == "id"


def test_planted_driver_is_found_and_noise_is_not():
    r = target_drivers(*prepare(synthetic()), "churn")
    cols = {d["column"]: d for d in r["drivers"]}
    assert r["focus"] == "Yes"
    assert cols["group"]["p"] < 0.001 and cols["group"]["rates"]["c"] > 0.45
    assert cols["noise"]["p"] > 0.01


def test_redundant_columns_reported():
    r = run_eda(synthetic(), "churn")
    pairs = {(p["a"], p["b"]) for p in r["correlations"]}
    assert ("x", "x2") in pairs


def test_findings_are_plain_text_with_numbers(telco):
    r = run_eda(telco, "Churn")
    texts = [f["text"] for f in r["findings"]]
    assert any("Contract" in t and "Month-to-month" in t for t in texts + [
        f["text"] for f in run_eda(telco, "Churn", max_findings=50)["findings"]])
    assert any("tenure" in t for t in texts)
    assert all(isinstance(t, str) and t for t in texts)


def test_numeric_target_and_no_target():
    df = synthetic()
    df["y"] = df["x"] * 3 + np.random.default_rng(1).normal(size=len(df))
    r = run_eda(df, "y")
    assert r["target"]["type"] == "numeric" and r["target"]["drivers"][0]["column"] in ("x", "x2")
    assert run_eda(df)["target"] is None


def test_report_is_json_serialisable(telco):
    json.dumps(run_eda(telco, "Churn"), default=str)


def test_cramers_v_bounds():
    assert cramers_v(pd.crosstab(["a", "a", "b", "b"] * 25, ["x", "x", "y", "y"] * 25)) == pytest.approx(1.0)


def test_charts_build(telco):
    assert charts.target_distribution(telco, "Churn")
    assert charts.correlation_heatmap(telco)
    assert charts.focus_rate_by_category(telco, "Churn", "Contract")
    assert charts.numeric_by_target(telco, "Churn", "tenure")
    assert charts.histogram(telco, "TotalCharges")


# ---- generality: nothing depends on the Telco/Churn column names
def _renamed_sales(seed=3, n=500):
    rng = np.random.default_rng(seed)
    region = rng.choice(["N", "S", "E"], n)
    ad = rng.gamma(4, 500, n)
    rev = ad * 0.5 + np.where(region == "N", 400, 0) + rng.normal(0, 50, n)
    return pd.DataFrame({"zzz_region": region, "zzz_ad": ad, "zzz_noise": rng.normal(size=n), "zzz_rev": rev})


def test_numeric_target_uses_numeric_and_categorical_drivers():
    r = run_eda(_renamed_sales(), "zzz_rev")
    cols = {d["column"]: d for d in r["target"]["drivers"]}
    assert cols["zzz_ad"]["p"] < 1e-6 and cols["zzz_region"]["kind"] == "categorical"
    assert cols["zzz_region"]["p"] < 1e-6 and cols["zzz_noise"]["p"] > 0.01
    texts = " ".join(f["text"] for f in r["findings"])
    assert "zzz_ad" in texts and "zzz_region" in texts


def test_charts_for_numeric_target():
    df = _renamed_sales()
    assert charts.numeric_target_distribution(df, "zzz_rev")
    assert charts.scatter_vs_target(df, "zzz_rev", "zzz_ad")
    assert charts.target_by_category(df, "zzz_rev", "zzz_region")


def test_no_numeric_columns_and_tiny_frames_do_not_crash():
    df = pd.DataFrame({"a": ["x", "y", "x", "y"] * 5, "b": ["p", "q", "q", "p"] * 5})
    r = run_eda(df, "a")
    assert r["numeric"] == [] and r["correlations"] == []
    run_eda(pd.DataFrame({"a": [1, 2, 3], "b": [3, 2, 1]}), "a")


def test_target_with_missing_values_and_boolean():
    df = synthetic()
    df.loc[:30, "churn"] = None
    run_eda(df, "churn")
    df2 = synthetic()
    df2["flag"] = df2["x"] > 0
    run_eda(df2, "flag")
