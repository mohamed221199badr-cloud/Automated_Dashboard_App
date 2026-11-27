import numpy as np
import pandas as pd
import pytest

from app.analysis.insights import rank, run_insights
from app.data.loaders import DEFAULT_DATASET


def sales(n=900, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    region = rng.choice(["North", "South", "East", "West"], n, p=[.7, .1, .1, .1])
    qty = rng.integers(1, 10, n)
    price = rng.normal(100, 5, n)
    amount = qty * price + np.where(region == "South", 1500, 0) + np.arange(n) * 0.5
    df = pd.DataFrame({"order_date": dates.strftime("%Y-%m-%d"), "region": region, "qty": qty,
                       "unit_price": price, "amount": amount, "noise": rng.normal(size=n)})
    df.loc[:200, "notes_score"] = np.nan
    df["notes_score"] = df["notes_score"].fillna(3.0) * rng.random(n)
    df.loc[::3, "notes_score"] = np.nan
    df.loc[5, "amount"] = 1e5
    return pd.concat([df, df.iloc[:30]], ignore_index=True)


def by_kind(res, kind):
    return [i for i in res["insights"] if i["kind"] == kind]


def test_planted_patterns_are_found():
    res = run_insights(sales(), top_n=30)
    kinds = {i["kind"] for i in res["insights"]}
    assert {"missing", "duplicates", "outliers", "segment_gap", "trend"} <= kinds
    assert any("South" in i["text"] for i in by_kind(res, "segment_gap"))
    assert any(i["evidence"]["duplicates"] == 30 for i in by_kind(res, "duplicates"))
    assert not res["detector_errors"]


def test_ranked_scores_descending_and_capped_per_kind():
    res = run_insights(sales(), top_n=5)
    scores = [i["score"] for i in res["insights"]]
    assert scores == sorted(scores, reverse=True) and len(scores) <= 5
    many = [{"kind": "a", "score": 1 - i / 100} for i in range(10)] + [{"kind": "b", "score": 0.1}]
    r = rank(many, 10, kind_cap=3)
    assert sum(1 for i in r if i["kind"] == "a") == 3 and any(i["kind"] == "b" for i in r)


def test_random_noise_gives_no_strong_insights():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=500), "b": rng.normal(size=500), "g": rng.choice(["x", "y", "z"], 500)})
    res = run_insights(df)
    assert not [i for i in res["insights"] if i["severity"] == "high"]
    assert not by_kind(res, "segment_gap") and not by_kind(res, "correlation")


def test_every_insight_has_evidence_and_action():
    for i in run_insights(sales(), top_n=30)["insights"]:
        assert i["text"] and i["action"] and i["title"] and i["severity"] in ("high", "medium", "low")


def test_rewrite_hook_is_optional_and_safe():
    df = sales()
    res = run_insights(df, rewrite=lambda i: "REWRITTEN")
    assert all(i["text"] == "REWRITTEN" and i["original_text"] for i in res["insights"])
    def boom(i): raise RuntimeError("quota")
    res2 = run_insights(df, rewrite=boom)
    assert all("original_text" not in i for i in res2["insights"])


def test_edge_cases_do_not_crash():
    for df in (pd.DataFrame(), pd.DataFrame({"a": [1]}), pd.DataFrame({"a": ["x", "y"] * 3}),
               pd.DataFrame({"a": [None] * 10, "b": [1] * 10})):
        run_insights(df)


def test_works_on_default_dataset_without_churn_assumptions():
    df = pd.read_csv(DEFAULT_DATASET)
    res = run_insights(df)
    assert res["insights"]
    assert not res["detector_errors"]


def test_segment_gap_evidence_uses_median_names():
    gap = by_kind(run_insights(sales(), top_n=30), "segment_gap")[0]["evidence"]
    assert "median_high" in gap and "median_low" in gap and "mean_high" not in gap


def test_shared_number_format():
    from app.analysis.common import fmt
    from app.analysis import eda
    assert fmt(1234.5) == "1,234" or fmt(1234.5) == "1,235"
    assert eda._fmt is fmt


def test_same_story_segment_gaps_are_merged():
    rng = np.random.default_rng(3)
    n = 600
    has = rng.choice(["Yes", "No"], n)
    df = pd.DataFrame({"service": has, "addon_a": np.where(has == "Yes", "on", "none"),
                       "addon_b": np.where(has == "Yes", "on", "none"),
                       "charge": np.where(has == "Yes", 90, 20) + rng.normal(0, 3, n)})
    gaps = by_kind(run_insights(df, top_n=20), "segment_gap")
    assert len(gaps) == 1 and gaps[0]["evidence"]["also_explained_by"]


def test_concentration_skips_non_additive_columns():
    from app.analysis.insights import looks_additive
    rng = np.random.default_rng(4)
    assert not looks_additive(pd.Series(rng.normal(100, 5, 300)), "value")   # clustered, like a unit price
    assert not looks_additive(pd.Series(rng.exponential(50, 300)), "discount_pct")
    assert not looks_additive(pd.Series(rng.exponential(50, 300) * -1), "amount")
    assert looks_additive(pd.Series(rng.exponential(50, 300)), "amount")
    res = run_insights(sales(), top_n=30)
    assert not any("unit_price" in i["columns"] for i in by_kind(res, "concentration"))


def test_weekly_trend_for_short_history_and_none_below_8_weeks():
    rng = np.random.default_rng(5)
    def frame(days):
        dates = pd.date_range("2025-01-01", periods=days, freq="D")
        return pd.DataFrame({"day": dates.strftime("%Y-%m-%d"), "sales": np.arange(days) * 2.0 + rng.normal(0, 1, days) + 50})
    res = run_insights(frame(100), top_n=20)
    t = by_kind(res, "trend")
    assert t and t[0]["evidence"]["period"] == "week"
    assert not by_kind(run_insights(frame(40), top_n=20), "trend")
