# Phase 6 review: Proactive Insights

Status update: Phase 6 was committed in b9ce35c with his approval. The 11 issues listed in section 6 were then addressed in two follow-up commits (see "Fix status" below). The text of sections 1 to 8 describes the code as first reviewed; the code listing in section 2 and the test output in section 5 show the current, fixed version.

## Fix status (the issues from section 6)

| # | Issue | Status |
|---|---|---|
| 1 | Insights page not in the UI smoke test | Fixed: `tests/test_baseline.py` VIEWS now includes "Proactive Insights" |
| 2 | Trends monthly only, 6 months minimum, leftover code | Improved: weekly buckets from 8 weeks of data, monthly from 6 months, nothing below 8 weeks; leftover code removed |
| 3 | Only the first date column used | Improved, not fully solved: the date column with the longest span is used. Still one date column per scan (documented in the docstring) |
| 4 | Median hides volume changes | Not changed, documented: the typical value is a median on purpose; row volume per period is not analysed |
| 5 | Repeated segment-gap cards, no multiple-testing control | Repeats fixed: for one measure, category columns that are almost the same grouping (Cramer's V of 0.6 or more) are merged and the weaker ones are listed under `also_explained_by`. Telco went from 3 similar service cards to 1. Multiple-testing correction NOT added (p < 0.001 plus an effect-size floor remain) |
| 6 | Concentration on non-additive columns, awkward `rows_share` | Fixed: `looks_additive()` skips negative, 0-to-1 bounded, tightly clustered (price-like) and rate/price/score-named columns; `rows_share` simplified. This is a heuristic, not a proof |
| 7 | Hand-tuned score cut-offs | Not changed. Still heuristic |
| 8 | `st.cache_data` hashes the whole dataframe | Not changed |
| 9 | Negative measures skipped in segment gaps | Not changed |
| 10 | Evidence keys `mean_high`/`mean_low` held medians | Fixed: now `median_high`/`median_low` (test added) |
| 11 | `rewrite` hook unused | Not changed (for Milestone 7) |
| Dup | `_fmt` private helper imported across modules | Fixed: shared `app/analysis/common.py` (`fmt`); `eda._fmt` is an alias |
| Dup | Outlier and correlation thresholds differ from eda.py | Documented, not unified: named constants `OUTLIER_IQR_FACTOR` (3.0 vs EDA 1.5) and `CORRELATION_MIN_ABS` (0.7 vs EDA 0.5) with the reason in the module docstring |
| Dup | Missing data and duplicates appear in profile and insights | Not changed |


## 1. Phase 6 files (from `git status --short`)

```
 M src/streamlit.py
?? .github/
?? src/app/analysis/insights.py
?? tests/test_insights.py
```

- `src/app/analysis/insights.py` new, 260 lines (the engine)
- `tests/test_insights.py` new, 79 lines (the 7 extra tests)
- `src/streamlit.py` modified (new "Proactive Insights" page, +about 45 lines, plus 1 import and 1 nav entry)
- `docs/PHASE6_REVIEW.md` this report
- `.github/workflows/ci.yml` is NOT Phase 6. It is the older, never-pushed CI file (token lacks workflow scope).

## 2. Implementation

### src/app/analysis/insights.py (complete)

```python
"""Proactive insights: deterministic detectors, scored and ranked. No LLM, no code execution.

Every insight carries its evidence (the numbers behind the sentence) so it can be checked.

Thresholds differ from the EDA report on purpose: EDA describes the data (outliers at 1.5 x IQR once they reach 5% of rows,
correlations from |r| 0.5), while Insights only raises what deserves attention (extreme values at 3 x IQR,
correlations from |r| 0.7). They are named constants below.

A later milestone may rewrite the text of the top insights with an LLM; the ranking never depends on one.
"""
import re
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from app.analysis.common import fmt as _fmt
from app.analysis.eda import MAX_CATEGORIES, cramers_v, prepare

OUTLIER_IQR_FACTOR = 3.0   # EDA uses 1.5
CORRELATION_MIN_ABS = 0.7  # EDA uses 0.5
SEVERITY = [(0.75, "high"), (0.5, "medium"), (0.0, "low")]
# Max insights per kind in the ranked list, so one noisy detector cannot fill the page.
KIND_CAP = 3


def _insight(kind: str, score: float, title: str, text: str, columns: List[str], action: str, **evidence) -> Dict[str, Any]:
    score = float(max(0.0, min(1.0, score)))
    sev = next(name for thr, name in SEVERITY if score >= thr)
    return {"kind": kind, "score": round(score, 3), "severity": sev, "title": title, "text": text,
            "columns": columns, "action": action, "evidence": evidence}


def _datetime_columns(d: pd.DataFrame, kinds) -> Dict[str, pd.Series]:
    """Real datetime columns, plus text columns that parse as dates (>= 90% of non-null values)."""
    out = {}
    for c in d.columns:
        s = d[c]
        if kinds[c] == "datetime":
            out[c] = s
        elif kinds[c] in ("categorical", "text", "id") and s.dtype == object:
            sample = s.dropna().astype(str).head(200)
            if sample.empty or not sample.str.contains(r"\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}").mean() > 0.9:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                parsed = pd.to_datetime(s, errors="coerce")
            if parsed.notna().sum() >= 0.9 * s.notna().sum() and parsed.nunique() > 2:
                out[c] = parsed
    return out


def detect_missing(d, kinds) -> List[Dict[str, Any]]:
    out = []
    for c in d.columns:
        pct = 100 * d[c].isna().mean()
        if kinds[c] != "empty" and pct >= 5:
            out.append(_insight("missing", 0.35 + pct / 100,
                                f"Missing values in {c}",
                                f"{c} is empty in {pct:.0f}% of rows ({int(d[c].isna().sum()):,}). Results that use it cover only the rows that have a value.",
                                [c], f"Check why {c} is blank, or fill it at the source.", null_pct=round(pct, 1)))
        elif kinds[c] == "empty":
            out.append(_insight("missing", 0.4, f"{c} has no data", f"{c} is completely empty.", [c],
                                f"Remove {c} or load it from the source.", null_pct=100.0))
    return out


def detect_duplicates(d, kinds) -> List[Dict[str, Any]]:
    n = int(d.duplicated().sum())
    if n and 100 * n / len(d) >= 1:
        pct = 100 * n / len(d)
        return [_insight("duplicates", 0.5 + pct / 100, "Duplicate rows",
                         f"{n:,} rows ({pct:.1f}%) are exact copies of other rows, which can inflate totals and counts.",
                         [], "Confirm whether the copies are real repeats or an export error.", duplicates=n)]
    return []


def detect_outliers(d, kinds) -> List[Dict[str, Any]]:
    out = []
    for c in [c for c in d.columns if kinds[c] == "numeric"]:
        s = d[c].dropna()
        if len(s) < 20 or s.nunique() < 5:
            continue
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        if iqr <= 0:
            continue
        hi = s[s > q3 + OUTLIER_IQR_FACTOR * iqr]
        lo = s[s < q1 - OUTLIER_IQR_FACTOR * iqr]
        n = len(hi) + len(lo)
        if n:
            pct = 100 * n / len(s)
            extreme = hi.max() if len(hi) >= len(lo) else lo.min()
            out.append(_insight("outliers", 0.45 + min(pct, 10) / 20, f"Extreme values in {c}",
                                f"{n:,} {'value' if n == 1 else 'values'} of {c} ({pct:.1f}%) {'is' if n == 1 else 'are'} far outside the normal range (typical {_fmt(s.median())}, most extreme {_fmt(extreme)}). "
                                f"They can distort averages.", [c], f"Check whether the extreme {c} values are real or entry errors.",
                                count=n, median=float(s.median()), extreme=float(extreme)))
    return out


def detect_correlations(d, kinds, min_abs=CORRELATION_MIN_ABS) -> List[Dict[str, Any]]:
    cols = [c for c in d.columns if kinds[c] == "numeric" and d[c].nunique() > 2]
    if len(cols) < 2:
        return []
    corr = d[cols].corr(method="spearman")
    out = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= min_abs:
                direction = "rise together" if r > 0 else "move in opposite directions"
                out.append(_insight("correlation", 0.4 + abs(r) * 0.4, f"{a} and {b} are linked",
                                    f"{a} and {b} {direction} (rank correlation {r:+.2f}). Correlation alone does not show that one causes the other.",
                                    [a, b], "Use one of them as a lever to test, or drop one from models and reports.", spearman=float(r)))
    return out


DUPLICATE_STORY_V = 0.6  # Cramer's V above which two category columns are treated as the same grouping


def _drop_same_story(d, found: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """For one measure, keep the strongest category column and drop weaker ones that are almost the same grouping
    (e.g. 'InternetService' vs 'OnlineSecurity', which mostly just encode 'has internet')."""
    kept: List[Dict[str, Any]] = []
    for ins in sorted(found, key=lambda i: -i["score"]):
        m, c = ins["columns"]
        dup = False
        for k in kept:
            if k["columns"][0] != m:
                continue
            other = k["columns"][1]
            ct = pd.crosstab(d[c].astype(str), d[other].astype(str))
            if min(ct.shape) > 1 and cramers_v(ct) >= DUPLICATE_STORY_V:
                dup = True
                k.setdefault("evidence", {}).setdefault("also_explained_by", []).append(c)
                break
        if not dup:
            kept.append(ins)
    return kept


def detect_segment_gaps(d, kinds) -> List[Dict[str, Any]]:
    """For each numeric measure and category column, find categories whose average differs clearly from the rest."""
    out = []
    nums = [c for c in d.columns if kinds[c] == "numeric" and d[c].nunique() > 5]
    cats = [c for c in d.columns if kinds[c] in ("categorical", "boolean") and 2 <= d[c].nunique() <= MAX_CATEGORIES]
    for m in nums:
        for c in cats:
            ok = d[[c, m]].dropna()
            g = ok.groupby(ok[c].astype(str))[m]
            sizes = g.size()
            keep = sizes[sizes >= max(10, 0.02 * len(ok))].index
            if len(keep) < 2 or ok[m].std() == 0:
                continue
            groups = [g.get_group(k).values for k in keep]
            h, p = stats.kruskal(*groups)
            eps2 = h / (len(ok) - 1)
            if p >= 0.001 or eps2 < 0.06:
                continue
            means = g.median()[keep].sort_values()
            lo, hi = means.index[0], means.index[-1]
            if means[lo] == 0 and means[hi] == 0:
                continue
            ratio = means[hi] / means[lo] if means[lo] else float("inf")
            if ratio < 1.25:
                continue
            rel = f"{ratio:.1f}x" if np.isfinite(ratio) else "far more"
            out.append(_insight("segment_gap", 0.35 + min(eps2, 0.5), f"{m} differs by {c}",
                                f"Typical (median) {m} is {_fmt(means[hi])} for {c} = '{hi}' ({int(sizes[hi]):,} rows) versus {_fmt(means[lo])} for '{lo}' "
                                f"({int(sizes[lo]):,} rows), {rel} higher.", [m, c],
                                f"Look into why '{hi}' and '{lo}' behave differently in {m}.",
                                high=str(hi), low=str(lo), median_high=float(means[hi]), median_low=float(means[lo]), effect=float(eps2), p=float(p)))
    return _drop_same_story(d, out)


NON_ADDITIVE_NAME = re.compile(r"price|rate|pct|percent|ratio|avg|average|score|discount|margin|age|%", re.I)


def looks_additive(s: pd.Series, name: str) -> bool:
    """True if summing the column is meaningful (amounts, counts), False for prices, rates, scores and similar.
    Heuristic: non-negative, the name does not look like a rate/price/score, and values are not tightly clustered
    (coefficient of variation under 0.3 is typical for a unit price)."""
    s = s.dropna()
    if s.empty or (s < 0).any() or s.sum() <= 0 or NON_ADDITIVE_NAME.search(str(name)):
        return False
    if s.max() <= 1:
        return False
    return bool(s.std() / s.mean() >= 0.3)


def detect_concentration(d, kinds) -> List[Dict[str, Any]]:
    """A few categories carry most of an additive measure (amounts, counts), well above their share of rows."""
    out = []
    nums = [c for c in d.columns if kinds[c] == "numeric" and d[c].nunique() > 5 and looks_additive(d[c], c)]
    cats = [c for c in d.columns if kinds[c] == "categorical" and 4 <= d[c].nunique() <= MAX_CATEGORIES]
    for c in cats:
        key = d[c].astype(str)
        row_share = key.value_counts(normalize=True)
        for m in nums:
            tot = d.groupby(key)[m].sum().sort_values(ascending=False)
            share = tot / tot.sum()
            top_k = max(1, int(np.ceil(len(tot) * 0.2)))
            top = share.index[:top_k]
            top_share = float(share.iloc[:top_k].sum())
            # only interesting when the top groups carry clearly more than their share of rows
            if top_share >= 0.6 and share.iloc[0] >= 0.3 and top_share - float(row_share.reindex(top).sum()) >= 0.15:
                names = ", ".join(f"'{k}'" for k in top)
                out.append(_insight("concentration", 0.3 + top_share / 2, f"{m} is concentrated in few {c} groups",
                                    f"{top_k} of {len(tot)} {c} groups ({names}) account for {top_share:.0%} of total {m}. Losing one would hit the total hard.",
                                    [m, c], f"Check dependence on {names}.", top_share=top_share, top=list(map(str, top))))
    return out


MIN_PERIODS = {"M": 6, "W": 8}


def _trend_setup(parsed: pd.Series):
    """Pick the bucket size from the date span: months from 6 months of data, weeks from 8 weeks, otherwise None."""
    span = parsed.max() - parsed.min()
    if pd.isna(span):
        return None
    if span >= pd.Timedelta(days=180):
        return "M"
    if span >= pd.Timedelta(days=56):
        return "W"
    return None


def _label(ts, freq: str) -> str:
    return f"{ts:%b %Y}" if freq == "M" else f"the week of {ts:%d %b %Y}"


def detect_trends(d, kinds) -> List[Dict[str, Any]]:
    """Sudden moves and steady trends of each numeric measure along ONE date column (the one covering the longest span).
    Monthly buckets for 6+ months of data, weekly for 8+ weeks; the typical value per period is the median."""
    out = []
    dates = _datetime_columns(d, kinds)
    if not dates:
        return out
    dc = max(dates, key=lambda c: (dates[c].max() - dates[c].min()) if dates[c].notna().any() else pd.Timedelta(0))
    parsed = dates[dc]
    freq = _trend_setup(parsed)
    if not freq:
        return out
    unit = "month" if freq == "M" else "week"
    need = MIN_PERIODS[freq]
    for m in [c for c in d.columns if kinds[c] == "numeric" and d[c].nunique() > 5]:
        ok = pd.DataFrame({"t": parsed, "v": d[m]}).dropna()
        grouped = ok.set_index("t")["v"].resample(freq)
        series = grouped.median().dropna()
        counts = grouped.count().reindex(series.index)
        if len(series) > 1 and counts.iloc[-1] < 0.5 * counts.iloc[:-1].median():
            series = series.iloc[:-1]  # last period is partial
        if len(series) < need:
            continue
        last, prev = series.iloc[-1], series.iloc[-2]
        base = series.iloc[:-1]
        sd = base.std()
        if prev and sd > 0:
            change = (last - prev) / abs(prev)
            z = (last - base.mean()) / sd
            if abs(z) >= 2 and abs(change) >= 0.15:
                verb = "rose" if change > 0 else "fell"
                when = _label(series.index[-1], freq)
                out.append(_insight("trend", 0.45 + min(abs(z), 5) / 10, f"{m} {verb} sharply in {when}",
                                    f"The typical value (median) of {m} {verb} {abs(change):.0%} versus the {unit} before ({_fmt(prev)} to {_fmt(last)}), "
                                    f"{abs(z):.1f} standard deviations from its usual level.", [m, dc],
                                    f"Find out what changed in {when}.", change=float(change), z=float(z),
                                    last=float(last), previous=float(prev), period=unit))
        if len(series) >= 8:
            res = stats.spearmanr(np.arange(len(series)), series.values)
            first = series.iloc[0]
            total_change = (series.iloc[-1] - first) / abs(first) if first else np.nan
            if abs(res.statistic) >= 0.8 and res.pvalue < 0.01 and np.isfinite(total_change) and abs(total_change) >= 0.2:
                verb = "grown" if total_change > 0 else "declined"
                out.append(_insight("trend", 0.4 + abs(res.statistic) * 0.3, f"{m} has steadily {verb}",
                                    f"The typical value (median) of {m} has {verb} {abs(total_change):.0%} from {_label(series.index[0], freq)} to "
                                    f"{_label(series.index[-1], freq)} in a consistent direction.", [m, dc], "Confirm whether this is expected.",
                                    total_change=float(total_change), rho=float(res.statistic), period=unit))
    return out


def detect_constants(d, kinds) -> List[Dict[str, Any]]:
    out = []
    for c in d.columns:
        if kinds[c] != "empty" and d[c].nunique(dropna=True) == 1 and len(d) > 1:
            out.append(_insight("constant", 0.25, f"{c} never changes", f"{c} has the same value in every row ('{d[c].dropna().iloc[0]}'), so it tells you nothing.",
                                [c], f"Ignore or remove {c}."))
    return out


DETECTORS = [detect_missing, detect_duplicates, detect_outliers, detect_correlations, detect_segment_gaps,
             detect_concentration, detect_trends, detect_constants]


def rank(insights: List[Dict[str, Any]], top_n: int, kind_cap: int = KIND_CAP) -> List[Dict[str, Any]]:
    """Highest score first, at most `kind_cap` per kind so the list stays varied."""
    seen: Dict[str, int] = {}
    out = []
    for i in sorted(insights, key=lambda i: -i["score"]):
        if seen.get(i["kind"], 0) >= kind_cap:
            continue
        seen[i["kind"]] = seen.get(i["kind"], 0) + 1
        out.append(i)
        if len(out) >= top_n:
            break
    return out


def run_insights(df: pd.DataFrame, top_n: int = 10, rewrite: Optional[callable] = None) -> Dict[str, Any]:
    """Scan a dataframe and return ranked insights. `rewrite(insight) -> str` is an optional hook (used by the later LLM layer);
    if it fails, the deterministic text is kept."""
    d, kinds = prepare(df)
    found: List[Dict[str, Any]] = []
    errors: List[str] = []
    for det in DETECTORS:
        try:
            found.extend(det(d, kinds))
        except Exception as e:  # one broken detector must not hide the others
            errors.append(f"{det.__name__}: {type(e).__name__}")
    top = rank(found, top_n)
    if rewrite:
        for i in top:
            try:
                new = rewrite(i)
                if new:
                    i["original_text"], i["text"] = i["text"], new
            except Exception:
                pass
    return {"insights": top, "total_found": len(found), "detector_errors": errors, "rows": len(df)}
```

### tests/test_insights.py (complete)

```python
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
```

### src/app/analysis/common.py (new in fix commit 1)

```python
"""Small helpers shared by the EDA and Insights engines."""


def fmt(n) -> str:
    """Compact number format for plain-language sentences."""
    return f"{n:,.0f}" if abs(n) >= 100 else f"{n:,.2f}".rstrip("0").rstrip(".")
```

### src/streamlit.py change (complete diff, as in b9ce35c, `git diff -- src/streamlit.py`)

```diff
diff --git a/src/streamlit.py b/src/streamlit.py
index 5eec56d..bbdb23d 100644
--- a/src/streamlit.py
+++ b/src/streamlit.py
@@ -11,6 +11,7 @@ from helper import *
 from controllers import DataController ,ProjectController
 from app.data.profile import profile_dataframe
 from app.analysis.eda import run_eda
+from app.analysis.insights import run_insights
 from app.analysis import charts
 from app.data.sql import ReadOnlyDB, SQLConnectionError
 from app.security.sql_guard import SQLNotAllowed
@@ -78,8 +79,9 @@ with st.sidebar:
     general_eda = "📊General EDA"
     dashboard = '🎮Interactive Dashboard'
     eda_report = '🤖Automated EDA Report'
+    insights_page = '💡Proactive Insights'
 
-    choice = st.radio("Navigation", [summary_stat,general_eda,dashboard,eda_report])
+    choice = st.radio("Navigation", [summary_stat,general_eda,dashboard,eda_report,insights_page])
 
 
 if choice== summary_stat:
@@ -248,3 +250,34 @@ if choice == eda_report:
                 st.plotly_chart(charts.histogram(df, col_pick))
         else:
             st.info("This dataset has no numeric columns to summarise.")
+
+
+@st.cache_data(show_spinner="Scanning your data for insights...")
+def _cached_insights(data):
+    return run_insights(data)
+
+
+if choice == insights_page:
+    st.title("Proactive Insights")
+    st.caption("The app scans your data on its own and lists what deserves attention, most important first. "
+               "Computed with statistics (no AI guesses); every card shows the numbers behind it.")
+    res = _cached_insights(df)
+    ins = res["insights"]
+    c1, c2, c3 = st.columns(3)
+    c1.metric("Insights shown", len(ins))
+    c2.metric("High priority", sum(1 for i in ins if i["severity"] == "high"))
+    c3.metric("Rows scanned", f"{res['rows']:,}")
+    if not ins:
+        st.success("Nothing unusual found: no notable quality problems, outliers, strong links or segment gaps.")
+    badge = {"high": "🔴 High", "medium": "🟠 Medium", "low": "🟢 Low"}
+    kinds_found = sorted({i["kind"] for i in ins})
+    pick = st.multiselect("Filter by type", kinds_found, default=kinds_found)
+    for i in [i for i in ins if i["kind"] in pick]:
+        with st.container(border=True):
+            st.markdown(f"**{badge[i['severity']]}** · {i['title']}")
+            st.write(i["text"])
+            st.caption(f"Suggested next step: {i['action']}")
+            with st.expander("Evidence"):
+                st.json({"type": i["kind"], "score": i["score"], "columns": i["columns"], **i["evidence"]})
+    if res["detector_errors"]:
+        st.warning("Some checks could not run on this data: " + ", ".join(res["detector_errors"]))
```

## 3. Architecture and execution flow

1. The user opens the "Proactive Insights" page. `streamlit.py` calls `_cached_insights(df)` (an `st.cache_data` wrapper around `run_insights`).
2. `run_insights(df)` calls `prepare(df)` from `eda.py`. It copies the data and converts numbers stored as text to numeric, and returns the column kinds.
3. Eight detector functions run, each on its own inside try/except: missing, duplicates, outliers, correlations, segment gaps, concentration, trends, constants. Each returns a list of insight dicts: kind, score (0 to 1), severity, title, text, columns, action, evidence.
4. `rank()` sorts by score and keeps at most 3 per kind, then the top N (default 10).
5. Optional `rewrite` hook: if given, it may replace the text of the top N (original kept in `original_text`); on any error the deterministic text stays. Nothing passes a rewrite function today, so it is unused code.
6. The page shows metrics, a type filter, one card per insight (severity badge, text, next step, "Evidence" expander with the raw numbers), and a warning if a detector crashed.

## 4. Dependencies on earlier phases

- Milestone 4: `app.analysis.eda.prepare`, `_fmt` (a private helper imported across modules) and `MAX_CATEGORIES`.
- Milestone 3: `column_kind` through `prepare` (kinds: numeric, categorical, boolean, id, text, empty, datetime).
- Page wiring uses the existing sidebar `df` and `st.cache_data` pattern from Milestone 4.
- Libraries already in requirements: pandas, numpy, scipy. No new dependency. No LLM, no network, no `.env`.

## 5. Insights tests (real run: `pytest tests/test_insights.py -v`; 7 original plus 5 added in the fix commits)

```

============================= test session starts ==============================
platform linux -- Python 3.10.12, pytest-9.2.0, pluggy-1.7.0 -- /tmp/v/bin/python
cachedir: .pytest_cache
rootdir: /tmp/m0
configfile: pytest.ini
plugins: anyio-4.16.0, langsmith-0.14.17
collecting ... collected 12 items

tests/test_insights.py::test_planted_patterns_are_found PASSED           [  8%]
tests/test_insights.py::test_ranked_scores_descending_and_capped_per_kind PASSED [ 16%]
tests/test_insights.py::test_random_noise_gives_no_strong_insights PASSED [ 25%]
tests/test_insights.py::test_every_insight_has_evidence_and_action PASSED [ 33%]
tests/test_insights.py::test_rewrite_hook_is_optional_and_safe PASSED    [ 41%]
tests/test_insights.py::test_edge_cases_do_not_crash PASSED              [ 50%]
tests/test_insights.py::test_works_on_default_dataset_without_churn_assumptions PASSED [ 58%]
tests/test_insights.py::test_segment_gap_evidence_uses_median_names PASSED [ 66%]
tests/test_insights.py::test_shared_number_format PASSED                 [ 75%]
tests/test_insights.py::test_same_story_segment_gaps_are_merged PASSED   [ 83%]
tests/test_insights.py::test_concentration_skips_non_additive_columns PASSED [ 91%]
tests/test_insights.py::test_weekly_trend_for_short_history_and_none_below_8_weeks PASSED [100%]

============================== 12 passed in 1.54s ==============================
```

The full suite earlier in this session (before these last edits to the text of two insights): 80 passed (73 committed plus these 7). I did not re-run the whole suite for this report, only these 7.

## 6. Bugs, duplicated logic, architecture problems (honest list)

Real issues:
1. Page not covered by the UI smoke test. `tests/test_baseline.py` has a VIEWS list for page rendering; I did not add the Insights page to it. It was only checked by screenshots and the 7 engine tests.
2. `detect_trends` always uses monthly buckets and needs at least 6 months. Data spanning under 6 months gets no trend insight, even though the gate lets 60 days through. Leftover edits in that function also make it harder to read.
3. Only the first date column is used for trends. Others are ignored.
4. Trend uses the monthly median, which hides volume changes (rows per month are not analysed) and is blind to a few large transactions. It is a deliberate robustness choice but it is a limitation.
5. No multiple-testing control in `detect_segment_gaps`. Every (numeric x category) pair is tested at p < 0.001 with an effect-size floor. On wide tables this can still yield some false positives and many repetitive cards (for Telco, 3 of the 4 insights are the same "MonthlyCharges differs by service" story). The per-kind cap of 3 hides but does not remove that.
6. `detect_concentration` has an awkward `rows_share` expression (hard to read, probably slower than needed) and still sums measures that are not additive (e.g. a price column). It only reports when a group's share of the total is well above its share of rows, which removes the common false alarm, but a non-additive column can still be reported.
7. Scores and severity cut-offs (0.5 and 0.75) are hand-tuned heuristics, not statistically calibrated, and scores from different detectors are only loosely comparable.
8. `st.cache_data` hashes the whole dataframe on every rerun (same pattern as the EDA page). Fine for the current upload limits, slow for big data.
9. `detect_segment_gaps` skips groups whose typical value is zero or negative (ratio test), so negative measures (profit) are not handled.
10. Naming bug: segment-gap evidence keys are called `mean_high` and `mean_low` but now hold medians (the text says median). Misleading for anyone reading the Evidence box.
11. The `rewrite` hook is untested against a real LLM and currently has no caller.

Duplicated logic with `eda.py` (not merged):
- Outliers: EDA uses 1.5 x IQR and reports at 5 percent of rows; Insights uses 3 x IQR and any count. Two thresholds for the same concept.
- Correlations: EDA uses |r| at least 0.5; Insights uses 0.7. Both compute Spearman separately.
- Missing data and duplicates are also reported by the data profile (`profile.py` warnings) and then again as insights. They can show the same fact on two pages.
- Each detector re-derives numeric and category column lists.

Architecture:
- Good: pure functions (DataFrame in, dicts out), no Streamlit import in the engine, detectors isolated so one crash does not hide the others, no LLM or code execution.
- Weak: the engine imports a private helper (`_fmt`) from eda.py. A shared `stats_utils` module would be cleaner. `insights.py` is one 260-line file that could split into detectors and ranking if it grows.

## 7. How insights are generated and how numbers are validated

Generation: each detector computes a statistic from the data with pandas, numpy or scipy, applies a fixed threshold, then fills a text template with those same numbers. Examples: Kruskal-Wallis test plus an effect size (epsilon squared at least 0.06, p below 0.001) and a median ratio of at least 1.25 for segment gaps; Spearman rank correlation at least 0.7; 3 x IQR fences for extreme values; monthly medians, a z-score of at least 2 and a change of at least 15 percent for sudden moves; Spearman rho at least 0.8 with p below 0.01 and at least 20 percent total change for steady trends. The numbers in the sentence and in the "Evidence" expander come from the same variables, so they cannot disagree.

Validation, stated plainly:
- Tests plant known patterns (a high-value region, 30 duplicated rows, a large outlier, missing values, an upward trend) and check they are found, and check that random noise gives no high-severity insight, no correlation and no segment gap.
- Independent spot check done for this report: recomputed some insights from /tmp/sales.csv (synthetic data, not his data) with plain pandas and compared:

```
corr ad_spend,units_sold: insight 0.8428; pandas 0.8428
corr units_sold,revenue: insight 0.7193; pandas 0.7193
revenue by product: insight says high Max=1161.41, low Basic=463.33; independent pandas median: 1161.41 / 463.33; match=True
outlier ['revenue'] 3
outlier ['ad_spend'] 1
revenue by region: insight says high North=869.05, low South=553.16; independent pandas median: 869.05 / 553.16; match=True
```

- There is NO automatic cross-check at runtime that recomputes each number independently. The evidence is traceable, not separately verified. Statistical caveats (correlation is not causation, no multiple-testing correction) are not applied to the numbers.

## 8. Deterministic or LLM?

100 percent deterministic Python. No LLM call exists in Phase 6, no Gemini import, no API key use, no network access, and no generated code is executed. The ranking never depends on a model. The optional `rewrite` hook is the only place an LLM could change wording later (Milestone 7); it is not wired to anything, and the original text is kept next to it if used.

## Not verified

- Behaviour on very large tables (performance not measured).
- Behaviour on his real data (not used).
- The UI page was only checked by screenshots (default Telco data, a messy synthetic xlsx, a synthetic sales csv), not by an automated UI test.
