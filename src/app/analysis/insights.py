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
