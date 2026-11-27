"""Automated EDA: deterministic statistics turned into plain-language findings. No LLM, no code execution."""
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from app.data.profile import column_kind, profile_dataframe

MAX_CATEGORIES = 20


def prepare(df: pd.DataFrame):
    """Return (clean copy, kinds). Numbers stored as text are converted so they can be analysed."""
    d = df.copy()
    kinds = {}
    for c in d.columns:
        k = column_kind(d[c])
        if k == "numeric_as_text":
            d[c] = pd.to_numeric(d[c].astype(str).str.strip(), errors="coerce")
            k = "numeric"
        kinds[c] = k
    return d, kinds


def _fmt(n) -> str:
    return f"{n:,.0f}" if abs(n) >= 100 else f"{n:,.2f}".rstrip("0").rstrip(".")


def _finding(kind, score, text, **evidence) -> Dict[str, Any]:
    return {"kind": kind, "score": float(score), "text": text, "evidence": evidence}


def cramers_v(ct: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    k = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if n and k else 0.0


def focus_class(target: pd.Series):
    """The class we describe rates for: the least frequent one (e.g. 'Yes' for churn)."""
    return target.value_counts().idxmin()


def target_is_categorical(s: pd.Series, kind: str) -> bool:
    return kind in ("categorical", "boolean") or (kind == "numeric" and s.nunique() <= 5)


def numeric_overview(d: pd.DataFrame, kinds) -> List[Dict[str, Any]]:
    out = []
    for c in [c for c in d.columns if kinds[c] == "numeric"]:
        s = d[c].dropna()
        if len(s) < 3:
            continue
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        out.append({"column": c, "mean": float(s.mean()), "median": float(s.median()), "std": float(s.std()),
                    "min": float(s.min()), "max": float(s.max()), "skew": float(stats.skew(s)),
                    "outliers": outliers, "outlier_pct": round(100 * outliers / len(s), 2)})
    return out


def top_correlations(d: pd.DataFrame, kinds, min_abs: float = 0.5) -> List[Dict[str, Any]]:
    cols = [c for c in d.columns if kinds[c] == "numeric" and d[c].nunique() > 2]
    pairs = []
    if len(cols) < 2:
        return pairs
    corr = d[cols].corr(method="spearman")
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= min_abs:
                pairs.append({"a": a, "b": b, "spearman": float(r)})
    return sorted(pairs, key=lambda p: -abs(p["spearman"]))


def target_drivers(d: pd.DataFrame, kinds, target: str) -> Dict[str, Any]:
    """Which columns relate most to the target, with effect sizes and p-values."""
    t = d[target]
    res: Dict[str, Any] = {"target": target, "type": None, "drivers": []}
    if target_is_categorical(t, kinds[target]):
        t = t.astype(str)
        focus = focus_class(t)
        is_focus = (t == focus)
        overall = float(is_focus.mean())
        res.update(type="categorical", focus=str(focus), overall_rate=overall)
        for c in d.columns:
            if c == target or kinds[c] in ("id", "text"):
                continue
            x = d[c]
            if kinds[c] == "numeric":
                a, b = x[is_focus].dropna(), x[~is_focus].dropna()
                if len(a) < 5 or len(b) < 5 or x.nunique() < 3:
                    continue
                p = stats.mannwhitneyu(a, b).pvalue
                sd = np.sqrt((a.var() + b.var()) / 2)
                dcoh = float((a.mean() - b.mean()) / sd) if sd > 0 else 0.0
                res["drivers"].append({"column": c, "kind": "numeric", "effect": abs(dcoh), "signed_effect": dcoh,
                                       "p": float(p), "mean_focus": float(a.mean()), "mean_rest": float(b.mean())})
            elif kinds[c] in ("categorical", "boolean") and x.nunique() <= MAX_CATEGORIES:
                ct = pd.crosstab(x.fillna("(missing)").astype(str), is_focus)
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                p = stats.chi2_contingency(ct, correction=False)[1]
                v = cramers_v(ct)
                rates = (ct[True] / ct.sum(axis=1)).sort_values(ascending=False)
                res["drivers"].append({"column": c, "kind": "categorical", "effect": v, "p": float(p),
                                       "rates": {str(k): float(r) for k, r in rates.items()},
                                       "counts": {str(k): int(n) for k, n in ct.sum(axis=1).items()}})
    elif kinds[target] == "numeric":
        res.update(type="numeric")
        for c in d.columns:
            if c == target or kinds[c] in ("id", "text"):
                continue
            if kinds[c] == "numeric":
                ok = d[[c, target]].dropna()
                if len(ok) > 10 and ok[c].nunique() > 1:
                    r, p = stats.spearmanr(ok[c], ok[target])
                    res["drivers"].append({"column": c, "kind": "numeric", "effect": abs(float(r)),
                                           "signed_effect": float(r), "p": float(p)})
            elif kinds[c] in ("categorical", "boolean") and d[c].nunique() <= MAX_CATEGORIES:
                ok = d[[c, target]].dropna()
                groups = [g[target].values for _, g in ok.groupby(ok[c].astype(str)) if len(g) >= 3]
                if len(groups) >= 2 and ok[target].nunique() > 1:
                    h, p = stats.kruskal(*groups)
                    eps2 = float(h / (len(ok) - 1)) if len(ok) > 1 else 0.0
                    means = ok.groupby(ok[c].astype(str))[target].mean().sort_values(ascending=False)
                    cnt = ok.groupby(ok[c].astype(str)).size()
                    res["drivers"].append({"column": c, "kind": "categorical", "effect": eps2, "p": float(p),
                                           "means": {str(k): float(v) for k, v in means.items()},
                                           "counts": {str(k): int(cnt[k]) for k in means.index}})
    res["drivers"].sort(key=lambda r: -r["effect"])
    return res


def _driver_text(res: Dict[str, Any], dr: Dict[str, Any]) -> str:
    t, c = res["target"], dr["column"]
    if res["type"] == "categorical":
        focus, overall = res["focus"], res["overall_rate"]
        if dr["kind"] == "categorical":
            top = next(iter(dr["rates"]))
            low = list(dr["rates"])[-1]
            return (f"{t} = '{focus}' is {dr['rates'][top]:.0%} when {c} = '{top}' ({dr['counts'][top]:,} rows) "
                    f"but only {dr['rates'][low]:.0%} when {c} = '{low}' ({dr['counts'][low]:,} rows); overall it is {overall:.0%}.")
        hi = "higher" if dr["signed_effect"] > 0 else "lower"
        return (f"Rows with {t} = '{focus}' have {hi} {c} on average ({_fmt(dr['mean_focus'])} vs {_fmt(dr['mean_rest'])} for the others).")
    if dr["kind"] == "categorical":
        top, low = next(iter(dr["means"])), list(dr["means"])[-1]
        return (f"Average {t} is {_fmt(dr['means'][top])} when {c} = '{top}' ({dr['counts'][top]:,} rows) versus "
                f"{_fmt(dr['means'][low])} when {c} = '{low}' ({dr['counts'][low]:,} rows).")
    hi = "rises" if dr["signed_effect"] > 0 else "falls"
    return f"{t} {hi} as {c} increases (rank correlation {dr['signed_effect']:+.2f})."


def run_eda(df: pd.DataFrame, target: Optional[str] = None, max_findings: int = 12) -> Dict[str, Any]:
    d, kinds = prepare(df)
    profile = profile_dataframe(df)
    numeric = numeric_overview(d, kinds)
    corr_pairs = top_correlations(d, kinds)
    findings: List[Dict[str, Any]] = []

    for w in profile["warnings"]:
        findings.append(_finding("quality", 0.9, w))
    for n in numeric:
        if n["outlier_pct"] >= 5:
            findings.append(_finding("outliers", 0.5 + n["outlier_pct"] / 100,
                                     f"{n['column']} has {n['outliers']:,} outliers ({n['outlier_pct']}% of rows) "
                                     f"outside the usual range.", column=n["column"]))
        if abs(n["skew"]) >= 1.5:
            findings.append(_finding("distribution", 0.4,
                                     f"{n['column']} is strongly skewed (skew {n['skew']:+.1f}): the average "
                                     f"({_fmt(n['mean'])}) differs from the median ({_fmt(n['median'])}).", column=n["column"]))
    for p in corr_pairs[:5]:
        strength = "very strongly" if abs(p["spearman"]) >= 0.8 else "strongly"
        findings.append(_finding("correlation", abs(p["spearman"]) * 0.9,
                                 f"{p['a']} and {p['b']} move {strength} together ({p['spearman']:+.2f}); they carry "
                                 f"overlapping information.", **p))

    drivers = None
    if target and target in d.columns:
        drivers = target_drivers(d, kinds, target)
        if drivers["type"] == "categorical":
            counts = d[target].astype(str).value_counts(normalize=True)
            if counts.iloc[0] >= 0.7:
                findings.append(_finding("imbalance", 0.8, f"{target} is imbalanced: '{counts.index[0]}' is {counts.iloc[0]:.0%} of rows."))
        for dr in drivers["drivers"]:
            if dr["kind"] == "categorical":
                thr = 0.1 if drivers["type"] == "categorical" else 0.06  # Cramer's V / epsilon-squared
            else:
                thr = 0.3  # Cohen's d / |rank correlation|
            if dr["p"] < 0.01 and dr["effect"] >= thr:
                findings.append(_finding("driver", min(1.0, dr["effect"] + 0.3), _driver_text(drivers, dr),
                                         column=dr["column"], effect=dr["effect"], p=dr["p"]))
    findings.sort(key=lambda f: -f["score"])
    return {"profile": profile, "numeric": numeric, "correlations": corr_pairs, "target": drivers,
            "findings": findings[:max_findings], "kinds": kinds}
