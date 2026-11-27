"""Fixed registry of safe analysis tools for the chat. Every tool is plain pandas/numpy/scipy code written here.
Nothing the user or an LLM types is ever evaluated as code: it can only choose a tool and fill its parameters,
and every parameter is validated against the real columns of the data."""
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats

from app.analysis.common import fmt
from app.analysis.eda import prepare
from app.analysis.insights import _datetime_columns, looks_additive, run_insights
from app.data.profile import profile_dataframe

MAX_ROWS_SHOWN = 50
AGGS = {"sum": "sum", "mean": "mean", "median": "median", "count": "count", "min": "min", "max": "max"}
OPS = {"==", "!=", ">", ">=", "<", "<=", "contains"}


class ToolError(Exception):
    """A user-facing problem (unknown column, wrong type...). The message says what to fix."""


@dataclass
class Data:
    df: pd.DataFrame
    d: pd.DataFrame = None
    kinds: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self.d, self.kinds = prepare(self.df)


@dataclass
class ToolResult:
    tool: str
    params: Dict[str, Any]
    text: str
    table: Optional[pd.DataFrame] = None
    chart: Any = None
    rows_used: int = 0


# ---------------------------------------------------------------- parameter helpers
def resolve_column(data: Data, name: Any, kinds: Optional[tuple] = None, what: str = "column") -> str:
    if name is None or str(name).strip() == "":
        raise ToolError(f"Which {what}? Available columns: {', '.join(map(str, data.d.columns[:20]))}.")
    name = str(name).strip()
    cols = list(data.d.columns)
    hit = next((c for c in cols if str(c) == name), None) or next((c for c in cols if str(c).lower() == name.lower()), None)
    if hit is None:
        raise ToolError(f"There is no column called '{name}'. Available columns: {', '.join(map(str, cols[:20]))}.")
    if kinds and data.kinds[hit] not in kinds:
        raise ToolError(f"'{hit}' is a {data.kinds[hit]} column; this question needs a {' or '.join(kinds)} column.")
    return hit


def _int(v, default, lo, hi):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


def _bool(v) -> bool:
    return v.strip().lower() in ("true", "yes", "1") if isinstance(v, str) else bool(v)


def _agg(v, default="sum"):
    v = str(v or default).lower()
    if v not in AGGS:
        raise ToolError(f"Unknown calculation '{v}'. Use one of: {', '.join(AGGS)}.")
    return v


def _cap(t: str) -> str:
    return t[:1].upper() + t[1:]


def _shown(t: pd.DataFrame) -> pd.DataFrame:
    return t.head(MAX_ROWS_SHOWN)


def apply_filters(data: Data, filters: Any) -> (pd.DataFrame, List[Dict[str, Any]]):
    """Boolean masks built from validated (column, operator, value) triples. No eval, no query strings."""
    d = data.d
    mask = pd.Series(True, index=d.index)
    clean: List[Dict[str, Any]] = []
    if not filters:
        return d, clean
    if not isinstance(filters, list) or len(filters) > 5:
        raise ToolError("Use at most 5 filters.")
    for f in filters:
        if not isinstance(f, dict):
            raise ToolError("A filter must have a column, an operator and a value.")
        col = resolve_column(data, f.get("column"))
        op = str(f.get("op", "==")).strip()
        if op not in OPS:
            raise ToolError(f"Unknown comparison '{op}'. Use one of: {', '.join(sorted(OPS))}.")
        val = f.get("value")
        s = d[col]
        if data.kinds[col] == "numeric":
            if op == "contains":
                raise ToolError(f"'contains' does not work on the numeric column '{col}'.")
            try:
                val = float(str(val).replace(",", ""))
            except ValueError:
                raise ToolError(f"'{val}' is not a number, but '{col}' is numeric.") from None
            m = {"==": s == val, "!=": s != val, ">": s > val, ">=": s >= val, "<": s < val, "<=": s <= val}[op]
        else:
            if op in (">", ">=", "<", "<="):
                raise ToolError(f"'{op}' only works on numeric columns, and '{col}' is not numeric.")
            text = s.astype(str)
            sval = str(val)
            if op == "contains":
                m = text.str.contains(sval, case=False, regex=False)
            else:
                actual = {v.lower(): v for v in text.unique()}
                if sval.lower() not in actual:
                    raise ToolError(f"No row has {col} = '{sval}'.")
                val = actual[sval.lower()]
                m = (text == val) if op == "==" else (text != val)
        mask &= m.fillna(False)
        clean.append({"column": col, "op": op, "value": val if not isinstance(val, float) else float(val)})
    return d[mask], clean


def _filter_text(filters) -> str:
    return "" if not filters else " where " + " and ".join(f"{f['column']} {f['op']} {f['value']}" for f in filters)


# ---------------------------------------------------------------- tools
def overview(data: Data, **_) -> ToolResult:
    prof = profile_dataframe(data.df)
    kinds = pd.Series(data.kinds).value_counts()
    text = f"The data has {prof['rows']:,} rows and {prof['columns']} columns ({', '.join(f'{n} {k}' for k, n in kinds.items())})."
    if prof["warnings"]:
        text += " Data quality notes: " + " ".join(prof["warnings"][:3])
    t = pd.DataFrame({"column": list(data.kinds), "type": list(data.kinds.values())})
    return ToolResult("overview", {}, text, _shown(t), None, len(data.df))


def describe_column(data: Data, column=None, **_) -> ToolResult:
    c = resolve_column(data, column)
    s, k = data.d[c], data.kinds[c]
    n = int(s.notna().sum())
    if k == "numeric":
        q = s.dropna()
        t = pd.DataFrame({"statistic": ["rows with a value", "min", "median", "mean", "max", "std"],
                          "value": [n, q.min(), q.median(), q.mean(), q.max(), q.std()]})
        text = (f"{c}: {n:,} values, from {fmt(q.min())} to {fmt(q.max())}. Typical (median) {fmt(q.median())}, average {fmt(q.mean())}.")
        return ToolResult("describe_column", {"column": c}, text, t, px.histogram(q, x=q.name or c, title=f"Distribution of {c}"), n)
    if k == "datetime" or c in _datetime_columns(data.d, data.kinds):
        p = _datetime_columns(data.d, data.kinds)[c].dropna()
        return ToolResult("describe_column", {"column": c}, f"{c} runs from {p.min():%Y-%m-%d} to {p.max():%Y-%m-%d} ({n:,} dates).", None, None, n)
    vc = s.astype(str).value_counts()
    t = pd.DataFrame({c: vc.index, "rows": vc.values, "share": (vc.values / vc.sum()).round(4)})
    text = f"{c} has {s.nunique():,} different values over {n:,} rows. Most common: '{vc.index[0]}' ({vc.iloc[0] / vc.sum():.0%})."
    return ToolResult("describe_column", {"column": c}, text, _shown(t), px.bar(t.head(15), x=c, y="rows", title=f"Most common values of {c}"), n)


def group_aggregate(data: Data, by=None, measure=None, agg="sum", top_n=10, ascending=False, filters=None, **_) -> ToolResult:
    by = resolve_column(data, by, ("categorical", "boolean", "id", "text"), "column to group by")
    agg = _agg(agg)
    d, flt = apply_filters(data, filters)
    top_n = _int(top_n, 10, 1, MAX_ROWS_SHOWN)
    if agg == "count":
        g = d.groupby(d[by].astype(str)).size().rename("rows")
        label, col_name = "number of rows", "rows"
        measure = None
    else:
        measure = resolve_column(data, measure, ("numeric",), "number to calculate")
        g = d.groupby(d[by].astype(str))[measure].agg(AGGS[agg]).rename(f"{agg} of {measure}")
        label, col_name = f"{agg} of {measure}", f"{agg} of {measure}"
    g = g.dropna().sort_values(ascending=_bool(ascending))
    if g.empty:
        raise ToolError("No rows match, so there is nothing to group.")
    shown = g.head(top_n).reset_index()
    shown.columns = [by, col_name]
    best, worst = shown.iloc[0], shown.iloc[-1]
    word = "Lowest" if _bool(ascending) else "Highest"
    text = (f"{_cap(label)} by {by}{_filter_text(flt)}: {word.lower()} is '{best[by]}' at {fmt(best[col_name])}"
            + (f"; the last of the {len(shown)} shown is '{worst[by]}' at {fmt(worst[col_name])}." if len(shown) > 1 else "."))
    if agg in ("sum", "count") and g.sum():
        text += f" '{best[by]}' is {best[col_name] / g.sum():.0%} of the total."
    params = {"by": by, "measure": measure, "agg": agg, "top_n": top_n, "ascending": _bool(ascending), "filters": flt}
    return ToolResult("group_aggregate", params, text, shown, px.bar(shown, x=by, y=col_name, title=f"{_cap(label)} by {by}"), len(d))


def top_rows(data: Data, measure=None, n=5, ascending=False, filters=None, **_) -> ToolResult:
    m = resolve_column(data, measure, ("numeric",), "number")
    d, flt = apply_filters(data, filters)
    n = _int(n, 5, 1, MAX_ROWS_SHOWN)
    t = d.dropna(subset=[m]).sort_values(m, ascending=_bool(ascending)).head(n)
    if t.empty:
        raise ToolError("No rows match.")
    cols = [m] + [c for c in t.columns if c != m][:7]
    word = "lowest" if _bool(ascending) else "highest"
    text = f"The {len(t)} {word} values of {m}{_filter_text(flt)} go from {fmt(t[m].iloc[0])} to {fmt(t[m].iloc[-1])}."
    return ToolResult("top_rows", {"measure": m, "n": n, "ascending": _bool(ascending), "filters": flt}, text, t[cols], None, len(d))


def trend(data: Data, measure=None, date_column=None, agg="mean", freq="M", filters=None, **_) -> ToolResult:
    agg = _agg(agg, "mean")
    freq = str(freq or "M").upper()[:1]
    if freq not in ("M", "W", "D"):
        raise ToolError("Use month (M), week (W) or day (D) for the period.")
    dates = _datetime_columns(data.d, data.kinds)
    if not dates:
        raise ToolError("This data has no date column, so I cannot show a trend over time.")
    dc = resolve_column(data, date_column) if date_column else next(iter(dates))
    if dc not in dates:
        raise ToolError(f"'{dc}' does not look like a date column. Date columns: {', '.join(map(str, dates))}.")
    d, flt = apply_filters(data, filters)
    if agg == "count":
        m = None
        s = pd.Series(1, index=d.index)
    else:
        m = resolve_column(data, measure, ("numeric",), "number")
        s = d[m]
    t = pd.DataFrame({"t": dates[dc].reindex(d.index), "v": s}).dropna()
    if len(t) < 3:
        raise ToolError("Not enough dated rows for a trend.")
    r = t.set_index("t")["v"].resample(freq).agg(AGGS[agg] if agg != "count" else "count").dropna()
    if len(r) < 2:
        raise ToolError("The dates cover too short a period for this grouping. Try a smaller period (week or day).")
    label = "rows" if agg == "count" else f"{agg} of {m}"
    unit = {"M": "month", "W": "week", "D": "day"}[freq]
    first, last = r.iloc[0], r.iloc[-1]
    change = f" ({(last - first) / abs(first):+.0%})" if first else ""
    text = (f"{_cap(label)} per {unit}{_filter_text(flt)}: from {fmt(first)} in {r.index[0]:%Y-%m-%d} to {fmt(last)} in {r.index[-1]:%Y-%m-%d}{change}. "
            f"Highest {unit}: {r.index[r.argmax()]:%Y-%m-%d} ({fmt(r.max())}); lowest: {r.index[r.argmin()]:%Y-%m-%d} ({fmt(r.min())}).")
    out = r.reset_index()
    out.columns = [dc, label]
    params = {"measure": m, "date_column": dc, "agg": agg, "freq": freq, "filters": flt}
    shown = out.copy()
    shown[dc] = shown[dc].dt.strftime("%Y-%m-%d")
    return ToolResult("trend", params, text, _shown(shown), px.line(out, x=dc, y=label, markers=True, title=f"{_cap(label)} per {unit}"), len(t))


def correlation(data: Data, a=None, b=None, **_) -> ToolResult:
    a = resolve_column(data, a, ("numeric",), "first number")
    b = resolve_column(data, b, ("numeric",), "second number")
    if a == b:
        raise ToolError("Pick two different columns.")
    ok = data.d[[a, b]].dropna()
    if len(ok) < 10 or ok[a].nunique() < 2 or ok[b].nunique() < 2:
        raise ToolError("Not enough varying values to measure a relationship.")
    rho, p = stats.spearmanr(ok[a], ok[b])
    strength = "very strong" if abs(rho) >= .8 else "strong" if abs(rho) >= .6 else "moderate" if abs(rho) >= .4 else "weak" if abs(rho) >= .2 else "no clear"
    direction = "positive" if rho > 0 else "negative"
    text = (f"{a} and {b} have a {strength}{'' if strength == 'no clear' else ' ' + direction} relationship (rank correlation {rho:+.2f}, {len(ok):,} rows). "
            "This shows they move together, not that one causes the other.")
    sample = ok.sample(min(len(ok), 2000), random_state=0)
    return ToolResult("correlation", {"a": a, "b": b}, text, pd.DataFrame({"statistic": ["rank correlation", "rows used"], "value": [round(float(rho), 4), len(ok)]}),
                      px.scatter(sample, x=a, y=b, opacity=.5, title=f"{b} vs {a}"), len(ok))


def count_where(data: Data, filters=None, **_) -> ToolResult:
    d, flt = apply_filters(data, filters)
    total = len(data.d)
    text = f"{len(d):,} of {total:,} rows ({len(d) / total:.1%}) match{_filter_text(flt)}." if flt else f"The data has {total:,} rows."
    return ToolResult("count_where", {"filters": flt}, text, pd.DataFrame({"matching rows": [len(d)], "all rows": [total]}), None, total)


def missing_values(data: Data, **_) -> ToolResult:
    n = data.d.isna().sum()
    t = pd.DataFrame({"column": n.index, "missing": n.values, "share": (n.values / max(len(data.d), 1)).round(4)})
    t = t[t["missing"] > 0].sort_values("missing", ascending=False)
    if t.empty:
        return ToolResult("missing_values", {}, "No column has missing values.", None, None, len(data.d))
    text = f"{len(t)} column(s) have missing values. Most: {t.iloc[0]['column']} ({t.iloc[0]['share']:.1%} of rows)."
    return ToolResult("missing_values", {}, text, _shown(t), px.bar(t.head(15), x="column", y="share", title="Share of missing values"), len(data.d))


def insights(data: Data, top_n=5, **_) -> ToolResult:
    res = run_insights(data.df, top_n=_int(top_n, 5, 1, 10))
    if not res["insights"]:
        return ToolResult("insights", {"top_n": top_n}, "Nothing unusual found in this data.", None, None, len(data.df))
    t = pd.DataFrame([{"priority": i["severity"], "finding": i["text"], "next step": i["action"]} for i in res["insights"]])
    return ToolResult("insights", {"top_n": len(t)}, f"{len(t)} things deserve attention. The first: {res['insights'][0]['text']}", t, None, len(data.df))


REGISTRY: Dict[str, Dict[str, Any]] = {
    "overview": {"fn": overview, "does": "rows, columns, column types and data quality notes", "params": {}},
    "describe_column": {"fn": describe_column, "does": "summary of one column", "params": {"column": "column name"}},
    "group_aggregate": {"fn": group_aggregate, "does": "total/average/median/count/min/max of a number per category, top N",
                        "params": {"by": "category column", "measure": "numeric column (not needed for count)", "agg": "sum|mean|median|count|min|max",
                                   "top_n": "int", "ascending": "bool", "filters": "optional list of {column, op, value}"}},
    "top_rows": {"fn": top_rows, "does": "the rows with the highest or lowest value of a number",
                 "params": {"measure": "numeric column", "n": "int", "ascending": "bool", "filters": "optional"}},
    "trend": {"fn": trend, "does": "a number over time", "params": {"measure": "numeric column", "date_column": "optional date column",
                                                                  "agg": "sum|mean|median|count", "freq": "M|W|D", "filters": "optional"}},
    "correlation": {"fn": correlation, "does": "relationship between two numeric columns", "params": {"a": "numeric column", "b": "numeric column"}},
    "count_where": {"fn": count_where, "does": "how many rows match conditions", "params": {"filters": "list of {column, op in == != > >= < <= contains, value}"}},
    "missing_values": {"fn": missing_values, "does": "columns with missing values", "params": {}},
    "insights": {"fn": insights, "does": "the most notable findings in the data", "params": {"top_n": "int"}},
}


def run_tool(data: Data, tool: str, params: Optional[Dict[str, Any]] = None) -> ToolResult:
    if tool not in REGISTRY:
        raise ToolError(f"Unknown tool '{tool}'.")
    if not isinstance(params, dict):
        params = {}
    return REGISTRY[tool]["fn"](data, **{k: v for k, v in params.items() if isinstance(k, str)})
