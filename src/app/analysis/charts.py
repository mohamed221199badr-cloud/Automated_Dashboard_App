"""Plotly charts for the automated EDA report."""
import pandas as pd
import plotly.express as px

from app.analysis.eda import focus_class, prepare


def target_distribution(df, target):
    vc = df[target].astype(str).value_counts().reset_index()
    vc.columns = [target, "rows"]
    return px.bar(vc, x=target, y="rows", title=f"Distribution of {target}")


def correlation_heatmap(df):
    d, kinds = prepare(df)
    cols = [c for c in d.columns if kinds[c] == "numeric" and d[c].nunique() > 2]
    fig = px.imshow(d[cols].corr(method="spearman"), zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                    text_auto=".2f", title="Correlation between numeric columns (Spearman)")
    return fig


def focus_rate_by_category(df, target, column):
    t = df[target].astype(str)
    focus = focus_class(t)
    g = (t == focus).groupby(df[column].fillna("(missing)").astype(str)).agg(["mean", "size"]).reset_index()
    g.columns = [column, "rate", "rows"]
    g = g.sort_values("rate", ascending=False)
    fig = px.bar(g, x=column, y="rate", hover_data=["rows"], title=f"Share of {target} = '{focus}' by {column}")
    fig.update_yaxes(tickformat=".0%")
    return fig


def numeric_by_target(df, target, column):
    d, _ = prepare(df)
    return px.box(d, x=d[target].astype(str), y=column, title=f"{column} by {target}", labels={"x": target})


def histogram(df, column):
    d, _ = prepare(df)
    return px.histogram(d, x=column, title=f"Distribution of {column}")


def numeric_target_distribution(df, target):
    d, _ = prepare(df)
    return px.histogram(d, x=target, title=f"Distribution of {target}")


def scatter_vs_target(df, target, column):
    d, _ = prepare(df)
    return px.scatter(d, x=column, y=target, opacity=0.5, title=f"{target} vs {column}")


def target_by_category(df, target, column):
    d, _ = prepare(df)
    return px.box(d, x=d[column].fillna("(missing)").astype(str), y=target, title=f"{target} by {column}",
                  labels={"x": column})
