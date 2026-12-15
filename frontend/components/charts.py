"""Plotly chart builders. They take plain data from the API and return figures.
Design rules: bars start at zero, group sizes in hover text, an overall-rate reference line."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PRIMARY = "#2563eb"
DANGER = "#dc2626"


def show_chart(fig: go.Figure, key: str) -> None:
    """The one place that draws a figure (so a Streamlit API change is a one-line fix)."""
    st.plotly_chart(fig, width="stretch", key=key)


def _style(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=title, template="plotly_white", height=height,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig


# ---------------------------------------------------------------- cleaning page
def missing_values_chart(columns: list[dict]) -> go.Figure | None:
    rows = [
        {"Column": c["name"], "Missing": c["missing_count"], "Blank text": c["blank_text_count"]}
        for c in columns if c["missing_count"] or c["blank_text_count"]
    ]
    if not rows:
        return None
    long_form = pd.DataFrame(rows).melt(id_vars="Column", var_name="Kind", value_name="Cells")
    fig = px.bar(long_form, x="Column", y="Cells", color="Kind", barmode="stack",
                 color_discrete_map={"Missing": DANGER, "Blank text": "#f59e0b"})
    return _style(fig, "Missing and blank cells per column", 320)


# ---------------------------------------------------------------- churn analysis
def churn_rate_bar(rows: list[dict], title: str, overall_rate: float | None = None) -> go.Figure:
    fig = px.bar(pd.DataFrame(rows), x="value", y="churn_rate_pct", text="churn_rate_pct",
                 hover_data=["customers", "churned"])
    fig.update_traces(marker_color=PRIMARY, texttemplate="%{text:.1f}%")
    if overall_rate is not None:
        fig.add_hline(y=overall_rate, line_dash="dash", line_color=DANGER,
                      annotation_text=f"Overall {overall_rate:.1f}%")
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Churn rate (%)", rangemode="tozero")
    return _style(fig, title)


def spread_chart(categorical: dict, min_group: int = 30) -> go.Figure | None:
    """Which columns separate churners from stayers most? Gap = highest minus lowest
    churn rate across groups of at least min_group customers."""
    rows = []
    for column, groups in categorical.items():
        usable = [g for g in groups if g.get("churn_rate_pct") is not None and g["customers"] >= min_group]
        if len(usable) < 2:
            continue
        high = max(usable, key=lambda g: g["churn_rate_pct"])
        low = min(usable, key=lambda g: g["churn_rate_pct"])
        rows.append({
            "column": column,
            "gap": round(high["churn_rate_pct"] - low["churn_rate_pct"], 1),
            "highest": f"{high['value']} ({high['churn_rate_pct']}%)",
            "lowest": f"{low['value']} ({low['churn_rate_pct']}%)",
        })
    if not rows:
        return None
    table = pd.DataFrame(rows).sort_values("gap")  # ascending: the biggest gap ends up on top
    fig = px.bar(table, x="gap", y="column", orientation="h", text="gap",
                 hover_data=["highest", "lowest"])
    fig.update_traces(marker_color=PRIMARY)
    fig.update_xaxes(title="Gap in churn rate between the highest and lowest group (percentage points)")
    fig.update_yaxes(title=None)
    return _style(fig, "Which characteristics separate churners from stayers?",
                  max(320, 28 * len(table) + 120))


# ---------------------------------------------------------------- customers and revenue
def customer_distribution_bar(rows: list[dict], title: str) -> go.Figure:
    fig = px.bar(pd.DataFrame(rows), x="value", y="customers", text="pct")
    fig.update_traces(marker_color=PRIMARY, texttemplate="%{text:.1f}%")
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Customers")
    return _style(fig, title)


def revenue_share_bar(rows: list[dict]) -> go.Figure:
    fig = px.bar(pd.DataFrame(rows), x="value", y="share_pct", text="share_pct")
    fig.update_traces(marker_color=PRIMARY, texttemplate="%{text:.1f}%")
    fig.update_xaxes(title="Monthly charge range (each group is a quarter of customers)")
    fig.update_yaxes(title="Share of monthly revenue (%)", rangemode="tozero")
    return _style(fig, "Where does the monthly revenue come from?")


# ---------------------------------------------------------------- distributions
def histogram_chart(name: str, histogram: dict) -> go.Figure:
    edges, counts = histogram["bin_edges"], histogram["counts"]
    centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    widths = [b - a for a, b in zip(edges[:-1], edges[1:])]
    fig = go.Figure(go.Bar(x=centers, y=counts, width=widths, marker_color=PRIMARY,
                           hovertemplate=f"{name}: %{{x:.1f}}<br>Customers: %{{y}}<extra></extra>"))
    fig.update_layout(bargap=0.02)
    fig.update_xaxes(title=name)
    fig.update_yaxes(title="Customers")
    return _style(fig, f"Distribution of {name}")


def box_chart(name: str, box: dict) -> go.Figure:
    """Box from precomputed statistics. Whiskers: the 1.5 x IQR fence, or the data extreme if closer."""
    fig = go.Figure(go.Box(
        x=[name], q1=[box["q1"]], median=[box["median"]], q3=[box["q3"]],
        lowerfence=[max(box["min"], box["lower_fence"])],
        upperfence=[min(box["max"], box["upper_fence"])],
        marker_color=PRIMARY, boxpoints=False,
    ))
    return _style(fig, f"Spread of {name}")


# ---------------------------------------------------------------- correlation
def correlation_heatmap(columns: list[str], matrix: list[list[float | None]]) -> go.Figure:
    text = [[None if v is None else f"{v:.2f}" for v in row] for row in matrix]
    fig = go.Figure(go.Heatmap(
        z=matrix, x=columns, y=columns, zmin=-1, zmax=1,
        colorscale="RdBu", reversescale=True, text=text, texttemplate="%{text}",
        hovertemplate="%{y} vs %{x}: %{z}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Correlation between numeric columns", 480)


def target_correlation_bar(items: list[dict], target_name: str) -> go.Figure:
    table = pd.DataFrame(items).sort_values("correlation")
    values = table["correlation"].tolist()
    fig = go.Figure(go.Bar(
        x=values, y=table["feature"], orientation="h",
        marker_color=[DANGER if v > 0 else PRIMARY for v in values],
        text=[f"{v:.2f}" for v in values],
    ))
    fig.update_xaxes(title=f"Correlation with {target_name}", range=[-1, 1])
    return _style(fig, f"Which numeric columns move with {target_name}?", 320)