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

# ---------------------------------------------------------------- model evaluation
def model_comparison_chart(rows: list[dict], selected: str) -> go.Figure:
    metrics = {"test_roc_auc": "ROC-AUC", "test_recall": "Recall", "test_precision": "Precision",
               "test_f1": "F1", "test_accuracy": "Accuracy"}
    table = pd.DataFrame(rows).melt(id_vars="model", value_vars=list(metrics),
                                    var_name="metric", value_name="score")
    table["metric"] = table["metric"].map(metrics)
    table["model"] = table["model"].map(lambda m: f"{m} ★" if m == selected else m)
    fig = px.bar(table, x="model", y="score", color="metric", barmode="group", text="score")
    fig.update_traces(texttemplate="%{text:.2f}")
    fig.update_yaxes(range=[0, 1.05], title="Score on the held-out test set")
    fig.update_xaxes(title=None)
    return _style(fig, "Model comparison (★ = selected model)", 420)


def confusion_matrix_chart(matrix: list[list[int]], negative: str, positive: str) -> go.Figure:
    text = []
    for row in matrix:
        total = sum(row) or 1
        text.append([f"{value:,}<br>{value / total:.0%} of row" for value in row])
    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=[f"Predicted: {negative}", f"Predicted: {positive}"],
        y=[f"Actual: {negative}", f"Actual: {positive}"],
        text=text, texttemplate="%{text}", colorscale="Blues", showscale=False,
        hovertemplate="%{y}, %{x}: %{z}<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "Confusion matrix (test set)")


def roc_chart(fpr: list[float], tpr: list[float], auc: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC {auc:.3f})",
                             line=dict(color=PRIMARY, width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess (AUC 0.5)",
                             line=dict(color="#9ca3af", dash="dash")))
    fig.update_xaxes(title="False positive rate (loyal customers wrongly flagged)", range=[0, 1])
    fig.update_yaxes(title="True positive rate (churners caught)", range=[0, 1.02])
    fig.update_layout(legend=dict(x=0.35, y=0.08))
    return _style(fig, "ROC curve (test set)")


# ---------------------------------------------------------------- predictions
def risk_gauge(probability: float, low: float, high: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=round(probability * 100, 1), number={"suffix": "%"},
        title={"text": "Churn probability"},
        gauge={
            "axis": {"range": [0, 100]}, "bar": {"color": "#111827"},
            "steps": [
                {"range": [0, low * 100], "color": "#bbf7d0"},
                {"range": [low * 100, high * 100], "color": "#fde68a"},
                {"range": [high * 100, 100], "color": "#fecaca"},
            ],
        },
    ))
    fig.update_layout(template="plotly_white", height=280, margin=dict(l=20, r=20, t=60, b=10))
    return fig


def factors_chart(factors: list[dict]) -> go.Figure:
    labels = [f"{f['feature']} = {f['customer_value']}" for f in factors]
    values = [f["effect_pct_points"] for f in factors]
    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", text=[f"{v:+.1f}" for v in values],
        marker_color=[DANGER if v > 0 else "#16a34a" for v in values],
    ))
    fig.update_xaxes(title="Change in churn probability compared with a typical customer (percentage points)")
    fig.update_yaxes(autorange="reversed")
    return _style(fig, "What moves this customer's risk?", 300)


def risk_distribution_bar(counts: dict[str, int]) -> go.Figure:
    order = ["Low Risk", "Medium Risk", "High Risk"]
    colors = ["#16a34a", "#f59e0b", DANGER]
    values = [counts.get(name, 0) for name in order]
    fig = go.Figure(go.Bar(x=order, y=values, marker_color=colors, text=values))
    fig.update_yaxes(title="Customers", rangemode="tozero")
    return _style(fig, "Customers by risk category", 320)


# ---------------------------------------------------------------- segmentation
def k_scores_chart(k_scores: list[dict], column: str, chosen_k: int, title: str, y_title: str) -> go.Figure:
    table = pd.DataFrame(k_scores)
    fig = px.line(table, x="k", y=column, markers=True)
    chosen = table[table["k"] == chosen_k]
    fig.add_trace(go.Scatter(x=chosen["k"], y=chosen[column], mode="markers",
                             marker=dict(size=14, color=DANGER), name="Chosen k"))
    fig.update_xaxes(dtick=1, title="Number of segments (k)")
    fig.update_yaxes(title=y_title)
    fig.update_layout(showlegend=False)
    return _style(fig, title, 320)


def segment_size_bar(segments: list[dict]) -> go.Figure:
    fig = px.bar(pd.DataFrame(segments), x="segment_name", y="customers",
                 text="share_of_customers_pct")
    fig.update_traces(marker_color=PRIMARY, texttemplate="%{text:.1f}%")
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Customers")
    return _style(fig, "Customers per segment")


def segment_comparison_chart(segments: list[dict]) -> go.Figure | None:
    first = segments[0]
    metrics = [k for k in first if k.startswith("avg_")]
    metrics += [k for k in ("share_of_monthly_revenue_pct", "churn_rate_pct") if k in first]
    if not metrics:
        return None
    table = pd.DataFrame(segments).melt(id_vars="segment_name", value_vars=metrics,
                                        var_name="metric", value_name="value")
    table["metric"] = (table["metric"].str.replace("avg_", "Average ", regex=False)
                       .str.replace("_pct", " (%)", regex=False)
                       .str.replace("_", " ", regex=False))
    fig = px.bar(table, x="segment_name", y="value", color="segment_name",
                 facet_col="metric", facet_col_wrap=3, text_auto=".1f")
    fig.update_yaxes(matches=None, showticklabels=True)   # each panel keeps its own scale
    fig.update_xaxes(showticklabels=False, title=None)    # the legend names the segments
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_layout(legend_title_text="Segment")
    rows = -(-len(metrics) // 3)  # ceiling division
    return _style(fig, "Segment comparison", 330 * rows + 90)


def segment_scatter(points: list[dict], explained: float) -> go.Figure:
    fig = px.scatter(pd.DataFrame(points), x="x", y="y", color="segment", opacity=0.55)
    fig.update_xaxes(title="Component 1")
    fig.update_yaxes(title="Component 2")
    fig.update_layout(legend_title_text="Segment")
    return _style(fig, f"Customers in 2D (this view keeps {explained:.0f}% of the variation)", 460)