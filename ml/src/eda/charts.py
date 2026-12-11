"""Interactive Plotly charts for exploratory data analysis."""

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure

from ml.src.eda.analysis import (
    TARGET,
    TENURE_LABELS,
    add_tenure_group,
    churn_rate_by,
    correlation_matrix,
)


def _with_status(df: pd.DataFrame) -> pd.DataFrame:
    """Add a readable 'Status' column (Stayed/Churned) for chart legends."""
    df = df.copy()
    df["Status"] = df[TARGET].map({0: "Stayed", 1: "Churned"})
    return df


def churn_distribution(df: pd.DataFrame) -> Figure:
    counts = _with_status(df)["Status"].value_counts().reset_index()
    counts.columns = ["Status", "Customers"]
    return px.pie(counts, names="Status", values="Customers",
                  hole=0.4, title="Customer Churn Distribution")


def tenure_histogram(df: pd.DataFrame) -> Figure:
    return px.histogram(_with_status(df), x="tenure", color="Status",
                        barmode="overlay", opacity=0.7, nbins=36,
                        title="Customer Tenure (months) by Churn Status")


def charges_boxplot(df: pd.DataFrame) -> Figure:
    return px.box(_with_status(df), x="Status", y="MonthlyCharges", color="Status",
                  title="Monthly Charges by Churn Status")


def churn_rate_bar(df: pd.DataFrame, column: str) -> Figure:
    table = churn_rate_by(add_tenure_group(df), column)
    if column == "tenure_group":  # keep the natural order, not sorted by rate
        table[column] = pd.Categorical(table[column], categories=TENURE_LABELS, ordered=True)
        table = table.sort_values(column)
    return px.bar(table, x=column, y="churn_rate_pct", text="churn_rate_pct",
                  hover_data=["customers", "churned"],
                  title=f"Churn Rate (%) by {column}")


def correlation_heatmap(df: pd.DataFrame) -> Figure:
    return px.imshow(correlation_matrix(df), text_auto=True,
                     color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     title="Correlation Matrix (numeric columns)")