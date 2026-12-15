"""Reusable metric cards."""

import streamlit as st

OVERVIEW_LABELS = {
    "total_customers": ("Total customers", "{:,.0f}"),
    "total_features": ("Features", "{:,.0f}"),
    "average_age": ("Average age", "{:.1f}"),
    "average_tenure": ("Average tenure", "{:.1f}"),
    "average_monthly_charges": ("Avg monthly charges", "{:,.2f}"),
    "total_revenue": ("Total revenue billed", "{:,.0f}"),
    "churned_customers": ("Churned customers", "{:,.0f}"),
    "churn_rate_pct": ("Churn rate", "{:.1f}%"),
}


def metric_row(metrics: list[tuple[str, object, str | None]]) -> None:
    """Show metrics side by side. Each item is (label, value, optional help text)."""
    for column, (label, value, help_text) in zip(st.columns(len(metrics)), metrics):
        column.metric(label, value, help=help_text)


def overview_cards(metrics: dict) -> None:
    """Cards for whichever overview metrics exist (age, churn, etc. appear only if available)."""
    items = []
    for key, (label, template) in OVERVIEW_LABELS.items():
        value = metrics.get(key)
        if value is not None:
            items.append((label, template.format(value), None))
    for start in range(0, len(items), 4):  # at most 4 cards per row
        metric_row(items[start:start + 4])