"""Reusable metric cards."""

import streamlit as st


def metric_row(metrics: list[tuple[str, object, str | None]]) -> None:
    """Show metrics side by side. Each item is (label, value, optional help text)."""
    for column, (label, value, help_text) in zip(st.columns(len(metrics)), metrics):
        column.metric(label, value, help=help_text)