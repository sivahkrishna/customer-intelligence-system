"""Page: exploratory data analysis (interactive charts driven by the analytics endpoints)."""

import pandas as pd
import streamlit as st

from frontend.components import charts
from frontend.components.metric_cards import overview_cards
from frontend.services import session

client = session.get_client()

st.title("🔍 Exploratory Analysis")
session.show_flash()
dataset = session.require_active_dataset()

overview = session.get_cached("overview", dataset["id"], client.get_overview,
                              spinner="Computing the overview...")
if overview is None:
    st.stop()
summary = session.get_cached("summary", dataset["id"], client.get_summary,
                             spinner="Summarising columns...")
if summary is None:
    st.stop()

header, refresh = st.columns([5, 1])
header.subheader(f"Dataset: {dataset['dataset_name']}")
if refresh.button("🔄 Refresh"):
    session.clear_dataset_cache(dataset["id"])
    st.rerun()

if overview["data_source"] == "cleaned":
    st.caption("✅ Using your cleaned dataset.")
else:
    st.caption("ℹ️ Using the original upload with default cleaning applied in memory. "
               "Customise it on the Data Cleaning page.")
target = overview["target"]
if target:
    st.caption(f"Churn means '{target['positive_class']}' in column '{target['column']}' "
               f"(decided by: {target['decided_by']}).")
else:
    st.info("No target column selected, so churn analysis is switched off.")
    st.page_link("pages/2_Datasets.py", label="Choose a target column", icon="📁")

overview_cards(overview["metrics"])

with st.expander("💡 Key findings (statistical, computed from your data, not AI-generated)", expanded=True):
    for sentence in overview["insights"]:
        st.write(f"- {sentence}")
    st.caption("Every number here was calculated from this dataset. Correlation does not prove cause.")

tab_churn, tab_customers, tab_dist, tab_corr, tab_tables = st.tabs(
    ["Churn analysis", "Customers & revenue", "Distributions", "Correlations", "Tables"]
)
categorical = summary["categorical"]
business = summary["business"]
overall_rate = overview["metrics"].get("churn_rate_pct")

# ------------------------------------------------------------------ churn
with tab_churn:
    if not target:
        st.info("Select a target column on the Datasets page to unlock this tab.")
    else:
        spread = charts.spread_chart(categorical)
        if spread is not None:
            charts.show_chart(spread, "spread_chart")
        if categorical:
            column = st.selectbox("Churn rate by...", list(categorical), key="churn_column")
            charts.show_chart(
                charts.churn_rate_bar(categorical[column], f"Churn rate by {column}", overall_rate),
                f"churn_by_{column}",
            )
            with st.expander("Show the numbers"):
                st.dataframe(pd.DataFrame(categorical[column]))
        for key, label in (("tenure_groups", "tenure group"), ("age_groups", "age group"),
                           ("monthly_charge_groups", "monthly charge group")):
            if key in business:
                charts.show_chart(
                    charts.churn_rate_bar(business[key], f"Churn rate by {label}", overall_rate),
                    f"business_{key}",
                )

# ------------------------------------------------------------------ customers and revenue
with tab_customers:
    if categorical:
        column = st.selectbox("Customers by...", list(categorical), key="distribution_column")
        charts.show_chart(
            charts.customer_distribution_bar(categorical[column], f"Customers by {column}"),
            f"customers_by_{column}",
        )
    for key, label in (("age_groups", "age group"), ("tenure_groups", "tenure group")):
        if key in business:
            charts.show_chart(
                charts.customer_distribution_bar(business[key], f"Customers by {label}"),
                f"customers_{key}",
            )
    share = business.get("monthly_revenue_share_by_charge_group_pct")
    if share:
        charts.show_chart(charts.revenue_share_bar(share), "revenue_share")
        st.caption("Each bar is a quarter of customers, ordered from lowest to highest monthly "
                   "charge. The bars show how much of total monthly revenue each quarter contributes.")
    if not categorical and not business:
        st.info("No category or group columns were found in this dataset.")

# ------------------------------------------------------------------ distributions
with tab_dist:
    distributions = session.get_cached("distributions", dataset["id"], client.get_distributions,
                                       spinner="Building distributions...")
    numeric = distributions["numeric"] if distributions else {}
    if not numeric:
        st.info("No numeric columns to plot.")
    else:
        column = st.selectbox("Numeric column", list(numeric), key="histogram_column")
        details = numeric[column]
        left, right = st.columns([2, 1])
        with left:
            charts.show_chart(charts.histogram_chart(column, details["histogram"]), f"hist_{column}")
        with right:
            charts.show_chart(charts.box_chart(column, details["box"]), f"box_{column}")
            st.metric("Values outside the 1.5 × IQR fences", details["box"]["outlier_count"],
                      help="Reported only. Outliers are never removed automatically.")

# ------------------------------------------------------------------ correlations
with tab_corr:
    correlation = session.get_cached("correlation", dataset["id"], client.get_correlation,
                                     spinner="Computing correlations...")
    if correlation and len(correlation["columns"]) >= 2:
        charts.show_chart(
            charts.correlation_heatmap(correlation["columns"], correlation["matrix"]), "heatmap"
        )
        if correlation["strong_pairs"]:
            st.markdown("**Strongly related pairs** (|correlation| ≥ 0.7)")
            for pair in correlation["strong_pairs"]:
                st.write(f"- {pair['feature_a']} and {pair['feature_b']}: {pair['correlation']}")
            st.caption("Pairs like these carry overlapping information. That is why segmentation "
                       "drops one column from each such pair.")
        if target and correlation["with_target"]:
            charts.show_chart(
                charts.target_correlation_bar(correlation["with_target"], target["column"]),
                "target_correlation",
            )
        st.caption(correlation["note"])
    else:
        st.info("At least two numeric columns are needed for a correlation view.")

# ------------------------------------------------------------------ tables
with tab_tables:
    if summary["numeric"]:
        st.markdown("**Numeric columns**")
        st.dataframe(pd.DataFrame(summary["numeric"]).T)
    if categorical:
        st.markdown("**Text columns**")
        picked = st.selectbox("Column", list(categorical), key="table_column")
        st.dataframe(pd.DataFrame(categorical[picked]))