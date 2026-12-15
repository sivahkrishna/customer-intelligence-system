"""Page: dashboard overview (the landing page)."""

import pandas as pd
import streamlit as st

from frontend.components import charts
from frontend.components.metric_cards import metric_row
from frontend.services import session

client = session.get_client()


def fmt(value, template: str) -> str:
    return "—" if value is None else template.format(value)


def build_activity(dataset: dict, models: list[dict], predictions: dict | None, segmentation: dict | None):
    """The latest events that have timestamps stored."""
    events = [(dataset["created_at"],
               f"Uploaded dataset '{dataset['dataset_name']}' ({dataset['row_count']:,} rows)")]
    for model in models:
        events.append((model["created_at"],
                       f"Trained {model['model_name']} (model #{model['id']}, "
                       f"ROC-AUC {(model['roc_auc'] or 0):.3f})"))
    if predictions:
        events.append((predictions["last_scored_at"],
                       f"Scored {predictions['customers_scored']:,} customers with model #{predictions['model_id']}"))
    if segmentation:
        events.append((segmentation["created_at"],
                       f"Grouped customers into {segmentation['n_clusters']} segments"))
    table = pd.DataFrame(events, columns=["when", "what"])
    table["when"] = pd.to_datetime(table["when"], utc=True)
    return table.sort_values("when", ascending=False).head(8)


st.title("📊 Dashboard")
session.show_flash()

# ------------------------------------------------------------------ nothing selected yet
dataset = session.fetch_active_dataset()
if dataset is None:
    listing = session.safe_call(client.list_datasets, 1, 50)
    if listing is None:
        st.stop()
    if listing["total"] == 0:
        st.header("Welcome 👋")
        st.write("Turn customer data into decisions in a few steps:")
        st.write("1. **Upload** a customer CSV and choose its ID and churn columns")
        st.write("2. **Clean** it and **explore** what drives churn")
        st.write("3. **Train** a churn model and **score** your customers")
        st.write("4. **Segment** customers into groups and review the findings")
        st.page_link("pages/2_Datasets.py", label="Upload your first dataset", icon="📁")
        st.stop()
    labels = {d["id"]: d["dataset_name"] for d in listing["items"]}
    choice = st.selectbox("Choose a dataset to see its dashboard", list(labels), format_func=labels.get,
                          index=None, placeholder="Select a dataset")
    if choice is not None:
        session.set_active_dataset(next(d for d in listing["items"] if d["id"] == choice))
        st.rerun()
    st.stop()

# ------------------------------------------------------------------ load everything (cached)
ds_id = dataset["id"]
overview = session.get_cached("overview", ds_id, client.get_overview, spinner="Loading the dashboard...")
if overview is None:
    st.stop()
models_page = session.get_cached("models", ds_id, lambda d: client.list_models(d, 1, 50))
models = models_page["items"] if models_page else []
predictions = session.get_optional_cached("pred_summary", ds_id, lambda d: client.get_prediction_summary(d))
segmentation = session.get_optional_cached("segmentation", ds_id, client.get_segmentation_summary)
cleaning = session.get_optional_cached("cleaning_report", ds_id, client.get_cleaning_report)

header, refresh = st.columns([5, 1])
header.subheader(f"Dataset: {dataset['dataset_name']}")
if refresh.button("🔄 Refresh"):
    session.clear_dataset_cache(ds_id)
    st.rerun()

# ------------------------------------------------------------------ KPI cards
metrics = overview["metrics"]
customers, revenue = metrics.get("total_customers"), metrics.get("total_revenue")
average_value = revenue / customers if revenue and customers else None
high_risk = predictions["risk_counts"]["High Risk"] if predictions else None

metric_row([
    ("Total customers", fmt(customers, "{:,}"), None),
    ("Churn rate", fmt(metrics.get("churn_rate_pct"), "{:.1f}%"),
     "Share of customers who churned. Needs a target column."),
    ("High-risk customers", fmt(high_risk, "{:,}"),
     "From saved predictions. Score customers on the Churn Prediction page."),
    ("Average billed per customer", fmt(average_value, "{:,.0f}"),
     "Total revenue ÷ customers. Shown only if the data has a revenue column."),
])
if predictions:
    st.caption(f"{high_risk / predictions['customers_scored']:.1%} of the {predictions['customers_scored']:,} "
               f"customers scored with {predictions['model_name']} (model #{predictions['model_id']}) are high risk.")

# ------------------------------------------------------------------ progress
steps = [
    ("Upload a dataset", True),
    ("Choose the ID and target columns", bool(dataset["id_column"] and dataset["target_column"])),
    ("Clean the data", cleaning is not None),
    ("Train a churn model", bool(models)),
    ("Score customers (saved predictions)", predictions is not None),
    ("Segment customers", segmentation is not None),
]
done = sum(1 for _, finished in steps if finished)
st.progress(done / len(steps), text=f"Project progress: {done} of {len(steps)} steps")
with st.expander("Checklist", expanded=done < len(steps)):
    for label, finished in steps:
        st.write(("✅ " if finished else "⬜ ") + label)

# ------------------------------------------------------------------ risk and segments
left, right = st.columns(2)
with left:
    st.subheader("Churn risk")
    if predictions is None:
        st.info("No saved predictions yet. Score customers to see risk here.")
        st.page_link("pages/5_Churn_Prediction.py", label="Go to Churn Prediction", icon="🎯")
    else:
        charts.show_chart(charts.risk_distribution_bar(predictions["risk_counts"]), "dash_risk")
        st.caption(predictions["note"])
        st.markdown("**Highest-risk customers**")
        top_table = pd.DataFrame(predictions["top_at_risk"])
        top_table["churn_probability"] = (top_table["churn_probability"] * 100).round(1).astype(str) + "%"
        st.dataframe(top_table)

with right:
    st.subheader("Customer segments")
    if segmentation is None:
        st.info("No segmentation yet.")
        st.page_link("pages/6_Customer_Segmentation.py", label="Go to Segmentation", icon="👥")
    else:
        segments = sorted(segmentation["segments"], key=lambda s: s["customers"], reverse=True)
        charts.show_chart(charts.segment_size_bar(segments), "dash_segments")
        if all("churn_rate_pct" in s for s in segments):
            riskiest = max(segments, key=lambda s: s["churn_rate_pct"])
            st.write(f"- Highest churn: **{riskiest['segment_name']}** ({riskiest['churn_rate_pct']}%)")
        if all("share_of_monthly_revenue_pct" in s for s in segments):
            biggest = max(segments, key=lambda s: s["share_of_monthly_revenue_pct"])
            st.write(f"- Largest revenue share: **{biggest['segment_name']}** "
                     f"({biggest['share_of_monthly_revenue_pct']}%)")

# ------------------------------------------------------------------ findings and activity
findings, activity = st.columns(2)
with findings:
    st.subheader("Key findings")
    for sentence in overview["insights"][:5]:
        st.write(f"- {sentence}")
    st.caption("Statistical findings computed from your data, not AI-generated.")
    st.page_link("pages/4_Exploratory_Analysis.py", label="See the full analysis", icon="🔍")

with activity:
    st.subheader("Recent activity")
    for row in build_activity(dataset, models, predictions, segmentation).itertuples():
        st.write(f"- `{row.when:%Y-%m-%d %H:%M} UTC`: {row.what}")
    st.caption("Only steps with a stored timestamp are listed.")