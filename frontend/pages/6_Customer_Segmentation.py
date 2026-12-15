"""Page: customer segmentation (K-Means, an unsupervised method)."""

import streamlit as st

from frontend.components import charts
from frontend.components.metric_cards import metric_row
from frontend.services import session

client = session.get_client()


def interpret_silhouette(score) -> str:
    """A rule of thumb, not a law."""
    if score is None:
        return "not available"
    if score >= 0.5:
        return "strong separation"
    if score >= 0.25:
        return "reasonable separation"
    return "weak separation: segments overlap a lot"


st.title("👥 Customer Segmentation")
session.show_flash()
dataset = session.require_active_dataset()
profile = session.get_profile(dataset["id"])
if profile is None:
    st.stop()
st.subheader(f"Dataset: {dataset['dataset_name']}")

with st.expander("How is this different from churn prediction?"):
    st.write("- **Churn prediction is supervised:** every customer has a known answer (stayed or left), "
             "and the model learns to predict it.")
    st.write("- **Segmentation is unsupervised:** there is no answer column. The algorithm (K-Means) "
             "groups customers who look alike, and we judge the result by how well separated and how "
             "useful the groups are.")
    st.write("- Churn is **not** used to form segments. It only describes them afterwards.")

# ------------------------------------------------------------------ run
protected = [c for c in (dataset["id_column"], dataset["target_column"]) if c]
numeric_columns = [c["name"] for c in profile["columns"] if c["kind"] == "numeric" and c["name"] not in protected]
with st.form("segmentation_form"):
    features = st.multiselect(
        "Columns to group customers by (optional)", numeric_columns,
        help="Leave empty to choose automatically: numeric columns with several distinct values, "
             "dropping columns that nearly duplicate an earlier one.")
    k_choice = st.selectbox("Number of segments", ["Automatic"] + list(range(2, 11)),
                            help="Automatic picks the best-separated grouping between 3 and 6 segments.")
    run = st.form_submit_button("Run segmentation", type="primary")
if run:
    if 0 < len(features) < 2:
        st.error("Choose at least two columns, or leave the list empty.")
    else:
        with st.spinner("Segmenting customers..."):
            result = session.safe_call(client.run_segmentation, dataset["id"], features or None,
                                       None if k_choice == "Automatic" else int(k_choice))
        if result:
            session.store_cached("segmentation", dataset["id"], result)
            session.flash(f"Customers grouped into {result['n_clusters']} segments.")
            st.rerun()

summary = session.get_optional_cached("segmentation", dataset["id"], client.get_segmentation_summary,
                                      spinner="Loading the latest segmentation...")
if summary is None:
    st.info("No segmentation yet. Press **Run segmentation** to create one.")
    st.stop()

# ------------------------------------------------------------------ overview
segments = sorted(summary["segments"], key=lambda s: s["customers"], reverse=True)
score = summary["silhouette_score"]
metric_row([
    ("Segments", summary["n_clusters"], summary["chosen_by"]),
    ("Silhouette score", f"{score:.3f}" if score is not None else "n/a", interpret_silhouette(score)),
    ("Customers assigned", f"{summary['customers_assigned']:,}", None),
])
st.caption(f"Grouped by: {', '.join(summary['features_used'])}  ·  silhouette reading: "
           f"{interpret_silhouette(score)} (rule of thumb: above 0.5 strong, 0.25 to 0.5 reasonable)")
for column, reason in summary["features_dropped"].items():
    st.caption(f"Not used: **{column}** ({reason})")

# callouts built only from the computed numbers
if all("churn_rate_pct" in s for s in segments):
    riskiest = max(segments, key=lambda s: s["churn_rate_pct"])
    st.write(f"- Highest churn: **{riskiest['segment_name']}** ({riskiest['churn_rate_pct']}% churn, "
             f"{riskiest['customers']:,} customers)")
if all("share_of_monthly_revenue_pct" in s for s in segments):
    biggest = max(segments, key=lambda s: s["share_of_monthly_revenue_pct"])
    st.write(f"- Largest revenue share: **{biggest['segment_name']}** "
             f"({biggest['share_of_monthly_revenue_pct']}% of monthly revenue)")

tab_cards, tab_compare, tab_map, tab_k = st.tabs(
    ["Segments", "Comparison", "Customer map", "How k was chosen"])

with tab_cards:
    for start in range(0, len(segments), 3):
        for column, segment in zip(st.columns(3), segments[start:start + 3]):
            with column.container(border=True):
                st.markdown(f"**{segment['segment_name']}**")
                st.metric("Customers", f"{segment['customers']:,}")
                st.caption(f"{segment['share_of_customers_pct']}% of customers")
                if "share_of_monthly_revenue_pct" in segment:
                    st.caption(f"{segment['share_of_monthly_revenue_pct']}% of monthly revenue")
                if "churn_rate_pct" in segment:
                    st.caption(f"Churn rate: {segment['churn_rate_pct']}%")
                for key, value in segment.items():
                    if key.startswith("avg_"):
                        st.caption(f"Average {key[4:]}: {value}")
    with st.expander("Plain-English descriptions (generated from the numbers)"):
        for line in summary["descriptions"]:
            st.write(f"- {line}")
    st.caption("'At Risk' means churn is at least 1.2 times the overall rate, a business rule rather "
               "than a statistical standard.")
    for note in summary["notes"]:
        st.caption(note)

with tab_compare:
    charts.show_chart(charts.segment_size_bar(segments), "segment_sizes")
    comparison = charts.segment_comparison_chart(segments)
    if comparison is not None:
        charts.show_chart(comparison, "segment_comparison")

with tab_map:
    charts.show_chart(charts.segment_scatter(summary["scatter_sample"], summary["pca_explained_variance_pct"]),
                      "segment_scatter")
    st.caption("A random sample of up to 1,500 customers. The two axes are combinations of the grouping "
               "columns (PCA), so the picture shows how separated the segments are, not individual values.")

with tab_k:
    left, right = st.columns(2)
    with left:
        charts.show_chart(charts.k_scores_chart(summary["k_scores"], "inertia", summary["n_clusters"],
                                                "Elbow method", "Inertia (lower = tighter groups)"), "elbow")
    with right:
        charts.show_chart(charts.k_scores_chart(summary["k_scores"], "silhouette", summary["n_clusters"],
                                                "Silhouette score", "Silhouette (higher = better separated)"),
                          "silhouette")
    st.caption("Inertia always falls as k grows, so look for the bend where gains slow down (the 'elbow'). "
               "Silhouette often favours very few groups, so the automatic choice is limited to 3 to 6 "
               "segments, a business decision about what is actionable. The red dot marks the chosen k.")