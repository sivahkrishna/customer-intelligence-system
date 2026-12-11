"""Interactive Plotly charts for customer segmentation."""

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure
from sklearn.decomposition import PCA

from ml.src.preprocessing.pipeline import RANDOM_STATE


def elbow_chart(scores: pd.DataFrame) -> Figure:
    return px.line(scores, x="k", y="inertia", markers=True,
                   title="Elbow Method: inertia for each number of clusters (k)")


def silhouette_chart(scores: pd.DataFrame) -> Figure:
    return px.line(scores, x="k", y="silhouette", markers=True,
                   title="Silhouette score for each number of clusters (k)")


def segment_size_chart(profile: pd.DataFrame) -> Figure:
    return px.bar(profile, x="segment_name", y="customers", text="customers",
                  title="Customers per segment")


def segment_comparison_chart(profile: pd.DataFrame) -> Figure:
    metrics = ["avg_tenure_months", "avg_monthly_charges",
               "avg_addon_services", "churn_rate_pct"]
    long_form = profile.melt(id_vars="segment_name", value_vars=metrics,
                             var_name="metric", value_name="value")
    figure = px.bar(long_form, x="segment_name", y="value", color="segment_name",
                    facet_col="metric", facet_col_wrap=2, text_auto=".1f",
                    title="Segment comparison")
    figure.update_yaxes(matches=None, showticklabels=True)  # each panel keeps its own scale
    figure.update_xaxes(showticklabels=False)               # the legend names the segments
    figure.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    return figure


def cluster_scatter(X_scaled, segment_labels) -> Figure:
    """Project the 3 scaled features onto 2 axes (PCA) so we can draw them."""
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_.sum()
    data = pd.DataFrame({
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "Segment": list(segment_labels),
    })
    return px.scatter(data, x="PC1", y="PC2", color="Segment", opacity=0.5,
                      title=f"Customer segments (2D view keeps {explained:.0%} of the variation)")