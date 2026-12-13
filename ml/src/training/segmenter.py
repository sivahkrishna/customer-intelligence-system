"""Generic K-Means segmentation. Data in; fitted pipeline, labels and scores out."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.src.preprocessing.pipeline import RANDOM_STATE

SILHOUETTE_SAMPLE = 5000


@dataclass
class SegmentationOptions:
    n_clusters: int | None = None   # None = choose automatically
    min_segments: int = 3           # business rules: fewer than 3 or more than 6 groups
    max_segments: int = 6           # are rarely actionable


@dataclass
class SegmentationResult:
    pipeline: Pipeline
    labels: np.ndarray
    k_scores: pd.DataFrame
    k: int
    chosen_by: str
    X_scaled: np.ndarray


def _preprocessor() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def segment_customers(X: pd.DataFrame, options: SegmentationOptions | None = None) -> SegmentationResult:
    options = options or SegmentationOptions()
    scaled = _preprocessor().fit_transform(X)

    rows = []
    for k in range(2, max(8, options.n_clusters or 0) + 1):
        # labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(scaled).labels_
        # inertia = float(KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(scaled).inertia_)
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(scaled)
        labels, inertia = kmeans.labels_, float(kmeans.inertia_)
        if len(set(labels)) < 2:
            continue
        silhouette = silhouette_score(
            scaled, labels,
            sample_size=min(len(scaled), SILHOUETTE_SAMPLE), random_state=RANDOM_STATE,
        )
        rows.append({"k": k, "inertia": round(inertia, 1), "silhouette": round(float(silhouette), 4)})
    scores = pd.DataFrame(rows)

    if options.n_clusters:
        k, chosen_by = options.n_clusters, "requested by the user"
    else:
        allowed = scores[(scores["k"] >= options.min_segments) & (scores["k"] <= options.max_segments)]
        if allowed.empty:
            raise ValueError("The data has too little variation to form separate segments.")
        k = int(allowed.loc[allowed["silhouette"].idxmax(), "k"])
        chosen_by = f"highest silhouette score among k = {options.min_segments} to {options.max_segments}"

    pipeline = Pipeline([
        ("preprocessor", _preprocessor()),
        ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)),
    ])
    pipeline.fit(X)
    return SegmentationResult(
        pipeline=pipeline,
        labels=pipeline.named_steps["kmeans"].labels_,
        k_scores=scores,
        k=k,
        chosen_by=chosen_by,
        X_scaled=pipeline.named_steps["preprocessor"].transform(X),
    )