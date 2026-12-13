from typing import Any

from pydantic import BaseModel, Field


class SegmentationRequest(BaseModel):
    features: list[str] | None = Field(default=None, min_length=2, max_length=8)
    n_clusters: int | None = Field(default=None, ge=2, le=10)


class SegmentationSummary(BaseModel):
    dataset_id: int
    data_source: str
    created_at: str
    features_used: list[str]
    features_dropped: dict[str, str]
    n_clusters: int
    chosen_by: str
    silhouette_score: float | None
    k_scores: list[dict[str, float]]
    segments: list[dict[str, Any]]
    descriptions: list[str]
    scatter_sample: list[dict[str, Any]]
    pca_explained_variance_pct: float
    customers_assigned: int
    notes: list[str]