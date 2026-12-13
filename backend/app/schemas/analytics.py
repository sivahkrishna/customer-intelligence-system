from typing import Any

from pydantic import BaseModel


class TargetInfo(BaseModel):
    column: str
    positive_class: str
    decided_by: str


class OverviewResponse(BaseModel):
    dataset_id: int
    data_source: str
    metrics: dict[str, float | int | None]
    detected_columns: dict[str, str]
    target: TargetInfo | None
    insights: list[str]


class SummaryResponse(BaseModel):
    dataset_id: int
    data_source: str
    numeric: dict[str, dict[str, float | int | None]]
    categorical: dict[str, list[dict[str, Any]]]
    business: dict[str, list[dict[str, Any]]]


class StrongPair(BaseModel):
    feature_a: str
    feature_b: str
    correlation: float


class FeatureCorrelation(BaseModel):
    feature: str
    correlation: float


class CorrelationResponse(BaseModel):
    dataset_id: int
    data_source: str
    columns: list[str]
    matrix: list[list[float | None]]
    strong_pairs: list[StrongPair]
    with_target: list[FeatureCorrelation]
    note: str = "Pearson correlation. Correlation does not imply causation."


class DistributionsResponse(BaseModel):
    dataset_id: int
    data_source: str
    numeric: dict[str, dict[str, Any]]