from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ModelName = Literal["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]


class TrainRequest(BaseModel):
    models: list[ModelName] | None = None     # None = train and compare all four
    cv_folds: int = Field(default=5, ge=3, le=10)
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    clip_outliers: bool = False


class ModelRead(BaseModel):
    """Note: model_path is deliberately NOT here."""

    model_config = ConfigDict(from_attributes=True, protected_namespaces=())

    id: int
    dataset_id: int
    model_name: str
    model_type: str
    model_version: str
    accuracy: float | None
    precision: float | None
    recall: float | None
    f1_score: float | None
    roc_auc: float | None
    created_at: datetime


class ModelList(BaseModel):
    items: list[ModelRead]
    total: int
    page: int
    page_size: int


class ModelMetrics(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: int
    model_name: str
    model_version: str
    selection_rule: str
    target_column: str
    positive_class: str
    negative_class: str
    data_source: str
    cv_folds: int
    test_size: float
    clip_outliers: bool
    train_rows: int
    test_rows: int
    rows_without_target: int
    positive_rate_pct: float
    cv_metrics: dict[str, float]
    test_metrics: dict[str, float]
    confusion_matrix: list[list[int]]   # rows = actual, columns = predicted: [[TN, FP], [FN, TP]]
    classification_report: str
    roc_curve: dict[str, list[float]]
    model_comparison: list[dict[str, Any]]
    numeric_features: list[str]
    categorical_features: list[str]
    excluded_features: dict[str, str]
    warnings: list[str]


class TrainResponse(BaseModel):
    trained_model: ModelRead
    metrics: ModelMetrics


class PredictRequest(BaseModel):
    customer: dict[str, Any]
    low_threshold: float = Field(default=0.30, gt=0, lt=1)
    high_threshold: float = Field(default=0.60, gt=0, lt=1)
    explain: bool = True

    @field_validator("customer")
    @classmethod
    def check_customer_size(cls, value: dict) -> dict:
        if not value or len(value) > 200:
            raise ValueError("Provide between 1 and 200 customer fields.")
        return value


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    predicted_class: int
    churn_probability: float
    risk_category: str
    model_version: str
    top_factors: list[dict[str, Any]] | None = None
    thresholds: dict[str, Any]

class AtRiskCustomer(BaseModel):
    customer_identifier: str
    churn_probability: float
    risk_category: str


class PredictionSummary(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: int
    model_name: str
    model_version: str
    customers_scored: int
    average_churn_probability: float
    risk_counts: dict[str, int]
    last_scored_at: datetime
    top_at_risk: list[AtRiskCustomer]
    note: str = (
        "Counts use each customer's most recent saved prediction from this model. "
        "Risk categories are as saved when the customers were scored."
    )