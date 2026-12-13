"""Generic churn-model training for any table with a binary target.
No file, database or web code here: data in, fitted pipeline and metadata out."""

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from ml.src.evaluation.metrics import evaluate_classifier
from ml.src.preprocessing.pipeline import RANDOM_STATE, build_preprocessor, get_feature_lists
from ml.src.training.train_churn import CV_SCORING, compute_reference_values, get_candidate_models

MAX_CATEGORY_VALUES = 50
ROC_POINTS = 100
SUSPICIOUS_AUC = 0.98
SELECTION_RULE = "Highest mean cross-validated ROC-AUC on the training set"


@dataclass
class TrainingOptions:
    model_names: list[str] | None = None   # None = train all four
    cv_folds: int = 5
    test_size: float = 0.2
    clip_outliers: bool = False


def select_features(X: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Drop columns that cannot help (or would hurt). Returns (kept columns, {dropped: reason})."""
    excluded = {}
    for column in X.columns:
        series = X[column]
        distinct = int(series.nunique(dropna=True))
        if distinct < 2:
            excluded[column] = "constant: one value or all blank"
        elif not pd.api.types.is_numeric_dtype(series) and distinct > MAX_CATEGORY_VALUES:
            excluded[column] = (
                f"{distinct} distinct text values: looks like an identifier or free text"
            )
    X = X.drop(columns=list(excluded)).copy()
    for column in X.columns:
        if pd.api.types.is_bool_dtype(X[column]):
            X[column] = X[column].astype(int)  # True/False -> 1/0
    return X, excluded


def train_churn_models(
    X: pd.DataFrame, y: pd.Series, options: TrainingOptions | None = None
) -> tuple[Pipeline, dict]:
    """Train, compare and select a model. y must be 0/1 with no missing values."""
    options = options or TrainingOptions()

    X, excluded = select_features(X)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after removing constant and identifier-like columns.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=options.test_size, stratify=y, random_state=RANDOM_STATE
    )
    numeric_cols, categorical_cols = get_feature_lists(X_train)

    candidates = get_candidate_models()
    if options.model_names:
        candidates = {n: m for n, m in candidates.items() if n in options.model_names}
    if not candidates:
        raise ValueError("None of the requested model names exist.")

    cv = StratifiedKFold(n_splits=options.cv_folds, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted, evaluations = [], {}, {}
    for name, model in candidates.items():
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols, options.clip_outliers)),
            ("model", model),
        ])
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=CV_SCORING)
        pipeline.fit(X_train, y_train)
        test = evaluate_classifier(pipeline, X_test, y_test)

        fitted[name], evaluations[name] = pipeline, test
        rows.append({
            "model": name,
            "cv_roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_recall": round(float(scores["test_recall"].mean()), 4),
            "cv_precision": round(float(scores["test_precision"].mean()), 4),
            "cv_f1": round(float(scores["test_f1"].mean()), 4),
            "test_accuracy": test["accuracy"],
            "test_precision": test["precision"],
            "test_recall": test["recall"],
            "test_f1": test["f1"],
            "test_roc_auc": test["roc_auc"],
        })

    best_row = max(rows, key=lambda row: row["cv_roc_auc"])
    best_name = best_row["model"]
    best_pipeline, best_eval = fitted[best_name], evaluations[best_name]

    probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    keep = np.linspace(0, len(fpr) - 1, min(ROC_POINTS, len(fpr))).astype(int)

    positive_rate = float(y.mean() * 100)
    warnings = []
    if excluded:
        warnings.append(f"{len(excluded)} columns were left out of training: {sorted(excluded)}.")
    if positive_rate < 10 or positive_rate > 90:
        warnings.append(
            "The classes are heavily imbalanced; judge models by recall, precision and ROC-AUC, not accuracy."
        )
    if max(best_row["cv_roc_auc"], best_row["test_roc_auc"]) >= SUSPICIOUS_AUC:
        warnings.append(
            "ROC-AUC is suspiciously high. A column may reveal the outcome (target leakage); review the features."
        )

    version = f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:4]}"
    metadata = {
        "model_name": best_name,
        "model_type": "churn_classifier",
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "scikit_learn_version": sklearn.__version__,
        "selection_rule": SELECTION_RULE,
        "cv_folds": options.cv_folds,
        "test_size": options.test_size,
        "clip_outliers": options.clip_outliers,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_pct": round(positive_rate, 2),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "excluded_features": excluded,
        "reference_values": compute_reference_values(X_train, numeric_cols, categorical_cols),
        "cv_metrics": {
            "roc_auc": best_row["cv_roc_auc"], "recall": best_row["cv_recall"],
            "precision": best_row["cv_precision"], "f1": best_row["cv_f1"],
        },
        "test_metrics": {
            key: best_eval[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")
        },
        "confusion_matrix": best_eval["confusion_matrix"],
        "classification_report": best_eval["classification_report"],
        "roc_curve": {
            "fpr": [round(float(v), 4) for v in fpr[keep]],
            "tpr": [round(float(v), 4) for v in tpr[keep]],
        },
        "model_comparison": rows,
        "warnings": warnings,
    }
    return best_pipeline, metadata