"""Train, compare and save churn prediction models."""

import json
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from ml.src.data.loader import PROJECT_ROOT, load_raw_data
from ml.src.evaluation.metrics import evaluate_classifier
from ml.src.preprocessing.pipeline import (
    RANDOM_STATE,
    build_preprocessor,
    clean_data,
    get_feature_lists,
    split_data,
)

ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"
CV_SCORING = ["roc_auc", "recall", "precision", "f1"]
SELECTION_RULE = "Highest mean 5-fold cross-validated ROC-AUC on the training set"

def compute_reference_values(X_train, numeric_cols, categorical_cols) -> dict:
    """Typical value per feature, from TRAINING data only (used for explanations)."""
    reference = {col: float(X_train[col].median()) for col in numeric_cols}
    reference.update({col: str(X_train[col].mode().iloc[0]) for col in categorical_cols})
    return reference


def get_candidate_models() -> dict:
    """The models we compare. All use a fixed random_state for reproducibility."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20,
            class_weight="balanced", random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def save_artifacts(pipeline, model_name, cv_metrics, test_metrics,
                   numeric_cols, categorical_cols, n_train, n_test,reference_values) -> tuple:
    """Save the fitted pipeline (.joblib) and its metadata (.json)."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    version = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    model_path = ARTIFACTS_DIR / f"churn_model_{version}.joblib"
    metadata_path = ARTIFACTS_DIR / f"churn_model_{version}.json"

    joblib.dump(pipeline, model_path)

    metadata = {
        "model_name": model_name,
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "scikit_learn_version": sklearn.__version__,
        "target": "Churn (1 = customer left, 0 = stayed)",
        "selection_rule": SELECTION_RULE,
        "train_rows": n_train,
        "test_rows": n_test,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "reference_values": reference_values,
        "cv_metrics": {k: float(v) for k, v in cv_metrics.items()},
        "test_metrics": test_metrics,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2))
    return model_path, metadata_path


def main() -> None:
    df, _ = clean_data(load_raw_data())
    X_train, X_test, y_train, y_test = split_data(df)
    numeric_cols, categorical_cols = get_feature_lists(X_train)

    print(f"Baseline accuracy (always predict 'Stayed'): {1 - y_test.mean():.3f}")
    print("Any useful model must be judged on more than accuracy.\n")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted, test_results = [], {}, {}

    for name, model in get_candidate_models().items():
        print(f"Training {name}...")
        # Preprocessor INSIDE the pipeline: refit on each CV fold -> no leakage
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", model),
        ])
        cv_scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=CV_SCORING)

        pipeline.fit(X_train, y_train)
        test_metrics = evaluate_classifier(pipeline, X_test, y_test)

        fitted[name] = pipeline
        test_results[name] = test_metrics
        rows.append({
            "model": name,
            "cv_roc_auc": cv_scores["test_roc_auc"].mean(),
            "cv_recall": cv_scores["test_recall"].mean(),
            "cv_precision": cv_scores["test_precision"].mean(),
            "cv_f1": cv_scores["test_f1"].mean(),
            "test_accuracy": test_metrics["accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
        })

    results = pd.DataFrame(rows).set_index("model").round(3)
    print("\n=== MODEL COMPARISON (rows = metrics) ===")
    print(results.T.to_string())

    best_name = results["cv_roc_auc"].idxmax()
    best_test = test_results[best_name]
    print(f"\nSelected model: {best_name}")
    print(f"Rule: {SELECTION_RULE}")

    print("\n=== CONFUSION MATRIX (test set) ===")
    (tn, fp), (fn, tp) = best_test["confusion_matrix"]
    print(f"True Negatives  (stayed, predicted stay):  {tn}")
    print(f"False Positives (stayed, predicted churn): {fp}")
    print(f"False Negatives (churned, predicted stay): {fn}")
    print(f"True Positives  (churned, caught):         {tp}")

    print("\n=== CLASSIFICATION REPORT (test set) ===")
    print(best_test["classification_report"])

    cv_metrics = results.loc[best_name, ["cv_roc_auc", "cv_recall", "cv_precision", "cv_f1"]]
    model_path, metadata_path = save_artifacts(
        fitted[best_name], best_name, cv_metrics.to_dict(), best_test,
        numeric_cols, categorical_cols, len(X_train), len(X_test),
        compute_reference_values(X_train, numeric_cols, categorical_cols),
    )
    print("=== SAVED ARTIFACTS ===")
    print(model_path)
    print(metadata_path)


if __name__ == "__main__":
    main()