"""Load a saved churn model and use it for predictions (inference only)."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ml.src.data.loader import PROJECT_ROOT

ARTIFACTS_DIR = PROJECT_ROOT / "ml" / "artifacts"

# Business rules, NOT universal statistical standards. Tune to your retention budget.
DEFAULT_LOW_THRESHOLD = 0.30    # below this -> Low Risk
DEFAULT_HIGH_THRESHOLD = 0.60   # at or above this -> High Risk
DECISION_THRESHOLD = 0.50       # probability needed for predicted_class = 1
MIN_EFFECT_PCT_POINTS = 1.0     # hide factors that move the risk by less than this


def find_latest_model(artifacts_dir: Path = ARTIFACTS_DIR) -> Path:
    """Return the newest saved churn model (version stamps sort chronologically)."""
    models = sorted(artifacts_dir.glob("churn_model_*.joblib"))
    if not models:
        raise FileNotFoundError(
            f"No trained model found in {artifacts_dir}. "
            "Run: python -m ml.src.training.train_churn"
        )
    return models[-1]


def _to_python(value):
    """Convert NumPy scalars to plain Python values; missing values become None."""
    if value is not None and not isinstance(value, str) and pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


class ChurnPredictor:
    def __init__(self, model_path=None,
                 low_threshold: float = DEFAULT_LOW_THRESHOLD,
                 high_threshold: float = DEFAULT_HIGH_THRESHOLD):
        if not 0 < low_threshold < high_threshold < 1:
            raise ValueError("Thresholds must satisfy 0 < low < high < 1.")
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

        path = Path(model_path) if model_path else find_latest_model()
        metadata_path = path.with_suffix(".json")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file missing: {metadata_path}")

        self.pipeline = joblib.load(path)
        self.metadata = json.loads(metadata_path.read_text())
        self.numeric_features = self.metadata["numeric_features"]
        self.categorical_features = self.metadata["categorical_features"]
        self.feature_columns = self.numeric_features + self.categorical_features
        self.reference_values = self.metadata.get("reference_values")
        self.model_version = self.metadata["model_version"]

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate input and put it in the shape the pipeline expects."""
        missing = [col for col in self.feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        X = df[self.feature_columns].copy()
        for col in self.numeric_features:
            # Text like "" or "abc" becomes NaN; the pipeline's imputer handles NaN
            X[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        for col in self.categorical_features:
            # Trim spaces; empty text becomes missing, exactly as cleaning did in training
            X[col] = X[col].map(lambda v: (v.strip() or np.nan) if isinstance(v, str) else v)
        return X

    def risk_category(self, probability: float) -> str:
        if probability >= self.high_threshold:
            return "High Risk"
        if probability >= self.low_threshold:
            return "Medium Risk"
        return "Low Risk"

    def predict_one(self, customer: dict, explain: bool = True, top_n: int = 3) -> dict:
        """Predict churn for a single customer given as a dictionary."""
        X = self._prepare(pd.DataFrame([customer]))
        probability = float(self.pipeline.predict_proba(X)[0, 1])

        result = {
            "predicted_class": int(probability >= DECISION_THRESHOLD),
            "churn_probability": round(probability, 4),
            "risk_category": self.risk_category(probability),
            "model_version": self.model_version,
        }
        if explain and self.reference_values:
            result["top_factors"] = self._explain(X, probability, top_n)
        return result

    def predict_bulk(self, df: pd.DataFrame, id_column: str = "customerID") -> pd.DataFrame:
        """Predict for many customers. Returns a report table."""
        if df.empty:
            raise ValueError("The uploaded data has no rows.")
        X = self._prepare(df)
        probabilities = self.pipeline.predict_proba(X)[:, 1]

        report = pd.DataFrame({
            "churn_probability": probabilities.round(4),
            "predicted_class": (probabilities >= DECISION_THRESHOLD).astype(int),
            "risk_category": [self.risk_category(p) for p in probabilities],
        }, index=df.index)
        if id_column in df.columns:
            report.insert(0, id_column, df[id_column])
        return report

    def _explain(self, X: pd.DataFrame, probability: float, top_n: int) -> list[dict]:
        """For each feature: how much does this customer's value move the risk
        compared with a typical (training) value?"""
        row = X.iloc[[0]]
        variants = pd.concat([row] * len(self.feature_columns), ignore_index=True)
        for i, col in enumerate(self.feature_columns):
            variants.loc[i, col] = self.reference_values[col]

        reference_probs = self.pipeline.predict_proba(variants)[:, 1]

        factors = []
        for col, ref_prob in zip(self.feature_columns, reference_probs):
            effect = probability - float(ref_prob)
            factors.append({
                "feature": col,
                "customer_value": _to_python(row.iloc[0][col]),
                "typical_value": self.reference_values[col],
                "effect_pct_points": round(effect * 100, 1),
                "direction": "increases risk" if effect > 0 else "decreases risk",
            })
        factors.sort(key=lambda f: abs(f["effect_pct_points"]), reverse=True)
        return factors[:top_n]