"""How does the decision threshold trade recall against precision?
Also: do the Low/Medium/High bands separate customers sensibly?"""

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from ml.src.data.loader import load_raw_data
from ml.src.preprocessing.pipeline import clean_data, split_data
from ml.src.prediction.predictor import ChurnPredictor

THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]


def main() -> None:
    predictor = ChurnPredictor()
    df, _ = clean_data(load_raw_data())
    _, X_test, _, y_test = split_data(df)  # same seed -> same test set as training

    proba = predictor.pipeline.predict_proba(X_test)[:, 1]

    rows = []
    for threshold in THRESHOLDS:
        predicted = (proba >= threshold).astype(int)
        rows.append({
            "threshold": threshold,
            "customers_flagged": int(predicted.sum()),
            "precision": round(precision_score(y_test, predicted, zero_division=0), 3),
            "recall": round(recall_score(y_test, predicted), 3),
            "f1": round(f1_score(y_test, predicted), 3),
        })
    print(f"Model: {predictor.metadata['model_name']} (version {predictor.model_version})")
    print(f"Test customers: {len(y_test)}, actual churners: {int(y_test.sum())}\n")
    print("=== THRESHOLD TRADE-OFF ===")
    print(pd.DataFrame(rows).to_string(index=False))

    bands = pd.Series([predictor.risk_category(p) for p in proba], index=y_test.index)
    summary = y_test.groupby(bands).agg(customers="count", actual_churn_rate="mean")
    summary = summary.reindex(["Low Risk", "Medium Risk", "High Risk"]).round(3)
    print("\n=== DO THE RISK BANDS WORK? (actual churn rate inside each band) ===")
    print(f"Bands: Low < {predictor.low_threshold} <= Medium < {predictor.high_threshold} <= High")
    print(summary.to_string())


if __name__ == "__main__":
    main()