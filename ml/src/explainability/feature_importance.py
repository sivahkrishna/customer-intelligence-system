"""Global feature importance via permutation importance."""

import pandas as pd
from sklearn.inspection import permutation_importance

from ml.src.data.loader import load_raw_data
from ml.src.prediction.predictor import ChurnPredictor
from ml.src.preprocessing.pipeline import RANDOM_STATE, clean_data, split_data


def compute_permutation_importance(pipeline, X, y, n_repeats: int = 5) -> pd.DataFrame:
    """Drop in ROC-AUC when each ORIGINAL column is shuffled (bigger = more important)."""
    result = permutation_importance(
        pipeline, X, y,
        scoring="roc_auc", n_repeats=n_repeats,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    table = pd.DataFrame({
        "feature": X.columns,
        "importance": result.importances_mean.round(4),
        "std": result.importances_std.round(4),
    })
    return table.sort_values("importance", ascending=False).reset_index(drop=True)


def main() -> None:
    predictor = ChurnPredictor()
    df, _ = clean_data(load_raw_data())
    _, X_test, _, y_test = split_data(df)

    table = compute_permutation_importance(predictor.pipeline, X_test, y_test)
    print(f"Model: {predictor.metadata['model_name']}")
    print("Importance = drop in ROC-AUC when the column is shuffled (test set)\n")
    print("=== TOP 10 FEATURES ===")
    print(table.head(10).to_string(index=False))
    print("\n=== FEATURES THE MODEL BARELY USES ===")
    print(table.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()