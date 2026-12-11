"""Run the preprocessing pipeline end to end and print what happened."""

import pandas as pd

from ml.src.data.loader import load_raw_data
from ml.src.preprocessing.pipeline import (
    build_preprocessor,
    clean_data,
    get_feature_lists,
    split_data,
)


def main() -> None:
    raw = load_raw_data()

    clean, report = clean_data(raw)
    print("=== CLEANING REPORT ===")
    for key, value in report.items():
        print(f"{key}: {value}")

    X_train, X_test, y_train, y_test = split_data(clean)
    print("\n=== SPLIT ===")
    print("Train:", X_train.shape, " Test:", X_test.shape)
    print("Churn rate train:", round(y_train.mean(), 3))
    print("Churn rate test: ", round(y_test.mean(), 3))

    numeric_cols, categorical_cols = get_feature_lists(X_train)
    print("\nNumeric columns:", numeric_cols)
    print("Categorical columns:", len(categorical_cols))

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    # fit_transform on TRAIN only; plain transform on TEST
    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)

    print("\n=== AFTER PREPROCESSING ===")
    print("Train matrix:", X_train_ready.shape)
    print("Test matrix: ", X_test_ready.shape)
    print("NaN left in train:", int(pd.DataFrame(X_train_ready).isna().sum().sum()))
    print("NaN left in test: ", int(pd.DataFrame(X_test_ready).isna().sum().sum()))

    names = preprocessor.get_feature_names_out()
    print("\nFirst 8 feature names:", list(names[:8]))

    scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
    print("\nMeans the scaler learned from TRAIN data only:")
    for col, mean in zip(numeric_cols, scaler.mean_):
        print(f"  {col}: {mean:.2f}")


if __name__ == "__main__":
    main()