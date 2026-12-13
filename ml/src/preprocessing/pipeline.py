"""Reusable cleaning and preprocessing for the churn dataset."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ml.src.preprocessing.transformers import IQRClipper

TARGET = "Churn"
ID_COLUMN = "customerID"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply rule-based cleaning. Returns the cleaned data and a summary report."""
    df = df.copy()  # never modify the caller's DataFrame
    original_rows = len(df)

    # 1. Tidy column names and trim whitespace in text columns
    df.columns = df.columns.str.strip()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].str.strip()

    # 2. Remove fully duplicated rows
    df = df.drop_duplicates()
    duplicates_removed = original_rows - len(df)

    # 3. Convert TotalCharges to numbers; blanks become NaN
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # 4. Brand-new customers (tenure 0) have not been billed yet -> 0.0
    new_customer_blank = df["TotalCharges"].isna() & (df["tenure"] == 0)
    filled_with_zero = int(new_customer_blank.sum())
    df.loc[new_customer_blank, "TotalCharges"] = 0.0

    # 5. Convert the target from text to numbers
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    if df[TARGET].isna().any():
        raise ValueError("Churn column contains values other than 'Yes'/'No'.")

    # 6. Drop the identifier: it has no predictive meaning
    df = df.drop(columns=[ID_COLUMN])

    report = {
        "original_rows": original_rows,
        "final_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "total_charges_filled_with_zero": filled_with_zero,
        "missing_values_remaining": int(df.isna().sum().sum()),
        "columns_dropped": [ID_COLUMN],
    }
    return df, report


def split_data(df: pd.DataFrame):
    """Separate features from target and split into train/test sets."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )


def get_feature_lists(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns)."""
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [col for col in X.columns if col not in numeric]
    return numeric, categorical


def build_preprocessor(
    numeric_cols: list[str], categorical_cols: list[str], clip_outliers: bool = False
) -> ColumnTransformer:
    """Build an UNFITTED preprocessor. Fit it on training data only."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if clip_outliers:
        numeric_steps.append(("outlier_clipper", IQRClipper()))
    numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric_cols),
        ("cat", categorical_pipeline, categorical_cols),
    ])