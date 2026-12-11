"""Print a data quality report for the raw churn dataset."""

import pandas as pd

from ml.src.data.loader import load_raw_data

TARGET = "Churn"
ID_COLUMN = "customerID"


def main() -> None:
    df = load_raw_data()

    print("=== 1. SHAPE ===")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

    print("=== 2. COLUMN TYPES ===")
    print(df.dtypes, "\n")

    print("=== 3. FIRST 5 ROWS ===")
    print(df.head().to_string(), "\n")

    print("=== 4. TRUE MISSING VALUES (NaN) ===")
    print(df.isnull().sum().sum(), "missing cells in total\n")

    print("=== 5. BLANK TEXT VALUES (hidden missing data) ===")
    text_columns = df.select_dtypes(include="object")
    blank_counts = text_columns.apply(lambda col: col.str.strip().eq("").sum())
    blank_counts = blank_counts[blank_counts > 0]
    print(blank_counts if not blank_counts.empty else "None found", "\n")

    print("=== 6. DUPLICATES ===")
    print("Fully duplicated rows:", df.duplicated().sum())
    print("Duplicated customer IDs:", df[ID_COLUMN].duplicated().sum(), "\n")

    print("=== 7. TARGET DISTRIBUTION ===")
    print(df[TARGET].value_counts())
    print(df[TARGET].value_counts(normalize=True).round(3), "\n")

    print("=== 8. NUMERIC SUMMARY ===")
    print(df.describe().round(2).to_string(), "\n")

    print("=== 9. UNIQUE VALUES IN CATEGORICAL COLUMNS ===")
    for col in text_columns.columns:
        if col in (ID_COLUMN, "TotalCharges"):
            continue
        print(f"{col}: {sorted(df[col].unique())}")
    print()

    print("=== 10. INVESTIGATING TotalCharges ===")
    total_numeric = pd.to_numeric(df["TotalCharges"], errors="coerce")
    bad_rows = df[total_numeric.isna()]
    print("Rows that cannot be converted to a number:", len(bad_rows))
    print(bad_rows[[ID_COLUMN, "tenure", "MonthlyCharges", "TotalCharges"]].to_string())


if __name__ == "__main__":
    main()