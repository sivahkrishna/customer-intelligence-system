"""Generic, rule-based cleaning shared by the API and (later) model training.

Everything here is deterministic and learns nothing from the data, so it is safe to run
BEFORE the train/test split. Learned steps (imputation, scaling, encoding) belong to the
scikit-learn pipeline and are fitted on training data only."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

NUMERIC_LIKE_THRESHOLD = 0.9  # a text column is converted if 90%+ of its values are numbers


@dataclass
class CleaningOptions:
    remove_duplicates: bool = True
    convert_numeric_text: bool = True
    drop_columns: list[str] = field(default_factory=list)


def _is_text_column(series: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _strip(value):
    return value.strip() if isinstance(value, str) else value


def clean_dataframe(
    df: pd.DataFrame,
    options: CleaningOptions | None = None,
    protected_columns: tuple | list = (),
) -> tuple[pd.DataFrame, dict]:
    """Return (cleaned copy, report). Protected columns (ID, target) are never converted or dropped."""
    options = options or CleaningOptions()
    protected = set(protected_columns)
    df = df.copy()
    original_rows, original_columns = df.shape

    # 1. Trim whitespace in text; cells that are then empty become real missing values
    blank_cells = 0
    for column in df.columns:
        if not _is_text_column(df[column]):
            continue
        series = df[column].astype(object).map(_strip)
        blank_mask = series.map(lambda value: isinstance(value, str) and value == "")
        blank_cells += int(blank_mask.sum())
        df[column] = series.mask(blank_mask, np.nan)

    # 2. Text columns that really hold numbers (like a TotalCharges stored as text)
    converted = []
    if options.convert_numeric_text:
        for column in df.columns:
            if column in protected or not _is_text_column(df[column]):
                continue
            present = df[column].dropna()
            if present.empty:
                continue
            numbers = pd.to_numeric(present, errors="coerce")
            if numbers.notna().mean() >= NUMERIC_LIKE_THRESHOLD:
                converted.append({
                    "column": str(column),
                    "non_numeric_values_set_to_missing": int(numbers.isna().sum()),
                })
                df[column] = pd.to_numeric(df[column], errors="coerce")

    # 3. Exact duplicate rows
    duplicates_removed = 0
    if options.remove_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        duplicates_removed = before - len(df)

    # 4. Columns the user chose to drop
    dropped = [c for c in options.drop_columns if c in df.columns and c not in protected]
    df = df.drop(columns=dropped)

    missing_remaining = {str(c): int(n) for c, n in df.isna().sum().items() if n > 0}

    operations = ["Trimmed leading and trailing spaces in text columns."]
    if blank_cells:
        operations.append(f"Converted {blank_cells} blank text cells to missing values.")
    for item in converted:
        operations.append(
            f"Converted '{item['column']}' from text to numbers "
            f"({item['non_numeric_values_set_to_missing']} non-numeric values set to missing)."
        )
    if options.remove_duplicates:
        operations.append(f"Removed {duplicates_removed} duplicate rows.")
    if dropped:
        operations.append(f"Dropped columns: {dropped}.")

    warnings = []
    if missing_remaining:
        warnings.append(
            f"{sum(missing_remaining.values())} missing values remain. They are not filled here; "
            "the model pipeline fills them using statistics from the training data only."
        )

    report = {
        "original_rows": int(original_rows),
        "final_rows": int(len(df)),
        "original_columns": int(original_columns),
        "final_columns": int(df.shape[1]),
        "duplicates_removed": int(duplicates_removed),
        "blank_text_cells_set_to_missing": int(blank_cells),
        "columns_converted_to_numeric": converted,
        "columns_dropped": dropped,
        "missing_values_remaining": missing_remaining,
        "operations": operations,
        "left_for_model_pipeline": [
            "Missing numeric values: median imputation (fitted on training data only)",
            "Missing categorical values: most frequent value (fitted on training data only)",
            "Numeric scaling: StandardScaler (fitted on training data only)",
            "Categorical encoding: OneHotEncoder, unseen categories ignored",
        ],
        "warnings": warnings,
    }
    return df, report