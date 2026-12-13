"""Describe a DataFrame: types, missing values, duplicates, statistics, preview.
Pure pandas: no database and no HTTP, so analytics can reuse it."""

import json

import pandas as pd

TARGET_NAME_HINTS = ("churn", "target", "label")
TOP_VALUES = 5
MAX_CATEGORIES_FOR_TOP_VALUES = 50
NUMERIC_LIKE_THRESHOLD = 0.9


def column_kind(series: pd.Series) -> str:
    """'numeric' or 'categorical' (booleans count as categorical)."""
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    return "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"


def blank_text_count(series: pd.Series) -> int:
    """Cells holding only whitespace. isna() cannot see these."""
    if column_kind(series) == "numeric" or pd.api.types.is_bool_dtype(series):
        return 0
    return int(series.astype("string").str.strip().eq("").sum())


def looks_numeric_but_is_text(series: pd.Series) -> bool:
    """A text column whose non-blank values are (almost) all numbers."""
    if column_kind(series) == "numeric":
        return False
    text = series.dropna().astype("string").str.strip()
    text = text[text != ""]
    if text.empty:
        return False
    converted = pd.to_numeric(text, errors="coerce")
    return float(converted.notna().mean()) >= NUMERIC_LIKE_THRESHOLD


def build_profile(df: pd.DataFrame, preview_rows: int = 15) -> dict:
    n_rows = len(df)

    columns = []
    for name in df.columns:
        series = df[name]
        missing = int(series.isna().sum())
        columns.append({
            "name": str(name),
            "dtype": str(series.dtype),
            "kind": column_kind(series),
            "missing_count": missing,
            "missing_pct": round(missing / n_rows * 100, 2),
            "blank_text_count": blank_text_count(series),
            "unique_count": int(series.nunique(dropna=True)),
            "looks_numeric_but_is_text": looks_numeric_but_is_text(series),
        })

    numeric_columns = [c["name"] for c in columns if c["kind"] == "numeric"]
    categorical_columns = [c["name"] for c in columns if c["kind"] == "categorical"]

    numeric_stats = {}
    if numeric_columns:
        described = df[numeric_columns].describe().T.round(2)
        numeric_stats = json.loads(described.to_json(orient="index"))

    categorical_summary = {}
    for column in categorical_columns:
        counts = df[column].value_counts(dropna=True)
        if len(counts) <= MAX_CATEGORIES_FOR_TOP_VALUES:  # skip ID-like columns
            categorical_summary[column] = [
                {"value": str(value), "count": int(count)}
                for value, count in counts.head(TOP_VALUES).items()
            ]

    # Suggestions only: the user makes the final choice
    suggested_id_columns = [
        c["name"] for c in columns
        if c["unique_count"] == n_rows
        and c["missing_count"] == 0
        and not pd.api.types.is_float_dtype(df[c["name"]])
    ]
    binary_columns = [c["name"] for c in columns if c["unique_count"] == 2]
    suggested_target_columns = sorted(
        binary_columns,
        key=lambda n: (not any(hint in n.lower() for hint in TARGET_NAME_HINTS), n),
    )

    duplicate_rows = int(df.duplicated().sum())
    warnings = []
    if duplicate_rows:
        warnings.append(f"{duplicate_rows} fully duplicated rows found.")
    for c in columns:
        if c["looks_numeric_but_is_text"]:
            warnings.append(
                f"Column '{c['name']}' contains mostly numbers but is stored as text "
                f"({c['blank_text_count']} blank values); it needs cleaning before modelling."
            )
        elif c["blank_text_count"]:
            warnings.append(f"Column '{c['name']}' has {c['blank_text_count']} blank text values.")
        if c["missing_count"]:
            warnings.append(
                f"Column '{c['name']}' has {c['missing_count']} missing values ({c['missing_pct']}%)."
            )

    return {
        "row_count": n_rows,
        "column_count": df.shape[1],
        "duplicate_rows": duplicate_rows,
        "total_missing_cells": int(df.isna().sum().sum()),
        "columns": columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_stats": numeric_stats,
        "categorical_summary": categorical_summary,
        "suggested_id_columns": suggested_id_columns,
        "suggested_target_columns": suggested_target_columns,
        "warnings": warnings,
        "preview": json.loads(df.head(preview_rows).to_json(orient="records")),
    }