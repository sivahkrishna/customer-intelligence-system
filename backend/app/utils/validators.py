"""Validation rules for uploaded datasets."""

import re
from pathlib import Path

import pandas as pd

from backend.app.core.exceptions import BadRequestError

ALLOWED_EXTENSIONS = {".csv"}
MAX_COLUMNS = 200
MAX_NAME_LENGTH = 255


def validate_extension(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise BadRequestError("Only .csv files are supported.")
    return suffix.lstrip(".")


def clean_dataset_name(requested: str | None, filename: str | None) -> str:
    """Pick a safe display name: no folders, no control characters, limited length."""
    raw = requested if requested and requested.strip() else Path(filename or "").stem
    name = Path(raw.replace("\\", "/")).name
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    if not name:
        raise BadRequestError("Dataset name cannot be empty.")
    return name[:MAX_NAME_LENGTH]


def read_csv_checked(path: Path) -> pd.DataFrame:
    """Parse a CSV and reject anything that is not a usable table."""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:  # must come first: it is a kind of ValueError
        raise BadRequestError("The file must be UTF-8 encoded text.")
    except pd.errors.EmptyDataError:
        raise BadRequestError("The CSV file contains no data.")
    except (pd.errors.ParserError, ValueError):
        raise BadRequestError("The file could not be read as a valid CSV.")

    if df.shape[0] == 0:
        raise BadRequestError("The CSV has a header but no data rows.")
    if df.shape[1] < 2:
        raise BadRequestError("The CSV needs at least 2 columns (is it comma-separated?).")
    if df.shape[1] > MAX_COLUMNS:
        raise BadRequestError(f"The CSV has more than {MAX_COLUMNS} columns.")
    return df


def validate_column_selection(
    df: pd.DataFrame, id_column: str | None, target_column: str | None
) -> None:
    """Check the user's choice of customer ID and churn target columns."""
    for label, column in (("ID", id_column), ("Target", target_column)):
        if column is not None and column not in df.columns:
            raise BadRequestError(f"{label} column '{column}' does not exist in this dataset.")

    if id_column and target_column and id_column == target_column:
        raise BadRequestError("The ID column and the target column must be different.")

    if id_column is not None:
        ids = df[id_column]
        if ids.isna().any() or ids.duplicated().any():
            raise BadRequestError(
                f"ID column '{id_column}' must have unique values and no blanks."
            )

    if target_column is not None:
        classes = int(df[target_column].dropna().nunique())
        if classes != 2:
            raise BadRequestError(
                f"Target column '{target_column}' must have exactly 2 classes (found {classes})."
            )

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def neutralize_spreadsheet_formulas(series: pd.Series) -> pd.Series:
    """Stop Excel/Sheets from running text that starts like a formula (CSV injection)."""
    return series.map(
        lambda v: "'" + v if isinstance(v, str) and v.startswith(FORMULA_PREFIXES) else v
    )