"""Business logic for cleaning datasets. Knows nothing about HTTP."""

import json

import pandas as pd
from sqlalchemy.orm import Session

from backend.app.core.exceptions import BadRequestError, NotFoundError
from backend.app.models import Dataset
from backend.app.schemas.preprocessing import CleanRequest
from backend.app.services import dataset_service
from backend.app.utils import analysis, file_handler
from ml.src.preprocessing.cleaning import CleaningOptions, clean_dataframe

CLEANED_SUFFIX = ".cleaned.csv"
REPORT_SUFFIX = ".report.json"


def protected_columns(dataset: Dataset) -> list[str]:
    return [c for c in (dataset.id_column, dataset.target_column) if c]


def clean_dataset(db: Session, dataset: Dataset, request: CleanRequest) -> dict:
    df = dataset_service.load_dataframe(dataset)  # always start from the ORIGINAL upload
    protected = protected_columns(dataset)

    unknown = [c for c in request.drop_columns if c not in df.columns]
    if unknown:
        raise BadRequestError(f"Cannot drop columns that do not exist: {unknown}")
    blocked = [c for c in request.drop_columns if c in protected]
    if blocked:
        raise BadRequestError(f"The ID and target columns cannot be dropped: {blocked}")

    options = CleaningOptions(
        remove_duplicates=request.remove_duplicates,
        convert_numeric_text=request.convert_numeric_text,
        drop_columns=list(request.drop_columns),
    )
    cleaned, report = clean_dataframe(df, options, protected)

    report["outliers"] = analysis.outlier_report(cleaned, dataset.id_column, dataset.target_column)
    if dataset.target_column:
        missing_target = int(cleaned[dataset.target_column].isna().sum())
        if missing_target:
            report["warnings"].append(
                f"Target column '{dataset.target_column}' has {missing_target} blank values; "
                "those rows cannot be used for training."
            )
    report["dataset_id"] = dataset.id
    report["dry_run"] = request.dry_run

    if not request.dry_run:
        cleaned_path = file_handler.derived_path(dataset.file_path, CLEANED_SUFFIX)
        report_path = file_handler.derived_path(dataset.file_path, REPORT_SUFFIX)
        file_handler.write_atomic(cleaned_path, lambda p: cleaned.to_csv(p, index=False))
        file_handler.write_atomic(
            report_path, lambda p: p.write_text(json.dumps(report), encoding="utf-8")
        )
        dataset.upload_status = "cleaned"
        db.commit()
    return report


def get_report(dataset: Dataset) -> dict:
    path = file_handler.derived_path(dataset.file_path, REPORT_SUFFIX)
    if not path.exists():
        raise NotFoundError(
            "This dataset has not been cleaned yet. Call POST /api/preprocessing/{id}/clean first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_cleaned_dataframe(dataset: Dataset) -> pd.DataFrame | None:
    path = file_handler.derived_path(dataset.file_path, CLEANED_SUFFIX)
    return pd.read_csv(path, encoding="utf-8") if path.exists() else None