"""Business logic for analytics. Knows nothing about HTTP."""

import pandas as pd

from backend.app.core.exceptions import BadRequestError
from backend.app.models import Dataset
from backend.app.services import dataset_service, preprocessing_service
from backend.app.utils import analysis
from ml.src.preprocessing.cleaning import CleaningOptions, clean_dataframe


def load_analysis_frame(dataset: Dataset) -> tuple[pd.DataFrame, str]:
    """The cleaned file if it exists; otherwise the upload cleaned in memory with defaults."""
    protected = preprocessing_service.protected_columns(dataset)
    cleaned = preprocessing_service.load_cleaned_dataframe(dataset)
    if cleaned is not None:
        df, source = cleaned, "cleaned"
    else:
        raw = dataset_service.load_dataframe(dataset)
        df, _ = clean_dataframe(raw, CleaningOptions(), protected)
        source = "raw (default cleaning applied in memory)"

    for column in protected:
        if column not in df.columns:
            raise BadRequestError(
                f"Column '{column}' is not in the cleaned data. Re-run cleaning or update the columns."
            )
    return df, source


def get_overview(dataset: Dataset) -> dict:
    df, source = load_analysis_frame(dataset)
    result = analysis.overview(df, dataset.id_column, dataset.target_column)
    result["insights"] = analysis.generate_insights(df, dataset.id_column, dataset.target_column)
    return {"dataset_id": dataset.id, "data_source": source, **result}


def get_summary(dataset: Dataset) -> dict:
    df, source = load_analysis_frame(dataset)
    i, t = dataset.id_column, dataset.target_column
    return {
        "dataset_id": dataset.id,
        "data_source": source,
        "numeric": analysis.numeric_summary(df, i, t),
        "categorical": analysis.categorical_summary(df, i, t),
        "business": analysis.business_analysis(df, i, t),
    }


def get_correlation(dataset: Dataset) -> dict:
    df, source = load_analysis_frame(dataset)
    result = analysis.correlation(df, dataset.id_column, dataset.target_column)
    return {"dataset_id": dataset.id, "data_source": source, **result}


def get_distributions(dataset: Dataset) -> dict:
    df, source = load_analysis_frame(dataset)
    numeric = analysis.distributions(df, dataset.id_column, dataset.target_column)
    return {"dataset_id": dataset.id, "data_source": source, "numeric": numeric}