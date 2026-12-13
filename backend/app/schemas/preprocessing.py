from typing import Any

from pydantic import BaseModel, Field


class CleanRequest(BaseModel):
    remove_duplicates: bool = True
    convert_numeric_text: bool = True
    drop_columns: list[str] = Field(default_factory=list, max_length=200)
    dry_run: bool = False  # True = show what would happen, save nothing


class CleaningReport(BaseModel):
    dataset_id: int
    dry_run: bool
    original_rows: int
    final_rows: int
    original_columns: int
    final_columns: int
    duplicates_removed: int
    blank_text_cells_set_to_missing: int
    columns_converted_to_numeric: list[dict[str, Any]]
    columns_dropped: list[str]
    missing_values_remaining: dict[str, int]
    outliers: dict[str, Any]
    operations: list[str]
    left_for_model_pipeline: list[str]
    warnings: list[str]