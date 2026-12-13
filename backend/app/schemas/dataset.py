from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class DatasetRead(BaseModel):
    """Note: file_path is deliberately NOT here. Clients never see server paths."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    dataset_name: str
    file_type: str
    row_count: int
    column_count: int
    id_column: str | None
    target_column: str | None
    upload_status: str
    created_at: datetime


class DatasetList(BaseModel):
    items: list[DatasetRead]
    total: int
    page: int
    page_size: int


class DatasetColumnsUpdate(BaseModel):
    id_column: str | None = None
    target_column: str | None = None


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    kind: str
    missing_count: int
    missing_pct: float
    blank_text_count: int
    unique_count: int
    looks_numeric_but_is_text: bool


class TopValue(BaseModel):
    value: str
    count: int


class DatasetProfile(BaseModel):
    dataset_id: int
    row_count: int
    column_count: int
    duplicate_rows: int
    total_missing_cells: int
    columns: list[ColumnProfile]
    numeric_columns: list[str]
    categorical_columns: list[str]
    numeric_stats: dict[str, dict[str, float | None]]
    categorical_summary: dict[str, list[TopValue]]
    suggested_id_columns: list[str]
    suggested_target_columns: list[str]
    warnings: list[str]
    preview: list[dict[str, Any]]