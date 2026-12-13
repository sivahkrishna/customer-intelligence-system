"""Business logic for datasets. Knows nothing about HTTP."""

import pandas as pd
from fastapi import UploadFile
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.exceptions import BadRequestError, ConflictError, NotFoundError
from backend.app.models import Dataset, User
from backend.app.utils import file_handler, profiling, validators
from backend.app.utils import file_handler, model_store, profiling, validators


def _blank_to_none(value: str | None) -> str | None:
    """Form fields arrive as '' when left empty."""
    return value if value and value.strip() else None


def get_owned_dataset(db: Session, dataset_id: int, user: User) -> Dataset:
    """Fetch a dataset only if it belongs to this user.
    'Does not exist' and 'belongs to someone else' deliberately look the same (404)."""
    dataset = db.scalar(
        select(Dataset).where(Dataset.id == dataset_id, Dataset.user_id == user.id)
    )
    if dataset is None:
        raise NotFoundError("Dataset not found.")
    return dataset


def load_dataframe(dataset: Dataset) -> pd.DataFrame:
    path = file_handler.resolve_stored_path(dataset.file_path)
    if not path.exists():
        raise NotFoundError("The dataset file is missing from storage.")
    return validators.read_csv_checked(path)


def create_dataset(
    db: Session,
    user: User,
    upload: UploadFile,
    dataset_name: str | None,
    id_column: str | None,
    target_column: str | None,
) -> Dataset:
    file_type = validators.validate_extension(upload.filename)
    name = validators.clean_dataset_name(dataset_name, upload.filename)
    id_column, target_column = _blank_to_none(id_column), _blank_to_none(target_column)

    existing = db.scalar(
        select(Dataset.id).where(Dataset.user_id == user.id, Dataset.dataset_name == name)
    )
    if existing is not None:
        raise ConflictError(f"You already have a dataset named '{name}'.")

    temp_path = file_handler.save_upload_to_temp(upload)
    try:
        df = validators.read_csv_checked(temp_path)
        validators.validate_column_selection(df, id_column, target_column)
        row_count, column_count = df.shape
        relative_path = file_handler.store_file(temp_path, user.id)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    dataset = Dataset(
        user_id=user.id,
        dataset_name=name,
        file_path=relative_path,
        file_type=file_type,
        row_count=row_count,
        column_count=column_count,
        id_column=id_column,
        target_column=target_column,
        upload_status="validated",
    )
    db.add(dataset)
    try:
        db.commit()
    except IntegrityError:  # two uploads with the same name at the same moment
        db.rollback()
        file_handler.delete_stored_file(relative_path)
        raise ConflictError(f"You already have a dataset named '{name}'.")
    except Exception:
        db.rollback()
        file_handler.delete_stored_file(relative_path)
        raise
    db.refresh(dataset)
    return dataset


def list_datasets(db: Session, user: User, page: int, page_size: int) -> tuple[list[Dataset], int]:
    total = db.scalar(
        select(func.count()).select_from(Dataset).where(Dataset.user_id == user.id)
    ) or 0
    rows = db.scalars(
        select(Dataset)
        .where(Dataset.user_id == user.id)
        .order_by(Dataset.created_at.desc(), Dataset.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return list(rows), total


def get_profile(dataset: Dataset) -> dict:
    profile = profiling.build_profile(load_dataframe(dataset))
    profile["dataset_id"] = dataset.id
    return profile


def update_columns(db: Session, dataset: Dataset, changes: dict) -> Dataset:
    if not changes:
        raise BadRequestError("Provide id_column and/or target_column.")

    new_id = _blank_to_none(changes["id_column"]) if "id_column" in changes else dataset.id_column
    new_target = (
        _blank_to_none(changes["target_column"]) if "target_column" in changes
        else dataset.target_column
    )
    validators.validate_column_selection(load_dataframe(dataset), new_id, new_target)

    dataset.id_column, dataset.target_column = new_id, new_target
    db.commit()
    db.refresh(dataset)
    return dataset


def delete_dataset(db: Session, dataset: Dataset) -> None:
    """Delete the DB row first (children go with it via ON DELETE CASCADE), then every file."""
    relative_path = dataset.file_path
    model_paths = [model.model_path for model in dataset.ml_models]
    db.delete(dataset)
    db.commit()
    file_handler.delete_stored_file(relative_path)
    for model_path in model_paths:
        model_store.delete_model_files(model_path)