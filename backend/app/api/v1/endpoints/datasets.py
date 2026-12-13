"""Dataset endpoints. Thin: validate input, call the service, return."""

from typing import Annotated

from fastapi import APIRouter, File, Form, Query, UploadFile, status

from backend.app.api.dependencies import CurrentUser, DbSession
from backend.app.schemas.dataset import (
    DatasetColumnsUpdate,
    DatasetList,
    DatasetProfile,
    DatasetRead,
)
from backend.app.services import dataset_service

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("/upload", response_model=DatasetRead, status_code=status.HTTP_201_CREATED)
def upload_dataset(
    db: DbSession,
    current_user: CurrentUser,
    file: Annotated[UploadFile, File(description="A UTF-8 encoded .csv file")],
    dataset_name: Annotated[str | None, Form()] = None,
    id_column: Annotated[str | None, Form()] = None,
    target_column: Annotated[str | None, Form()] = None,
):
    """Upload and validate a CSV. Optionally name the customer ID and churn target columns."""
    return dataset_service.create_dataset(
        db, current_user, file, dataset_name, id_column, target_column
    )


@router.get("", response_model=DatasetList)
def list_datasets(
    db: DbSession,
    current_user: CurrentUser,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
):
    """List your datasets, newest first."""
    datasets, total = dataset_service.list_datasets(db, current_user, page, page_size)
    return DatasetList(
        items=[DatasetRead.model_validate(d) for d in datasets],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{dataset_id}", response_model=DatasetRead)
def get_dataset(dataset_id: int, db: DbSession, current_user: CurrentUser):
    return dataset_service.get_owned_dataset(db, dataset_id, current_user)


@router.get("/{dataset_id}/profile", response_model=DatasetProfile)
def get_dataset_profile(dataset_id: int, db: DbSession, current_user: CurrentUser):
    """Column types, missing values, duplicates, statistics, preview and data-quality warnings."""
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return dataset_service.get_profile(dataset)


@router.patch("/{dataset_id}/columns", response_model=DatasetRead)
def update_dataset_columns(
    dataset_id: int, data: DatasetColumnsUpdate, db: DbSession, current_user: CurrentUser
):
    """Choose (or clear) the customer ID and churn target columns."""
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return dataset_service.update_columns(db, dataset, data.model_dump(exclude_unset=True))


@router.delete("/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: int, db: DbSession, current_user: CurrentUser):
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    dataset_service.delete_dataset(db, dataset)