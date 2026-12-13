"""Preprocessing endpoints. Thin: check ownership, call the service, return."""

from fastapi import APIRouter

from backend.app.api.dependencies import CurrentUser, DbSession
from backend.app.schemas.preprocessing import CleanRequest, CleaningReport
from backend.app.services import dataset_service, preprocessing_service

router = APIRouter(prefix="/preprocessing", tags=["Preprocessing"])


@router.post("/{dataset_id}/clean", response_model=CleaningReport)
def clean_dataset(dataset_id: int, data: CleanRequest, db: DbSession, current_user: CurrentUser):
    """Apply rule-based cleaning. Use dry_run=true to preview without saving anything."""
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return preprocessing_service.clean_dataset(db, dataset, data)


@router.get("/{dataset_id}/report", response_model=CleaningReport)
def get_cleaning_report(dataset_id: int, db: DbSession, current_user: CurrentUser):
    """The saved report from the most recent (non dry-run) cleaning."""
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return preprocessing_service.get_report(dataset)