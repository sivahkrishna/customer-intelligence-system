"""Segmentation endpoints. Thin: check ownership, call the service, return."""

from fastapi import APIRouter

from backend.app.api.dependencies import CurrentUser, DbSession
from backend.app.schemas.segmentation import SegmentationRequest, SegmentationSummary
from backend.app.services import dataset_service, segmentation_service

router = APIRouter(prefix="/segmentation", tags=["Segmentation"])


@router.post("/{dataset_id}/run", response_model=SegmentationSummary)
def run_segmentation(
    dataset_id: int, db: DbSession, current_user: CurrentUser,
    data: SegmentationRequest | None = None,
):
    """Segment customers with K-Means. Leave the body empty to choose features and k automatically."""
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return segmentation_service.run_segmentation(db, dataset, data or SegmentationRequest())


@router.get("/{dataset_id}/summary", response_model=SegmentationSummary)
def segmentation_summary(dataset_id: int, db: DbSession, current_user: CurrentUser):
    """The saved result of the latest segmentation run."""
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return segmentation_service.get_summary(dataset)