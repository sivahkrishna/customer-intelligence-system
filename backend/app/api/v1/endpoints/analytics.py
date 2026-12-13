"""Analytics endpoints. Thin: check ownership, call the service, return."""

from fastapi import APIRouter

from backend.app.api.dependencies import CurrentUser, DbSession
from backend.app.schemas.analytics import (
    CorrelationResponse,
    DistributionsResponse,
    OverviewResponse,
    SummaryResponse,
)
from backend.app.services import analytics_service, dataset_service

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/{dataset_id}/overview", response_model=OverviewResponse)
def overview(dataset_id: int, db: DbSession, current_user: CurrentUser):
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return analytics_service.get_overview(dataset)


@router.get("/{dataset_id}/summary", response_model=SummaryResponse)
def summary(dataset_id: int, db: DbSession, current_user: CurrentUser):
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return analytics_service.get_summary(dataset)


@router.get("/{dataset_id}/correlation", response_model=CorrelationResponse)
def correlation(dataset_id: int, db: DbSession, current_user: CurrentUser):
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return analytics_service.get_correlation(dataset)


@router.get("/{dataset_id}/distributions", response_model=DistributionsResponse)
def distributions(dataset_id: int, db: DbSession, current_user: CurrentUser):
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return analytics_service.get_distributions(dataset)