"""Insight endpoints. Thin: check ownership, call the service, return."""

from fastapi import APIRouter

from backend.app.api.dependencies import CurrentUser, DbSession
from backend.app.schemas.insights import InsightRequest, InsightResult, ProviderStatus
from backend.app.services import dataset_service, insight_service

router = APIRouter(prefix="/insights", tags=["AI Insights"])


@router.get("/status", response_model=ProviderStatus)
def provider_status(current_user: CurrentUser):
    """Which AI provider the server is configured for (never the key)."""
    return insight_service.provider_status()


@router.post("/{dataset_id}/generate", response_model=InsightResult)
def generate(dataset_id: int, db: DbSession, current_user: CurrentUser, data: InsightRequest | None = None):
    """Generate insights. With use_ai=false (the default) nothing leaves the server."""
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return insight_service.generate_insights(db, dataset, data or InsightRequest())


@router.get("/{dataset_id}", response_model=InsightResult)
def latest(dataset_id: int, db: DbSession, current_user: CurrentUser):
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return insight_service.get_insights(dataset)