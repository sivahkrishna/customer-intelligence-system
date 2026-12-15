"""Collects every endpoint module into one router."""

from fastapi import APIRouter

from backend.app.api.v1.endpoints import (
    analytics, auth, datasets, insights, ml, preprocessing, segmentation,
)

api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(datasets.router)
api_router.include_router(preprocessing.router)
api_router.include_router(analytics.router)
api_router.include_router(ml.router)
api_router.include_router(segmentation.router)
api_router.include_router(insights.router)