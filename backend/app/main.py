"""FastAPI entry point. Run: python -m uvicorn backend.app.main:app --reload"""

import logging

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.app.api.dependencies import DbSession
from backend.app.api.v1.router import api_router
from backend.app.config import settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI-Powered Customer Intelligence System",
    description="Upload customer data, predict churn, segment customers and generate insights.",
    version="0.1.0",
)
register_exception_handlers(app)
app.include_router(api_router, prefix="/api")


@app.get("/health", tags=["System"])
def health_check(db: DbSession):
    """Used by Docker and monitors to check the API and database are alive."""
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        logger.exception("Health check failed: database unreachable")
        return JSONResponse(status_code=503, content={"status": "unavailable", "database": "down"})
    return {"status": "ok", "database": "up", "environment": settings.environment}