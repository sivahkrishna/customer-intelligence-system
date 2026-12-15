"""ML endpoints. Thin: check ownership, call the service, return."""

from typing import Annotated

from fastapi import APIRouter, File, Form, Query, Response, UploadFile, status

from backend.app.api.dependencies import CurrentUser, DbSession
from backend.app.schemas.ml import (
    ModelList,
    ModelMetrics,
    ModelRead,
    PredictRequest,
    PredictResponse,
    TrainRequest,
    TrainResponse,
)
from backend.app.services import dataset_service, prediction_service, training_service

router = APIRouter(prefix="/ml", tags=["Machine Learning"])


@router.post("/{dataset_id}/train", response_model=TrainResponse, status_code=status.HTTP_201_CREATED)
def train(dataset_id: int, data: TrainRequest, db: DbSession, current_user: CurrentUser):
    """Train and compare models on this dataset, then save the best one. May take a minute or two."""
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    model, metadata = training_service.train_models(db, dataset, data)
    return TrainResponse(
        trained_model=ModelRead.model_validate(model),
        metrics=training_service.build_metrics(model, metadata),
    )


@router.get("/{dataset_id}/models", response_model=ModelList)
def list_models(
    dataset_id: int, db: DbSession, current_user: CurrentUser,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
):
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    models, total = training_service.list_models(db, dataset, page, page_size)
    return ModelList(
        items=[ModelRead.model_validate(m) for m in models],
        total=total, page=page, page_size=page_size,
    )


@router.get("/models/{model_id}/metrics", response_model=ModelMetrics)
def model_metrics(model_id: int, db: DbSession, current_user: CurrentUser):
    """Comparison table, confusion matrix, ROC curve points, features and warnings."""
    model = training_service.get_owned_model(db, model_id, current_user)
    return training_service.read_metrics(model)


@router.post("/models/{model_id}/predict", response_model=PredictResponse)
def predict(model_id: int, data: PredictRequest, db: DbSession, current_user: CurrentUser):
    """Predict churn for one customer. Risk thresholds are optional business rules."""
    model = training_service.get_owned_model(db, model_id, current_user)
    return prediction_service.predict_single(model, data)


@router.post(
    "/models/{model_id}/bulk-predict",
    response_class=Response,
    responses={200: {"content": {"text/csv": {}}, "description": "CSV prediction report"}},
)
def bulk_predict(
    model_id: int, db: DbSession, current_user: CurrentUser,
    file: Annotated[UploadFile, File(description="CSV with the same feature columns as the training data")],
    low_threshold: Annotated[float, Form(gt=0, lt=1)] = 0.30,
    high_threshold: Annotated[float, Form(gt=0, lt=1)] = 0.60,
    save_results: Annotated[bool, Form()] = True,
):
    """Score a CSV and download the report. Results are also saved to the database unless save_results=false."""
    model = training_service.get_owned_model(db, model_id, current_user)
    csv_text, saved = prediction_service.bulk_predict(
        db, model, file, low_threshold, high_threshold, save_results
    )
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={
            "Content-Disposition": f'attachment; filename="churn_predictions_model_{model.id}.csv"',
            "X-Rows-Saved": str(saved),
        },
    )

@router.get("/{dataset_id}/predictions/summary", response_model=PredictionSummary)
def prediction_summary(
    dataset_id: int, db: DbSession, current_user: CurrentUser,
    model_id: Annotated[int | None, Query(ge=1)] = None,
    top: Annotated[int, Query(ge=1, le=50)] = 10,
):
    """Risk counts and the highest-risk customers from saved predictions
    (each customer's most recent prediction from one model)."""
    dataset = dataset_service.get_owned_dataset(db, dataset_id, current_user)
    return prediction_service.summarize_predictions(db, dataset, model_id, top)