"""Business logic for training and inspecting models. Knows nothing about HTTP."""

import json

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.app.core.exceptions import BadRequestError, NotFoundError
from backend.app.models import Dataset, MLModel, User
from backend.app.schemas.ml import ModelMetrics, TrainRequest
from backend.app.services import analytics_service
from backend.app.utils import analysis, model_store
from ml.src.training.trainer import TrainingOptions, train_churn_models

MIN_ROWS = 100
MIN_CLASS_COUNT = 30


def get_owned_model(db: Session, model_id: int, user: User) -> MLModel:
    """Fetch a model only if its dataset belongs to this user (otherwise: 404)."""
    model = db.scalar(
        select(MLModel)
        .join(Dataset, MLModel.dataset_id == Dataset.id)
        .where(MLModel.id == model_id, Dataset.user_id == user.id)
    )
    if model is None:
        raise NotFoundError("Model not found.")
    return model


def train_models(db: Session, dataset: Dataset, request: TrainRequest) -> tuple[MLModel, dict]:
    target = dataset.target_column
    if not target:
        raise BadRequestError(
            "Select a target column first: PATCH /api/datasets/{id}/columns."
        )

    df, source = analytics_service.load_analysis_frame(dataset)
    try:
        y_all, info = analysis.target_binary(df, target)
    except ValueError as error:
        raise BadRequestError(str(error))

    labelled = y_all.notna()
    y = y_all[labelled].astype(int)
    feature_names = [c for c in df.columns if c not in (dataset.id_column, target)]
    X = df.loc[labelled, feature_names]

    if len(y) < MIN_ROWS:
        raise BadRequestError(f"At least {MIN_ROWS} labelled rows are needed to train (found {len(y)}).")
    class_counts = y.value_counts()
    if len(class_counts) < 2 or int(class_counts.min()) < MIN_CLASS_COUNT:
        raise BadRequestError(f"Each class needs at least {MIN_CLASS_COUNT} examples to train reliably.")

    negative = [v for v in df[target].dropna().unique() if str(v) != info["positive_class"]]
    options = TrainingOptions(
        model_names=list(request.models) if request.models else None,
        cv_folds=request.cv_folds,
        test_size=request.test_size,
        clip_outliers=request.clip_outliers,
    )

    db.commit()  # we are about to compute for minutes: release the idle DB connection first
    try:
        pipeline, metadata = train_churn_models(X, y, options)
    except ValueError as error:
        raise BadRequestError(str(error))

    metadata.update({
        "dataset_id": dataset.id,
        "id_column": dataset.id_column,
        "target_column": target,
        "positive_class": info["positive_class"],
        "negative_class": str(negative[0]) if negative else "other",
        "data_source": source,
        "rows_without_target": int((~labelled).sum()),
    })

    relative_path = model_store.save_model_files(
        dataset.user_id, dataset.id, metadata["model_version"], pipeline, metadata
    )
    test = metadata["test_metrics"]
    model = MLModel(
        dataset_id=dataset.id,
        model_name=metadata["model_name"],
        model_type=metadata["model_type"],
        model_version=metadata["model_version"],
        model_path=relative_path,
        accuracy=test["accuracy"],
        precision=test["precision"],
        recall=test["recall"],
        f1_score=test["f1"],
        roc_auc=test["roc_auc"],
    )
    db.add(model)
    dataset.upload_status = "trained"
    try:
        db.commit()
    except Exception:
        db.rollback()
        model_store.delete_model_files(relative_path)
        raise
    db.refresh(model)
    return model, metadata


def build_metrics(model: MLModel, metadata: dict) -> ModelMetrics:
    return ModelMetrics.model_validate({**metadata, "model_id": model.id})


def read_metrics(model: MLModel) -> ModelMetrics:
    path = model_store.metadata_path(model.model_path)
    if not path.exists():
        raise NotFoundError("Model files are missing from storage.")
    return build_metrics(model, json.loads(path.read_text(encoding="utf-8")))


def list_models(db: Session, dataset: Dataset, page: int, page_size: int) -> tuple[list[MLModel], int]:
    total = db.scalar(
        select(func.count()).select_from(MLModel).where(MLModel.dataset_id == dataset.id)
    ) or 0
    rows = db.scalars(
        select(MLModel)
        .where(MLModel.dataset_id == dataset.id)
        .order_by(MLModel.created_at.desc(), MLModel.id.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
    ).all()
    return list(rows), total