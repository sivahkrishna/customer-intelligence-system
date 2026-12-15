"""Business logic for predictions. Knows nothing about HTTP."""

import pandas as pd
from fastapi import UploadFile
from sqlalchemy import insert
from sqlalchemy.orm import Session
from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from backend.app.core.exceptions import BadRequestError, NotFoundError
from backend.app.models import Dataset, MLModel, Prediction
from backend.app.core.exceptions import BadRequestError, NotFoundError
from backend.app.models import MLModel, Prediction
from backend.app.schemas.ml import PredictRequest
from backend.app.utils import file_handler, model_store, validators
from ml.src.prediction.predictor import ChurnPredictor

MAX_BULK_ROWS = 50_000


def load_predictor(model: MLModel, low: float, high: float) -> ChurnPredictor:
    path = model_store.resolve_model_path(model.model_path)
    if not path.exists():
        raise NotFoundError("Model files are missing from storage.")
    try:
        return ChurnPredictor(model_path=path, low_threshold=low, high_threshold=high)
    except FileNotFoundError:
        raise NotFoundError("Model files are missing from storage.")
    except ValueError as error:
        raise BadRequestError(str(error))


def predict_single(model: MLModel, request: PredictRequest) -> dict:
    predictor = load_predictor(model, request.low_threshold, request.high_threshold)
    try:
        result = predictor.predict_one(request.customer, explain=request.explain)
    except ValueError as error:
        raise BadRequestError(str(error))
    result["thresholds"] = {
        "low": request.low_threshold,
        "high": request.high_threshold,
        "note": "Risk bands are configurable business rules, not statistical standards.",
    }
    return result


def bulk_predict(
    db: Session, model: MLModel, upload: UploadFile,
    low: float, high: float, save_results: bool,
) -> tuple[str, int]:
    """Score an uploaded CSV. Returns (CSV report text, number of rows saved to the database)."""
    dataset = model.dataset
    predictor = load_predictor(model, low, high)

    validators.validate_extension(upload.filename)
    temp_path = file_handler.save_upload_to_temp(upload)
    try:
        df = validators.read_csv_checked(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)
    if len(df) > MAX_BULK_ROWS:
        raise BadRequestError(f"At most {MAX_BULK_ROWS} rows can be scored in one request.")

    try:
        scored = predictor.predict_bulk(df, id_column=dataset.id_column or "")
    except ValueError as error:
        raise BadRequestError(str(error))

    if dataset.id_column and dataset.id_column in df.columns:
        identifiers = df[dataset.id_column].astype(str).str.slice(0, 100)
    else:
        identifiers = pd.Series([f"row-{n}" for n in range(1, len(df) + 1)], index=df.index)

    saved = 0
    if save_results:
        rows = [
            {
                "dataset_id": dataset.id,
                "model_id": model.id,
                "customer_identifier": customer_id,
                "predicted_class": int(predicted),
                "churn_probability": float(probability),
                "risk_category": risk,
            }
            for customer_id, probability, predicted, risk in zip(
                identifiers, scored["churn_probability"], scored["predicted_class"], scored["risk_category"]
            )
        ]
        db.execute(insert(Prediction), rows)  # one efficient bulk insert
        db.commit()
        saved = len(rows)

    report = scored[["churn_probability", "predicted_class", "risk_category"]].copy()
    report.insert(0, "customer_id", validators.neutralize_spreadsheet_formulas(identifiers))
    report["model_version"] = model.model_version
    return report.to_csv(index=False), saved

RISK_LEVELS = ("Low Risk", "Medium Risk", "High Risk")


def summarize_predictions(db: Session, dataset: Dataset, model_id: int | None, top_n: int) -> dict:
    """Summarise one model's saved predictions. Each customer's MOST RECENT prediction counts once."""
    if model_id is None:  # default: the model that scored most recently
        model_id = db.scalar(
            select(Prediction.model_id)
            .where(Prediction.dataset_id == dataset.id)
            .order_by(Prediction.created_at.desc(), Prediction.id.desc())
            .limit(1)
        )
    if model_id is None:
        raise NotFoundError("No saved predictions yet. Score customers on the Churn Prediction page first.")

    model = db.scalar(select(MLModel).where(MLModel.id == model_id, MLModel.dataset_id == dataset.id))
    if model is None:
        raise NotFoundError("Model not found.")

    ranked = (
        select(
            Prediction.customer_identifier,
            Prediction.churn_probability,
            Prediction.risk_category,
            Prediction.created_at,
            func.row_number().over(
                partition_by=Prediction.customer_identifier,
                order_by=(Prediction.created_at.desc(), Prediction.id.desc()),
            ).label("rn"),
        )
        .where(Prediction.dataset_id == dataset.id, Prediction.model_id == model.id)
        .subquery()
    )
    latest = select(ranked).where(ranked.c.rn == 1).subquery()

    scored, average, last_scored = db.execute(
        select(func.count(), func.avg(latest.c.churn_probability), func.max(latest.c.created_at))
        .select_from(latest)
    ).one()
    if not scored:
        raise NotFoundError("No saved predictions for this model yet.")

    counts = dict(db.execute(
        select(latest.c.risk_category, func.count()).group_by(latest.c.risk_category)
    ).all())
    top = db.execute(
        select(latest.c.customer_identifier, latest.c.churn_probability, latest.c.risk_category)
        .order_by(latest.c.churn_probability.desc(), latest.c.customer_identifier)
        .limit(top_n)
    ).all()

    return {
        "model_id": model.id,
        "model_name": model.model_name,
        "model_version": model.model_version,
        "customers_scored": int(scored),
        "average_churn_probability": round(float(average), 4),
        "risk_counts": {level: int(counts.get(level, 0)) for level in RISK_LEVELS},
        "last_scored_at": last_scored,
        "top_at_risk": [
            {"customer_identifier": row.customer_identifier,
             "churn_probability": row.churn_probability,
             "risk_category": row.risk_category}
            for row in top
        ],
    }