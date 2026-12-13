"""Business logic for customer segmentation. Knows nothing about HTTP."""

import json
from datetime import datetime, timezone

import pandas as pd
from sqlalchemy import delete, insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.core.exceptions import BadRequestError, NotFoundError
from backend.app.models import CustomerSegment, Dataset
from backend.app.schemas.segmentation import SegmentationRequest
from backend.app.services import analytics_service
from backend.app.utils import analysis, file_handler
from backend.app.utils import segments as segment_tools
from ml.src.training.segmenter import SegmentationOptions, segment_customers

SUMMARY_SUFFIX = ".segmentation.json"
MIN_ROWS = 50


def run_segmentation(db: Session, dataset: Dataset, request: SegmentationRequest) -> dict:
    df, source = analytics_service.load_analysis_frame(dataset)
    if len(df) < MIN_ROWS:
        raise BadRequestError(f"At least {MIN_ROWS} rows are needed for segmentation (found {len(df)}).")

    features, dropped = segment_tools.choose_features(
        df, dataset.id_column, dataset.target_column, request.features
    )

    db.commit()  # release the idle DB connection before computing
    try:
        result = segment_customers(df[features], SegmentationOptions(n_clusters=request.n_clusters))
    except ValueError as error:
        raise BadRequestError(str(error))

    df = df.copy()
    df["cluster_id"] = result.labels
    try:
        y, _ = analysis.target_binary(df, dataset.target_column)
    except ValueError:
        y = None  # the target is not usable as a 0/1 outcome: describe segments without churn

    detected = analysis.detect_columns(df)
    profile = segment_tools.profile_segments(df, features, y)
    names = segment_tools.name_segments(profile, df, detected, y, features)

    records = json.loads(profile.reset_index().to_json(orient="records"))
    for record in records:
        record["segment_name"] = names[record["cluster_id"]]

    segment_names = df["cluster_id"].map(names)
    if dataset.id_column:
        identifiers = df[dataset.id_column].astype(str).str.slice(0, 100)
    else:
        identifiers = pd.Series([f"row-{n}" for n in range(1, len(df) + 1)], index=df.index)

    rows = [
        {
            "dataset_id": dataset.id,
            "customer_identifier": customer_id,
            "cluster_id": int(cluster),
            "segment_name": name,
        }
        for customer_id, cluster, name in zip(identifiers, df["cluster_id"], segment_names)
    ]
    try:  # replace the old assignment in ONE transaction
        db.execute(delete(CustomerSegment).where(CustomerSegment.dataset_id == dataset.id))
        db.execute(insert(CustomerSegment), rows)
        db.commit()
    except IntegrityError:
        db.rollback()
        raise BadRequestError("Customer IDs must be unique (after trimming to 100 characters).")

    scatter, explained = segment_tools.scatter_sample(result.X_scaled, segment_names)
    chosen = result.k_scores[result.k_scores["k"] == result.k]
    notes = [
        "Segments describe existing customers; they are not predictions.",
        "Silhouette is computed on a random sample of up to 5000 customers.",
    ]
    if y is not None:
        notes.append("Churn was NOT used to form segments; it only describes them.")

    summary = {
        "dataset_id": dataset.id,
        "data_source": source,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "features_used": features,
        "features_dropped": dropped,
        "n_clusters": result.k,
        "chosen_by": result.chosen_by,
        "silhouette_score": float(chosen["silhouette"].iloc[0]) if not chosen.empty else None,
        "k_scores": json.loads(result.k_scores.to_json(orient="records")),
        "segments": records,
        "descriptions": segment_tools.describe_segments(records),
        "scatter_sample": scatter,
        "pca_explained_variance_pct": explained,
        "customers_assigned": len(rows),
        "notes": notes,
    }
    path = file_handler.derived_path(dataset.file_path, SUMMARY_SUFFIX)
    file_handler.write_atomic(path, lambda p: p.write_text(json.dumps(summary), encoding="utf-8"))
    return summary


def get_summary(dataset: Dataset) -> dict:
    path = file_handler.derived_path(dataset.file_path, SUMMARY_SUFFIX)
    if not path.exists():
        raise NotFoundError(
            "No segmentation yet. Call POST /api/segmentation/{id}/run first."
        )
    return json.loads(path.read_text(encoding="utf-8"))