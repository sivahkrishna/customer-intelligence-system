"""Storage for trained model files.
Loading a model means unpickling it, so we ONLY load files this server wrote itself."""

import json
import logging
from pathlib import Path

import joblib

from backend.app.config import settings
from backend.app.utils import file_handler

logger = logging.getLogger(__name__)


def _json_default(value):
    return value.item() if hasattr(value, "item") else str(value)


def model_root() -> Path:
    root = settings.model_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def save_model_files(user_id: int, dataset_id: int, version: str, pipeline, metadata: dict) -> str:
    """Write <name>.joblib and <name>.json. Returns the path relative to the model root."""
    relative = Path(str(user_id)) / str(dataset_id) / f"churn_model_{version}.joblib"
    model_path = model_root() / relative
    metadata_path = model_path.with_suffix(".json")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        file_handler.write_atomic(model_path, lambda p: joblib.dump(pipeline, p))
        file_handler.write_atomic(
            metadata_path,
            lambda p: p.write_text(json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8"),
        )
    except Exception:
        model_path.unlink(missing_ok=True)
        metadata_path.unlink(missing_ok=True)
        raise
    return relative.as_posix()


def resolve_model_path(relative_path: str) -> Path:
    """Absolute path of a stored model, refusing anything outside the model folder."""
    root = model_root()
    candidate = (root / relative_path).resolve()
    if root not in candidate.parents:
        raise ValueError("Stored model path escapes the model directory.")
    return candidate


def metadata_path(relative_path: str) -> Path:
    return resolve_model_path(relative_path).with_suffix(".json")


def delete_model_files(relative_path: str) -> None:
    try:
        path = resolve_model_path(relative_path)
        path.unlink(missing_ok=True)
        path.with_suffix(".json").unlink(missing_ok=True)
    except (OSError, ValueError):
        logger.exception("Could not delete model files for %s", relative_path)