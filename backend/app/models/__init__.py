"""Import every model so SQLAlchemy and Alembic know about all tables."""

from backend.app.models.dataset import Dataset
from backend.app.models.ml_model import MLModel
from backend.app.models.prediction import Prediction
from backend.app.models.segmentation import CustomerSegment
from backend.app.models.user import User

__all__ = ["CustomerSegment", "Dataset", "MLModel", "Prediction", "User"]