from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("churn_probability >= 0 AND churn_probability <= 1", name="probability_range"),
        CheckConstraint("predicted_class IN (0, 1)", name="class_binary"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("ml_models.id", ondelete="CASCADE"), index=True)
    customer_identifier: Mapped[str] = mapped_column(String(100), index=True)
    predicted_class: Mapped[int]
    churn_probability: Mapped[float]
    risk_category: Mapped[str] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    dataset: Mapped["Dataset"] = relationship(back_populates="predictions")
    model: Mapped["MLModel"] = relationship(back_populates="predictions")