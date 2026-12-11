from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base


class Dataset(Base):
    __tablename__ = "datasets"
    __table_args__ = (UniqueConstraint("user_id", "dataset_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    dataset_name: Mapped[str] = mapped_column(String(255))
    file_path: Mapped[str] = mapped_column(String(500))
    file_type: Mapped[str] = mapped_column(String(20))
    row_count: Mapped[int]
    column_count: Mapped[int]
    id_column: Mapped[str | None] = mapped_column(String(100))
    target_column: Mapped[str | None] = mapped_column(String(100))
    upload_status: Mapped[str] = mapped_column(
        String(20), default="uploaded", server_default="uploaded"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    owner: Mapped["User"] = relationship(back_populates="datasets")
    ml_models: Mapped[list["MLModel"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True
    )
    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True
    )
    segments: Mapped[list["CustomerSegment"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", passive_deletes=True
    )