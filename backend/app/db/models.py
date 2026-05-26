"""SQLAlchemy ORM models."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.database import Base


# ── App-managed tables (created automatically) ────────────────────────────

class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_text: Mapped[str] = mapped_column(Text, nullable=False)
    predicted_label: Mapped[str] = mapped_column(String(10), nullable=False)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    model_version: Mapped[str] = mapped_column(String(10), nullable=False, default="v1")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )
    user_ip: Mapped[str | None] = mapped_column(String(45), nullable=True)

    feedback: Mapped[list["Feedback"]] = relationship("Feedback", back_populates="prediction")


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False
    )
    user_correction: Mapped[str] = mapped_column(String(10), nullable=False)
    comments: Mapped[str | None] = mapped_column(Text, nullable=True)

    prediction: Mapped["Prediction"] = relationship("Prediction", back_populates="feedback")


# ── Read-only models for the existing CSV tables ──────────────────────────
# Table names are configurable via TRUE_NEWS_TABLE / FAKE_NEWS_TABLE in .env

class TrueNews(Base):
    """Reflects the existing a1_True.csv table imported into PostgreSQL."""
    __tablename__ = "a1_true"          # override via settings if different
    __table_args__ = {"extend_existing": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str | None] = mapped_column(Text)
    subject: Mapped[str | None] = mapped_column(String(255))
    date: Mapped[str | None] = mapped_column(String(100))


class FakeNews(Base):
    """Reflects the existing a2_Fake.csv table imported into PostgreSQL."""
    __tablename__ = "a2_fake"          # override via settings if different
    __table_args__ = {"extend_existing": True}

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str | None] = mapped_column(Text)
    text: Mapped[str | None] = mapped_column(Text)
    subject: Mapped[str | None] = mapped_column(String(255))
    date: Mapped[str | None] = mapped_column(String(100))
