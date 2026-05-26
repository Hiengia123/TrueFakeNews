"""Pydantic schemas for request/response validation."""

import uuid
from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field

T = TypeVar("T")


# ── /predict ─────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str = Field(..., min_length=5, max_length=5000, description="News headline or article.")
    model_version: Literal["v1", "v2"] = Field("v1", description="Which model to use.")


class PredictResponse(BaseModel):
    prediction_id: uuid.UUID
    prediction: Literal["Fake", "True"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_version: str


# ── /feedback ─────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    prediction_id: uuid.UUID
    user_correction: Literal["Fake", "True"]
    comments: str | None = Field(default=None, max_length=1000)


class FeedbackResponse(BaseModel):
    id: uuid.UUID
    message: str = "Feedback recorded. Thank you!"


# ── /stats ────────────────────────────────────────────────────────────────

class StatsResponse(BaseModel):
    total_predictions: int
    fake_count: int
    true_count: int
    fake_ratio: float
    true_ratio: float
    model_v1_count: int
    model_v2_count: int


# ── /models ───────────────────────────────────────────────────────────────

class ModelInfo(BaseModel):
    version: str
    name: str
    description: str
    weights_file: str
    is_loaded: bool


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


# ── /predictions (history) ───────────────────────────────────────────────

class PredictionRecord(BaseModel):
    id: uuid.UUID
    input_text: str
    predicted_label: str
    confidence_score: float
    model_version: str
    created_at: datetime

    class Config:
        from_attributes = True


# ── /data (CSV tables) ────────────────────────────────────────────────────

class NewsItem(BaseModel):
    """Flexible schema for rows from the existing true/fake CSV tables."""
    model_config = {"extra": "allow"}

    title: str | None = None
    text: str | None = None
    subject: str | None = None
    date: str | None = None


# ── Generic paginated wrapper ─────────────────────────────────────────────

class PaginatedResponse(BaseModel, Generic[T]):
    items: list[Any]
    total: int
    page: int
    size: int

    @property
    def pages(self) -> int:
        return max(1, -(-self.total // self.size))  # ceiling division
