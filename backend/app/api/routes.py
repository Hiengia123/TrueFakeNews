"""API v1 routes."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
from backend.app.db.crud import (
    create_feedback,
    create_prediction,
    get_news_page,
    get_recent_predictions,
    get_stats,
)
from backend.app.db.database import get_db
from backend.app.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    ModelsResponse,
    PaginatedResponse,
    PredictRequest,
    PredictResponse,
    PredictionRecord,
    StatsResponse,
)
from backend.app.services.inference_service import inference_service

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["Fake News Detection"])


# ── Prediction ────────────────────────────────────────────────────────────

@router.post("/predict", response_model=PredictResponse, status_code=status.HTTP_200_OK)
async def predict(
    payload: PredictRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> PredictResponse:
    """Run BERT inference and persist the result."""
    try:
        result = inference_service.predict(payload.text, payload.model_version)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        log.exception("Inference error: %s", exc)
        raise HTTPException(status_code=500, detail="Model inference failed.")

    user_ip = request.client.host if request.client else None
    record = await create_prediction(
        db=db,
        input_text=payload.text,
        predicted_label=result["prediction"],
        confidence_score=result["confidence"],
        model_version=result["model_version"],
        user_ip=user_ip,
    )

    return PredictResponse(
        prediction_id=record.id,
        prediction=result["prediction"],
        confidence=result["confidence"],
        model_version=result["model_version"],
    )


# ── Feedback ──────────────────────────────────────────────────────────────

@router.post("/feedback", response_model=FeedbackResponse, status_code=status.HTTP_201_CREATED)
async def feedback(
    payload: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
) -> FeedbackResponse:
    """Record a user correction for a previous prediction."""
    record = await create_feedback(
        db=db,
        prediction_id=payload.prediction_id,
        user_correction=payload.user_correction,
        comments=payload.comments,
    )
    return FeedbackResponse(id=record.id)


# ── Stats & models ────────────────────────────────────────────────────────

@router.get("/stats", response_model=StatsResponse)
async def stats(db: AsyncSession = Depends(get_db)) -> StatsResponse: # type: ignore
    """Aggregated prediction statistics for the dashboard."""
    data = await get_stats(db)
    return StatsResponse(**data)


@router.get("/models", response_model=ModelsResponse)
async def models() -> ModelsResponse:
    """List both available BERT model versions and their load status."""
    return ModelsResponse(models=inference_service.list_models()) # type: ignore


# ── Prediction history ────────────────────────────────────────────────────

@router.get("/predictions", response_model=PaginatedResponse)
async def predictions(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse:
    """Recent prediction history (latest first)."""
    data = await get_recent_predictions(db, page=page, size=size)
    items = [PredictionRecord.model_validate(r) for r in data["items"]]
    return PaginatedResponse(items=items, total=data["total"], page=page, size=size)


# ── CSV data browsing ─────────────────────────────────────────────────────

@router.get("/data/true-news", response_model=PaginatedResponse)
async def true_news(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    search: str | None = Query(None, max_length=200),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse:
    """Browse the imported True news dataset."""
    data = await get_news_page(db, table=settings.true_news_table, page=page, size=size, search=search)
    return PaginatedResponse(items=data["items"], total=data["total"], page=page, size=size)


@router.get("/data/fake-news", response_model=PaginatedResponse)
async def fake_news(
    page: int = Query(1, ge=1),
    size: int = Query(20, ge=1, le=100),
    search: str | None = Query(None, max_length=200),
    db: AsyncSession = Depends(get_db),
) -> PaginatedResponse:
    """Browse the imported Fake news dataset."""
    data = await get_news_page(db, table=settings.fake_news_table, page=page, size=size, search=search)
    return PaginatedResponse(items=data["items"], total=data["total"], page=page, size=size)


@router.get("/stats", response_model=StatsResponse, status_code=status.HTTP_200_OK)
async def stats(db: AsyncSession = Depends(get_db)) -> StatsResponse:
    """Return aggregated prediction statistics for the dashboard."""
    data = await get_stats(db)
    return StatsResponse(**data)
