"""CRUD helpers — async database operations."""

import uuid
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from backend.app.core.config import settings
from backend.app.db.models import Feedback, FakeNews, Prediction, TrueNews


# ── Predictions ───────────────────────────────────────────────────────────

async def create_prediction(
    db: AsyncSession,
    input_text: str,
    predicted_label: str,
    confidence_score: float,
    model_version: str = "v1",
    user_ip: str | None = None,
) -> Prediction:
    prediction = Prediction(
        input_text=input_text,
        predicted_label=predicted_label,
        confidence_score=confidence_score,
        model_version=model_version,
        user_ip=user_ip,
    )
    db.add(prediction)
    await db.commit()
    await db.refresh(prediction)
    return prediction


async def get_recent_predictions(
    db: AsyncSession, page: int = 1, size: int = 20
) -> dict:
    offset = (page - 1) * size
    total = await db.scalar(select(func.count()).select_from(Prediction))
    rows = (
        await db.execute(
            select(Prediction).order_by(Prediction.created_at.desc()).offset(offset).limit(size)
        )
    ).scalars().all()
    return {"items": rows, "total": total or 0, "page": page, "size": size}


# ── Feedback ──────────────────────────────────────────────────────────────

async def create_feedback(
    db: AsyncSession,
    prediction_id: uuid.UUID,
    user_correction: str,
    comments: str | None = None,
) -> Feedback:
    feedback = Feedback(
        prediction_id=prediction_id,
        user_correction=user_correction,
        comments=comments,
    )
    db.add(feedback)
    await db.commit()
    await db.refresh(feedback)
    return feedback


# ── Stats ─────────────────────────────────────────────────────────────────

async def get_stats(db: AsyncSession) -> dict:
    total = await db.scalar(select(func.count()).select_from(Prediction)) or 0
    fake_count = await db.scalar(
        select(func.count()).select_from(Prediction).where(Prediction.predicted_label == "Fake")
    ) or 0
    true_count = total - fake_count

    # Model version breakdown
    v1_count = await db.scalar(
        select(func.count()).select_from(Prediction).where(Prediction.model_version == "v1")
    ) or 0
    v2_count = await db.scalar(
        select(func.count()).select_from(Prediction).where(Prediction.model_version == "v2")
    ) or 0

    return {
        "total_predictions": total,
        "fake_count": fake_count,
        "true_count": true_count,
        "fake_ratio": round(fake_count / total, 4) if total else 0.0,
        "true_ratio": round(true_count / total, 4) if total else 0.0,
        "model_v1_count": v1_count,
        "model_v2_count": v2_count,
    }


# ── CSV data browsing (existing tables) ───────────────────────────────────

async def get_news_page(
    db: AsyncSession,
    table: str,
    page: int = 1,
    size: int = 20,
    search: str | None = None,
) -> dict:
    """
    Generic paginated reader for existing CSV tables.
    Uses raw SQL so it works regardless of ORM mapping details.
    `table` is validated against the whitelist to prevent SQL injection.
    """
    allowed = {settings.true_news_table, settings.fake_news_table}
    if table not in allowed:
        raise ValueError(f"Table '{table}' is not allowed.")

    offset = (page - 1) * size

    if search:
        where = "WHERE title ILIKE :search OR text ILIKE :search"
        params: dict[str, Any] = {"search": f"%{search}%", "limit": size, "offset": offset}
        count_q = text(f"SELECT COUNT(*) FROM {table} {where}")
        data_q = text(f"SELECT * FROM {table} {where} LIMIT :limit OFFSET :offset")
    else:
        params = {"limit": size, "offset": offset}
        count_q = text(f"SELECT COUNT(*) FROM {table}")
        data_q = text(f"SELECT * FROM {table} LIMIT :limit OFFSET :offset")

    total = (await db.execute(count_q, params)).scalar() or 0
    rows = (await db.execute(data_q, params)).mappings().all()

    return {"items": [dict(r) for r in rows], "total": total, "page": page, "size": size}
