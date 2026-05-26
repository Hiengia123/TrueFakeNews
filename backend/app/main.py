"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.core.config import settings
from backend.app.db.database import Base, engine
from backend.app.services.inference_service import inference_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: create app tables & load both ML models into memory."""
    log.info("Starting up %s v%s …", settings.app_name, settings.app_version)

    # Only creates app-owned tables (predictions, feedback).
    # The existing CSV tables (a1_true, a2_fake) are NOT touched.
    from backend.app.db.models import Feedback, Prediction
    async with engine.begin() as conn:
        await conn.run_sync(
            Base.metadata.create_all,
            tables=[Prediction.__table__, Feedback.__table__], # type: ignore
            checkfirst=True,
        )

    # Load both BERT model versions
    inference_service.load_all()
    yield
    log.info("Shutting down.")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/health", tags=["System"])
async def health():
    loaded = [v["version"] for v in inference_service.list_models() if v["is_loaded"]]
    return {
        "status": "ok",
        "version": settings.app_version,
        "models_loaded": loaded,
        "database": settings.async_database_url.split("@")[-1],
    }
