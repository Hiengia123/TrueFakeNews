"""Application settings — loaded from .env file."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Application
    app_name: str = "Fake News Detector API"
    app_version: str = "1.0.0"
    debug: bool = False

    # PostgreSQL — raw URL from .env (postgresql://...)
    dw_db_url: str = "postgresql://postgres:password@localhost:5432/FakeNews"

    # Existing CSV table names in the DB
    true_news_table: str = "a1_true"
    fake_news_table: str = "a2_fake"

    # ML Models
    model_v1_path: str = "ml/weights/model_weights.pt"
    model_v2_path: str = "ml/weights/model_weights_v2.pt"
    bert_model_name: str = "bert-base-uncased"

    # CORS
    allowed_origins: list[str] = ["http://localhost:5173", "http://localhost:3000", "http://localhost:8080"]

    @property
    def async_database_url(self) -> str:
        """Convert standard postgresql:// URL → asyncpg-compatible URL."""
        url = self.dw_db_url
        if url.startswith("postgres://"):
            url = "postgresql+asyncpg://" + url[len("postgres://"):]
        elif url.startswith("postgresql://"):
            url = "postgresql+asyncpg://" + url[len("postgresql://"):]
        return url


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
