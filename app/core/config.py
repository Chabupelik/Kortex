from __future__ import annotations

from functools import lru_cache
from typing import Any

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def normalize_user_language(value: str | None) -> str:
    return (value or "").strip().lower() or "ru"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    bot_token: str = ""
    allowed_user_ids: str = ""

    openai_api_key: str = ""
    openai_base_url: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_whisper_model: str = "whisper-1"
    openai_vision_model: str = ""
    openai_router_model: str = ""
    intent_router_enabled: bool = True

    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_dim: int = 384
    embedding_cache_dir: str = "data/fastembed"
    embedding_idle_unload_seconds: int = 300

    postgres_user: str = "kortex"
    postgres_password: str = "postgres"
    postgres_db: str = "kortex_db"
    postgres_host: str = "db"
    postgres_port: int = 5432

    tavily_api_key: str = ""
    timezone: str = "Europe/Moscow"
    user_language: str = "ru"
    default_city: str = "Moscow"
    city_rss_urls: str = ""
    dialog_history_limit: int = 12
    dialog_history_max_chars: int = 6000
    tool_result_max_chars: int = 2800
    python_sandbox_timeout: float = 5.0
    reminder_poll_seconds: int = 15
    morning_digest_enabled: bool = True
    morning_digest_cron: str = "0 8,20 * * *"
    business_trigger_words: str = "кортекс,kortex"

    @field_validator("user_language", mode="before")
    @classmethod
    def _validate_user_language(cls, value: Any) -> str:
        return normalize_user_language(str(value) if value is not None else None)

    @property
    def database_url(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def openai_api_keys_list(self) -> list[str]:
        return list(
            dict.fromkeys(
                k.strip() for k in self.openai_api_key.split(",") if k.strip()
            )
        )

    @property
    def allowed_user_ids_list(self) -> list[int]:
        return [int(x.strip()) for x in self.allowed_user_ids.split(",") if x.strip()]

    @property
    def city_rss_urls_list(self) -> list[str]:
        return list(
            dict.fromkeys(
                url.strip() for url in self.city_rss_urls.split(",") if url.strip()
            )
        )

    @property
    def business_trigger_words_list(self) -> list[str]:
        return list(
            dict.fromkeys(
                word.strip().lower()
                for word in self.business_trigger_words.split(",")
                if word.strip()
            )
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
