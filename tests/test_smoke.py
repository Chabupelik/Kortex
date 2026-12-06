from __future__ import annotations

from app.core.config import Settings
from app.main import create_dispatcher


def test_settings_properties(test_settings: Settings) -> None:
    assert test_settings.allowed_user_ids_list == [101, 202]
    assert test_settings.database_url.startswith("postgresql+asyncpg://")
    assert test_settings.redis_url.startswith("redis://")
    assert test_settings.embedding_model == "intfloat/multilingual-e5-small"
    assert test_settings.embedding_dim == 384
    assert test_settings.embedding_cache_dir == "data/fastembed"


def test_dispatcher_bootstrap(test_settings: Settings) -> None:
    dp = create_dispatcher(test_settings)
    assert dp["settings"] is test_settings
