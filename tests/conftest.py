from __future__ import annotations

import pytest

from app.core.config import Settings


@pytest.fixture
def test_settings() -> Settings:
    """Provide isolated test settings without reading real secrets."""
    return Settings(
        bot_token="123456:test-token",
        allowed_user_ids="101, 202",
        openai_api_key="sk-test",
    )
