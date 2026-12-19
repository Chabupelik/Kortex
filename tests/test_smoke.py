from __future__ import annotations

from app.core.config import Settings
from app.main import create_container, create_dispatcher


def test_settings_properties(test_settings: Settings) -> None:
    assert test_settings.allowed_user_ids_list == [101, 202]
    assert test_settings.database_url.startswith("postgresql+asyncpg://")
    assert test_settings.embedding_model == "intfloat/multilingual-e5-small"
    assert test_settings.embedding_dim == 384
    assert test_settings.embedding_cache_dir == "data/fastembed"
    assert test_settings.dialog_history_limit == 12
    assert test_settings.dialog_history_max_chars == 6000
    assert test_settings.tool_result_max_chars == 2800
    assert test_settings.python_sandbox_timeout == 5.0
    assert test_settings.reminder_poll_seconds == 15
    assert test_settings.morning_digest_enabled is True
    assert test_settings.morning_digest_cron == "0 8,20 * * *"
    assert test_settings.intent_router_enabled is True
    assert test_settings.user_language == "ru"
    assert test_settings.openai_api_keys_list == ["sk-test"]

    multi_key_settings = Settings(
        bot_token="123:abc",
        openai_api_key=" gsk_one , gsk_two, gsk_one ",
        city_rss_urls=" https://example.com/a.xml , https://example.com/b.xml , https://example.com/a.xml ",
        user_language=" EN ",
    )
    assert multi_key_settings.openai_api_keys_list == ["gsk_one", "gsk_two"]
    assert multi_key_settings.user_language == "en"
    assert multi_key_settings.city_rss_urls_list == [
        "https://example.com/a.xml",
        "https://example.com/b.xml",
    ]


def test_dispatcher_bootstrap(test_settings: Settings) -> None:
    container = create_container(test_settings)
    dp = create_dispatcher(container=container)
    assert dp["settings"] is test_settings
    assert "openai_client" in dp.workflow_data
    assert "assistant_service" in dp.workflow_data
    assert "forward_buffer" in dp.workflow_data
    assert "business_buffer" in dp.workflow_data
    assert "chat_service" in dp.workflow_data
    assert "business_chat_service" in dp.workflow_data
    assert "briefing_service" in dp.workflow_data
    assert "memory_service" in dp.workflow_data
    assert "note_service" in dp.workflow_data
    assert "task_service" in dp.workflow_data
    assert "reminder_service" in dp.workflow_data
    assert "web_integration" in dp.workflow_data
    assert "weather_integration" in dp.workflow_data
    assert "code_runner" in dp.workflow_data
    assert "tool_registry" in dp.workflow_data
    assert len(dp["tool_registry"].openai_schemas()) == 13
    assert [r.name for r in dp.sub_routers] == [
        "common_commands",
        "notes_commands",
        "tasks_commands",
        "reminders_commands",
        "briefing_commands",
        "callbacks",
        "business_chat",
        "assistant_chat",
    ]
