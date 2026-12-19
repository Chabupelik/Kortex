from __future__ import annotations

import io
import json
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import httpx
import pytest
from aiogram import Bot, types
from aiogram.exceptions import TelegramForbiddenError
from aiogram.methods import SendMessage
from apscheduler.triggers.cron import CronTrigger
from openai import APIStatusError
from PIL import Image
from pydantic import BaseModel, Field
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import Settings
from app.embeddings.local import LocalEmbeddingService
from app.filters import HasUserFilter, NoteQueryFilter
from app.integrations.weather import WeatherIntegration
from app.models import Base
from app.repositories.memory_repo import MemoryRepository
from app.routers.briefing import briefing_command
from app.routers.notes import notes_command
from app.routers.reminders import reminders_command
from app.routers.tasks import tasks_command
from app.schemas.assistant import LLMCompletion, ToolCallInfo
from app.services.assistant_service import AssistantService
from app.services.briefing_service import BriefingService
from app.services.memory_service import MemoryService
from app.services.note_service import NoteService, parse_note_command_text
from app.services.reminder_service import ReminderService
from app.services.scheduler_service import SchedulerService
from app.services.task_service import TaskService
from app.tools import (
    ToolContext,
    ToolRegistry,
    register_memory_tools,
    register_note_tools,
    register_reminder_tools,
    register_task_tools,
)


class _DeterministicEmbedder:
    async def embed_passage(self, text: str) -> list[float]:
        return self._vec(text)

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)

    @staticmethod
    def _vec(text: str) -> list[float]:
        lowered = text.lower()
        return [
            1.0 if "spake2" in lowered or "крипт" in lowered else 0.0,
            1.0 if "wispr" in lowered or "сертификат" in lowered else 0.0,
            1.0 if "vps" in lowered or "порт" in lowered else 0.0,
            1.0
            if any(w in lowered for w in ("девушк", "лет", "максим", "др"))
            else 0.0,
        ] + [0.0] * 380


class _ToolLLMClient:
    def __init__(self, completions: list[LLMCompletion]) -> None:
        self.completions = list(completions)
        self.calls: list[dict[str, Any]] = []

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        model_override: str | None = None,
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        _ = (temperature, model_override, tool_choice, response_format)
        self.calls.append({"messages": messages, "tools": tools})
        if self.completions:
            return self.completions.pop(0)
        return LLMCompletion(content="Готово")

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        language: str = "ru",
    ) -> str:
        return ""


@pytest.fixture
async def stage3_session_maker() -> AsyncGenerator[
    async_sessionmaker[AsyncSession], None
]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    yield session_maker
    await engine.dispose()


async def test_tool_registry_schemas_validation_and_truncation() -> None:
    class _DemoArgs(BaseModel):
        query: str = Field(description="Query text")
        title: str | None = Field(default=None, description="Optional item title")

    registry = ToolRegistry(max_result_chars=220)

    async def _handler(ctx: ToolContext, args: _DemoArgs) -> dict[str, Any]:
        return {"user_id": ctx.user_id, "payload": "a" * 500}

    registry.register("demo", "Demo tool", _DemoArgs, _handler)
    schemas = registry.openai_schemas()
    assert schemas[0]["function"]["name"] == "demo"
    params = schemas[0]["function"]["parameters"]
    assert "title" not in params
    assert "title" in params["properties"]
    assert params["properties"]["title"]["type"] == "string"
    assert "anyOf" not in params["properties"]["title"]
    assert "default" not in params["properties"]["title"]

    bad = await registry.execute("demo", "{}", ToolContext(user_id=101))
    assert "validation_error" in bad

    truncated = await registry.execute(
        "demo", '{"query": "ok"}', ToolContext(user_id=101)
    )
    assert truncated.endswith("...[truncated]")
    assert len(truncated) <= 235


async def test_memory_service_save_hybrid_search_and_auto_rag(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    embedder = _DeterministicEmbedder()
    memory_svc = MemoryService(stage3_session_maker, embedder)

    await memory_svc.save_memory(
        user_id=101,
        content="Добавить pinning сертификата в Wispr",
        category="Wispr",
        tags=["security", "tls"],
    )
    await memory_svc.save_memory(
        user_id=101,
        content="Контейнер x-ui на VPS слушает порт 2053",
        category="VPS",
        tags=["docker"],
    )

    hits = await memory_svc.search_memories(
        user_id=101, query="порт на VPS", limit=5, min_score=0.3
    )
    assert len(hits) >= 1
    assert "2053" in hits[0].content

    rag_block = await memory_svc.format_context_memories(user_id=101, query="порт VPS")
    assert "2053" in rag_block

    await memory_svc.save_memory(
        user_id=101,
        content="Максиму 18 лет, день рождения 23 октября; девушка Аня, 18 лет, ДР 25 апреля",
        category="personal",
        tags=["максим", "аня"],
    )
    personal_rag = await memory_svc.format_context_memories(
        user_id=101,
        query="Че знаешь обо мне? У меня есть девушка, скок мне лет",
    )
    assert "Аня" in personal_rag
    assert "18" in personal_rag
    assert "[#" in personal_rag


async def test_memory_repo_postgres_sql_avoids_setweight_cast_error() -> None:
    fake_result = MagicMock()
    fake_result.all.return_value = []
    fake_session = MagicMock()
    fake_session.execute = AsyncMock(return_value=fake_result)

    repo = MemoryRepository(fake_session)
    await repo._search_postgres(
        user_id=101,
        query_text="какие-то задачи и девушка",
        query_embedding=[0.0] * 384,
        limit=5,
    )
    stmt = fake_session.execute.await_args.args[0]
    compiled_sql = str(stmt.compile(dialect=postgresql.dialect()))
    assert "ts_rank(to_tsvector(" in compiled_sql
    assert "setweight" not in compiled_sql.lower()


async def test_memory_update_and_delete_tools(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    embedder = _DeterministicEmbedder()
    memory_svc = MemoryService(stage3_session_maker, embedder)
    registry = ToolRegistry()
    register_memory_tools(registry, memory_svc)

    saved_raw = await registry.execute(
        "save_memory",
        json.dumps(
            {
                "content": "Девушка АняЯ, 18 лет",
                "category": "personal",
                "tags": ["аня"],
            }
        ),
        ToolContext(user_id=101),
    )
    mem_id = json.loads(saved_raw)["id"]

    updated_raw = await registry.execute(
        "update_memory",
        json.dumps(
            {
                "memory_id": mem_id,
                "content": "Девушка Аня, 18 лет, день рождения 25 апреля",
            }
        ),
        ToolContext(user_id=101),
    )
    updated = json.loads(updated_raw)
    assert updated["status"] == "updated"
    assert "Аня," in updated["content"]

    hits = await memory_svc.search_memories(user_id=101, query="девушка")
    assert len(hits) == 1
    assert hits[0].id == mem_id
    assert "25 апреля" in hits[0].content

    deleted_raw = await registry.execute(
        "delete_memory",
        json.dumps({"memory_id": mem_id}),
        ToolContext(user_id=101),
    )
    assert json.loads(deleted_raw)["status"] == "deleted"

    missing_raw = await registry.execute(
        "update_memory",
        json.dumps({"memory_id": mem_id, "content": "Нет записи"}),
        ToolContext(user_id=101),
    )
    assert json.loads(missing_raw)["status"] == "not_found"


def test_local_embedding_registers_custom_e5_model(tmp_path: Any) -> None:
    svc = LocalEmbeddingService(
        model_name="intfloat/multilingual-e5-small",
        cache_dir=str(tmp_path),
        dim=384,
    )
    with (
        patch("fastembed.TextEmbedding.list_supported_models", return_value=[]),
        patch("fastembed.TextEmbedding.add_custom_model") as mock_add,
        patch("fastembed.TextEmbedding.__init__", return_value=None) as mock_init,
    ):
        svc._get_model()

        mock_add.assert_called_once()
        assert mock_add.call_args.kwargs["model"] == "intfloat/multilingual-e5-small"
        assert mock_add.call_args.kwargs["dim"] == 384
        assert mock_add.call_args.kwargs["model_file"] == "onnx/model_quantized.onnx"
        assert mock_add.call_args.kwargs["sources"].hf == "Xenova/multilingual-e5-small"

        mock_init.assert_called_once()
        assert mock_init.call_args.kwargs["threads"] == 2
        assert mock_init.call_args.kwargs["enable_cpu_mem_arena"] is False

        assert svc.unload() is True
        assert svc._model is None
        assert svc.unload() is False

        svc._get_model()
        assert mock_init.call_count == 2
        svc.close()


async def test_brain_dump_tool_calling_and_commands(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    embedder = _DeterministicEmbedder()
    memory_svc = MemoryService(stage3_session_maker, embedder)
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    reminder_svc = ReminderService(stage3_session_maker, timezone_name="Europe/Moscow")

    registry = ToolRegistry(max_result_chars=2800)
    register_memory_tools(registry, memory_svc)
    register_task_tools(registry, task_svc)
    register_reminder_tools(registry, reminder_svc)

    llm = _ToolLLMClient(
        [
            LLMCompletion(
                tool_calls=[
                    ToolCallInfo(
                        id="t1",
                        name="save_memory",
                        arguments=json.dumps(
                            {
                                "content": "Идея про SPAKE2",
                                "category": "Crypto",
                                "tags": ["spake2"],
                            }
                        ),
                    ),
                    ToolCallInfo(
                        id="t2",
                        name="manage_tasks",
                        arguments=json.dumps(
                            {
                                "action": "add",
                                "title": "Проверить скрипт самоуничтожения",
                                "project": "Kortex",
                            }
                        ),
                    ),
                    ToolCallInfo(
                        id="t3",
                        name="set_reminder",
                        arguments=json.dumps(
                            {
                                "text": "Проверить скрипт",
                                "run_at": "2026-12-06T20:00:00+03:00",
                            }
                        ),
                    ),
                ],
                raw_message={"role": "assistant", "content": None, "tool_calls": []},
            ),
            LLMCompletion(content="Всё разложил: заметку, задачу и напоминание."),
        ]
    )

    assistant = AssistantService(
        llm_client=llm,
        session_maker=stage3_session_maker,
        memory_service=memory_svc,
        tool_registry=registry,
    )

    reply = await assistant.generate_reply(
        "Запомни идею про SPAKE2, добавь задачу проверить скрипт и напомни в 20:00",
        user_id=101,
    )
    assert reply.tool_calls_used == 3
    assert "Всё разложил" in reply.text
    assert llm.calls[0]["tools"] is not None
    assert len(llm.calls[0]["tools"]) == 7

    tasks = await task_svc.list_tasks(101)
    assert len(tasks) == 1
    assert tasks[0].title == "Проверить скрипт самоуничтожения"

    reminders = await reminder_svc.list_reminders(101)
    assert len(reminders) == 1
    assert reminders[0].text == "Проверить скрипт"

    msg = MagicMock(spec=types.Message)
    msg.from_user = SimpleNamespace(id=101)
    msg.answer = AsyncMock()

    await tasks_command(msg, msg.from_user, task_svc)
    assert "Проверить скрипт самоуничтожения" in msg.answer.await_args.args[0]

    msg.answer.reset_mock()
    await reminders_command(msg, msg.from_user, reminder_svc)
    assert "Проверить скрипт" in msg.answer.await_args.args[0]


async def test_scheduler_due_oneoff_cron_and_morning_digest(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    reminder_svc = ReminderService(stage3_session_maker, timezone_name="Europe/Moscow")

    past = (datetime.now(UTC) - timedelta(minutes=2)).isoformat()
    await reminder_svc.create_reminder(101, "Снять пельмени", run_at=past)
    await reminder_svc.create_reminder(
        101,
        "Утренний чек",
        run_at=past,
        repeat_cron="30 7 * * 1-5",
    )
    await task_svc.add_task(101, "Доделать RAG", project="Kortex")

    bot = MagicMock(spec=Bot)
    bot.send_message = AsyncMock()

    scheduler = SchedulerService(
        bot=bot,
        reminder_service=reminder_svc,
        task_service=task_svc,
        allowed_user_ids=[101],
        timezone_name="Europe/Moscow",
    )

    sent_count = await scheduler.process_due_reminders()
    assert sent_count == 2
    assert bot.send_message.await_count == 2

    active_after = await reminder_svc.list_reminders(101)
    assert len(active_after) == 1
    assert active_after[0].text == "Утренний чек"

    bot.send_message.reset_mock()
    await scheduler.send_morning_digest()
    bot.send_message.assert_awaited_once()
    digest_text = bot.send_message.await_args.kwargs["text"]
    assert "брифинг" in digest_text
    assert "Доделать RAG" in digest_text

    default_cron = Settings.model_fields["morning_digest_cron"].default
    assert default_cron == "0 8,20 * * *"
    assert CronTrigger.from_crontab(default_cron) is not None


async def test_scheduler_stops_retrying_failed_reminders(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    reminder_svc = ReminderService(stage3_session_maker, timezone_name="Europe/Moscow")
    bot = MagicMock(spec=Bot)
    scheduler = SchedulerService(
        bot=bot,
        reminder_service=reminder_svc,
        task_service=task_svc,
        allowed_user_ids=[101],
        timezone_name="Europe/Moscow",
        max_reminder_attempts=3,
    )
    past = (datetime.now(UTC) - timedelta(minutes=2)).isoformat()

    await reminder_svc.create_reminder(
        101,
        "Blocked cron",
        run_at=past,
        repeat_cron="30 7 * * *",
    )
    bot.send_message = AsyncMock(
        side_effect=TelegramForbiddenError(
            method=SendMessage(chat_id=101, text="x"),
            message="Forbidden: bot was blocked by the user",
        )
    )
    assert await scheduler.process_due_reminders() == 0
    assert await scheduler.process_due_reminders() == 0
    assert bot.send_message.await_count == 1
    assert await reminder_svc.list_reminders(101) == []
    assert scheduler._failed_attempts == {}

    await reminder_svc.create_reminder(101, "Oneoff fail", run_at=past)
    bot.send_message = AsyncMock(side_effect=RuntimeError("network timeout"))
    for _ in range(4):
        assert await scheduler.process_due_reminders() == 0
    assert bot.send_message.await_count == 3
    assert await reminder_svc.list_reminders(101) == []
    assert scheduler._failed_attempts == {}

    cron_rem = await reminder_svc.create_reminder(
        101,
        "Cron blip",
        run_at=past,
        repeat_cron="30 7 * * *",
    )
    bot.send_message = AsyncMock(side_effect=RuntimeError("502"))
    for _ in range(4):
        assert await scheduler.process_due_reminders() == 0
    assert bot.send_message.await_count == 3
    active_cron = await reminder_svc.list_reminders(101)
    assert len(active_cron) == 1
    assert active_cron[0].run_at.astimezone(UTC) > datetime.now(UTC)
    assert scheduler._failed_attempts == {}
    await reminder_svc.cancel_reminder(101, cron_rem.id)

    await reminder_svc.create_reminder(101, "Recoverable", run_at=past)
    bot.send_message = AsyncMock(side_effect=[RuntimeError("blip"), None])
    assert await scheduler.process_due_reminders() == 0
    assert len(scheduler._failed_attempts) == 1
    assert await scheduler.process_due_reminders() == 1
    assert await reminder_svc.list_reminders(101) == []
    assert scheduler._failed_attempts == {}


async def test_reminder_delay_minutes_and_local_command_formatting(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    reminder_svc = ReminderService(stage3_session_maker, timezone_name="Europe/Moscow")
    registry = ToolRegistry()
    register_reminder_tools(registry, reminder_svc)

    before = datetime.now(UTC)
    created_raw = await registry.execute(
        "set_reminder",
        json.dumps({"text": "Вытащить пельмени", "delay_minutes": 5}),
        ToolContext(user_id=101),
    )
    created = json.loads(created_raw)
    assert created["status"] == "scheduled"
    assert "+03:00" in created["run_at"]
    scheduled_dt = datetime.fromisoformat(created["run_at"])
    delta_sec = (scheduled_dt.astimezone(UTC) - before).total_seconds()
    assert 295 <= delta_sec <= 310

    await reminder_svc.create_reminder(
        101,
        "Точный звонок",
        run_at="2026-12-06T17:00:45+00:00",
    )
    await task_svc.add_task(
        101,
        "Сдать отчёт",
        deadline="2026-12-06T18:30:00+00:00",
    )

    msg = MagicMock(spec=types.Message)
    msg.from_user = SimpleNamespace(id=101)
    msg.answer = AsyncMock()

    await reminders_command(msg, msg.from_user, reminder_svc)
    reminders_text = msg.answer.await_args.args[0]
    assert "06.12 20:00:45" in reminders_text

    msg.answer.reset_mock()
    await tasks_command(msg, msg.from_user, task_svc)
    tasks_text = msg.answer.await_args.args[0]
    assert "06.12 21:30" in tasks_text


async def test_briefing_service_includes_news_and_manual_command(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    reminder_svc = ReminderService(stage3_session_maker, timezone_name="Europe/Moscow")
    await task_svc.add_task(101, "Проверить деплой", project="Kortex")

    now = datetime.now(UTC)
    real_weather = WeatherIntegration(
        default_city="Moscow", timezone_name="Europe/Moscow"
    )
    real_weather.get_weather = AsyncMock(  # type: ignore[method-assign]
        return_value={
            "status": "ok",
            "city": "Москва",
            "current": {
                "temp_c": -3.0,
                "feels_like_c": -7.5,
                "humidity_pct": 85,
                "wind_ms": 4.2,
                "wind_gusts_ms": 8.0,
                "precipitation_mm": 0.2,
                "weather_code": 71,
                "condition": "небольшой снег",
            },
            "hourly_next_24h": [
                {
                    "time": "09:00",
                    "temp_c": -3.0,
                    "precip_prob_pct": 70,
                    "precipitation_mm": 0.3,
                    "wind_ms": 4.0,
                    "weather_code": 71,
                    "condition": "небольшой снег",
                }
            ],
            "daily": [
                {
                    "date": now.strftime("%Y-%m-%d"),
                    "temp_min_c": -5.0,
                    "temp_max_c": -1.0,
                    "precip_prob_pct": 75,
                    "precipitation_sum_mm": 1.2,
                    "wind_max_ms": 6.0,
                    "weather_code": 71,
                    "condition": "небольшой снег",
                }
            ],
        }
    )
    fake_weather = real_weather
    fake_web = MagicMock()
    fake_web.fetch_news_digest = AsyncMock(
        return_value={
            "world": [
                {
                    "title": "Саммит в Европе",
                    "source": "Коммерсантъ Мир",
                    "url": "https://example.com/w1",
                    "published_at": now.isoformat(),
                    "content": "Итоги переговоров.",
                    "image_url": "https://example.com/w1.jpg",
                }
            ],
            "russia": [
                {
                    "title": "Индекс промышленности вырос",
                    "source": "РБК",
                    "url": "https://example.com/r1",
                    "published_at": now.isoformat(),
                    "content": "Данные за месяц.",
                }
            ],
            "city": [
                {
                    "title": "Изменения маршрутов транспорта в Москве",
                    "source": "Городской портал",
                    "url": "https://example.com/c1",
                    "published_at": now.isoformat(),
                    "content": "График на 7 декабря.",
                }
            ],
        }
    )
    sample_img = io.BytesIO()
    Image.new("RGB", (320, 180), (40, 120, 200)).save(sample_img, format="PNG")
    fake_web.download_images = AsyncMock(
        return_value={"https://example.com/w1.jpg": sample_img.getvalue()}
    )

    llm_payload = json.dumps(
        {
            "world": [
                {
                    "title": "Саммит в Европе",
                    "date": now.strftime("%d.%m"),
                    "summary": "Стороны согласовали итоговое коммюнике и график встреч.",
                    "source": "Коммерсантъ",
                    "url": "https://example.com/w1",
                }
            ],
            "russia": [
                {
                    "title": "Рост промпроизводства",
                    "date": "06.12",
                    "summary": "Показатель прибавил 3% по итогам года.",
                    "source": "РБК",
                    "url": "https://example.com/r1",
                }
            ],
            "city": [
                {
                    "title": "Обновление маршрутов",
                    "date": "06.12",
                    "summary": "Расписание автобусов изменится с 7 декабря.",
                    "source": "Городской портал",
                    "url": "https://example.com/c1",
                }
            ],
        },
        ensure_ascii=False,
    )
    llm = _ToolLLMClient(
        [
            LLMCompletion(content=llm_payload),
            LLMCompletion(content=llm_payload),
        ]
    )

    briefing = BriefingService(
        reminder_service=reminder_svc,
        task_service=task_svc,
        weather_integration=fake_weather,
        web_integration=fake_web,
        llm_client=llm,
        timezone_name="Europe/Moscow",
        default_city="Moscow",
    )

    msg = MagicMock(spec=types.Message)
    msg.from_user = SimpleNamespace(id=101)
    placeholder = MagicMock()
    placeholder.delete = AsyncMock()
    msg.answer = AsyncMock(return_value=placeholder)
    msg.answer_photo = AsyncMock()
    msg.answer_media_group = AsyncMock()

    await briefing_command(msg, msg.from_user, briefing)

    fake_web.fetch_news_digest.assert_awaited_once_with("Москва", enrich=True)
    fake_web.download_images.assert_awaited_once()
    placeholder.delete.assert_awaited_once()
    msg.answer.assert_awaited_once()
    msg.answer_photo.assert_awaited_once()
    ov_file = msg.answer_photo.await_args.kwargs["photo"]
    assert ov_file.filename == "kortex_0_briefing.png"
    with Image.open(io.BytesIO(ov_file.data)) as ov_img:
        assert ov_img.width == 1080
        assert ov_img.height >= 650

    msg.answer_media_group.assert_awaited_once()
    media_list = msg.answer_media_group.await_args.kwargs["media"]
    assert len(media_list) == 3
    assert media_list[0].caption is None
    first_bytes = media_list[0].media.data
    with Image.open(io.BytesIO(first_bytes)) as rendered_page:
        assert rendered_page.width == 1080
        assert rendered_page.height >= 550

    morning_now = datetime(2026, 12, 7, 8, 0, tzinfo=ZoneInfo("Europe/Moscow"))
    pkg = await briefing.build_briefing_package_for_user(101, now=morning_now)
    assert pkg.overview_page is not None
    assert pkg.overview_page[0] == "kortex_0_briefing.png"
    assert len(pkg.pages) == 3
    assert "Погода (Москва)" in pkg.summary_html
    assert "Что надеть:" in pkg.summary_html
    assert "Проверить деплой" in pkg.summary_html
    assert "Утренний брифинг" in pkg.html_fallback
    assert "Погода (Москва)" in pkg.html_fallback
    assert "Проверить деплой" in pkg.html_fallback
    assert "Стороны согласовали итоговое коммюнике" in pkg.html_fallback
    assert "<a href=" not in pkg.html_fallback
    expected_pub = now.astimezone(ZoneInfo("Europe/Moscow")).strftime("%d.%m %H:%M")
    assert expected_pub in pkg.html_fallback

    evening_now = datetime(2026, 12, 7, 20, 0, tzinfo=ZoneInfo("Europe/Moscow"))
    evening_pkg = await briefing.build_briefing_package_for_user(101, now=evening_now)
    assert "Вечерний брифинг" in evening_pkg.summary_html

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_413: Any = httpx.Response(413, request=req)
    err_413 = APIStatusError(
        "Request too large",
        response=resp_413,
        body=None,
    )
    compact_json = json.dumps(
        {
            "world": [
                {
                    "ref": "w1",
                    "title": "Итоги саммита",
                    "date": now.strftime("%d.%m"),
                    "summary": "Лидеры подписали соглашение.",
                    "source": "Коммерсантъ Мир",
                }
            ],
            "russia": [],
            "city": [],
        },
        ensure_ascii=False,
    )
    retry_llm = MagicMock()
    retry_llm.chat_completion = AsyncMock(
        side_effect=[err_413, LLMCompletion(content=compact_json)]
    )
    briefing_retry = BriefingService(
        reminder_service=reminder_svc,
        task_service=task_svc,
        web_integration=fake_web,
        llm_client=retry_llm,
        timezone_name="Europe/Moscow",
        default_city="Moscow",
    )
    curated_retry = await briefing_retry._curate_news_sections(
        now,
        "Москва",
        {
            "world": [
                {
                    "title": "Саммит в Европе",
                    "source": "Коммерсантъ Мир",
                    "url": "https://example.com/very-long-" + "%D1%81" * 20,
                    "published_at": now.isoformat(),
                    "content": "Подробный текст. " * 40,
                    "image_url": "https://example.com/w1.jpg",
                }
            ],
            "russia": [],
            "city": [],
        },
    )
    assert retry_llm.chat_completion.await_count == 2
    first_prompt = retry_llm.chat_completion.await_args_list[0].kwargs["messages"][1][
        "content"
    ]
    assert "[w1]" in first_prompt
    assert "%D1%81" not in first_prompt
    assert curated_retry["world"][0]["image_url"] == "https://example.com/w1.jpg"
    assert curated_retry["world"][0]["date"] == expected_pub

    six_world = [
        {
            "ref": f"w{idx}",
            "title": f"Мировая новость #{idx}",
            "date": now.strftime("%d.%m"),
            "summary": f"Факты по событию {idx}.",
            "source": "Коммерсантъ Мир",
        }
        for idx in range(1, 7)
    ]
    six_llm = MagicMock()
    six_llm.chat_completion = AsyncMock(
        return_value=LLMCompletion(
            content=json.dumps(
                {"world": six_world, "russia": [], "city": []}, ensure_ascii=False
            )
        )
    )
    six_briefing = BriefingService(
        reminder_service=reminder_svc,
        task_service=task_svc,
        web_integration=fake_web,
        llm_client=six_llm,
        timezone_name="Europe/Moscow",
        default_city="Moscow",
    )
    curated_six = await six_briefing._curate_news_sections(
        now,
        "Москва",
        {
            "world": [
                {
                    "title": f"Новость {idx}",
                    "source": "Коммерсантъ Мир",
                    "url": f"https://example.com/w{idx}",
                    "published_at": now.isoformat(),
                    "content": f"Текст {idx}",
                }
                for idx in range(1, 7)
            ],
            "russia": [],
            "city": [],
        },
    )
    assert len(curated_six["world"]) == 6

    partial_llm = MagicMock()
    partial_llm.chat_completion = AsyncMock(
        return_value=LLMCompletion(
            content=json.dumps(
                {
                    "world": [
                        {
                            "ref": "w1",
                            "title": "Мировая новость #1",
                            "date": now.strftime("%d.%m"),
                            "summary": "Факты по миру.",
                            "source": "Коммерсантъ Мир",
                        }
                    ],
                    "russia": [],
                    "city": [],
                },
                ensure_ascii=False,
            )
        )
    )
    partial_briefing = BriefingService(
        reminder_service=reminder_svc,
        task_service=task_svc,
        web_integration=fake_web,
        llm_client=partial_llm,
        timezone_name="Europe/Moscow",
        default_city="Moscow",
    )
    curated_partial = await partial_briefing._curate_news_sections(
        now,
        "Москва",
        {
            "world": [
                {
                    "title": "Мир 1",
                    "source": "Коммерсантъ Мир",
                    "url": "https://example.com/w1",
                    "published_at": now.isoformat(),
                    "content": "Описание 1",
                }
            ],
            "russia": [],
            "city": [
                {
                    "title": "Городское событие дня",
                    "source": "Город ТВ",
                    "url": "https://example.com/c1",
                    "published_at": now.isoformat(),
                    "content": "Подробности городского события.",
                    "image_url": "https://example.com/c1.jpg",
                }
            ],
        },
    )
    assert len(curated_partial["world"]) == 1
    assert curated_partial["world"][0]["title"] == "Мировая новость #1"
    assert len(curated_partial["city"]) == 1
    assert curated_partial["city"][0]["title"] == "Городское событие дня"
    assert curated_partial["city"][0]["image_url"] == "https://example.com/c1.jpg"


async def test_briefing_enforces_user_language_retry_and_rss_fallback(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    reminder_svc = ReminderService(stage3_session_maker, timezone_name="Europe/Moscow")
    now = datetime.now(UTC)
    raw_news = {
        "world": [
            {
                "title": "Саммит в Европе завершён",
                "source": "Коммерсантъ Мир",
                "url": "https://example.com/w1",
                "published_at": now.isoformat(),
                "content": "Участники согласовали итоговый документ.",
            }
        ],
        "russia": [
            {
                "title": "Обмен пленными между РФ и Украиной",
                "source": "Интерфакс",
                "url": "https://example.com/r1",
                "published_at": now.isoformat(),
                "content": "Стороны провели очередной этап обмена.",
            }
        ],
        "city": [],
    }
    english_slop = json.dumps(
        {
            "world": [
                {
                    "ref": "w1",
                    "title": "European summit concludes",
                    "date": now.strftime("%d.%m %H:%M"),
                    "summary": "Participants agreed on the final document.",
                    "source": "Коммерсантъ Мир",
                }
            ],
            "russia": [
                {
                    "ref": "r1",
                    "title": "Prisoner exchange took place",
                    "date": now.strftime("%d.%m %H:%M"),
                    "summary": "The sides completed the next exchange stage.",
                    "source": "Интерфакс",
                }
            ],
            "city": [],
        }
    )
    russian_retry = json.dumps(
        {
            "world": [
                {
                    "ref": "w1",
                    "title": "Завершился саммит в Европе",
                    "date": now.strftime("%d.%m %H:%M"),
                    "summary": "Участники согласовали итоговый документ.",
                    "source": "Коммерсантъ Мир",
                }
            ],
            "russia": [
                {
                    "ref": "r1",
                    "title": "РФ и Украина провели обмен",
                    "date": now.strftime("%d.%m %H:%M"),
                    "summary": "Стороны завершили очередной этап обмена пленными.",
                    "source": "Интерфакс",
                }
            ],
            "city": [],
        },
        ensure_ascii=False,
    )

    retry_llm = MagicMock()
    retry_llm.chat_completion = AsyncMock(
        side_effect=[
            LLMCompletion(content=english_slop),
            LLMCompletion(content=russian_retry),
        ]
    )
    ru_briefing = BriefingService(
        reminder_service=reminder_svc,
        task_service=task_svc,
        llm_client=retry_llm,
        timezone_name="Europe/Moscow",
        default_city="Moscow",
        user_language="ru",
    )
    res_ru = await ru_briefing._curate_news_sections(now, "Москва", raw_news)
    assert retry_llm.chat_completion.await_count == 2
    first_sys = retry_llm.chat_completion.await_args_list[0].kwargs["messages"][0][
        "content"
    ]
    assert "СТРОГО на русском языке" in first_sys
    assert res_ru["russia"][0]["title"] == "РФ и Украина провели обмен"

    stubborn_llm = MagicMock()
    stubborn_llm.chat_completion = AsyncMock(
        side_effect=[
            LLMCompletion(content=english_slop),
            LLMCompletion(content=english_slop),
        ]
    )
    ru_fallback_briefing = BriefingService(
        reminder_service=reminder_svc,
        task_service=task_svc,
        llm_client=stubborn_llm,
        timezone_name="Europe/Moscow",
        default_city="Moscow",
        user_language="ru",
    )
    res_preserved = await ru_fallback_briefing._curate_news_sections(
        now, "Москва", raw_news
    )
    assert res_preserved["world"][0]["title"] == "Саммит в Европе завершён"
    assert res_preserved["russia"][0]["title"] == "Обмен пленными между РФ и Украиной"

    en_llm = MagicMock()
    en_llm.chat_completion = AsyncMock(return_value=LLMCompletion(content=english_slop))
    en_briefing = BriefingService(
        reminder_service=reminder_svc,
        task_service=task_svc,
        llm_client=en_llm,
        timezone_name="Europe/Moscow",
        default_city="Moscow",
        user_language="en",
    )
    res_en = await en_briefing._curate_news_sections(now, "Moscow", raw_news)
    assert en_llm.chat_completion.await_count == 1
    en_sys = en_llm.chat_completion.await_args_list[0].kwargs["messages"][0]["content"]
    assert "strictly in English" in en_sys
    assert res_en["russia"][0]["title"] == "Prisoner exchange took place"


async def test_notes_service_tool_and_command(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    note_svc = NoteService(stage3_session_maker, timezone_name="Europe/Moscow")
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    registry = ToolRegistry()
    register_note_tools(registry, note_svc)
    register_task_tools(registry, task_svc)

    note_schemas = registry.openai_schemas(domains=["notes"])
    assert [s["function"]["name"] for s in note_schemas] == ["manage_notes"]
    assert "NOT actionable to-do tasks" in note_schemas[0]["function"]["description"]

    created_raw = await registry.execute(
        "manage_notes",
        json.dumps(
            {
                "action": "add",
                "title": "Privacy-first счётчик уникальных визитов",
                "content": (
                    "- Считать `HMAC-SHA256(daily_salt, ip + user_agent)` и класть в "
                    "Redis HyperLogLog (`PFADD`) `<visitor_key>` с TTL 24 часа без сохранения IP.\n"
                    "```python\n"
                    'key = hmac.new(salt, ip.encode(), "sha256").hexdigest()\n'
                    "```"
                ),
                "category": "идея",
            },
            ensure_ascii=False,
        ),
        ToolContext(user_id=101),
    )
    created = json.loads(created_raw)
    assert created["status"] == "created"
    note_id = created["id"]
    assert created["title"] == "Privacy-first счётчик уникальных визитов"

    disambig_llm = MagicMock()
    disambig_llm.chat_completion = AsyncMock(
        side_effect=[
            LLMCompletion(content='{"domains": ["notes"], "must_call_tool": true}'),
            LLMCompletion(content="Записал заметку."),
        ]
    )
    assistant = AssistantService(
        llm_client=disambig_llm,
        tool_registry=registry,
        enable_intent_router=True,
    )
    await assistant.generate_reply("запиши эту идею", user_id=101)
    router_prompt = disambig_llm.chat_completion.await_args_list[0].kwargs["messages"][
        0
    ]["content"]
    main_prompt = disambig_llm.chat_completion.await_args_list[1].kwargs["messages"][0][
        "content"
    ]
    assert "выбери notes (НЕ tasks!)" in router_prompt
    assert "НЕ ПУТАЙ" in main_prompt
    assert "manage_notes" in main_prompt
    assert "НЕ переписывай дословно" in main_prompt

    search_res = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps({"action": "list", "query": "HyperLogLog"}),
            ToolContext(user_id=101),
        )
    )
    assert len(search_res["notes"]) == 1
    assert search_res["notes"][0]["id"] == note_id

    updated_res = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps(
                {
                    "action": "update",
                    "note_id": note_id,
                    "category": "бэкенд",
                },
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert updated_res["status"] == "updated"
    assert updated_res["category"] == "бэкенд"

    msg = MagicMock(spec=types.Message)
    msg.from_user = SimpleNamespace(id=101)
    msg.answer = AsyncMock()
    msg.text = "/notes"
    await notes_command(
        msg, msg.from_user, note_svc, parse_note_command_text(msg.text or "")
    )
    list_text = msg.answer.await_args.args[0]
    assert "Privacy-first счётчик уникальных визитов" in list_text
    assert f"#{note_id}" in list_text
    assert "бэкенд" in list_text
    assert "HMAC-SHA256" in list_text
    assert (
        "• Считать <code>HMAC-SHA256(daily_salt, ip + user_agent)</code>" in list_text
    )
    assert "&lt;visitor_key&gt;" in list_text
    assert '<pre><code class="language-python">key = hmac.new' in list_text
    assert "```" not in list_text

    msg.answer.reset_mock()
    msg.text = f"/notes #{note_id}"
    await notes_command(
        msg, msg.from_user, note_svc, parse_note_command_text(msg.text or "")
    )
    assert "Privacy-first счётчик уникальных визитов" in msg.answer.await_args.args[0]

    msg.answer.reset_mock()
    msg.text = "/notes несуществующийзапрос"
    await notes_command(
        msg, msg.from_user, note_svc, parse_note_command_text(msg.text or "")
    )
    assert "не найдено" in msg.answer.await_args.args[0]

    deleted_res = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps({"action": "delete", "note_id": note_id}),
            ToolContext(user_id=101),
        )
    )
    assert deleted_res["status"] == "deleted"

    msg.answer.reset_mock()
    msg.text = "/notes"
    await notes_command(
        msg, msg.from_user, note_svc, parse_note_command_text(msg.text or "")
    )
    assert "пока нет" in msg.answer.await_args.args[0]


async def test_manage_tasks_update_preserves_id_and_updates_fields(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    registry = ToolRegistry()
    register_task_tools(registry, task_svc)

    created = json.loads(
        await registry.execute(
            "manage_tasks",
            json.dumps(
                {
                    "action": "add",
                    "title": "Старое название задачи",
                    "project": "Portfolio",
                    "deadline": "2026-12-20T18:00:00",
                },
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert created["status"] == "created"
    task_id = created["id"]

    no_fields = json.loads(
        await registry.execute(
            "manage_tasks",
            json.dumps({"action": "update", "task_id": task_id}),
            ToolContext(user_id=101),
        )
    )
    assert no_fields["status"] == "error"

    missing = json.loads(
        await registry.execute(
            "manage_tasks",
            json.dumps(
                {
                    "action": "update",
                    "task_id": 999999,
                    "title": "Несуществующая",
                },
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert missing["status"] == "not_found"

    updated_title = json.loads(
        await registry.execute(
            "manage_tasks",
            json.dumps(
                {
                    "action": "update",
                    "task_id": task_id,
                    "title": "Сайт портфолио сделать",
                },
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert updated_title["status"] == "updated"
    assert updated_title["id"] == task_id
    assert updated_title["title"] == "Сайт портфолио сделать"
    assert updated_title["project"] == "Portfolio"

    cleared_meta = json.loads(
        await registry.execute(
            "manage_tasks",
            json.dumps(
                {
                    "action": "update",
                    "task_id": task_id,
                    "project": "",
                    "deadline": "",
                },
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert cleared_meta["status"] == "updated"
    assert cleared_meta["id"] == task_id
    assert cleared_meta["project"] is None
    assert cleared_meta["deadline"] is None

    tasks = await task_svc.list_tasks(101)
    assert len(tasks) == 1
    assert tasks[0].id == task_id
    assert tasks[0].title == "Сайт портфолио сделать"
    assert tasks[0].project is None
    assert tasks[0].deadline is None


async def test_notes_task_linking_filtering_relinking_and_counts(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    note_svc = NoteService(stage3_session_maker, timezone_name="Europe/Moscow")
    registry = ToolRegistry()
    register_task_tools(registry, task_svc)
    register_note_tools(registry, note_svc)

    task_a = await task_svc.add_task(101, "Сделать сайт портфолио", project="Web")
    task_b = await task_svc.add_task(101, "Настроить CI/CD")
    foreign_task = await task_svc.add_task(202, "Чужая задача")

    linked = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps(
                {
                    "action": "add",
                    "title": "Счётчик визитов без IP",
                    "content": "• HMAC-SHA256 с суточной солью",
                    "category": "бэкенд",
                    "task_id": task_a.id,
                },
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert linked["status"] == "created"
    assert linked["task_id"] == task_a.id
    linked_note_id = linked["id"]

    unlinked = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps(
                {
                    "action": "add",
                    "title": "Свободная заметка",
                    "content": "• Без привязки к задаче",
                },
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert unlinked["status"] == "created"
    assert unlinked["task_id"] is None
    unlinked_note_id = unlinked["id"]

    missing_link = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps(
                {
                    "action": "add",
                    "title": "Ошибка",
                    "content": "• Тест",
                    "task_id": 999999,
                },
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert missing_link["status"] == "error"

    foreign_link = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps(
                {
                    "action": "add",
                    "title": "Чужая",
                    "content": "• Тест",
                    "task_id": foreign_task.id,
                },
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert foreign_link["status"] == "error"

    filtered_a = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps({"action": "list", "task_id": task_a.id}),
            ToolContext(user_id=101),
        )
    )
    assert [n["id"] for n in filtered_a["notes"]] == [linked_note_id]

    filtered_unlinked = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps({"action": "list", "task_id": 0}),
            ToolContext(user_id=101),
        )
    )
    assert [n["id"] for n in filtered_unlinked["notes"]] == [unlinked_note_id]

    tasks_payload = json.loads(
        await registry.execute(
            "manage_tasks",
            json.dumps({"action": "list"}),
            ToolContext(user_id=101),
        )
    )
    counts_by_id = {t["id"]: t["notes_count"] for t in tasks_payload["tasks"]}
    assert counts_by_id[task_a.id] == 1
    assert counts_by_id[task_b.id] == 0

    msg = MagicMock(spec=types.Message)
    msg.from_user = SimpleNamespace(id=101)
    msg.answer = AsyncMock()
    await tasks_command(msg, msg.from_user, task_svc)
    tasks_msg = msg.answer.await_args.args[0]
    assert "📝 1 заметка" in tasks_msg
    assert "📝 0 заметок" in tasks_msg

    msg.answer.reset_mock()
    msg.text = f"/notes task #{task_a.id}"
    await notes_command(
        msg, msg.from_user, note_svc, parse_note_command_text(msg.text or "")
    )
    notes_a_msg = msg.answer.await_args.args[0]
    assert f"Заметки по задаче #{task_a.id}" in notes_a_msg
    assert f"задача #{task_a.id}" in notes_a_msg
    assert "Счётчик визитов без IP" in notes_a_msg
    assert "Свободная заметка" not in notes_a_msg

    msg.answer.reset_mock()
    msg.text = f"/notes задача {task_b.id}"
    await notes_command(
        msg, msg.from_user, note_svc, parse_note_command_text(msg.text or "")
    )
    assert (
        f"Заметок по задаче <code>#{task_b.id}</code> пока нет."
        in (msg.answer.await_args.args[0])
    )

    assistant = AssistantService(
        _ToolLLMClient([]),
        task_service=task_svc,
        note_service=note_svc,
    )
    domain_ctx = await assistant._load_domain_context(101, ["notes"])
    assert f"#{task_a.id} [Web] Сделать сайт портфолио (заметок: 1)" in domain_ctx
    assert f"#{task_b.id} Настроить CI/CD (заметок: 0)" in domain_ctx
    assert f"#{linked_note_id} [задача #{task_a.id}] [бэкенд]" in domain_ctx

    relinked = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps(
                {
                    "action": "update",
                    "note_id": linked_note_id,
                    "task_id": task_b.id,
                }
            ),
            ToolContext(user_id=101),
        )
    )
    assert relinked["status"] == "updated"
    assert relinked["task_id"] == task_b.id

    counts_after_relink = await task_svc.count_notes_for_tasks(
        101, [task_a.id, task_b.id]
    )
    assert counts_after_relink.get(task_a.id, 0) == 0
    assert counts_after_relink.get(task_b.id, 0) == 1

    detached = json.loads(
        await registry.execute(
            "manage_notes",
            json.dumps(
                {
                    "action": "update",
                    "note_id": linked_note_id,
                    "unlink_task": True,
                }
            ),
            ToolContext(user_id=101),
        )
    )
    assert detached["status"] == "updated"
    assert detached["task_id"] is None
    assert (await task_svc.count_notes_for_tasks(101, [task_b.id])).get(
        task_b.id, 0
    ) == 0

    await note_svc.update_note(
        101, linked_note_id, task_id=task_b.id, update_task_id=True
    )
    assert await task_svc.delete_task(101, task_b.id) is True
    surviving_note = await note_svc.get_note(101, linked_note_id)
    assert surviving_note is not None
    assert surviving_note.task_id is None


async def test_manage_tasks_batch_add_complete_and_delete_eight_tasks(
    stage3_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    task_svc = TaskService(stage3_session_maker, timezone_name="Europe/Moscow")
    registry = ToolRegistry()
    register_task_tools(registry, task_svc)

    titles = [f"Задача #{i}" for i in range(1, 9)]
    created = json.loads(
        await registry.execute(
            "manage_tasks",
            json.dumps(
                {"action": "add", "titles": titles, "project": "Kortex"},
                ensure_ascii=False,
            ),
            ToolContext(user_id=101),
        )
    )
    assert created["status"] == "created"
    assert created["count"] == 8
    assert len(created["tasks"]) == 8
    all_ids = [item["id"] for item in created["tasks"]]
    assert len(set(all_ids)) == 8

    stored = await task_svc.list_tasks(101)
    assert len(stored) == 8

    first_four = all_ids[:4]
    completed = json.loads(
        await registry.execute(
            "manage_tasks",
            json.dumps({"action": "complete", "task_ids": [*first_four, 999999]}),
            ToolContext(user_id=101),
        )
    )
    assert completed["status"] == "completed"
    assert completed["completed_ids"] == first_four
    assert completed["not_found_ids"] == [999999]
    assert len(await task_svc.list_tasks(101, status="pending")) == 4

    last_four = all_ids[4:]
    deleted = json.loads(
        await registry.execute(
            "manage_tasks",
            json.dumps({"action": "delete", "task_ids": last_four}),
            ToolContext(user_id=101),
        )
    )
    assert deleted["status"] == "deleted"
    assert deleted["deleted_ids"] == last_four
    assert deleted["not_found_ids"] == []
    assert await task_svc.list_tasks(101, status="pending") == []


async def test_has_user_and_note_query_filters() -> None:
    user_filter = HasUserFilter()
    msg_without_user = MagicMock(spec=types.Message)
    msg_without_user.from_user = None
    assert await user_filter(msg_without_user) is False

    msg_with_user = MagicMock(spec=types.Message)
    msg_with_user.from_user = SimpleNamespace(id=101)
    assert await user_filter(msg_with_user) == {"user": msg_with_user.from_user}

    note_filter = NoteQueryFilter()
    for raw_text, expected in (
        ("/notes", ("all", None, None, None)),
        ("/notes task #12", ("task", 12, None, None)),
        ("/notes задача 7", ("task", 7, None, None)),
        ("/notes #42", ("id", None, 42, None)),
        ("/notes 5", ("id", None, 5, None)),
        ("/notes архитектура", ("search", None, None, "архитектура")),
    ):
        msg = MagicMock(spec=types.Message)
        msg.text = raw_text
        injected = await note_filter(msg)
        q = injected["note_query"]
        assert (q.kind, q.task_id, q.note_id, q.query) == expected
