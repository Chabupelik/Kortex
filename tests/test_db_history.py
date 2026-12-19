from __future__ import annotations

from collections.abc import AsyncGenerator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram import types
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.models import Base
from app.repositories import ChatMessageRepository
from app.routers.chat import handle_text_message
from app.routers.common import clear_command
from app.schemas.assistant import LLMCompletion
from app.services.assistant_service import AssistantService
from app.services.chat_service import ChatService


class _StubLLMClient:
    def __init__(self) -> None:
        self.completions: list[LLMCompletion] = []
        self.calls: list[list[dict[str, Any]]] = []

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        model_override: str | None = None,
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        _ = (tools, temperature, model_override, tool_choice, response_format)
        self.calls.append(messages)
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
async def db_session_maker() -> AsyncGenerator[async_sessionmaker[AsyncSession], None]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda sync_conn: Base.metadata.create_all(
                sync_conn,
                tables=[Base.metadata.tables["chat_messages"]],
            )
        )

    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    yield session_maker
    await engine.dispose()


def test_metadata_registers_all_core_tables() -> None:
    assert {"chat_messages", "memories", "notes", "tasks", "reminders"}.issubset(
        Base.metadata.tables.keys()
    )


async def test_chat_message_repository_crud_and_ordering(
    db_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    async with db_session_maker() as session:
        repo = ChatMessageRepository(session)
        await repo.add_message(101, "user", "первое")
        await repo.add_message(101, "assistant", "второе")
        await repo.add_message(202, "user", "чужое")
        await repo.add_message(101, "user", "третье")
        await session.commit()

    async with db_session_maker() as session:
        repo = ChatMessageRepository(session)
        recent = await repo.get_recent_messages(101, limit=2)
        assert [(m.role, m.content) for m in recent] == [
            ("assistant", "второе"),
            ("user", "третье"),
        ]

        deleted = await repo.clear_history(101)
        await session.commit()
        assert deleted == 3
        assert await repo.get_recent_messages(101, limit=10) == []
        assert len(await repo.get_recent_messages(202, limit=10)) == 1


async def test_assistant_service_persists_and_trims_history_with_short_tx(
    db_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    fake_llm = _StubLLMClient()
    fake_llm.completions = [
        LLMCompletion(content="Запомнил число 42."),
        LLMCompletion(content="Ты назвал 42."),
    ]
    service = AssistantService(
        fake_llm,
        history_limit=10,
        history_max_chars=100,
        session_maker=db_session_maker,
    )

    await service.generate_reply("Запомни 42", user_id=101)
    await service.generate_reply("Какое число?", user_id=101)

    second_prompt_messages = fake_llm.calls[1]
    assert [m["role"] for m in second_prompt_messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert second_prompt_messages[1]["content"] == "Запомни 42"
    assert second_prompt_messages[2]["content"] == "Запомнил число 42."
    assert second_prompt_messages[3]["content"] == "Какое число?"

    async with db_session_maker() as session:
        repo = ChatMessageRepository(session)
        await repo.add_message(101, "user", "x" * 95)
        await session.commit()

    fake_llm.completions = [LLMCompletion(content="Ок")]
    await service.generate_reply("Проверка бюджета", user_id=101)
    third_prompt_messages = fake_llm.calls[2]
    assert [m["role"] for m in third_prompt_messages] == ["system", "user", "user"]
    assert third_prompt_messages[1]["content"] == "x" * 95


async def test_chat_and_clear_command_with_short_sessions(
    db_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    fake_llm = _StubLLMClient()
    fake_llm.completions = [LLMCompletion(content="Ответ с историей")]
    service = AssistantService(fake_llm, session_maker=db_session_maker)

    msg = MagicMock(spec=types.Message)
    msg.from_user = SimpleNamespace(id=101)
    msg.text = "Привет, запомни это"
    msg.answer = AsyncMock()

    await handle_text_message(msg, msg.from_user, ChatService(service))
    msg.answer.assert_awaited_once()

    clear_msg = MagicMock(spec=types.Message)
    clear_msg.from_user = SimpleNamespace(id=101)
    clear_msg.answer = AsyncMock()

    await clear_command(clear_msg, clear_msg.from_user, service)
    assert "удалено сообщений: <b>2</b>" in clear_msg.answer.await_args.args[0]


async def test_extra_context_truncated_in_persisted_history(
    db_session_maker: async_sessionmaker[AsyncSession],
) -> None:
    fake_llm = _StubLLMClient()
    fake_llm.completions = [
        LLMCompletion(content="Разобрал."),
        LLMCompletion(content="Отвечаю."),
    ]
    service = AssistantService(
        fake_llm,
        history_limit=10,
        history_max_chars=6000,
        session_maker=db_session_maker,
    )

    huge_extra = "[Пересланные сообщения]:\n" + ("длинное сообщение " * 60)
    await service.generate_reply(
        "Что думаешь?",
        user_id=101,
        extra_context=huge_extra,
    )
    assert huge_extra in fake_llm.calls[0][-1]["content"]

    await service.generate_reply("А что по задачам?", user_id=101)
    replayed_user = fake_llm.calls[1][1]["content"]
    assert len(replayed_user) < len(huge_extra)
    assert "[Контекст:" in replayed_user
    assert "Что думаешь?" in replayed_user
