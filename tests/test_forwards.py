from __future__ import annotations

import asyncio
import io
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

from aiogram import Bot, types
from aiogram.enums import ParseMode

from app.routers.callbacks import (
    analyze_forwarded_callback,
    cancel_forwarded_callback,
)
from app.routers.chat import handle_forwarded_message, handle_text_message
from app.schemas.assistant import LLMCompletion
from app.services.assistant_service import AssistantService
from app.services.chat_service import ChatService
from app.services.forward_buffer_service import ForwardBufferService, ForwardedItem


class _StubLLM:
    def __init__(self) -> None:
        self.calls: list[list[dict[str, Any]]] = []
        self.reply = "Краткий разбор готов."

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
        return LLMCompletion(content=self.reply)

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        language: str = "ru",
    ) -> str:
        return "голосовое из пересылки"


def test_forward_origin_formatting() -> None:
    svc = ForwardBufferService(timezone_name="Europe/Moscow")
    dt = datetime(2026, 12, 6, 11, 20, tzinfo=UTC)

    user_origin = types.MessageOriginUser(
        date=dt,
        sender_user=types.User(
            id=1, is_bot=False, first_name="Иван", username="ivan_dev"
        ),
    )
    hidden_origin = types.MessageOriginHiddenUser(
        date=dt,
        sender_user_name="Скрытый Автор",
    )
    channel_origin = types.MessageOriginChannel(
        date=dt,
        chat=types.Chat(id=-1001, type="channel", title="Новости"),
        message_id=42,
        author_signature="Редактор",
    )

    assert svc.format_origin(
        cast(types.Message, SimpleNamespace(forward_origin=user_origin))
    ) == ("Иван (@ivan_dev)", "06.12 14:20")
    assert svc.format_origin(
        cast(types.Message, SimpleNamespace(forward_origin=hidden_origin))
    ) == ("Скрытый Автор", "06.12 14:20")
    assert svc.format_origin(
        cast(types.Message, SimpleNamespace(forward_origin=channel_origin))
    ) == ("Новости / Редактор", "06.12 14:20")


async def test_forwarded_burst_prompts_once_and_attaches_to_followup() -> None:
    llm = _StubLLM()
    service = AssistantService(llm)
    buffer = ForwardBufferService(debounce_seconds=0.02)

    bot = MagicMock(spec=Bot)
    bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=777))
    bot.edit_message_text = AsyncMock()
    bot.edit_message_reply_markup = AsyncMock()

    for idx in range(1, 7):
        fwd = MagicMock(spec=types.Message)
        fwd.from_user = SimpleNamespace(id=101)
        fwd.chat = SimpleNamespace(id=101)
        fwd.bot = bot
        fwd.forward_origin = types.MessageOriginHiddenUser(
            date=datetime(2026, 12, 6, 11, 0, tzinfo=UTC),
            sender_user_name="Алиса",
        )
        fwd.text = f"Сообщение #{idx}"
        fwd.caption = None
        fwd.voice = None
        fwd.photo = None
        fwd.document = None
        fwd.video = None
        fwd.video_note = None
        fwd.sticker = None
        await handle_forwarded_message(
            fwd, fwd.from_user, ChatService(service, forward_buffer=buffer)
        )

    await asyncio.sleep(0.06)

    bot.send_message.assert_awaited_once()
    sent_text = bot.send_message.await_args.kwargs["text"]
    assert "6</b> пересланных сообщений" in sent_text
    assert bot.send_message.await_args.kwargs["reply_markup"] is not None

    followup = MagicMock(spec=types.Message)
    followup.from_user = SimpleNamespace(
        id=101, full_name="Максим", username=None, language_code="ru"
    )
    followup.chat = SimpleNamespace(id=101, type="private")
    followup.bot = bot
    followup.reply_to_message = None
    followup.text = "Что она хотела сказать?"
    followup.answer = AsyncMock()

    await handle_text_message(
        followup, followup.from_user, ChatService(service, forward_buffer=buffer)
    )

    bot.edit_message_reply_markup.assert_awaited_once_with(
        chat_id=101,
        message_id=777,
        reply_markup=None,
    )
    user_prompt = llm.calls[0][-1]["content"]
    assert "[Пересланные сообщения]:" in user_prompt
    assert "Сообщение #1" in user_prompt
    assert "Сообщение #6" in user_prompt
    assert "Что она хотела сказать?" in user_prompt
    followup.answer.assert_awaited_once_with(
        "Краткий разбор готов.", parse_mode=ParseMode.HTML
    )
    await buffer.stop()


async def test_forwarded_callbacks_analyze_and_cancel() -> None:
    llm = _StubLLM()
    service = AssistantService(llm)
    buffer = ForwardBufferService(debounce_seconds=0.02)

    buffer.enqueue(
        user_id=101,
        chat_id=101,
        item=ForwardedItem(sender="Иван", sent_at="06.12 14:00", text="Текст 1"),
        on_ready=AsyncMock(),
    )
    await asyncio.sleep(0.05)

    prompt_msg = MagicMock(spec=types.Message)
    prompt_msg.chat = SimpleNamespace(id=101, type="private")
    prompt_msg.bot = None
    prompt_msg.edit_text = AsyncMock()
    prompt_msg.edit_reply_markup = AsyncMock()
    prompt_msg.answer = AsyncMock()

    analyze_call = MagicMock(spec=types.CallbackQuery)
    analyze_call.from_user = SimpleNamespace(
        id=101, full_name="Максим", username=None, language_code="ru"
    )
    analyze_call.message = prompt_msg
    analyze_call.answer = AsyncMock()

    chat_svc = ChatService(service, forward_buffer=buffer)
    await analyze_forwarded_callback(analyze_call, chat_svc)
    analyze_call.answer.assert_awaited_once_with("Разбираю...")
    prompt_msg.edit_text.assert_awaited_once()
    assert "[Пересланные сообщения]:" in llm.calls[0][-1]["content"]
    prompt_msg.answer.assert_awaited_once_with(
        "Краткий разбор готов.", parse_mode=ParseMode.HTML
    )

    buffer.enqueue(
        user_id=101,
        chat_id=101,
        item=ForwardedItem(sender="Иван", sent_at=None, text="Текст 2"),
        on_ready=AsyncMock(),
    )
    cancel_call = MagicMock(spec=types.CallbackQuery)
    cancel_call.from_user = SimpleNamespace(id=101)
    cancel_call.message = prompt_msg
    cancel_call.answer = AsyncMock()
    prompt_msg.edit_text.reset_mock()

    await cancel_forwarded_callback(cancel_call, chat_svc)
    assert buffer.pop_pending(101) is None
    cancel_call.answer.assert_awaited_once_with("Сброшено")
    prompt_msg.edit_text.assert_awaited_once_with(
        "Пересланные сообщения сброшены.", reply_markup=None
    )
    await buffer.stop()


async def test_forwarded_photo_attached_to_multimodal_prompt() -> None:
    llm = _StubLLM()
    service = AssistantService(llm)
    buffer = ForwardBufferService(debounce_seconds=0.02)

    bot = MagicMock(spec=Bot)

    async def _dl(file: Any, destination: io.BytesIO) -> io.BytesIO:
        destination.write(b"fake-screenshot")
        destination.seek(0)
        return destination

    bot.download = AsyncMock(side_effect=_dl)
    bot.send_message = AsyncMock(return_value=SimpleNamespace(message_id=888))
    bot.edit_message_reply_markup = AsyncMock()

    fwd_photo = MagicMock(spec=types.Message)
    fwd_photo.from_user = SimpleNamespace(id=101)
    fwd_photo.chat = SimpleNamespace(id=101)
    fwd_photo.bot = bot
    fwd_photo.forward_origin = types.MessageOriginHiddenUser(
        date=datetime(2026, 12, 6, 14, 0, tzinfo=UTC),
        sender_user_name="Аня",
    )
    fwd_photo.text = None
    fwd_photo.caption = None
    fwd_photo.voice = None
    fwd_photo.document = None
    fwd_photo.video = None
    fwd_photo.video_note = None
    fwd_photo.sticker = None
    fwd_photo.photo = [SimpleNamespace(file_id="scr-1", file_size=256)]

    await handle_forwarded_message(
        fwd_photo, fwd_photo.from_user, ChatService(service, forward_buffer=buffer)
    )
    await asyncio.sleep(0.05)

    followup = MagicMock(spec=types.Message)
    followup.from_user = SimpleNamespace(
        id=101, full_name="Максим", username=None, language_code="ru"
    )
    followup.chat = SimpleNamespace(id=101, type="private")
    followup.bot = bot
    followup.reply_to_message = None
    followup.text = "Что там на скриншоте?"
    followup.answer = AsyncMock()

    await handle_text_message(
        followup, followup.from_user, ChatService(service, forward_buffer=buffer)
    )

    sent_content = llm.calls[0][-1]["content"]
    assert isinstance(sent_content, list)
    assert "Приложенное фото/скриншот" in sent_content[0]["text"]
    assert sent_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    await buffer.stop()
