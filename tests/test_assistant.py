from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from aiogram import Bot, types

from app.routers.chat import handle_text_message, handle_voice_message
from app.routers.common import help_command, start_command
from app.schemas.assistant import LLMCompletion, ToolCallInfo
from app.services.assistant_service import AssistantService
from app.utils.telegram import split_message


class FakeLLMClient:
    def __init__(self) -> None:
        self.completions: list[LLMCompletion] = [
            LLMCompletion(content="Привет! Чем помочь?")
        ]
        self.calls: list[list[dict[str, Any]]] = []
        self.transcript = "напомни проверить сервер"

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
    ) -> LLMCompletion:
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
        return self.transcript


async def test_assistant_service_text_and_voice() -> None:
    fake_llm = FakeLLMClient()
    service = AssistantService(fake_llm, timezone_name="Europe/Moscow")

    reply = await service.generate_reply("Привет")
    assert reply.text == "Привет! Чем помочь?"
    assert reply.tool_calls_used == 0
    assert "Europe/Moscow" in fake_llm.calls[0][0]["content"]
    assert fake_llm.calls[0][1]["content"] == "Привет"

    fake_llm.completions = [LLMCompletion(content="Записал задачу.")]
    voice_reply = await service.handle_voice(b"fake-ogg-bytes")
    assert voice_reply.transcribed_text == "напомни проверить сервер"
    assert voice_reply.text == "Записал задачу."


async def test_assistant_service_tool_loop_limit() -> None:
    fake_llm = FakeLLMClient()
    fake_llm.completions = [
        LLMCompletion(
            tool_calls=[ToolCallInfo(id="c1", name="unknown_tool", arguments="{}")],
            raw_message={"role": "assistant", "content": None},
        )
        for _ in range(5)
    ]
    service = AssistantService(fake_llm, max_tool_iterations=2)

    reply = await service.generate_reply("Сделай что-нибудь")
    assert reply.tool_calls_used == 2
    assert "Превышен лимит шагов" in reply.text


def test_split_message_respects_max_length() -> None:
    long_text = ("строка текста для проверки\n" * 300).strip()
    chunks = split_message(long_text, max_length=100)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


async def test_routers_commands_and_chat() -> None:
    fake_llm = FakeLLMClient()
    service = AssistantService(fake_llm)

    msg = MagicMock(spec=types.Message)
    msg.answer = AsyncMock()
    msg.text = "Привет"
    msg.voice = None

    await start_command(msg)
    assert "Kortex" in msg.answer.await_args.args[0]

    await help_command(msg)
    assert "Голосовые" in msg.answer.await_args.args[0]

    msg.answer.reset_mock()
    await handle_text_message(msg, service)
    msg.answer.assert_awaited_once_with("Привет! Чем помочь?", parse_mode=None)

    # Voice handler
    fake_llm.completions = [LLMCompletion(content="Принял голосовое.")]
    bot = MagicMock(spec=Bot)

    async def fake_download(file: Any, destination: io.BytesIO) -> io.BytesIO:
        destination.write(b"ogg-audio")
        destination.seek(0)
        return destination

    bot.download = AsyncMock(side_effect=fake_download)

    voice_msg = MagicMock(spec=types.Message)
    voice_msg.bot = bot
    voice_msg.voice = SimpleNamespace(file_id="voice-1")
    voice_msg.answer = AsyncMock()

    await handle_voice_message(voice_msg, service)
    sent_text = voice_msg.answer.await_args.args[0]
    assert "🎙 напомни проверить сервер" in sent_text
    assert "Принял голосовое." in sent_text
