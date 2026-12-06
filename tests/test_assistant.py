from __future__ import annotations

import io
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from aiogram import Bot, types
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from openai import BadRequestError
from pydantic import BaseModel, Field

from app.routers.chat import handle_text_message, handle_voice_message
from app.routers.common import help_command, start_command
from app.schemas.assistant import LLMCompletion, ToolCallInfo, UserContext
from app.services.assistant_service import AssistantService
from app.tools.registry import ToolContext, ToolRegistry
from app.utils.telegram import answer_long, markdown_to_telegram_html, split_message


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
        model_override: str | None = None,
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
    service = AssistantService(
        fake_llm,
        timezone_name="Europe/Moscow",
        default_city="Санкт-Петербург",
    )
    user_ctx = UserContext(
        user_id=101,
        full_name="Максим",
        username="chabupelik",
        language_code="ru",
        chat_type="private",
    )

    reply = await service.generate_reply("Привет", user_context=user_ctx)
    assert reply.text == "Привет! Чем помочь?"
    assert reply.tool_calls_used == 0
    system_prompt = fake_llm.calls[0][0]["content"]
    assert "Europe/Moscow" in system_prompt
    assert "Санкт-Петербург" in system_prompt
    assert "Максим, @chabupelik, tg_id=101, lang=ru" in system_prompt
    assert "загружено 0 из макс. 12" in system_prompt
    assert fake_llm.calls[0][1]["content"] == "Привет"

    fake_llm.completions = [LLMCompletion(content="Записал задачу.")]
    voice_reply = await service.handle_voice(
        b"fake-ogg-bytes",
        user_context=user_ctx,
    )
    assert voice_reply.transcribed_text == "напомни проверить сервер"
    assert voice_reply.text == "Записал задачу."
    assert "голосовое сообщение" in fake_llm.calls[1][0]["content"]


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


def test_markdown_to_telegram_html_formatting_and_escaping() -> None:
    raw = (
        "### Итоги\n"
        "- **Анализ**: `my_snake_case` и a < b & C++\n"
        "*Курсив* и [ссылка](https://example.com)\n"
        "```python\n"
        "x = 1 < 2\n"
        "```"
    )
    rendered = markdown_to_telegram_html(raw)
    assert "<b>Итоги</b>" in rendered
    assert (
        "• <b>Анализ</b>: <code>my_snake_case</code> и a &lt; b &amp; C++" in rendered
    )
    assert "<i>Курсив</i>" in rendered
    assert '<a href="https://example.com">ссылка</a>' in rendered
    assert '<pre><code class="language-python">x = 1 &lt; 2</code></pre>' in rendered


async def test_answer_long_falls_back_on_telegram_bad_request() -> None:
    msg = MagicMock(spec=types.Message)
    msg.answer = AsyncMock(
        side_effect=[
            TelegramBadRequest(method=MagicMock(), message="can't parse entities"),
            None,
        ]
    )

    await answer_long(msg, "**Привет**")
    assert msg.answer.await_count == 2
    assert msg.answer.await_args_list[0].kwargs == {"parse_mode": ParseMode.HTML}
    assert msg.answer.await_args_list[1].args == ("**Привет**",)
    assert msg.answer.await_args_list[1].kwargs == {"parse_mode": None}


async def test_routers_commands_and_chat() -> None:
    fake_llm = FakeLLMClient()
    service = AssistantService(fake_llm)

    msg = MagicMock(spec=types.Message)
    msg.answer = AsyncMock()
    msg.from_user = SimpleNamespace(
        id=101,
        full_name="Максим",
        username="chabupelik",
        language_code="ru",
    )
    msg.chat = SimpleNamespace(type="private")
    msg.reply_to_message = SimpleNamespace(text="Старое сообщение", caption=None)
    msg.text = "Привет"
    msg.voice = None

    await start_command(msg)
    assert "Kortex" in msg.answer.await_args.args[0]

    await help_command(msg)
    assert "голосовой диалог" in msg.answer.await_args.args[0]

    msg.answer.reset_mock()
    await handle_text_message(msg, service)
    msg.answer.assert_awaited_once_with(
        "Привет! Чем помочь?", parse_mode=ParseMode.HTML
    )
    sent_system = fake_llm.calls[0][0]["content"]
    sent_user = fake_llm.calls[0][1]["content"]
    assert "Максим" in sent_system
    assert "Старое сообщение" in sent_user
    assert "Привет" in sent_user

    fake_llm.completions = [LLMCompletion(content="Принял голосовое.")]
    bot = MagicMock(spec=Bot)

    async def fake_download(file: Any, destination: io.BytesIO) -> io.BytesIO:
        destination.write(b"ogg-audio")
        destination.seek(0)
        return destination

    bot.download = AsyncMock(side_effect=fake_download)

    voice_msg = MagicMock(spec=types.Message)
    voice_msg.bot = bot
    voice_msg.from_user = SimpleNamespace(id=101)
    voice_msg.voice = SimpleNamespace(file_id="voice-1")
    voice_msg.answer = AsyncMock()

    await handle_voice_message(voice_msg, service)
    sent_text = voice_msg.answer.await_args.args[0]
    assert "🎙 напомни проверить сервер" in sent_text
    assert "Принял голосовое." in sent_text


def _make_bad_request(message: str) -> BadRequestError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp: Any = httpx.Response(400, request=req, json={"error": {"message": message}})
    return BadRequestError(message, response=resp, body={"error": {"message": message}})


class _BadRequestLLMClient:
    def __init__(self, outcomes: list[LLMCompletion | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        model_override: str | None = None,
    ) -> LLMCompletion:
        self.calls.append({"messages": messages, "tools": tools})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        language: str = "ru",
    ) -> str:
        return ""


async def test_assistant_recovers_from_tool_validation_bad_request() -> None:
    class _SearchArgs(BaseModel):
        query: str = Field(description="Query")

    registry = ToolRegistry()

    async def _search_handler(ctx: ToolContext, args: _SearchArgs) -> dict[str, Any]:
        _ = ctx
        return {"found": f"ДР 23 октября ({args.query})"}

    registry.register("search_memory", "Search memory", _SearchArgs, _search_handler)

    err = _make_bad_request(
        "tool call validation failed: attempted to call tool 'search_query' which was not in request.tools"
    )
    llm_retry = _BadRequestLLMClient(
        [
            err,
            LLMCompletion(
                tool_calls=[
                    ToolCallInfo(
                        id="c1",
                        name="search_memory",
                        arguments='{"query": "день рождения"}',
                    )
                ],
                raw_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "search_memory",
                                "arguments": '{"query": "день рождения"}',
                            },
                        }
                    ],
                },
            ),
            LLMCompletion(content="У тебя ДР 23 октября."),
        ]
    )
    assistant = AssistantService(llm_retry, tool_registry=registry)
    reply = await assistant.generate_reply("Когда у меня др?", user_id=101)
    assert reply.text == "У тебя ДР 23 октября."
    assert reply.tool_calls_used == 1
    assert "search_memory" in llm_retry.calls[1]["messages"][-1]["content"]
    assert llm_retry.calls[1]["messages"][-1]["role"] == "user"

    llm_fallback = _BadRequestLLMClient(
        [
            LLMCompletion(
                tool_calls=[
                    ToolCallInfo(
                        id="c1",
                        name="search_memory",
                        arguments='{"query": "др"}',
                    )
                ],
                raw_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "search_memory",
                                "arguments": '{"query": "др"}',
                            },
                        }
                    ],
                },
            ),
            err,
            err,
            LLMCompletion(content="Отвечаю без инструментов: ДР 23 октября."),
        ]
    )
    assistant_fb = AssistantService(llm_fallback, tool_registry=registry)
    fb_reply = await assistant_fb.generate_reply("Когда у меня др?", user_id=101)
    assert "Отвечаю без инструментов" in fb_reply.text
    last_call = llm_fallback.calls[-1]
    assert last_call["tools"] is None
    assert all(m["role"] != "tool" for m in last_call["messages"])
    assert "ДР 23 октября" in last_call["messages"][0]["content"]

    llm_non_tool = _BadRequestLLMClient([_make_bad_request("invalid image payload")])
    assistant_err = AssistantService(llm_non_tool, tool_registry=registry)
    with pytest.raises(BadRequestError):
        await assistant_err.generate_reply("Привет", user_id=101)
