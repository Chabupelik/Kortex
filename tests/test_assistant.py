from __future__ import annotations

import base64
import io
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from aiogram import Bot, types
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from openai import AuthenticationError, BadRequestError, RateLimitError
from PIL import Image
from pydantic import BaseModel, Field

from app.core.config import Settings
from app.integrations.openai_client import OpenAIClient
from app.routers.chat import handle_text_message, handle_voice_message
from app.routers.common import help_command, start_command
from app.schemas.assistant import LLMCompletion, ToolCallInfo, UserContext
from app.services.assistant_service import (
    AssistantService,
    _parse_router_decision,
    _prepare_image_for_llm,
)
from app.services.chat_service import ChatService
from app.tools.registry import ToolContext, ToolRegistry
from app.utils.telegram import (
    answer_long,
    format_rate_limit_message,
    markdown_to_telegram_html,
    split_message,
)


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
    chat_svc = ChatService(service)
    await handle_text_message(msg, msg.from_user, chat_svc)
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

    await handle_voice_message(voice_msg, voice_msg.from_user, chat_svc)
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
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "temperature": temperature,
                "model_override": model_override,
                "tool_choice": tool_choice,
                "response_format": response_format,
            }
        )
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


async def test_intent_router_narrows_domains_forces_required_and_falls_back() -> None:
    assert _parse_router_decision(
        '<think>нужна задача</think>\n{"domains": ["tasks", "unknown"], "must_call_tool": true}',
        ["memory", "tasks", "web"],
    ) == (["tasks"], True)
    assert _parse_router_decision(
        '{"domains": ["unknown"], "must_call_tool": true}',
        ["memory", "tasks"],
    ) == (None, False)
    assert _parse_router_decision("not json", ["memory", "tasks"]) == (None, False)

    class _DummyArgs(BaseModel):
        value: str = Field(description="val")

    registry = ToolRegistry()

    async def _mem_handler(ctx: ToolContext, args: _DummyArgs) -> dict[str, Any]:
        _ = ctx
        return {"saved": args.value}

    async def _task_handler(ctx: ToolContext, args: _DummyArgs) -> dict[str, Any]:
        _ = ctx
        return {"deleted": args.value}

    registry.register(
        "save_memory", "Save memory", _DummyArgs, _mem_handler, domain="memory"
    )
    registry.register(
        "manage_tasks", "Manage tasks", _DummyArgs, _task_handler, domain="tasks"
    )

    assert registry.domains() == ["memory", "tasks"]
    assert len(registry.openai_schemas(domains=["tasks"])) == 1

    llm_chat = _BadRequestLLMClient(
        [
            LLMCompletion(content='{"domains": [], "must_call_tool": false}'),
            LLMCompletion(content="Привет!"),
        ]
    )
    svc_chat = AssistantService(
        llm_chat, tool_registry=registry, enable_intent_router=True
    )
    chat_reply = await svc_chat.generate_reply("Привет!", user_id=101)
    assert chat_reply.text == "Привет!"
    assert llm_chat.calls[0]["response_format"] == {"type": "json_object"}
    assert llm_chat.calls[1]["tools"] is None

    llm_tasks = _BadRequestLLMClient(
        [
            LLMCompletion(content='{"domains": ["tasks"], "must_call_tool": true}'),
            LLMCompletion(
                tool_calls=[
                    ToolCallInfo(
                        id="t1",
                        name="manage_tasks",
                        arguments='{"value": "2"}',
                    )
                ],
                raw_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "t1",
                            "type": "function",
                            "function": {
                                "name": "manage_tasks",
                                "arguments": '{"value": "2"}',
                            },
                        }
                    ],
                },
            ),
            LLMCompletion(content="Удалил задачу #2."),
        ]
    )
    svc_tasks = AssistantService(
        llm_tasks,
        tool_registry=registry,
        enable_intent_router=True,
        router_model="fast-router",
    )
    task_reply = await svc_tasks.generate_reply("удали вторую", user_id=101)
    assert task_reply.text == "Удалил задачу #2."
    assert task_reply.tool_calls_used == 1
    assert llm_tasks.calls[0]["model_override"] == "fast-router"
    assert len(llm_tasks.calls[1]["tools"]) == 1
    assert llm_tasks.calls[1]["tools"][0]["function"]["name"] == "manage_tasks"
    assert llm_tasks.calls[1]["tool_choice"] == "required"
    assert llm_tasks.calls[2]["tool_choice"] is None

    llm_req_fallback = _BadRequestLLMClient(
        [
            LLMCompletion(content='{"domains": ["memory"], "must_call_tool": true}'),
            _make_bad_request("Tool choice is required, but model did not call a tool"),
            LLMCompletion(content="Ответил текстом после auto."),
        ]
    )
    svc_req_fb = AssistantService(
        llm_req_fallback, tool_registry=registry, enable_intent_router=True
    )
    req_fb_reply = await svc_req_fb.generate_reply("Просто спросил", user_id=101)
    assert req_fb_reply.text == "Ответил текстом после auto."
    assert llm_req_fallback.calls[1]["tool_choice"] == "required"
    assert llm_req_fallback.calls[2]["tool_choice"] == "auto"

    llm_router_err = _BadRequestLLMClient(
        [
            RuntimeError("router unavailable"),
            LLMCompletion(content="Обычный ответ со всеми тулами."),
        ]
    )
    svc_router_err = AssistantService(
        llm_router_err, tool_registry=registry, enable_intent_router=True
    )
    err_reply = await svc_router_err.generate_reply("Привет", user_id=101)
    assert err_reply.text == "Обычный ответ со всеми тулами."
    assert len(llm_router_err.calls[1]["tools"]) == 2


def _make_rate_limit_error(
    message: str = "Rate limit reached. Please try again in 11m54.096s.",
    retry_after: str | None = "20",
) -> RateLimitError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    resp: Any = httpx.Response(
        429, request=req, headers=headers, json={"error": {"message": message}}
    )
    return RateLimitError(message, response=resp, body={"error": {"message": message}})


def _make_auth_error() -> AuthenticationError:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp: Any = httpx.Response(401, request=req, json={"error": {"message": "bad key"}})
    return AuthenticationError(
        "bad key", response=resp, body={"error": {"message": "bad key"}}
    )


async def test_openai_client_rotates_keys_sticky_on_429_and_401() -> None:
    cfg = Settings(openai_api_key="gsk_key1, gsk_key2, gsk_key3")
    oc = OpenAIClient(cfg)

    client1 = MagicMock()
    client2 = MagicMock()
    client3 = MagicMock()

    ok_chat = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Ответ со 2-го ключа", tool_calls=[])
            )
        ]
    )
    ok_audio = SimpleNamespace(text="Привет с 3-го ключа")

    client1.chat.completions.create = AsyncMock(side_effect=_make_rate_limit_error())
    client2.chat.completions.create = AsyncMock(
        side_effect=[ok_chat, _make_auth_error()]
    )
    client3.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Ответ с 3-го ключа", tool_calls=[])
                )
            ]
        )
    )
    client3.audio.transcriptions.create = AsyncMock(return_value=ok_audio)

    client1.close = AsyncMock()
    client2.close = AsyncMock()
    client3.close = AsyncMock()

    oc._clients = [client1, client2, client3]

    res1 = await oc.chat_completion([{"role": "user", "content": "Привет"}])
    assert res1.content == "Ответ со 2-го ключа"
    client1.chat.completions.create.assert_awaited_once()
    client2.chat.completions.create.assert_awaited_once()
    assert (
        client2.chat.completions.create.await_args_list[0].kwargs[
            "max_completion_tokens"
        ]
        == 8192
    )

    res2 = await oc.chat_completion([{"role": "user", "content": "Ещё раз"}])
    assert res2.content == "Ответ с 3-го ключа"
    assert client1.chat.completions.create.await_count == 1
    assert client2.chat.completions.create.await_count == 2
    assert client3.chat.completions.create.await_count == 1

    transcript = await oc.transcribe_audio(b"ogg")
    assert transcript == "Привет с 3-го ключа"

    client3.chat.completions.create = AsyncMock(side_effect=_make_rate_limit_error())
    client1.chat.completions.create = AsyncMock(side_effect=_make_rate_limit_error())
    oc._cooldown_until = [1e9, 1e9, 1e9]
    with pytest.raises(RateLimitError):
        await oc.chat_completion([{"role": "user", "content": "Нет живых"}])

    await oc.close()
    client1.close.assert_awaited_once()
    client2.close.assert_awaited_once()
    client3.close.assert_awaited_once()


async def test_rate_limit_fast_fail_in_router_and_user_message() -> None:
    rate_err = _make_rate_limit_error("Please try again in 11m54.096s.")
    assert format_rate_limit_message(rate_err) == (
        "Лимит запросов или токенов API (429). Попробуй через 11m54s."
    )

    class _DummyArgs(BaseModel):
        value: str = Field(description="val")

    registry = ToolRegistry()

    async def _noop(ctx: ToolContext, args: _DummyArgs) -> dict[str, Any]:
        _ = (ctx, args)
        return {"ok": True}

    registry.register("save_memory", "Save", _DummyArgs, _noop, domain="memory")

    llm_same_model = _BadRequestLLMClient([rate_err])
    svc_same = AssistantService(
        llm_same_model, tool_registry=registry, enable_intent_router=True
    )
    with pytest.raises(RateLimitError):
        await svc_same.generate_reply("Привет", user_id=101)
    assert len(llm_same_model.calls) == 1

    msg = MagicMock(spec=types.Message)
    msg.answer = AsyncMock()
    msg.from_user = SimpleNamespace(
        id=101, full_name="Максим", username=None, language_code="ru"
    )
    msg.chat = SimpleNamespace(type="private")
    msg.reply_to_message = None
    msg.text = "Привет"
    llm_handler = _BadRequestLLMClient([rate_err])
    svc_handler = AssistantService(llm_handler)
    await handle_text_message(msg, msg.from_user, ChatService(svc_handler))
    msg.answer.assert_awaited_once_with(
        "Лимит запросов или токенов API (429). Попробуй через 11m54s.",
        parse_mode=None,
    )


async def test_casual_banter_uses_livelier_temperature_and_anti_apology_prompt() -> (
    None
):
    class _DummyToolArgs(BaseModel):
        query: str = Field(description="Query")

    registry = ToolRegistry()

    async def _noop(ctx: ToolContext, args: _DummyToolArgs) -> dict[str, Any]:
        _ = (ctx, args)
        return {"ok": True}

    registry.register("web_search", "Search", _DummyToolArgs, _noop, domain="web")

    llm = _BadRequestLLMClient(
        [
            LLMCompletion(content='{"domains": [], "must_call_tool": false}'),
            LLMCompletion(content="Да ладно, 18 в профиле — ещё не пенсия."),
        ]
    )
    svc = AssistantService(llm, tool_registry=registry, enable_intent_router=True)
    reply = await svc.generate_reply(
        "че ж ты так",
        user_id=101,
        extra_context='[Пересланные сообщения]:\n1. [XO-XO]: "Ей 18", звучит по-старперски',
    )

    assert "18" in reply.text
    assert llm.calls[1]["tools"] is None
    assert llm.calls[1]["temperature"] == 0.65
    system_prompt = llm.calls[1]["messages"][0]["content"]
    assert "рофлит" in system_prompt
    assert "search_news" in system_prompt


async def test_xml_tool_call_recovery_and_history_sanitization() -> None:
    xml_reply = (
        "<think>нужно открыть ссылку</think>\n"
        "<tool_call>\n"
        "<function=fetch_url>\n"
        "<parameter=url>\n"
        "https://github.com/example/project\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    mock_client = MagicMock()
    mock_client.chat = MagicMock()
    mock_client.chat.completions = MagicMock()
    mock_client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=xml_reply, tool_calls=None)
                )
            ]
        )
    )

    class _FetchArgs(BaseModel):
        url: str = Field(description="URL")

    registry = ToolRegistry()
    seen_urls: list[str] = []

    async def _fetch(ctx: ToolContext, args: _FetchArgs) -> dict[str, Any]:
        _ = ctx
        seen_urls.append(args.url)
        return {"url": args.url, "content": "README проекта"}

    registry.register("fetch_url", "Fetch URL", _FetchArgs, _fetch, domain="web")
    tools = registry.openai_schemas()

    oc = OpenAIClient(Settings(openai_api_key="k1"), client=mock_client)
    parsed_completion = await oc.chat_completion(
        [{"role": "user", "content": "Глянь проект"}],
        tools=tools,
    )
    assert len(parsed_completion.tool_calls) == 1
    assert parsed_completion.tool_calls[0].name == "fetch_url"
    assert (
        '"https://github.com/example/project"'
        in parsed_completion.tool_calls[0].arguments
    )
    assert "<tool_call" not in (parsed_completion.content or "")

    history_repo = MagicMock()
    history_repo.get_recent_messages = AsyncMock(
        return_value=[
            SimpleNamespace(role="user", content="глянь"),
            SimpleNamespace(role="assistant", content=xml_reply),
        ]
    )
    history_repo.add_message = AsyncMock()

    escalate_llm = _BadRequestLLMClient(
        [
            LLMCompletion(content='{"domains": [], "must_call_tool": false}'),
            LLMCompletion(content=xml_reply),
            LLMCompletion(
                tool_calls=[
                    ToolCallInfo(
                        id="c1",
                        name="fetch_url",
                        arguments='{"url": "https://github.com/example/project"}',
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
                                "name": "fetch_url",
                                "arguments": '{"url": "https://github.com/example/project"}',
                            },
                        }
                    ],
                },
            ),
            LLMCompletion(content="Репо выглядит солидно."),
        ]
    )
    svc = AssistantService(
        escalate_llm, tool_registry=registry, enable_intent_router=True
    )
    res = await svc.generate_reply(
        "Ещё раз глянь", user_id=101, history_repo=history_repo
    )
    assert res.text == "Репо выглядит солидно."
    assert seen_urls == ["https://github.com/example/project"]
    assert all(
        "<tool_call" not in str(m.get("content", ""))
        for call in escalate_llm.calls
        for m in call["messages"]
    )
    saved_assistant = history_repo.add_message.await_args_list[-1].args[2]
    assert "<tool_call" not in saved_assistant
    assert "Автопамять" in escalate_llm.calls[0]["messages"][0]["content"]
    assert "ТИХО вызывай save_memory" in escalate_llm.calls[1]["messages"][0]["content"]


async def test_photo_turn_uses_intent_router_compacts_image_and_injects_domain_context() -> (
    None
):
    assert _prepare_image_for_llm(b"fake-bytes", "image/jpeg") == (
        b"fake-bytes",
        "image/jpeg",
    )

    large_buf = io.BytesIO()
    Image.new("RGB", (1600, 1200), (24, 90, 180)).save(large_buf, format="PNG")
    oversized_png = large_buf.getvalue()

    compact_bytes, compact_mime = _prepare_image_for_llm(oversized_png, "image/png")
    assert compact_mime == "image/jpeg"
    with Image.open(io.BytesIO(compact_bytes)) as compact_img:
        assert max(compact_img.size) <= 1024

    class _DummyArgs(BaseModel):
        value: str = Field(description="val")

    registry = ToolRegistry()

    async def _noop(ctx: ToolContext, args: _DummyArgs) -> dict[str, Any]:
        _ = (ctx, args)
        return {"status": "ok"}

    registry.register("manage_tasks", "Manage tasks", _DummyArgs, _noop, domain="tasks")
    registry.register("manage_notes", "Manage notes", _DummyArgs, _noop, domain="notes")
    registry.register("web_search", "Search web", _DummyArgs, _noop, domain="web")

    stub_tasks = MagicMock()
    stub_tasks.list_tasks = AsyncMock(
        return_value=[
            SimpleNamespace(
                id=14,
                project="Portfolio",
                title="Сайт портфолио сделать. Длинное старое описание",
            )
        ]
    )
    stub_tasks.count_notes_for_tasks = AsyncMock(return_value={})
    stub_notes = MagicMock()
    stub_notes.list_notes = AsyncMock(return_value=[])

    llm = _BadRequestLLMClient(
        [
            LLMCompletion(
                content='{"domains": ["tasks", "notes"], "must_call_tool": true}'
            ),
            LLMCompletion(content="Обновил #14 и записал заметку."),
        ]
    )
    service = AssistantService(
        llm,
        tool_registry=registry,
        enable_intent_router=True,
        router_model="fast-router",
        task_service=stub_tasks,
        note_service=stub_notes,
    )

    reply = await service.handle_image(
        oversized_png,
        mime_type="image/png",
        caption="переделай задачу #14 и сохрани скрин в заметку",
        user_id=101,
    )
    assert reply.text == "Обновил #14 и записал заметку."

    router_call = llm.calls[0]
    assert router_call["model_override"] == "fast-router"
    router_user_text = router_call["messages"][-1]["content"]
    assert "Приложено изображений: 1" in router_user_text
    assert "image_url" not in str(router_call["messages"])

    main_call = llm.calls[1]
    tool_names = [t["function"]["name"] for t in main_call["tools"]]
    assert tool_names == ["manage_tasks", "manage_notes"]
    main_system = main_call["messages"][0]["content"]
    assert "#14 [Portfolio]" in main_system
    assert "Сохранённые заметки: пусто" in main_system

    image_part = main_call["messages"][-1]["content"][1]
    image_url: str = image_part["image_url"]["url"]
    assert image_url.startswith("data:image/jpeg;base64,")
    decoded = base64.b64decode(image_url.split(",", 1)[1])
    with Image.open(io.BytesIO(decoded)) as sent_img:
        assert max(sent_img.size) <= 1024


async def test_vision_turn_hands_off_to_text_model_or_summarizes_on_post_tool_429() -> (
    None
):
    class _NoteArgs(BaseModel):
        title: str = Field(description="Title")

    registry = ToolRegistry()

    async def _add_note(ctx: ToolContext, args: _NoteArgs) -> dict[str, Any]:
        _ = ctx
        return {"status": "created", "id": 3, "title": args.title}

    registry.register(
        "manage_notes", "Manage notes", _NoteArgs, _add_note, domain="notes"
    )

    tool_call_completion = LLMCompletion(
        tool_calls=[
            ToolCallInfo(
                id="n1",
                name="manage_notes",
                arguments='{"title": "Визиты без IP"}',
            )
        ],
        raw_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "n1",
                    "type": "function",
                    "function": {
                        "name": "manage_notes",
                        "arguments": '{"title": "Визиты без IP"}',
                    },
                }
            ],
        },
    )

    llm_handoff = _BadRequestLLMClient(
        [
            tool_call_completion,
            _make_rate_limit_error("vision rate limit"),
            LLMCompletion(content="Готово, сохранил заметку #3."),
        ]
    )
    svc_handoff = AssistantService(
        llm_handoff,
        tool_registry=registry,
        vision_model="vision-m",
    )
    reply_a = await svc_handoff.handle_image(
        b"fake-bytes",
        mime_type="image/jpeg",
        caption="сохрани в заметки",
        user_id=101,
    )
    assert reply_a.text == "Готово, сохранил заметку #3."
    assert reply_a.tool_calls_used == 1
    assert llm_handoff.calls[0]["model_override"] == "vision-m"
    assert llm_handoff.calls[1]["model_override"] == "vision-m"
    handoff_call = llm_handoff.calls[2]
    assert handoff_call["model_override"] is None
    assert handoff_call["tools"] is None
    assert "image_url" not in str(handoff_call["messages"])

    llm_both_429 = _BadRequestLLMClient(
        [
            tool_call_completion,
            _make_rate_limit_error("vision rate limit"),
            _make_rate_limit_error("text rate limit"),
        ]
    )
    svc_both_429 = AssistantService(
        llm_both_429,
        tool_registry=registry,
        vision_model="vision-m",
    )
    reply_b = await svc_both_429.handle_image(
        b"fake-bytes",
        mime_type="image/jpeg",
        caption="сохрани в заметки",
        user_id=101,
    )
    assert reply_b.tool_calls_used == 1
    assert "#3" in reply_b.text
    assert "Визиты без IP" in reply_b.text
    assert "уже выполнены" in reply_b.text


async def test_assistant_expands_routed_tools_and_recovers_from_tool_choice_none_400() -> (
    None
):
    class _TaskArgs(BaseModel):
        title: str = Field(description="Task title")

    class _NoteArgs(BaseModel):
        content: str = Field(description="Note text")

    registry = ToolRegistry()

    async def _task_handler(ctx: ToolContext, args: _TaskArgs) -> dict[str, Any]:
        _ = (ctx, args)
        return {"status": "added"}

    async def _note_handler(ctx: ToolContext, args: _NoteArgs) -> dict[str, Any]:
        _ = ctx
        return {"status": "saved", "id": 7, "title": args.content}

    registry.register(
        "manage_tasks", "Manage tasks", _TaskArgs, _task_handler, domain="tasks"
    )
    registry.register(
        "manage_notes", "Manage notes", _NoteArgs, _note_handler, domain="notes"
    )

    note_tool_call = LLMCompletion(
        tool_calls=[
            ToolCallInfo(
                id="call_note",
                name="manage_notes",
                arguments='{"content": "Заметка про видео"}',
            )
        ],
        raw_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_note",
                    "type": "function",
                    "function": {
                        "name": "manage_notes",
                        "arguments": '{"content": "Заметка про видео"}',
                    },
                }
            ],
        },
    )
    llm_expand = _BadRequestLLMClient(
        [
            LLMCompletion(content='{"domains": ["tasks"], "must_call_tool": true}'),
            _make_bad_request(
                "Tool call validation failed: attempted to call tool 'manage_notes' which was not in request.tools"
            ),
            note_tool_call,
            LLMCompletion(content="Сохранил в заметки #7."),
        ]
    )
    assistant_expand = AssistantService(
        llm_expand,
        tool_registry=registry,
        enable_intent_router=True,
    )
    reply_a = await assistant_expand.generate_reply(
        "запиши идею в заметки", user_id=101
    )
    assert reply_a.text == "Сохранил в заметки #7."
    assert reply_a.tool_calls_used == 1
    assert {s["function"]["name"] for s in llm_expand.calls[2]["tools"]} == {
        "manage_tasks",
        "manage_notes",
    }
    assert {s["function"]["name"] for s in llm_expand.calls[3]["tools"]} == {
        "manage_tasks",
        "manage_notes",
    }

    llm_tool_choice_none = _BadRequestLLMClient(
        [
            _make_bad_request(
                "attempted to call tool 'unknown_tool' which was not in request.tools"
            ),
            _make_bad_request(
                "attempted to call tool 'unknown_tool' which was not in request.tools"
            ),
            _make_bad_request("Tool choice is none, but model called a tool"),
        ]
    )
    assistant_b = AssistantService(llm_tool_choice_none, tool_registry=registry)
    reply_b = await assistant_b.generate_reply("сделай что-нибудь", user_id=101)
    assert "Не удалось выполнить действие" in reply_b.text
    assert llm_tool_choice_none.calls[-1]["tools"] is None


async def test_assistant_step_limit_preserves_completed_tools_summary() -> None:
    class _TaskArgs(BaseModel):
        title: str = Field(description="Task title")

    registry = ToolRegistry()
    counter = {"n": 0}

    async def _add_task(ctx: ToolContext, args: _TaskArgs) -> dict[str, Any]:
        _ = ctx
        counter["n"] += 1
        return {"status": "created", "id": counter["n"], "title": args.title}

    registry.register(
        "manage_tasks", "Manage tasks", _TaskArgs, _add_task, domain="tasks"
    )

    loop_llm = _BadRequestLLMClient(
        [
            LLMCompletion(
                tool_calls=[
                    ToolCallInfo(
                        id=f"c{i}",
                        name="manage_tasks",
                        arguments=f'{{"title": "Задача {i}"}}',
                    )
                ],
                raw_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"c{i}",
                            "type": "function",
                            "function": {
                                "name": "manage_tasks",
                                "arguments": f'{{"title": "Задача {i}"}}',
                            },
                        }
                    ],
                },
            )
            for i in range(1, 4)
        ]
    )
    service = AssistantService(
        loop_llm,
        tool_registry=registry,
        max_tool_iterations=2,
    )
    reply = await service.generate_reply("добавь задачи", user_id=101)
    assert reply.tool_calls_used == 2
    assert "Превышен лимит шагов" in reply.text
    assert "Задача 1" in reply.text
    assert "Задача 2" in reply.text
    assert "действия выше уже выполнены" in reply.text
