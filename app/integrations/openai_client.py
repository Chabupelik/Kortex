from __future__ import annotations

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from openai import (
    AsyncOpenAI,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)

from app.core.config import Settings
from app.schemas.assistant import LLMCompletion, ToolCallInfo

logger = logging.getLogger(__name__)

_T = TypeVar("_T")


def _parse_retry_after_seconds(exc: RateLimitError) -> float:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        raw_sec = headers.get("retry-after")
        if raw_sec is not None:
            try:
                return max(5.0, float(raw_sec))
            except ValueError:
                pass
        raw_ms = headers.get("retry-after-ms")
        if raw_ms is not None:
            try:
                return max(5.0, float(raw_ms) / 1000.0)
            except ValueError:
                pass
    return 60.0


class OpenAIClient:
    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._chat_model = settings.openai_model
        self._whisper_model = settings.openai_whisper_model
        if client is not None:
            self._clients = [client]
        else:
            keys = settings.openai_api_keys_list or ["missing-api-key"]
            sdk_retries = 0 if len(keys) > 1 else 2
            self._clients = [
                AsyncOpenAI(
                    api_key=key,
                    base_url=settings.openai_base_url or None,
                    timeout=60.0,
                    max_retries=sdk_retries,
                )
                for key in keys
            ]
        self._cooldown_until: list[float] = [0.0] * len(self._clients)
        self._active_idx = 0

    def _select_indices(self) -> list[int]:
        total = len(self._clients)
        if total == 1:
            return [0]
        now = time.monotonic()
        order = [(self._active_idx + offset) % total for offset in range(total)]
        ready = [idx for idx in order if self._cooldown_until[idx] <= now]
        if ready:
            return ready
        soonest = min(range(total), key=lambda idx: self._cooldown_until[idx])
        return [soonest]

    async def _run_with_failover(
        self,
        operation: Callable[[AsyncOpenAI], Awaitable[_T]],
    ) -> _T:
        candidates = self._select_indices()
        total = len(self._clients)
        last_exc: Exception | None = None

        for idx in candidates:
            try:
                result = await operation(self._clients[idx])
            except RateLimitError as exc:
                delay = _parse_retry_after_seconds(exc)
                self._cooldown_until[idx] = time.monotonic() + delay
                self._active_idx = (idx + 1) % total
                last_exc = exc
                logger.warning(
                    "LLM API key #%d/%d rate-limited (cooldown %.1fs), rotating",
                    idx + 1,
                    total,
                    delay,
                )
                continue
            except (AuthenticationError, PermissionDeniedError) as exc:
                self._cooldown_until[idx] = time.monotonic() + 3600.0
                self._active_idx = (idx + 1) % total
                last_exc = exc
                logger.warning(
                    "LLM API key #%d/%d rejected (%s), rotating",
                    idx + 1,
                    total,
                    exc,
                )
                continue

            self._active_idx = idx
            self._cooldown_until[idx] = 0.0
            return result

        assert last_exc is not None
        raise last_exc

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        model_override: str | None = None,
        tool_choice: str | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCompletion:
        kwargs: dict[str, Any] = {
            "model": model_override or self._chat_model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        if response_format is not None:
            kwargs["response_format"] = response_format

        response = await self._run_with_failover(
            lambda client: client.chat.completions.create(**kwargs)
        )
        message = response.choices[0].message

        tool_calls = [
            ToolCallInfo(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments,
            )
            for call in (message.tool_calls or [])
        ]
        raw_message: dict[str, Any] = {"role": "assistant"}
        if message.content is not None:
            raw_message["content"] = message.content
        if message.tool_calls:
            raw_message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in message.tool_calls
            ]

        return LLMCompletion(
            content=message.content,
            tool_calls=tool_calls,
            raw_message=raw_message,
        )

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        language: str = "ru",
    ) -> str:
        transcript = await self._run_with_failover(
            lambda client: client.audio.transcriptions.create(
                model=self._whisper_model,
                file=(filename, audio_bytes),
                language=language,
            )
        )
        return (transcript.text or "").strip()

    async def close(self) -> None:
        for client in self._clients:
            await client.close()
