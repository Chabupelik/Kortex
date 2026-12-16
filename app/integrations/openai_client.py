from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from openai import (
    AsyncOpenAI,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)

from app.core.config import Settings, normalize_user_language
from app.schemas.assistant import LLMCompletion, ToolCallInfo

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE
)
_QWEN_FUNC_RE = re.compile(
    r"<function=([a-zA-Z0-9_.-]+)\s*>([\s\S]*?)</function>",
    re.IGNORECASE,
)
_QWEN_PARAM_RE = re.compile(
    r"<parameter=([a-zA-Z0-9_.-]+)\s*>([\s\S]*?)</parameter>",
    re.IGNORECASE,
)


def _coerce_param_value(raw_val: str, schema_type: str | None) -> Any:
    val = raw_val.strip()
    if schema_type == "integer":
        try:
            return int(val)
        except ValueError:
            return val
    if schema_type == "number":
        try:
            return float(val)
        except ValueError:
            return val
    if schema_type == "boolean":
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    if schema_type in {"array", "object"}:
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def _extract_text_tool_calls(
    content: str,
    tools: list[dict[str, Any]] | None,
) -> tuple[str, list[ToolCallInfo]]:
    if not content or not tools or "<tool_call" not in content.lower():
        return content, []

    schema_map: dict[str, dict[str, str]] = {}
    for schema in tools:
        fn = schema.get("function")
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        params = fn.get("parameters") or {}
        props = params.get("properties") if isinstance(params, dict) else {}
        prop_types: dict[str, str] = {}
        if isinstance(props, dict):
            for k, spec in props.items():
                if (
                    isinstance(k, str)
                    and isinstance(spec, dict)
                    and isinstance(spec.get("type"), str)
                ):
                    prop_types[k] = spec["type"]
        schema_map[name] = prop_types

    parsed_calls: list[ToolCallInfo] = []
    idx = 0
    for block_match in _TOOL_CALL_BLOCK_RE.finditer(content):
        inner = block_match.group(1).strip()
        fn_match = _QWEN_FUNC_RE.search(inner)
        if fn_match:
            fn_name = fn_match.group(1).strip()
            if fn_name in schema_map:
                prop_types = schema_map[fn_name]
                args: dict[str, Any] = {}
                for p_match in _QWEN_PARAM_RE.finditer(fn_match.group(2)):
                    p_key = p_match.group(1).strip()
                    p_val = p_match.group(2)
                    args[p_key] = _coerce_param_value(p_val, prop_types.get(p_key))
                idx += 1
                parsed_calls.append(
                    ToolCallInfo(
                        id=f"call_parsed_{idx}",
                        name=fn_name,
                        arguments=json.dumps(args, ensure_ascii=False),
                    )
                )
            continue

        try:
            payload = json.loads(inner)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        fn_name = str(payload.get("name") or "").strip()
        if fn_name not in schema_map:
            continue
        raw_args = payload.get("arguments")
        if raw_args is None:
            raw_args = payload.get("parameters", {})
        if isinstance(raw_args, str):
            args_json = raw_args
        elif isinstance(raw_args, dict):
            args_json = json.dumps(raw_args, ensure_ascii=False)
        else:
            args_json = "{}"
        idx += 1
        parsed_calls.append(
            ToolCallInfo(
                id=f"call_parsed_{idx}",
                name=fn_name,
                arguments=args_json,
            )
        )

    cleaned = _TOOL_CALL_BLOCK_RE.sub("", content)
    cleaned = _THINK_BLOCK_RE.sub("", cleaned).strip()
    return cleaned, parsed_calls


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
        self._default_language = normalize_user_language(settings.user_language)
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
            "max_completion_tokens": 8192,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        if response_format is not None:
            kwargs["response_format"] = response_format

        response = await self._run_with_failover(
            lambda client: client.chat.completions.create(**kwargs)
        )
        choice = response.choices[0]
        if getattr(choice, "finish_reason", None) == "length":
            logger.warning(
                "LLM completion truncated (finish_reason=length, model=%s)",
                kwargs["model"],
            )
        message = choice.message

        msg_content: str | None = message.content
        tool_calls = [
            ToolCallInfo(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments,
            )
            for call in (message.tool_calls or [])
        ]
        if not tool_calls and msg_content and tools:
            cleaned_text, fallback_calls = _extract_text_tool_calls(msg_content, tools)
            if fallback_calls:
                tool_calls = fallback_calls
                msg_content = cleaned_text or None
                logger.info(
                    "Recovered %d XML/text tool call(s) from model content",
                    len(tool_calls),
                )

        raw_message: dict[str, Any] = {"role": "assistant"}
        if msg_content is not None:
            raw_message["content"] = msg_content
        if tool_calls:
            raw_message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments,
                    },
                }
                for call in tool_calls
            ]

        return LLMCompletion(
            content=msg_content,
            tool_calls=tool_calls,
            raw_message=raw_message,
        )

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        language: str | None = None,
    ) -> str:
        target_language = normalize_user_language(language or self._default_language)
        transcript = await self._run_with_failover(
            lambda client: client.audio.transcriptions.create(
                model=self._whisper_model,
                file=(filename, audio_bytes),
                language=target_language,
            )
        )
        return (transcript.text or "").strip()

    async def close(self) -> None:
        for client in self._clients:
            await client.close()
