from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI

from app.core.config import Settings
from app.schemas.assistant import LLMCompletion, ToolCallInfo


class OpenAIClient:
    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._chat_model = settings.openai_model
        self._whisper_model = settings.openai_whisper_model
        self._client = client or AsyncOpenAI(
            api_key=settings.openai_api_key or "missing-api-key",
            base_url=settings.openai_base_url or None,
            timeout=60.0,
        )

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

        response = await self._client.chat.completions.create(**kwargs)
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
        transcript = await self._client.audio.transcriptions.create(
            model=self._whisper_model,
            file=(filename, audio_bytes),
            language=language,
        )
        return (transcript.text or "").strip()

    async def close(self) -> None:
        await self._client.close()
