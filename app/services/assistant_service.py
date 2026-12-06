from __future__ import annotations

import json
import logging
from datetime import datetime, tzinfo
from typing import Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.schemas.assistant import AssistantReply, LLMCompletion

logger = logging.getLogger(__name__)

_WEEKDAYS_RU = (
    "понедельник",
    "вторник",
    "среда",
    "четверг",
    "пятница",
    "суббота",
    "воскресенье",
)


class LLMClientProtocol(Protocol):
    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
    ) -> LLMCompletion: ...

    async def transcribe_audio(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        language: str = "ru",
    ) -> str: ...


class AssistantService:
    def __init__(
        self,
        llm_client: LLMClientProtocol,
        timezone_name: str = "Europe/Moscow",
        max_tool_iterations: int = 8,
    ) -> None:
        self._llm = llm_client
        self._timezone_name = timezone_name
        self._tz = self._resolve_timezone(timezone_name)
        self._max_tool_iterations = max(1, max_tool_iterations)

    @staticmethod
    def _resolve_timezone(timezone_name: str) -> tzinfo | None:
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            logger.warning("Unknown timezone '%s', falling back to UTC", timezone_name)
            return None

    def _build_system_prompt(self) -> str:
        now = datetime.now(self._tz)
        weekday = _WEEKDAYS_RU[now.weekday()]
        return (
            "Ты личный ИИ-ассистент Kortex. Отвечай кратко, по делу и без воды.\n"
            f"Текущие дата и время ({self._timezone_name}): "
            f"{now.strftime('%Y-%m-%d %H:%M')} ({weekday})."
        )

    async def generate_reply(self, user_text: str) -> AssistantReply:
        cleaned = user_text.strip()
        if not cleaned:
            return AssistantReply(text="Пришли текстовый запрос или голосовое.")

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": cleaned},
        ]

        tool_calls_used = 0
        for _ in range(self._max_tool_iterations):
            completion = await self._llm.chat_completion(messages=messages)
            if not completion.tool_calls:
                reply_text = (completion.content or "").strip()
                return AssistantReply(
                    text=reply_text or "Модель вернула пустой ответ.",
                    tool_calls_used=tool_calls_used,
                )

            messages.append(completion.raw_message)
            for call in completion.tool_calls:
                tool_calls_used += 1
                logger.info("Tool requested before registry setup: %s", call.name)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(
                            {
                                "status": "unavailable",
                                "error": f"Tool '{call.name}' is not configured yet.",
                            },
                            ensure_ascii=False,
                        ),
                    }
                )

        return AssistantReply(
            text="Превышен лимит шагов обработки запроса. Попробуй переформулировать.",
            tool_calls_used=tool_calls_used,
        )

    async def handle_voice(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
    ) -> AssistantReply:
        transcribed = await self._llm.transcribe_audio(
            audio_bytes=audio_bytes,
            filename=filename,
        )
        if not transcribed:
            return AssistantReply(
                text="Не удалось распознать речь в голосовом сообщении.",
                transcribed_text="",
            )

        reply = await self.generate_reply(transcribed)
        return reply.model_copy(update={"transcribed_text": transcribed})
