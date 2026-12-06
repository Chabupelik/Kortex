from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime, tzinfo
from typing import Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.schemas.assistant import AssistantReply, LLMCompletion, UserContext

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
    """Minimal contract required from an LLM & transcription integration."""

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


class HistoryMessageProtocol(Protocol):
    """Structural contract for stored dialog messages."""

    @property
    def role(self) -> str: ...

    @property
    def content(self) -> str: ...


class ChatHistoryProtocol(Protocol):
    """Repository contract for short-term user dialog history."""

    async def get_recent_messages(
        self,
        user_id: int,
        limit: int = 12,
    ) -> Sequence[HistoryMessageProtocol]: ...

    async def add_message(
        self,
        user_id: int,
        role: str,
        content: str,
    ) -> Any: ...

    async def clear_history(self, user_id: int) -> int: ...


class AssistantService:
    """Core AI assistant orchestration (system prompt, history, tool loop, voice)."""

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        timezone_name: str = "Europe/Moscow",
        default_city: str = "Moscow",
        max_tool_iterations: int = 8,
        history_limit: int = 12,
        history_max_chars: int = 6000,
    ) -> None:
        self._llm = llm_client
        self._timezone_name = timezone_name
        self._default_city = default_city
        self._tz = self._resolve_timezone(timezone_name)
        self._max_tool_iterations = max(1, max_tool_iterations)
        self._history_limit = max(0, history_limit)
        self._history_max_chars = max(0, history_max_chars)

    @staticmethod
    def _resolve_timezone(timezone_name: str) -> tzinfo | None:
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            logger.warning("Unknown timezone '%s', falling back to UTC", timezone_name)
            return None

    def _build_system_prompt(
        self,
        user_context: UserContext | None = None,
        loaded_history_count: int = 0,
    ) -> str:
        now = datetime.now(self._tz)
        weekday = _WEEKDAYS_RU[now.weekday()]

        lines = [
            "Ты Kortex — личный ИИ-ассистент.",
            (
                "Тон: общайся на «ты», живо и естественно, как умный собеседник, "
                "без канцелярита и дежурных фраз вроде «Чем могу помочь?»."
            ),
            (
                "Стиль: по умолчанию отвечай максимально кратко — если хватает «Да/Нет» "
                "или 1–2 предложений, не пиши простыню. В серьёзных вопросах "
                "(медицина, код, право, расчёты, разборы) переходи на чёткий, "
                "точный и структурный ответ без домыслов."
            ),
            (
                "Честность: если чего-то не знаешь или нужный инструмент не "
                "подключён — говори прямо, не выдумывай."
            ),
            (
                f"Сейчас ({self._timezone_name}): "
                f"{now.strftime('%Y-%m-%d %H:%M')} ({weekday})."
            ),
            f"Город по умолчанию: {self._default_city}.",
        ]

        if user_context is not None:
            identity_parts: list[str] = []
            if user_context.full_name:
                identity_parts.append(user_context.full_name)
            if user_context.username:
                identity_parts.append(f"@{user_context.username}")
            identity_parts.append(f"tg_id={user_context.user_id}")
            if user_context.language_code:
                identity_parts.append(f"lang={user_context.language_code}")
            lines.append(f"Пользователь: {', '.join(identity_parts)}.")

            if user_context.chat_type and user_context.chat_type != "private":
                lines.append(f"Чат: {user_context.chat_type}.")
            if user_context.input_mode == "voice":
                lines.append(
                    "Ввод: голосовое сообщение (учитывай возможные опечатки распознавания речи)."
                )

        if self._history_limit > 0:
            lines.append(
                f"Память диалога: загружено {loaded_history_count} "
                f"из макс. {self._history_limit} последних сообщений."
            )

        return "\n".join(lines)

    def _trim_history(
        self,
        history: Sequence[HistoryMessageProtocol],
    ) -> list[dict[str, str]]:
        if not history or self._history_max_chars <= 0:
            return []

        selected: list[dict[str, str]] = []
        total_chars = 0
        for item in reversed(history):
            if item.role not in {"user", "assistant"} or not item.content:
                continue
            item_len = len(item.content)
            if total_chars + item_len > self._history_max_chars:
                break
            selected.append({"role": item.role, "content": item.content})
            total_chars += item_len

        selected.reverse()
        return selected

    async def generate_reply(
        self,
        user_text: str,
        *,
        user_id: int | None = None,
        history_repo: ChatHistoryProtocol | None = None,
        user_context: UserContext | None = None,
        extra_context: str | None = None,
    ) -> AssistantReply:
        """Generate an assistant response using user context and recent dialog history."""
        cleaned = user_text.strip()
        if not cleaned:
            return AssistantReply(text="Пришли текстовый запрос или голосовое.")

        effective_user_id = (
            user_id
            if user_id is not None
            else (user_context.user_id if user_context is not None else None)
        )

        history_messages: list[dict[str, str]] = []
        if (
            history_repo is not None
            and effective_user_id is not None
            and self._history_limit > 0
        ):
            recent = await history_repo.get_recent_messages(
                effective_user_id, limit=self._history_limit
            )
            history_messages = self._trim_history(recent)

        context_blocks: list[str] = []
        if extra_context:
            context_blocks.append(extra_context)
        if user_context is not None and user_context.reply_to_text:
            context_blocks.append(
                f"[Ответ на сообщение]:\n{user_context.reply_to_text}"
            )
        context_blocks.append(cleaned)
        llm_user_content = "\n\n".join(context_blocks)

        system_prompt = self._build_system_prompt(
            user_context=user_context,
            loaded_history_count=len(history_messages),
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *history_messages,
            {"role": "user", "content": llm_user_content},
        ]

        tool_calls_used = 0
        for _ in range(self._max_tool_iterations):
            completion = await self._llm.chat_completion(messages=messages)
            if not completion.tool_calls:
                reply_text = (completion.content or "").strip()
                if not reply_text:
                    return AssistantReply(
                        text="Модель вернула пустой ответ.",
                        tool_calls_used=tool_calls_used,
                    )

                if history_repo is not None and effective_user_id is not None:
                    await history_repo.add_message(
                        effective_user_id, "user", llm_user_content
                    )
                    await history_repo.add_message(
                        effective_user_id, "assistant", reply_text
                    )

                return AssistantReply(
                    text=reply_text,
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

    async def transcribe_voice(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
    ) -> str:
        """Transcribe voice audio bytes via the configured STT client."""
        return await self._llm.transcribe_audio(
            audio_bytes=audio_bytes,
            filename=filename,
        )

    async def handle_voice(
        self,
        audio_bytes: bytes,
        filename: str = "voice.ogg",
        *,
        user_id: int | None = None,
        history_repo: ChatHistoryProtocol | None = None,
        user_context: UserContext | None = None,
        extra_context: str | None = None,
    ) -> AssistantReply:
        """Transcribe voice audio and generate an assistant reply."""
        transcribed = await self.transcribe_voice(
            audio_bytes=audio_bytes,
            filename=filename,
        )
        if not transcribed:
            return AssistantReply(
                text="Не удалось распознать речь в голосовом сообщении.",
                transcribed_text="",
            )

        voice_context = (
            user_context.model_copy(update={"input_mode": "voice"})
            if user_context is not None
            else None
        )
        reply = await self.generate_reply(
            transcribed,
            user_id=user_id,
            history_repo=history_repo,
            user_context=voice_context,
            extra_context=extra_context,
        )
        return reply.model_copy(update={"transcribed_text": transcribed})

    async def clear_history(
        self,
        user_id: int,
        history_repo: ChatHistoryProtocol,
    ) -> int:
        """Clear stored short-term dialog history for the user."""
        return await history_repo.clear_history(user_id)
