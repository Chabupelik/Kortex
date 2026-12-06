from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import datetime, tzinfo
from typing import Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.chat_message_repo import ChatMessageRepository
from app.schemas.assistant import AssistantReply, LLMCompletion, UserContext
from app.services.memory_service import MemoryService
from app.tools.registry import ToolContext, ToolRegistry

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


class HistoryMessageProtocol(Protocol):
    @property
    def role(self) -> str: ...

    @property
    def content(self) -> str: ...


class ChatHistoryProtocol(Protocol):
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
    def __init__(
        self,
        llm_client: LLMClientProtocol,
        timezone_name: str = "Europe/Moscow",
        default_city: str = "Moscow",
        max_tool_iterations: int = 8,
        history_limit: int = 12,
        history_max_chars: int = 6000,
        session_maker: async_sessionmaker[AsyncSession] | None = None,
        memory_service: MemoryService | None = None,
        tool_registry: ToolRegistry | None = None,
    ) -> None:
        self._llm = llm_client
        self._timezone_name = timezone_name
        self._default_city = default_city
        self._tz = self._resolve_timezone(timezone_name)
        self._max_tool_iterations = max(1, max_tool_iterations)
        self._history_limit = max(0, history_limit)
        self._history_max_chars = max(0, history_max_chars)
        self._session_maker = session_maker
        self._memory_service = memory_service
        self._tool_registry = tool_registry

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
        rag_context: str = "",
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
                "Инструменты: если пользователь скидывает поток мыслей, разбивай "
                "сущности по нужным тулам (save_memory, manage_tasks, set_reminder). "
                "Даты и время для тулов передавай в ISO 8601 с учётом часового пояса."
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

        if rag_context:
            lines.append(f"Релевантная долговременная память:\n{rag_context}")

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

    async def _load_recent_history(
        self,
        user_id: int | None,
        history_repo: ChatHistoryProtocol | None,
    ) -> list[dict[str, str]]:
        if user_id is None or self._history_limit <= 0:
            return []

        if history_repo is not None:
            recent = await history_repo.get_recent_messages(
                user_id, limit=self._history_limit
            )
            return self._trim_history(recent)

        if self._session_maker is None:
            return []

        async with self._session_maker() as session:
            repo = ChatMessageRepository(session)
            recent = await repo.get_recent_messages(user_id, limit=self._history_limit)
            return self._trim_history(recent)

    async def _save_turn(
        self,
        user_id: int | None,
        user_content: str,
        assistant_content: str,
        history_repo: ChatHistoryProtocol | None,
    ) -> None:
        if user_id is None:
            return

        if history_repo is not None:
            await history_repo.add_message(user_id, "user", user_content)
            await history_repo.add_message(user_id, "assistant", assistant_content)
            return

        if self._session_maker is None:
            return

        async with self._session_maker() as session:
            repo = ChatMessageRepository(session)
            await repo.add_message(user_id, "user", user_content)
            await repo.add_message(user_id, "assistant", assistant_content)
            await session.commit()

    async def generate_reply(
        self,
        user_text: str,
        *,
        user_id: int | None = None,
        history_repo: ChatHistoryProtocol | None = None,
        user_context: UserContext | None = None,
        extra_context: str | None = None,
    ) -> AssistantReply:
        cleaned = user_text.strip()
        if not cleaned:
            return AssistantReply(text="Пришли текстовый запрос или голосовое.")

        effective_user_id = (
            user_id
            if user_id is not None
            else (user_context.user_id if user_context is not None else None)
        )

        history_messages = await self._load_recent_history(
            effective_user_id, history_repo
        )

        rag_context = ""
        if self._memory_service is not None and effective_user_id is not None:
            rag_context = await self._memory_service.format_context_memories(
                effective_user_id, cleaned
            )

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
            rag_context=rag_context,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *history_messages,
            {"role": "user", "content": llm_user_content},
        ]

        tool_schemas = (
            self._tool_registry.openai_schemas()
            if self._tool_registry is not None and self._tool_registry.has_tools
            else None
        )

        tool_calls_used = 0
        for _ in range(self._max_tool_iterations):
            completion = await self._llm.chat_completion(
                messages=messages,
                tools=tool_schemas,
            )
            if not completion.tool_calls:
                reply_text = (completion.content or "").strip()
                if not reply_text:
                    return AssistantReply(
                        text="Модель вернула пустой ответ.",
                        tool_calls_used=tool_calls_used,
                    )

                await self._save_turn(
                    effective_user_id,
                    llm_user_content,
                    reply_text,
                    history_repo,
                )
                return AssistantReply(
                    text=reply_text,
                    tool_calls_used=tool_calls_used,
                )

            messages.append(completion.raw_message)
            for call in completion.tool_calls:
                tool_calls_used += 1
                if self._tool_registry is not None and effective_user_id is not None:
                    tool_output = await self._tool_registry.execute(
                        call.name,
                        call.arguments,
                        ToolContext(user_id=effective_user_id),
                    )
                else:
                    tool_output = json.dumps(
                        {
                            "status": "unavailable",
                            "error": f"Tool '{call.name}' is not configured.",
                        },
                        ensure_ascii=False,
                    )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": tool_output,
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
        history_repo: ChatHistoryProtocol | None = None,
    ) -> int:
        if history_repo is not None:
            return await history_repo.clear_history(user_id)
        if self._session_maker is None:
            return 0
        async with self._session_maker() as session:
            repo = ChatMessageRepository(session)
            deleted = await repo.clear_history(user_id)
            await session.commit()
            return deleted
