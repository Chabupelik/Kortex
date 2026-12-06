from __future__ import annotations

import asyncio
import base64
import json
import logging
from collections.abc import Sequence
from datetime import datetime, tzinfo
from typing import Any, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from openai import BadRequestError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.chat_message_repo import ChatMessageRepository
from app.schemas.assistant import AssistantReply, LLMCompletion, UserContext
from app.services.memory_service import MemoryService
from app.tools.registry import ToolContext, ToolRegistry
from app.utils.documents import extract_document_text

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

_TOOL_VALIDATION_MARKERS = (
    "tool call validation",
    "tool_use_failed",
    "not in request.tools",
    "failed to call a function",
)


def _is_tool_validation_error(exc: BadRequestError) -> bool:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and err.get("code") == "tool_use_failed":
            return True
    text = f"{exc} {body or ''}".lower()
    return any(marker in text for marker in _TOOL_VALIDATION_MARKERS)


def _extract_tool_names(tool_schemas: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    for schema in tool_schemas:
        fn = schema.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.append(fn["name"])
    return names


def _with_system_suffix(
    messages: list[dict[str, Any]],
    suffix: str,
) -> list[dict[str, Any]]:
    updated = [dict(msg) for msg in messages]
    if updated and updated[0].get("role") == "system":
        base = str(updated[0].get("content") or "")
        updated[0]["content"] = f"{base}\n\n{suffix}" if base else suffix
    else:
        updated.insert(0, {"role": "system", "content": suffix})
    return updated


def _messages_without_tool_roles(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    clean: list[dict[str, Any]] = []
    tool_outputs: list[str] = []
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            content = str(msg.get("content") or "").strip()
            if content:
                tool_outputs.append(content)
            continue
        if role == "assistant" and msg.get("tool_calls"):
            text = str(msg.get("content") or "").strip()
            if text:
                clean.append({"role": "assistant", "content": text})
            continue
        clean.append(dict(msg))

    if tool_outputs:
        summary = "\n".join(tool_outputs)
        return _with_system_suffix(
            clean,
            f"[Результаты уже выполненных инструментов]:\n{summary}",
        )
    return clean


class LLMClientProtocol(Protocol):
    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.3,
        model_override: str | None = None,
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
        vision_model: str = "",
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
        self._vision_model = vision_model.strip()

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
                "Личная память о пользователе: обязательно вызывай save_memory, "
                "когда пользователь сообщает новые факты о себе, имени, возрасте, ДР, "
                "близких, привычках, предпочтениях, проектах или просит запомнить. "
                "При сохранении исправляй очевидные опечатки клавиатуры в словах и именах "
                "(дубли букв, случайный регистр) и разворачивай сокращения в полные слова, "
                "если это не логин, ник или код. НИКОГДА не отвечай «Запомнил», не вызвав "
                "save_memory или update_memory! Если пользователь исправляет факт, "
                "просит забыть или ты видишь устаревшую/ошибочную запись — меняй её "
                "через update_memory или удаляй через delete_memory (используй #id из "
                "блока памяти ниже или сначала найди через search_memory), не плодя "
                "дубликаты. Если вопрос касается прошлых фактов и их нет ниже — "
                "вызови search_memory. Не дублируй в память задачи и напоминания."
            ),
            (
                "Инструменты и запрет на выдумки: НИКОГДА не угадывай из головы "
                "погоду (get_weather), свежие новости/версии (web_search), содержимое "
                "URL (fetch_url), арифметику, даты/дни недели на другие годы и "
                "парсинг (run_python). Вызывай СТРОГО только точные имена инструментов "
                "из переданного списка tools (например search_memory, save_memory, "
                "update_memory, delete_memory, web_search) — никогда не выдумывай свои "
                "имена функций. В потоке мыслей разбивай сущности по save_memory, "
                "manage_tasks, set_reminder. Даты для тулов передавай в ISO 8601."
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
        image_bytes: bytes | None = None,
        image_mime: str = "image/jpeg",
        images: Sequence[tuple[bytes, str]] | None = None,
    ) -> AssistantReply:
        attached_images: list[tuple[bytes, str]] = list(images or [])
        if image_bytes is not None:
            attached_images.append((image_bytes, image_mime))
        attached_images = attached_images[:3]

        cleaned = user_text.strip()
        if not cleaned and not attached_images:
            return AssistantReply(
                text="Пришли текстовый запрос, файл, фото или голосовое."
            )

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

        user_message_content: Any = llm_user_content
        saved_user_content = llm_user_content
        model_override: str | None = None
        if attached_images:
            parts: list[dict[str, Any]] = [{"type": "text", "text": llm_user_content}]
            for raw_bytes, mime in attached_images:
                b64_image = base64.b64encode(raw_bytes).decode("ascii")
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64_image}"},
                    }
                )
            user_message_content = parts
            saved_user_content = (
                f"[Изображение ({len(attached_images)})] {llm_user_content}"
            )
            if self._vision_model:
                model_override = self._vision_model

        system_prompt = self._build_system_prompt(
            user_context=user_context,
            loaded_history_count=len(history_messages),
            rag_context=rag_context,
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            *history_messages,
            {"role": "user", "content": user_message_content},
        ]

        tool_schemas = (
            self._tool_registry.openai_schemas()
            if self._tool_registry is not None and self._tool_registry.has_tools
            else None
        )

        tool_calls_used = 0
        for _ in range(self._max_tool_iterations):
            completion = await self._chat_with_tool_recovery(
                messages=messages,
                tool_schemas=tool_schemas,
                model_override=model_override,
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
                    saved_user_content,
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
                logger.info(
                    "Executing tool '%s' args=%s",
                    call.name,
                    call.arguments[:200],
                )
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
        images: Sequence[tuple[bytes, str]] | None = None,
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
            images=images,
        )
        return reply.model_copy(update={"transcribed_text": transcribed})

    async def handle_image(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
        caption: str | None = None,
        *,
        user_id: int | None = None,
        user_context: UserContext | None = None,
        extra_context: str | None = None,
        extra_images: Sequence[tuple[bytes, str]] | None = None,
    ) -> AssistantReply:
        prompt = (caption or "").strip() or (
            "Что на этом изображении или скриншоте? Если там текст, код или "
            "ошибка — прочитай и разбери по делу."
        )
        all_images: list[tuple[bytes, str]] = list(extra_images or [])
        all_images.append((image_bytes, mime_type))
        return await self.generate_reply(
            prompt,
            user_id=user_id,
            user_context=user_context,
            extra_context=extra_context,
            images=all_images,
        )

    async def handle_document(
        self,
        file_bytes: bytes,
        filename: str,
        caption: str | None = None,
        *,
        user_id: int | None = None,
        user_context: UserContext | None = None,
        extra_context: str | None = None,
    ) -> AssistantReply:
        extracted = await asyncio.to_thread(
            extract_document_text,
            file_bytes,
            filename,
        )
        if not extracted:
            return AssistantReply(
                text=(
                    "Не удалось извлечь текст из файла. Если это скан или картинка — "
                    "отправь как изображение."
                )
            )

        doc_block = f"[Документ: {filename}]\n{extracted}"
        combined_extra = (
            f"{extra_context}\n\n{doc_block}" if extra_context else doc_block
        )
        prompt = (caption or "").strip() or (
            f"Проанализируй содержимое файла {filename} и выдели главное."
        )
        return await self.generate_reply(
            prompt,
            user_id=user_id,
            user_context=user_context,
            extra_context=combined_extra,
        )

    async def _chat_with_tool_recovery(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]] | None,
        model_override: str | None,
    ) -> LLMCompletion:
        try:
            return await self._llm.chat_completion(
                messages=messages,
                tools=tool_schemas,
                model_override=model_override,
            )
        except BadRequestError as exc:
            if not tool_schemas or not _is_tool_validation_error(exc):
                raise

            logger.warning(
                "LLM tool call validation failed (%s), retrying with explicit tool list",
                exc,
            )
            allowed = ", ".join(_extract_tool_names(tool_schemas))
            retry_messages = _with_system_suffix(
                messages,
                (
                    f"[СИСТЕМНАЯ ПОПРАВКА]: Предыдущий вызов инструмента отклонён ({exc}). "
                    f"Вызывай СТРОГО точное имя из списка: {allowed} с валидным JSON "
                    "по схеме, либо ответь текстом без вызова инструментов."
                ),
            )
            try:
                return await self._llm.chat_completion(
                    messages=retry_messages,
                    tools=tool_schemas,
                    model_override=model_override,
                )
            except BadRequestError as exc2:
                if not _is_tool_validation_error(exc2):
                    raise

                logger.warning(
                    "LLM tool call validation failed twice (%s), falling back without tools",
                    exc2,
                )
                plain_messages = _with_system_suffix(
                    _messages_without_tool_roles(messages),
                    (
                        "[СИСТЕМНАЯ ПОПРАВКА]: Инструменты в этом шаге отключены. "
                        "Ответь пользователю текстом на основе доступных данных или "
                        "честно сообщи, если сведений недостаточно."
                    ),
                )
                return await self._llm.chat_completion(
                    messages=plain_messages,
                    tools=None,
                    model_override=model_override,
                )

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
