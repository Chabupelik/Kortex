from __future__ import annotations

import io
import logging
from typing import Literal

from aiogram import F, Router, types
from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories.chat_message_repo import ChatMessageRepository
from app.schemas.assistant import UserContext
from app.services.assistant_service import AssistantService
from app.utils.telegram import answer_long

logger = logging.getLogger(__name__)

router = Router(name="assistant_chat")

_MAX_REPLY_QUOTE_CHARS = 1000


def _history_context(
    message: types.Message,
    session: AsyncSession | None,
) -> tuple[int | None, ChatMessageRepository | None]:
    if session is None or message.from_user is None:
        return None, None
    return message.from_user.id, ChatMessageRepository(session)


def _extract_reply_text(message: types.Message) -> str | None:
    reply = getattr(message, "reply_to_message", None)
    if reply is None:
        return None

    raw = getattr(reply, "text", None) or getattr(reply, "caption", None) or ""
    cleaned = raw.strip()
    if not cleaned:
        return None
    if len(cleaned) > _MAX_REPLY_QUOTE_CHARS:
        return f"{cleaned[:_MAX_REPLY_QUOTE_CHARS].rstrip()}…"
    return cleaned


def _build_user_context(
    message: types.Message,
    input_mode: Literal["text", "voice"],
) -> UserContext | None:
    user = getattr(message, "from_user", None)
    if user is None:
        return None

    chat = getattr(message, "chat", None)
    return UserContext(
        user_id=user.id,
        full_name=(getattr(user, "full_name", "") or "").strip(),
        username=getattr(user, "username", None),
        language_code=getattr(user, "language_code", None),
        chat_type=getattr(chat, "type", None),
        input_mode=input_mode,
        reply_to_text=_extract_reply_text(message),
    )


@router.message(F.voice)
async def handle_voice_message(
    message: types.Message,
    assistant_service: AssistantService,
    session: AsyncSession | None = None,
) -> None:
    """Download Telegram voice message in memory, transcribe, and reply."""
    if message.voice is None or message.bot is None:
        return

    user_id, repo = _history_context(message, session)
    user_context = _build_user_context(message, input_mode="voice")
    buffer = io.BytesIO()
    try:
        await message.bot.download(message.voice, destination=buffer)
        reply = await assistant_service.handle_voice(
            audio_bytes=buffer.getvalue(),
            filename="voice.ogg",
            user_id=user_id,
            history_repo=repo,
            user_context=user_context,
        )
    except Exception:
        logger.exception("Failed to process voice message")
        await message.answer(
            "Ошибка при обработке голосового сообщения. Попробуй ещё раз.",
            parse_mode=None,
        )
        return

    response_text = (
        f"🎙 {reply.transcribed_text}\n\n{reply.text}"
        if reply.transcribed_text
        else reply.text
    )
    await answer_long(message, response_text)


@router.message(F.text & ~F.text.startswith("/"))
async def handle_text_message(
    message: types.Message,
    assistant_service: AssistantService,
    session: AsyncSession | None = None,
) -> None:
    """Forward non-command text messages to AssistantService."""
    if not message.text:
        return

    user_id, repo = _history_context(message, session)
    user_context = _build_user_context(message, input_mode="text")
    try:
        reply = await assistant_service.generate_reply(
            message.text,
            user_id=user_id,
            history_repo=repo,
            user_context=user_context,
        )
    except Exception:
        logger.exception("Failed to generate assistant reply")
        await message.answer(
            "Не удалось получить ответ от модели. Попробуй позже.",
            parse_mode=None,
        )
        return

    await answer_long(message, reply.text)
