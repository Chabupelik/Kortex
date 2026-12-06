from __future__ import annotations

import io
import logging

from aiogram import F, Router, types
from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories.chat_message_repo import ChatMessageRepository
from app.services.assistant_service import AssistantService
from app.utils.telegram import answer_long

logger = logging.getLogger(__name__)

router = Router(name="assistant_chat")


def _history_context(
    message: types.Message,
    session: AsyncSession | None,
) -> tuple[int | None, ChatMessageRepository | None]:
    if session is None or message.from_user is None:
        return None, None
    return message.from_user.id, ChatMessageRepository(session)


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
    buffer = io.BytesIO()
    try:
        await message.bot.download(message.voice, destination=buffer)
        reply = await assistant_service.handle_voice(
            audio_bytes=buffer.getvalue(),
            filename="voice.ogg",
            user_id=user_id,
            history_repo=repo,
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
    try:
        reply = await assistant_service.generate_reply(
            message.text,
            user_id=user_id,
            history_repo=repo,
        )
    except Exception:
        logger.exception("Failed to generate assistant reply")
        await message.answer(
            "Не удалось получить ответ от модели. Попробуй позже.",
            parse_mode=None,
        )
        return

    await answer_long(message, reply.text)
