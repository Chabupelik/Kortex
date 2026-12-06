from __future__ import annotations

import io
import logging

from aiogram import F, Router, types

from app.services.assistant_service import AssistantService
from app.utils.telegram import answer_long

logger = logging.getLogger(__name__)

router = Router(name="assistant_chat")


@router.message(F.voice)
async def handle_voice_message(
    message: types.Message,
    assistant_service: AssistantService,
) -> None:
    if message.voice is None or message.bot is None:
        return

    buffer = io.BytesIO()
    try:
        await message.bot.download(message.voice, destination=buffer)
        reply = await assistant_service.handle_voice(
            audio_bytes=buffer.getvalue(),
            filename="voice.ogg",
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
) -> None:
    if not message.text:
        return

    try:
        reply = await assistant_service.generate_reply(message.text)
    except Exception:
        logger.exception("Failed to generate assistant reply")
        await message.answer(
            "Не удалось получить ответ от модели. Попробуй позже.",
            parse_mode=None,
        )
        return

    await answer_long(message, reply.text)
