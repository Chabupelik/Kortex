from __future__ import annotations

import contextlib
import io
import logging

from aiogram import Bot, F, Router, flags, types
from sqlalchemy.ext.asyncio import AsyncSession

from app.keyboards.forward import forward_actions_keyboard
from app.repositories.chat_message_repo import ChatMessageRepository
from app.services.assistant_service import AssistantService
from app.services.forward_buffer_service import (
    ForwardBufferService,
    ForwardedItem,
    PendingForwardBatch,
)
from app.utils.telegram import answer_long, build_user_context, extract_reply_text

logger = logging.getLogger(__name__)

router = Router(name="assistant_chat")


def _history_context(
    message: types.Message,
    session: AsyncSession | None,
) -> tuple[int | None, ChatMessageRepository | None]:
    if session is None or message.from_user is None:
        return None, None
    return message.from_user.id, ChatMessageRepository(session)


def _format_forward_count_prompt(count: int) -> str:
    mod100 = count % 100
    mod10 = count % 10
    if 11 <= mod100 <= 14:
        word = "пересланных сообщений"
    elif mod10 == 1:
        word = "пересланное сообщение"
    elif 2 <= mod10 <= 4:
        word = "пересланных сообщения"
    else:
        word = "пересланных сообщений"

    return (
        f"📥 Собрал <b>{count}</b> {word}.\nРазобрать сразу или допишешь свой вопрос?"
    )


async def _extract_forwarded_text(
    message: types.Message,
    assistant_service: AssistantService,
) -> str:
    text = (message.text or message.caption or "").strip()
    if message.voice is not None and message.bot is not None:
        buffer = io.BytesIO()
        try:
            await message.bot.download(message.voice, destination=buffer)
            transcript = await assistant_service.transcribe_voice(buffer.getvalue())
            if transcript:
                return f"[Голосовое]: {transcript}"
        except Exception:
            logger.exception("Failed to transcribe forwarded voice message")
        return "[Голосовое сообщение]"

    if text:
        return text
    if message.photo:
        return "[Фото без подписи]"
    if message.document:
        name = getattr(message.document, "file_name", None) or "файл"
        return f"[Документ: {name}]"
    if message.video or message.video_note:
        return "[Видео]"
    if message.sticker:
        emoji = getattr(message.sticker, "emoji", "") or ""
        return f"[Стикер {emoji}]".strip()
    return "[Вложение без текста]"


async def _clear_forward_prompt_markup(
    bot: Bot | None,
    prompt_ref: tuple[int, int] | None,
) -> None:
    if bot is None or prompt_ref is None:
        return
    chat_id, message_id = prompt_ref
    with contextlib.suppress(Exception):
        await bot.edit_message_reply_markup(
            chat_id=chat_id,
            message_id=message_id,
            reply_markup=None,
        )


def _consume_pending_forwards(
    forward_buffer: ForwardBufferService | None,
    user_id: int | None,
) -> tuple[str | None, tuple[int, int] | None]:
    if forward_buffer is None or user_id is None:
        return None, None
    popped = forward_buffer.pop_pending(user_id)
    if popped is None:
        return None, None
    return popped


@router.message(F.forward_origin)
@flags.skip_typing
async def handle_forwarded_message(
    message: types.Message,
    assistant_service: AssistantService,
    forward_buffer: ForwardBufferService,
) -> None:
    """Buffer forwarded messages and ask the user whether to analyze or wait."""
    if message.from_user is None or message.bot is None:
        return

    sender, sent_at = forward_buffer.format_origin(message)
    content = await _extract_forwarded_text(message, assistant_service)
    item = ForwardedItem(sender=sender, sent_at=sent_at, text=content)

    bot = message.bot

    async def _on_batch_ready(
        uid: int,
        cid: int,
        batch: PendingForwardBatch,
    ) -> None:
        text = _format_forward_count_prompt(len(batch.items))
        markup = forward_actions_keyboard()
        if batch.prompt_chat_id is not None and batch.prompt_message_id is not None:
            try:
                await bot.edit_message_text(
                    chat_id=batch.prompt_chat_id,
                    message_id=batch.prompt_message_id,
                    text=text,
                    reply_markup=markup,
                )
                return
            except Exception:
                pass
        sent = await bot.send_message(chat_id=cid, text=text, reply_markup=markup)
        forward_buffer.set_prompt_message(uid, cid, sent.message_id)

    forward_buffer.enqueue(
        user_id=message.from_user.id,
        chat_id=message.chat.id,
        item=item,
        on_ready=_on_batch_ready,
    )


@router.message(F.voice)
async def handle_voice_message(
    message: types.Message,
    assistant_service: AssistantService,
    session: AsyncSession | None = None,
    forward_buffer: ForwardBufferService | None = None,
) -> None:
    """Download Telegram voice message in memory, transcribe, and reply."""
    if message.voice is None or message.bot is None:
        return

    user_id, repo = _history_context(message, session)
    uid = message.from_user.id if message.from_user is not None else None
    extra_context, prompt_ref = _consume_pending_forwards(forward_buffer, uid)
    await _clear_forward_prompt_markup(message.bot, prompt_ref)

    user_context = build_user_context(
        getattr(message, "from_user", None),
        getattr(message, "chat", None),
        input_mode="voice",
        reply_to_text=extract_reply_text(message),
    )
    buffer = io.BytesIO()
    try:
        await message.bot.download(message.voice, destination=buffer)
        reply = await assistant_service.handle_voice(
            audio_bytes=buffer.getvalue(),
            filename="voice.ogg",
            user_id=user_id,
            history_repo=repo,
            user_context=user_context,
            extra_context=extra_context,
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
    forward_buffer: ForwardBufferService | None = None,
) -> None:
    """Forward non-command text messages to AssistantService."""
    if not message.text:
        return

    user_id, repo = _history_context(message, session)
    uid = message.from_user.id if message.from_user is not None else None
    extra_context, prompt_ref = _consume_pending_forwards(forward_buffer, uid)
    await _clear_forward_prompt_markup(getattr(message, "bot", None), prompt_ref)

    user_context = build_user_context(
        getattr(message, "from_user", None),
        getattr(message, "chat", None),
        input_mode="text",
        reply_to_text=extract_reply_text(message),
    )
    try:
        reply = await assistant_service.generate_reply(
            message.text,
            user_id=user_id,
            history_repo=repo,
            user_context=user_context,
            extra_context=extra_context,
        )
    except Exception:
        logger.exception("Failed to generate assistant reply")
        await message.answer(
            "Не удалось получить ответ от модели. Попробуй позже.",
            parse_mode=None,
        )
        return

    await answer_long(message, reply.text)
