from __future__ import annotations

import contextlib
import io
import logging

from aiogram import Bot, F, Router, flags, types
from openai import RateLimitError

from app.keyboards.forward import forward_actions_keyboard
from app.services.assistant_service import AssistantService
from app.services.forward_buffer_service import (
    ForwardBufferService,
    ForwardedItem,
    PendingForwardBatch,
)
from app.utils.documents import (
    extract_document_text,
    guess_image_mime,
    is_image_document,
)
from app.utils.telegram import (
    answer_long,
    build_user_context,
    extract_reply_text,
    format_rate_limit_message,
)

logger = logging.getLogger(__name__)

router = Router(name="assistant_chat")

_MAX_TELEGRAM_FILE_BYTES = 15 * 1024 * 1024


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


async def _extract_forwarded_item(
    message: types.Message,
    assistant_service: AssistantService,
    sender: str,
    sent_at: str | None,
) -> ForwardedItem:
    text = (message.text or message.caption or "").strip()
    if message.voice is not None and message.bot is not None:
        buffer = io.BytesIO()
        try:
            await message.bot.download(message.voice, destination=buffer)
            transcript = await assistant_service.transcribe_voice(buffer.getvalue())
            if transcript:
                return ForwardedItem(
                    sender=sender, sent_at=sent_at, text=f"[Голосовое]: {transcript}"
                )
        except Exception:
            logger.exception("Failed to transcribe forwarded voice message")
        return ForwardedItem(
            sender=sender, sent_at=sent_at, text="[Голосовое сообщение]"
        )

    if message.photo and message.bot is not None:
        largest = message.photo[-1]
        if (largest.file_size or 0) <= _MAX_TELEGRAM_FILE_BYTES:
            buffer = io.BytesIO()
            try:
                await message.bot.download(largest, destination=buffer)
                label = (
                    f"{text}\n[Приложенное изображение]"
                    if text
                    else "[Приложенное фото/скриншот — см. изображение]"
                )
                return ForwardedItem(
                    sender=sender,
                    sent_at=sent_at,
                    text=label,
                    image_bytes=buffer.getvalue(),
                    image_mime="image/jpeg",
                )
            except Exception:
                logger.warning("Could not download forwarded photo", exc_info=True)
        return ForwardedItem(
            sender=sender,
            sent_at=sent_at,
            text=text or "[Фото без подписи]",
        )

    if message.document is not None and message.bot is not None:
        doc = message.document
        name = doc.file_name or "file.txt"
        if (doc.file_size or 0) <= _MAX_TELEGRAM_FILE_BYTES:
            buffer = io.BytesIO()
            try:
                await message.bot.download(doc, destination=buffer)
                if is_image_document(doc.mime_type, name):
                    label = (
                        f"{text}\n[Приложенный скриншот {name}]"
                        if text
                        else f"[Приложенный скриншот {name} — см. изображение]"
                    )
                    return ForwardedItem(
                        sender=sender,
                        sent_at=sent_at,
                        text=label,
                        image_bytes=buffer.getvalue(),
                        image_mime=guess_image_mime(doc.mime_type, name),
                    )
                extracted = extract_document_text(
                    buffer.getvalue(), name, max_chars=1500
                )
                if extracted:
                    prefix = f"{text}\n" if text else ""
                    return ForwardedItem(
                        sender=sender,
                        sent_at=sent_at,
                        text=f"{prefix}[Документ {name}]:\n{extracted}",
                    )
            except Exception:
                logger.warning("Could not parse forwarded document %s", name)
        return ForwardedItem(
            sender=sender,
            sent_at=sent_at,
            text=text or f"[Документ: {name}]",
        )

    if text:
        return ForwardedItem(sender=sender, sent_at=sent_at, text=text)
    if message.video or message.video_note:
        return ForwardedItem(sender=sender, sent_at=sent_at, text="[Видео]")
    if message.sticker:
        emoji = getattr(message.sticker, "emoji", "") or ""
        return ForwardedItem(
            sender=sender, sent_at=sent_at, text=f"[Стикер {emoji}]".strip()
        )
    return ForwardedItem(sender=sender, sent_at=sent_at, text="[Вложение без текста]")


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
) -> tuple[str | None, list[tuple[bytes, str]], tuple[int, int] | None]:
    if forward_buffer is None or user_id is None:
        return None, [], None
    popped = forward_buffer.pop_pending(user_id)
    if popped is None:
        return None, [], None
    return popped.text, popped.images, popped.prompt_ref


@router.message(F.forward_origin)
@flags.skip_typing
async def handle_forwarded_message(
    message: types.Message,
    assistant_service: AssistantService,
    forward_buffer: ForwardBufferService,
) -> None:
    if message.from_user is None or message.bot is None:
        return

    sender, sent_at = forward_buffer.format_origin(message)
    item = await _extract_forwarded_item(message, assistant_service, sender, sent_at)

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
    forward_buffer: ForwardBufferService | None = None,
) -> None:
    if message.voice is None or message.bot is None:
        return

    from_user = getattr(message, "from_user", None)
    user_id = from_user.id if from_user is not None else None
    extra_context, fwd_images, prompt_ref = _consume_pending_forwards(
        forward_buffer, user_id
    )
    await _clear_forward_prompt_markup(message.bot, prompt_ref)

    user_context = build_user_context(
        from_user,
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
            user_context=user_context,
            extra_context=extra_context,
            images=fwd_images or None,
        )
    except RateLimitError as exc:
        logger.warning("Rate limit reached while processing voice message: %s", exc)
        await message.answer(format_rate_limit_message(exc), parse_mode=None)
        return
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


@router.message(F.photo)
async def handle_photo_message(
    message: types.Message,
    assistant_service: AssistantService,
    forward_buffer: ForwardBufferService | None = None,
) -> None:
    if not message.photo or message.bot is None:
        return

    largest = message.photo[-1]
    if (largest.file_size or 0) > _MAX_TELEGRAM_FILE_BYTES:
        await message.answer("Изображение слишком большое (макс. 15 МБ).")
        return

    from_user = getattr(message, "from_user", None)
    user_id = from_user.id if from_user is not None else None
    extra_context, fwd_images, prompt_ref = _consume_pending_forwards(
        forward_buffer, user_id
    )
    await _clear_forward_prompt_markup(message.bot, prompt_ref)

    user_context = build_user_context(
        from_user,
        getattr(message, "chat", None),
        input_mode="text",
        reply_to_text=extract_reply_text(message),
    )
    buffer = io.BytesIO()
    try:
        await message.bot.download(largest, destination=buffer)
        reply = await assistant_service.handle_image(
            image_bytes=buffer.getvalue(),
            mime_type="image/jpeg",
            caption=message.caption,
            user_id=user_id,
            user_context=user_context,
            extra_context=extra_context,
            extra_images=fwd_images or None,
        )
    except RateLimitError as exc:
        logger.warning("Rate limit reached while processing photo message: %s", exc)
        await message.answer(format_rate_limit_message(exc), parse_mode=None)
        return
    except Exception:
        logger.exception("Failed to process photo message")
        await message.answer(
            "Не удалось обработать изображение. Проверь модель или попробуй позже.",
            parse_mode=None,
        )
        return

    await answer_long(message, reply.text)


@router.message(F.document)
async def handle_document_message(
    message: types.Message,
    assistant_service: AssistantService,
    forward_buffer: ForwardBufferService | None = None,
) -> None:
    if message.document is None or message.bot is None:
        return

    doc = message.document
    if (doc.file_size or 0) > _MAX_TELEGRAM_FILE_BYTES:
        await message.answer("Файл слишком большой (макс. 15 МБ).")
        return

    from_user = getattr(message, "from_user", None)
    user_id = from_user.id if from_user is not None else None
    extra_context, fwd_images, prompt_ref = _consume_pending_forwards(
        forward_buffer, user_id
    )
    await _clear_forward_prompt_markup(message.bot, prompt_ref)

    user_context = build_user_context(
        from_user,
        getattr(message, "chat", None),
        input_mode="text",
        reply_to_text=extract_reply_text(message),
    )
    filename = doc.file_name or "document.txt"
    buffer = io.BytesIO()
    try:
        await message.bot.download(doc, destination=buffer)
        if is_image_document(doc.mime_type, filename):
            reply = await assistant_service.handle_image(
                image_bytes=buffer.getvalue(),
                mime_type=guess_image_mime(doc.mime_type, filename),
                caption=message.caption,
                user_id=user_id,
                user_context=user_context,
                extra_context=extra_context,
                extra_images=fwd_images or None,
            )
        else:
            reply = await assistant_service.handle_document(
                file_bytes=buffer.getvalue(),
                filename=filename,
                caption=message.caption,
                user_id=user_id,
                user_context=user_context,
                extra_context=extra_context,
            )
    except ValueError as exc:
        await message.answer(f"Неподдерживаемый формат файла: {exc}", parse_mode=None)
        return
    except RateLimitError as exc:
        logger.warning(
            "Rate limit reached while processing document '%s': %s", filename, exc
        )
        await message.answer(format_rate_limit_message(exc), parse_mode=None)
        return
    except Exception:
        logger.exception("Failed to process document '%s'", filename)
        await message.answer(
            "Ошибка при чтении документа. Попробуй другой файл.",
            parse_mode=None,
        )
        return

    await answer_long(message, reply.text)


@router.message(F.text & ~F.text.startswith("/"))
async def handle_text_message(
    message: types.Message,
    assistant_service: AssistantService,
    forward_buffer: ForwardBufferService | None = None,
) -> None:
    if not message.text:
        return

    from_user = getattr(message, "from_user", None)
    user_id = from_user.id if from_user is not None else None
    extra_context, fwd_images, prompt_ref = _consume_pending_forwards(
        forward_buffer, user_id
    )
    await _clear_forward_prompt_markup(getattr(message, "bot", None), prompt_ref)

    user_context = build_user_context(
        from_user,
        getattr(message, "chat", None),
        input_mode="text",
        reply_to_text=extract_reply_text(message),
    )
    try:
        reply = await assistant_service.generate_reply(
            message.text,
            user_id=user_id,
            user_context=user_context,
            extra_context=extra_context,
            images=fwd_images or None,
        )
    except RateLimitError as exc:
        logger.warning("Rate limit reached while generating reply: %s", exc)
        await message.answer(format_rate_limit_message(exc), parse_mode=None)
        return
    except Exception:
        logger.exception("Failed to generate assistant reply")
        await message.answer(
            "Не удалось получить ответ от модели. Попробуй позже.",
            parse_mode=None,
        )
        return

    await answer_long(message, reply.text)
