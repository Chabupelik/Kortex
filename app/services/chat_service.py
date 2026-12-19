from __future__ import annotations

import contextlib
import io
import logging

from aiogram import Bot, types
from aiogram.utils.chat_action import ChatActionSender
from openai import RateLimitError

from app.core.prompts import DEFAULT_FORWARD_ANALYZE_PROMPT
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
from app.utils.formatters import format_forward_count_prompt
from app.utils.telegram import (
    MAX_TELEGRAM_FILE_BYTES,
    answer_long,
    build_user_context,
    extract_reply_text,
    format_rate_limit_message,
)

logger = logging.getLogger(__name__)


class ChatService:
    def __init__(
        self,
        assistant_service: AssistantService,
        forward_buffer: ForwardBufferService | None = None,
    ) -> None:
        self._assistant = assistant_service
        self._forward_buffer = forward_buffer

    async def _extract_forwarded_item(
        self,
        message: types.Message,
        sender: str,
        sent_at: str | None,
    ) -> ForwardedItem:
        text = (message.text or message.caption or "").strip()
        if message.voice is not None and message.bot is not None:
            buffer = io.BytesIO()
            try:
                await message.bot.download(message.voice, destination=buffer)
                transcript = await self._assistant.transcribe_voice(buffer.getvalue())
                if transcript:
                    return ForwardedItem(
                        sender=sender,
                        sent_at=sent_at,
                        text=f"[Голосовое]: {transcript}",
                    )
            except Exception:
                logger.exception("Failed to transcribe forwarded voice message")
            return ForwardedItem(
                sender=sender, sent_at=sent_at, text="[Голосовое сообщение]"
            )

        if message.photo and message.bot is not None:
            largest = message.photo[-1]
            if (largest.file_size or 0) <= MAX_TELEGRAM_FILE_BYTES:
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
            if (doc.file_size or 0) <= MAX_TELEGRAM_FILE_BYTES:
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
        return ForwardedItem(
            sender=sender, sent_at=sent_at, text="[Вложение без текста]"
        )

    @staticmethod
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
        self,
        user_id: int,
    ) -> tuple[str | None, list[tuple[bytes, str]], tuple[int, int] | None]:
        if self._forward_buffer is None:
            return None, [], None
        popped = self._forward_buffer.pop_pending(user_id)
        if popped is None:
            return None, [], None
        return popped.text, popped.images, popped.prompt_ref

    async def enqueue_forwarded_message(
        self,
        message: types.Message,
        user: types.User,
    ) -> None:
        if self._forward_buffer is None or message.bot is None:
            return

        sender, sent_at = self._forward_buffer.format_origin(message)
        item = await self._extract_forwarded_item(message, sender, sent_at)
        bot = message.bot
        forward_buffer = self._forward_buffer

        async def _on_batch_ready(
            uid: int,
            cid: int,
            batch: PendingForwardBatch,
        ) -> None:
            text = format_forward_count_prompt(len(batch.items))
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
            user_id=user.id,
            chat_id=message.chat.id,
            item=item,
            on_ready=_on_batch_ready,
        )

    async def process_voice(
        self,
        message: types.Message,
        user: types.User,
    ) -> None:
        if message.voice is None or message.bot is None:
            return

        extra_context, fwd_images, prompt_ref = self._consume_pending_forwards(user.id)
        await self._clear_forward_prompt_markup(message.bot, prompt_ref)

        user_context = build_user_context(
            user,
            getattr(message, "chat", None),
            input_mode="voice",
            reply_to_text=extract_reply_text(message),
        )
        buffer = io.BytesIO()
        try:
            await message.bot.download(message.voice, destination=buffer)
            reply = await self._assistant.handle_voice(
                audio_bytes=buffer.getvalue(),
                filename="voice.ogg",
                user_id=user.id,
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

    async def process_photo(
        self,
        message: types.Message,
        user: types.User,
    ) -> None:
        if not message.photo or message.bot is None:
            return

        largest = message.photo[-1]
        if (largest.file_size or 0) > MAX_TELEGRAM_FILE_BYTES:
            await message.answer("Изображение слишком большое (макс. 15 МБ).")
            return

        extra_context, fwd_images, prompt_ref = self._consume_pending_forwards(user.id)
        await self._clear_forward_prompt_markup(message.bot, prompt_ref)

        user_context = build_user_context(
            user,
            getattr(message, "chat", None),
            input_mode="text",
            reply_to_text=extract_reply_text(message),
        )
        buffer = io.BytesIO()
        try:
            await message.bot.download(largest, destination=buffer)
            reply = await self._assistant.handle_image(
                image_bytes=buffer.getvalue(),
                mime_type="image/jpeg",
                caption=message.caption,
                user_id=user.id,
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

    async def process_document(
        self,
        message: types.Message,
        user: types.User,
    ) -> None:
        if message.document is None or message.bot is None:
            return

        doc = message.document
        if (doc.file_size or 0) > MAX_TELEGRAM_FILE_BYTES:
            await message.answer("Файл слишком большой (макс. 15 МБ).")
            return

        extra_context, fwd_images, prompt_ref = self._consume_pending_forwards(user.id)
        await self._clear_forward_prompt_markup(message.bot, prompt_ref)

        user_context = build_user_context(
            user,
            getattr(message, "chat", None),
            input_mode="text",
            reply_to_text=extract_reply_text(message),
        )
        filename = doc.file_name or "document.txt"
        buffer = io.BytesIO()
        try:
            await message.bot.download(doc, destination=buffer)
            if is_image_document(doc.mime_type, filename):
                reply = await self._assistant.handle_image(
                    image_bytes=buffer.getvalue(),
                    mime_type=guess_image_mime(doc.mime_type, filename),
                    caption=message.caption,
                    user_id=user.id,
                    user_context=user_context,
                    extra_context=extra_context,
                    extra_images=fwd_images or None,
                )
            else:
                reply = await self._assistant.handle_document(
                    file_bytes=buffer.getvalue(),
                    filename=filename,
                    caption=message.caption,
                    user_id=user.id,
                    user_context=user_context,
                    extra_context=extra_context,
                )
        except ValueError as exc:
            await message.answer(
                f"Неподдерживаемый формат файла: {exc}", parse_mode=None
            )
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

    async def process_text(
        self,
        message: types.Message,
        user: types.User,
    ) -> None:
        if not message.text:
            return

        extra_context, fwd_images, prompt_ref = self._consume_pending_forwards(user.id)
        await self._clear_forward_prompt_markup(
            getattr(message, "bot", None), prompt_ref
        )

        user_context = build_user_context(
            user,
            getattr(message, "chat", None),
            input_mode="text",
            reply_to_text=extract_reply_text(message),
        )
        try:
            reply = await self._assistant.generate_reply(
                message.text,
                user_id=user.id,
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

    async def analyze_forwarded_callback(self, call: types.CallbackQuery) -> None:
        msg = call.message
        if self._forward_buffer is None:
            await call.answer(
                "Пересланные сообщения уже неактуальны.", show_alert=False
            )
            return

        popped = self._forward_buffer.pop_pending(call.from_user.id)
        if popped is None:
            await call.answer(
                "Пересланные сообщения уже неактуальны.", show_alert=False
            )
            if isinstance(msg, types.Message):
                with contextlib.suppress(Exception):
                    await msg.edit_reply_markup(reply_markup=None)
            return

        await call.answer("Разбираю...")
        if not isinstance(msg, types.Message):
            return

        with contextlib.suppress(Exception):
            await msg.edit_text(
                "🧠 Разбираю пересланные сообщения...", reply_markup=None
            )

        user_context = build_user_context(call.from_user, msg.chat, input_mode="text")
        try:
            if msg.bot is not None:
                async with ChatActionSender.typing(bot=msg.bot, chat_id=msg.chat.id):
                    reply = await self._assistant.generate_reply(
                        DEFAULT_FORWARD_ANALYZE_PROMPT,
                        user_id=call.from_user.id,
                        user_context=user_context,
                        extra_context=popped.text,
                        images=popped.images or None,
                    )
            else:
                reply = await self._assistant.generate_reply(
                    DEFAULT_FORWARD_ANALYZE_PROMPT,
                    user_id=call.from_user.id,
                    user_context=user_context,
                    extra_context=popped.text,
                    images=popped.images or None,
                )
        except RateLimitError as exc:
            logger.warning("Rate limit reached analyzing forwarded messages: %s", exc)
            await msg.answer(format_rate_limit_message(exc), parse_mode=None)
            return
        except Exception:
            logger.exception("Failed to analyze forwarded messages")
            await msg.answer(
                "Не удалось разобрать пересланные сообщения. Попробуй позже.",
                parse_mode=None,
            )
            return

        await answer_long(msg, reply.text)

    async def cancel_forwarded_callback(self, call: types.CallbackQuery) -> None:
        if self._forward_buffer is not None:
            self._forward_buffer.clear(call.from_user.id)
        await call.answer("Сброшено")
        if isinstance(call.message, types.Message):
            with contextlib.suppress(Exception):
                await call.message.edit_text(
                    "Пересланные сообщения сброшены.",
                    reply_markup=None,
                )
