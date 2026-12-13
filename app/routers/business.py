from __future__ import annotations

import contextlib
import io
import logging
from datetime import UTC, datetime
from typing import Any

from aiogram import Bot, Router, types
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from openai import RateLimitError

from app.core.config import Settings
from app.services.assistant_service import AssistantService
from app.services.business_buffer_service import (
    BusinessBufferedMessage,
    BusinessBufferService,
    extract_business_trigger,
)
from app.utils.documents import guess_image_mime, is_image_document
from app.utils.telegram import (
    TELEGRAM_MAX_MESSAGE_LENGTH,
    build_user_context,
    extract_reply_text,
    format_rate_limit_message,
    markdown_to_telegram_html,
    split_message,
)

logger = logging.getLogger(__name__)

router = Router(name="business_chat")

_MAX_TELEGRAM_FILE_BYTES = 15 * 1024 * 1024
_BOT_USERNAME_CACHE: dict[int, str] = {}


def _format_sender_name(user: types.User) -> str:
    full = (getattr(user, "full_name", "") or "").strip()
    username = getattr(user, "username", None)
    if full and username:
        return f"{full} (@{username})"
    if full:
        return full
    if username:
        return f"@{username}"
    return f"user_{user.id}"


def _format_chat_label(chat: types.Chat) -> str:
    full = (getattr(chat, "full_name", "") or "").strip()
    title = (getattr(chat, "title", "") or "").strip()
    username = (getattr(chat, "username", None) or "").strip().lstrip("@")
    name = full or title
    if name and username:
        return f"{name} (@{username})"
    if name:
        return name
    if username:
        return f"@{username}"
    chat_id = getattr(chat, "id", None)
    if isinstance(chat_id, int):
        return f"chat_{chat_id}"
    return ""


def _extract_photo_file_info(
    msg: Any,
) -> tuple[Any, str, str, int | None] | None:
    photos = getattr(msg, "photo", None)
    if photos:
        largest = photos[-1]
        return (
            largest,
            largest.file_id,
            "image/jpeg",
            getattr(largest, "file_size", None),
        )
    doc = getattr(msg, "document", None)
    if doc is not None:
        name = getattr(doc, "file_name", None) or "image"
        mime = getattr(doc, "mime_type", None)
        if is_image_document(mime, name):
            return (
                doc,
                doc.file_id,
                guess_image_mime(mime, name),
                getattr(doc, "file_size", None),
            )
    return None


def _describe_message_for_buffer(message: types.Message) -> str:
    text = (
        getattr(message, "text", None) or getattr(message, "caption", None) or ""
    ).strip()
    media_tag = ""
    if getattr(message, "photo", None):
        media_tag = "[Фото]"
    elif getattr(message, "document", None) is not None:
        doc = message.document
        name = (
            (getattr(doc, "file_name", None) or "файл") if doc is not None else "файл"
        )
        mime = getattr(doc, "mime_type", None) if doc is not None else None
        media_tag = (
            f"[Скриншот/изображение: {name}]"
            if is_image_document(mime, name)
            else f"[Документ: {name}]"
        )
    elif getattr(message, "voice", None) is not None:
        media_tag = "[Голосовое сообщение]"
    elif (
        getattr(message, "video", None) is not None
        or getattr(message, "video_note", None) is not None
    ):
        media_tag = "[Видео]"
    elif getattr(message, "sticker", None) is not None:
        emoji = getattr(message.sticker, "emoji", "") or ""
        media_tag = f"[Стикер {emoji}]".strip()

    if text and media_tag:
        return f"{text} {media_tag}"
    return text or media_tag or "[Сообщение без текста]"


def _connection_can_reply(conn: types.BusinessConnection) -> bool:
    rights = getattr(conn, "rights", None)
    if rights is not None:
        can_reply_right = getattr(rights, "can_reply", None)
        if isinstance(can_reply_right, bool):
            return can_reply_right
    can_reply_legacy = getattr(conn, "can_reply", None)
    if isinstance(can_reply_legacy, bool):
        return can_reply_legacy
    return True


async def _authorize_connection(
    message: types.Message,
    business_buffer: BusinessBufferService,
    allowed_ids: frozenset[int],
) -> tuple[int, bool] | None:
    conn_id = getattr(message, "business_connection_id", None)
    if not conn_id:
        return None

    cached = business_buffer.get_connection_info(conn_id)
    if cached is not None:
        owner_id, can_reply = cached
        return cached if owner_id in allowed_ids else None

    if message.bot is None:
        return None

    try:
        conn = await message.bot.get_business_connection(conn_id)
    except Exception:
        logger.warning(
            "Failed to verify business_connection_id=%s", conn_id, exc_info=True
        )
        return None

    if conn.user.id not in allowed_ids:
        logger.warning(
            "Unauthorized business connection ignored: conn_id=%s owner_id=%s",
            conn_id,
            conn.user.id,
        )
        return None

    can_reply = _connection_can_reply(conn)
    business_buffer.register_connection(
        conn_id,
        conn.user.id,
        enabled=conn.is_enabled,
        can_reply=can_reply,
    )
    if not conn.is_enabled:
        return None
    return conn.user.id, can_reply


async def _resolve_bot_username(bot: Bot) -> str | None:
    bot_id = getattr(bot, "id", None)
    if isinstance(bot_id, int) and bot_id in _BOT_USERNAME_CACHE:
        return _BOT_USERNAME_CACHE[bot_id]

    try:
        me = await bot.get_me()
    except Exception:
        return None

    username = getattr(me, "username", None)
    if isinstance(username, str) and username.strip():
        clean = username.strip().lstrip("@")
        if isinstance(bot_id, int):
            _BOT_USERNAME_CACHE[bot_id] = clean
        return clean
    return None


async def _download_telegram_file(
    bot: Bot,
    file_target: Any,
    file_size: int | None = None,
) -> bytes | None:
    if file_size is not None and file_size > _MAX_TELEGRAM_FILE_BYTES:
        return None
    buffer = io.BytesIO()
    try:
        await bot.download(file_target, destination=buffer)
        raw = buffer.getvalue()
        return raw or None
    except Exception:
        logger.warning("Failed to download Telegram Business media", exc_info=True)
        return None


def _format_business_chunk_html(chunk: str, *, include_header: bool) -> str:
    rendered = markdown_to_telegram_html(chunk)
    header = "<b>🤖 Kortex</b>\n" if include_header else ""
    return f"{header}<blockquote>{rendered}</blockquote>"


async def _deliver_business_reply(
    message: types.Message,
    status_msg: types.Message | None,
    text: str,
    *,
    format_markdown: bool = True,
) -> list[int]:
    chunk_limit = 3400 if format_markdown else TELEGRAM_MAX_MESSAGE_LENGTH - 32
    chunks = split_message(text, max_length=chunk_limit)
    edited_first = False
    sent_ids: list[int] = []

    for idx, chunk in enumerate(chunks):
        include_header = idx == 0
        plain_fallback = f"🤖 Kortex\n\n{chunk}" if include_header else chunk

        if not format_markdown:
            target_text = plain_fallback
            parse_mode: ParseMode | None = None
        else:
            html_body = _format_business_chunk_html(
                chunk, include_header=include_header
            )
            if len(html_body) > TELEGRAM_MAX_MESSAGE_LENGTH:
                target_text = plain_fallback
                parse_mode = None
            else:
                target_text = html_body
                parse_mode = ParseMode.HTML

        if idx == 0 and status_msg is not None and not edited_first:
            try:
                await status_msg.edit_text(target_text, parse_mode=parse_mode)
                edited_first = True
                mid = getattr(status_msg, "message_id", None)
                if isinstance(mid, int):
                    sent_ids.append(mid)
                continue
            except TelegramBadRequest:
                if parse_mode == ParseMode.HTML:
                    with contextlib.suppress(Exception):
                        await status_msg.edit_text(plain_fallback, parse_mode=None)
                        edited_first = True
                        mid = getattr(status_msg, "message_id", None)
                        if isinstance(mid, int):
                            sent_ids.append(mid)
                        continue
            except Exception:
                logger.debug(
                    "Could not edit business status placeholder; falling back to answer",
                    exc_info=True,
                )

        try:
            sent = await message.answer(target_text, parse_mode=parse_mode)
        except TelegramBadRequest:
            sent = await message.answer(plain_fallback, parse_mode=None)
        mid = getattr(sent, "message_id", None)
        if isinstance(mid, int):
            sent_ids.append(mid)

    return sent_ids


@router.business_connection()
async def handle_business_connection(
    event: types.BusinessConnection,
    business_buffer: BusinessBufferService,
    settings: Settings,
) -> None:
    allowed_ids = frozenset(settings.allowed_user_ids_list)
    if event.user.id not in allowed_ids:
        logger.warning(
            "Unauthorized business connection blocked: owner_id=%s username=%s",
            event.user.id,
            event.user.username,
        )
        return

    can_reply = _connection_can_reply(event)
    business_buffer.register_connection(
        event.id,
        event.user.id,
        enabled=event.is_enabled,
        can_reply=can_reply,
    )
    logger.info(
        "Business connection %s updated: owner_id=%s enabled=%s can_reply=%s",
        event.id,
        event.user.id,
        event.is_enabled,
        can_reply,
    )


@router.business_message()
async def handle_business_message(
    message: types.Message,
    assistant_service: AssistantService,
    business_buffer: BusinessBufferService,
    settings: Settings,
) -> None:
    from_user = getattr(message, "from_user", None)
    conn_id = getattr(message, "business_connection_id", None)
    if (
        from_user is None
        or from_user.is_bot
        or not conn_id
        or message.bot is None
        or isinstance(getattr(message, "sender_business_bot", None), types.User)
    ):
        return

    allowed_ids = frozenset(settings.allowed_user_ids_list)
    auth = await _authorize_connection(message, business_buffer, allowed_ids)
    if auth is None:
        return
    _owner_id, can_reply = auth

    photo_info = _extract_photo_file_info(message)
    msg_dt = getattr(message, "date", None)
    if not isinstance(msg_dt, datetime):
        msg_dt = datetime.now(UTC)

    # Passively buffer every message (both contact & owner) with zero LLM calls
    business_buffer.record_message(
        conn_id,
        message.chat.id,
        BusinessBufferedMessage(
            author=_format_sender_name(from_user),
            text=_describe_message_for_buffer(message),
            timestamp=msg_dt,
            is_owner=(from_user.id in allowed_ids),
            photo_file_id=photo_info[1] if photo_info is not None else None,
            message_id=getattr(message, "message_id", None),
        ),
    )

    # Only whitelisted owners can trigger Kortex in business DMs
    if from_user.id not in allowed_ids:
        return

    raw_text = getattr(message, "text", None) or getattr(message, "caption", None) or ""
    bot_username = await _resolve_bot_username(message.bot)
    query = extract_business_trigger(
        raw_text,
        trigger_words=settings.business_trigger_words_list,
        bot_username=bot_username,
    )
    if query is None:
        return

    if not can_reply:
        logger.warning(
            "Business connection %s does not allow bot replies (can_reply=False)",
            conn_id,
        )
        return

    with contextlib.suppress(Exception):
        await message.bot.send_chat_action(
            chat_id=message.chat.id,
            action="typing",
            business_connection_id=conn_id,
        )

    status_msg: types.Message | None = None
    with contextlib.suppress(Exception):
        status_msg = await message.answer(
            "<b>🤖 Kortex</b> · <i>⏳ думаю…</i>",
            parse_mode=ParseMode.HTML,
        )

    chat_context = business_buffer.format_context(
        conn_id,
        message.chat.id,
        chat_label=_format_chat_label(message.chat),
        exclude_message_id=getattr(message, "message_id", None),
    )

    base_ctx = build_user_context(
        from_user,
        message.chat,
        input_mode="text",
        reply_to_text=extract_reply_text(message),
    )
    user_context = (
        base_ctx.model_copy(update={"chat_type": "business_private"})
        if base_ctx is not None
        else None
    )

    # Download images lazily only after strict owner + trigger gate passes
    images: list[tuple[bytes, str]] = []
    seen_file_ids: set[str] = set()

    if photo_info is not None:
        target, fid, mime, fsize = photo_info
        raw_bytes = await _download_telegram_file(message.bot, target, fsize)
        if raw_bytes is not None:
            images.append((raw_bytes, mime))
            seen_file_ids.add(fid)

    reply_msg = getattr(message, "reply_to_message", None)
    if reply_msg is not None and len(images) < 3:
        reply_photo = _extract_photo_file_info(reply_msg)
        if reply_photo is not None and reply_photo[1] not in seen_file_ids:
            r_target, r_fid, r_mime, r_size = reply_photo
            r_bytes = await _download_telegram_file(message.bot, r_target, r_size)
            if r_bytes is not None:
                images.append((r_bytes, r_mime))
                seen_file_ids.add(r_fid)

    if len(images) < 3:
        recent_fids = business_buffer.recent_photo_file_ids(
            conn_id,
            message.chat.id,
            lookback=4,
            limit=3 - len(images),
            exclude_message_id=getattr(message, "message_id", None),
        )
        for fid in recent_fids:
            if fid in seen_file_ids:
                continue
            raw_bytes = await _download_telegram_file(message.bot, fid)
            if raw_bytes is not None:
                images.append((raw_bytes, "image/jpeg"))
                seen_file_ids.add(fid)

    doc = getattr(message, "document", None)
    doc_name = (getattr(doc, "file_name", None) or "document.txt") if doc else ""
    doc_mime = getattr(doc, "mime_type", None) if doc else None

    try:
        if doc is not None and not is_image_document(doc_mime, doc_name):
            doc_bytes = await _download_telegram_file(
                message.bot, doc, getattr(doc, "file_size", None)
            )
            if doc_bytes is None:
                await _deliver_business_reply(
                    message,
                    status_msg,
                    "Файл слишком большой или не удалось скачать (макс. 15 МБ).",
                    format_markdown=False,
                )
                return
            reply = await assistant_service.handle_document(
                file_bytes=doc_bytes,
                filename=doc_name,
                caption=query or None,
                user_id=from_user.id,
                user_context=user_context,
                extra_context=chat_context or None,
                use_dialog_history=False,
            )
        else:
            effective_query = query or (
                "Разбери контекст и приложенные изображения по делу."
                if images
                else "Прокомментируй последнее сообщение или контекст переписки выше."
            )
            reply = await assistant_service.generate_reply(
                effective_query,
                user_id=from_user.id,
                user_context=user_context,
                extra_context=chat_context or None,
                images=images or None,
                use_dialog_history=False,
            )
    except ValueError as exc:
        await _deliver_business_reply(
            message,
            status_msg,
            f"Неподдерживаемый формат файла: {exc}",
            format_markdown=False,
        )
        return
    except RateLimitError as exc:
        logger.warning("Rate limit reached in business chat: %s", exc)
        await _deliver_business_reply(
            message,
            status_msg,
            format_rate_limit_message(exc),
            format_markdown=False,
        )
        return
    except Exception:
        logger.exception("Failed to process Telegram Business message")
        await _deliver_business_reply(
            message,
            status_msg,
            "Не удалось обработать запрос. Попробуй ещё раз.",
            format_markdown=False,
        )
        return

    reply_msg_ids = await _deliver_business_reply(message, status_msg, reply.text)
    business_buffer.record_message(
        conn_id,
        message.chat.id,
        BusinessBufferedMessage(
            author="Kortex",
            text=reply.text,
            timestamp=datetime.now(UTC),
            is_owner=True,
            message_id=reply_msg_ids[0] if reply_msg_ids else None,
        ),
    )


@router.edited_business_message()
async def handle_edited_business_message(
    message: types.Message,
    business_buffer: BusinessBufferService,
    settings: Settings,
) -> None:
    conn_id = message.business_connection_id
    if not conn_id:
        return

    allowed_ids = frozenset(settings.allowed_user_ids_list)
    if (await _authorize_connection(message, business_buffer, allowed_ids)) is None:
        return

    message_id = getattr(message, "message_id", None)
    if not isinstance(message_id, int):
        return

    text = _describe_message_for_buffer(message)
    photo_info = _extract_photo_file_info(message)
    photo_file_id = photo_info[1] if photo_info is not None else None
    if not text and not photo_file_id:
        return

    business_buffer.update_message(
        conn_id,
        message.chat.id,
        message_id,
        text=text,
        photo_file_id=photo_file_id,
    )


@router.deleted_business_messages()
async def handle_deleted_business_messages(
    event: types.BusinessMessagesDeleted,
    business_buffer: BusinessBufferService,
) -> None:
    if not event.business_connection_id or not event.message_ids:
        return

    business_buffer.delete_messages(
        event.business_connection_id,
        event.chat.id,
        event.message_ids,
    )
