from __future__ import annotations

import contextlib
import html
import io
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, Literal, Protocol

from aiogram import Bot, types
from aiogram.enums import ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import BufferedInputFile, InputMediaPhoto, LinkPreviewOptions

from app.schemas.assistant import UserContext

logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LENGTH = 4096
MAX_TELEGRAM_FILE_BYTES = 15 * 1024 * 1024
_MARKDOWN_SPLIT_LENGTH = 3500
_MAX_REPLY_QUOTE_CHARS = 1000

_FENCED_CODE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n([\s\S]*?)```")
_FENCED_PLAIN_RE = re.compile(r"```([\s\S]*?)```")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s)]+)\)")
_HEADING_RE = re.compile(r"(?m)^#{1,6}[ \t]+(.+)$")
_BOLD_STAR_RE = re.compile(r"\*\*(.+?)\*\*")
_BOLD_UNDER_RE = re.compile(r"(?<!\w)__(.+?)__(?!\w)")
_STRIKE_RE = re.compile(r"~~(.+?)~~")
_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_ITALIC_UNDER_RE = re.compile(r"(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])")
_BULLET_RE = re.compile(r"(?m)^([ \t]{0,4})[-*][ \t]+")
_RETRY_AFTER_TEXT_RE = re.compile(r"try again in ([0-9hms.]+)", re.IGNORECASE)


def markdown_to_telegram_html(text: str) -> str:
    if not text:
        return ""

    tokens: list[str] = []

    def _store(rendered: str) -> str:
        idx = len(tokens)
        tokens.append(rendered)
        return f"\x00KORTEX{idx}\x00"

    def _replace_fenced(match: re.Match[str]) -> str:
        lang = match.group(1).strip()
        code = html.escape(match.group(2).rstrip("\r\n"), quote=False)
        if lang:
            safe_lang = html.escape(lang, quote=True)
            return _store(
                f'<pre><code class="language-{safe_lang}">{code}</code></pre>'
            )
        return _store(f"<pre>{code}</pre>")

    def _replace_fenced_plain(match: re.Match[str]) -> str:
        code = html.escape(match.group(1).strip("\r\n"), quote=False)
        return _store(f"<pre>{code}</pre>")

    def _replace_inline_code(match: re.Match[str]) -> str:
        code = html.escape(match.group(1), quote=False)
        return _store(f"<code>{code}</code>")

    def _replace_link(match: re.Match[str]) -> str:
        label = html.escape(match.group(1), quote=False)
        url = html.escape(match.group(2), quote=True)
        return _store(f'<a href="{url}">{label}</a>')

    rendered = _FENCED_CODE_RE.sub(_replace_fenced, text)
    rendered = _FENCED_PLAIN_RE.sub(_replace_fenced_plain, rendered)
    rendered = _INLINE_CODE_RE.sub(_replace_inline_code, rendered)
    rendered = _LINK_RE.sub(_replace_link, rendered)

    rendered = html.escape(rendered, quote=False)
    rendered = _HEADING_RE.sub(r"<b>\1</b>", rendered)
    rendered = _BOLD_STAR_RE.sub(r"<b>\1</b>", rendered)
    rendered = _BOLD_UNDER_RE.sub(r"<b>\1</b>", rendered)
    rendered = _STRIKE_RE.sub(r"<s>\1</s>", rendered)
    rendered = _ITALIC_STAR_RE.sub(r"<i>\1</i>", rendered)
    rendered = _ITALIC_UNDER_RE.sub(r"<i>\1</i>", rendered)
    rendered = _BULLET_RE.sub(r"\1• ", rendered)

    for idx, token in enumerate(tokens):
        rendered = rendered.replace(f"\x00KORTEX{idx}\x00", token)
    return rendered


def split_message(
    text: str,
    max_length: int = TELEGRAM_MAX_MESSAGE_LENGTH,
) -> list[str]:
    if not text:
        return [""]
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    remaining = text
    while remaining:
        if len(remaining) <= max_length:
            chunks.append(remaining)
            break

        split_at = remaining.rfind("\n", 0, max_length)
        if split_at <= 0:
            split_at = remaining.rfind(" ", 0, max_length)
        if split_at <= 0:
            split_at = max_length

        chunks.append(remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()

    return [chunk for chunk in chunks if chunk] or [text[:max_length]]


async def _send_html_chunks(
    send_fn: Callable[[str, ParseMode | None], Awaitable[Any]],
    html_text: str,
) -> None:
    for chunk in split_message(html_text, max_length=TELEGRAM_MAX_MESSAGE_LENGTH):
        try:
            await send_fn(chunk, ParseMode.HTML)
        except TelegramBadRequest:
            logger.warning("Telegram HTML parse failed, falling back to plain text")
            plain = html.unescape(re.sub(r"<[^>]+>", "", chunk))
            for plain_chunk in split_message(
                plain, max_length=TELEGRAM_MAX_MESSAGE_LENGTH
            ):
                await send_fn(plain_chunk, None)


async def answer_html_long(message: types.Message, html_text: str) -> None:
    preview_off = LinkPreviewOptions(is_disabled=True)
    await _send_html_chunks(
        lambda chunk, mode: message.answer(
            chunk, parse_mode=mode, link_preview_options=preview_off
        ),
        html_text,
    )


async def send_bot_html_long(bot: Bot, chat_id: int, html_text: str) -> None:
    preview_off = LinkPreviewOptions(is_disabled=True)
    await _send_html_chunks(
        lambda chunk, mode: bot.send_message(
            chat_id=chat_id,
            text=chunk,
            parse_mode=mode,
            link_preview_options=preview_off,
        ),
        html_text,
    )


def _build_media_group(
    pages: list[tuple[str, bytes]],
    caption: str | None = None,
) -> list[InputMediaPhoto]:
    clean_caption = caption[:1024] if caption else None
    media: list[InputMediaPhoto] = []
    for idx, (filename, img_bytes) in enumerate(pages[:10]):
        media.append(
            InputMediaPhoto(
                media=BufferedInputFile(img_bytes, filename=filename),
                caption=clean_caption if idx == 0 else None,
                parse_mode=ParseMode.HTML if (idx == 0 and clean_caption) else None,
            )
        )
    return media


async def answer_photo_file(
    message: types.Message,
    filename: str,
    photo_bytes: bytes,
    caption: str | None = None,
) -> None:
    clean_caption = caption[:1024] if caption else None
    await message.answer_photo(
        photo=BufferedInputFile(photo_bytes, filename=filename),
        caption=clean_caption,
        parse_mode=ParseMode.HTML if clean_caption else None,
    )


async def send_bot_photo_file(
    bot: Bot,
    chat_id: int,
    filename: str,
    photo_bytes: bytes,
    caption: str | None = None,
) -> None:
    clean_caption = caption[:1024] if caption else None
    await bot.send_photo(
        chat_id=chat_id,
        photo=BufferedInputFile(photo_bytes, filename=filename),
        caption=clean_caption,
        parse_mode=ParseMode.HTML if clean_caption else None,
    )


async def answer_media_album(
    message: types.Message,
    pages: list[tuple[str, bytes]],
    caption: str | None = None,
) -> None:
    media = _build_media_group(pages, caption=caption)
    if media:
        await message.answer_media_group(media=media)  # type: ignore[arg-type]


async def send_bot_media_album(
    bot: Bot,
    chat_id: int,
    pages: list[tuple[str, bytes]],
    caption: str | None = None,
) -> None:
    media = _build_media_group(pages, caption=caption)
    if media:
        await bot.send_media_group(chat_id=chat_id, media=media)  # type: ignore[arg-type]


async def download_telegram_file(
    bot: Bot,
    file_target: Any,
    file_size: int | None = None,
    *,
    max_bytes: int = MAX_TELEGRAM_FILE_BYTES,
) -> bytes | None:
    if file_size is not None and file_size > max_bytes:
        return None
    buffer = io.BytesIO()
    try:
        await bot.download(file_target, destination=buffer)
        raw = buffer.getvalue()
        return raw or None
    except Exception:
        logger.warning("Failed to download Telegram media", exc_info=True)
        return None


class BriefingPackageProtocol(Protocol):
    @property
    def overview_page(self) -> tuple[str, bytes] | None: ...

    @property
    def pages(self) -> list[tuple[str, bytes]]: ...

    @property
    def summary_html(self) -> str: ...

    @property
    def news_html(self) -> str: ...

    @property
    def html_fallback(self) -> str: ...


async def _deliver_briefing(
    pkg: BriefingPackageProtocol,
    *,
    send_photo: Callable[[str, bytes], Awaitable[None]],
    send_album: Callable[[list[tuple[str, bytes]]], Awaitable[None]],
    send_html: Callable[[str], Awaitable[None]],
    target_label: str,
) -> None:
    if pkg.overview_page is not None or pkg.pages:
        if pkg.overview_page is not None:
            try:
                await send_photo(*pkg.overview_page)
            except Exception:
                logger.warning(
                    "Failed to send briefing overview photo%s, falling back to HTML text",
                    target_label,
                    exc_info=True,
                )
                await send_html(pkg.summary_html)
        else:
            await send_html(pkg.summary_html)

        if pkg.pages:
            try:
                await send_album(pkg.pages)
                return
            except Exception:
                logger.warning(
                    "Failed to send briefing album%s, falling back to HTML text",
                    target_label,
                    exc_info=True,
                )
        if pkg.news_html:
            await send_html(pkg.news_html)
        return

    await send_html(pkg.html_fallback)


async def deliver_briefing_to_message(
    message: types.Message,
    pkg: BriefingPackageProtocol,
) -> None:
    await _deliver_briefing(
        pkg,
        send_photo=lambda filename, data: answer_photo_file(message, filename, data),
        send_album=lambda pages: answer_media_album(message, pages),
        send_html=lambda text: answer_html_long(message, text),
        target_label="",
    )


async def deliver_briefing_to_chat(
    bot: Bot,
    chat_id: int,
    pkg: BriefingPackageProtocol,
) -> None:
    await _deliver_briefing(
        pkg,
        send_photo=lambda filename, data: send_bot_photo_file(
            bot, chat_id, filename, data
        ),
        send_album=lambda pages: send_bot_media_album(bot, chat_id, pages),
        send_html=lambda text: send_bot_html_long(bot, chat_id, text),
        target_label=f" to user_id={chat_id}",
    )


class BriefingBuilderProtocol(Protocol):
    async def build_briefing_package_for_user(
        self,
        user_id: int,
    ) -> BriefingPackageProtocol: ...


async def send_manual_briefing(
    message: types.Message,
    user_id: int,
    briefing_service: BriefingBuilderProtocol,
) -> None:
    status_msg = await message.answer(
        "⏳ Собираю выпуск: погода, планы, новости и фото..."
    )
    try:
        pkg = await briefing_service.build_briefing_package_for_user(user_id)
    except Exception:
        logger.exception("Failed to build manual briefing")
        with contextlib.suppress(Exception):
            await status_msg.delete()
        await message.answer("Не удалось собрать брифинг. Попробуй чуть позже.")
        return

    with contextlib.suppress(Exception):
        await status_msg.delete()

    await deliver_briefing_to_message(message, pkg)


async def answer_long(
    message: types.Message,
    text: str,
    format_markdown: bool = True,
) -> None:
    chunk_limit = (
        _MARKDOWN_SPLIT_LENGTH if format_markdown else TELEGRAM_MAX_MESSAGE_LENGTH
    )
    for chunk in split_message(text, max_length=chunk_limit):
        if not format_markdown:
            await message.answer(chunk, parse_mode=None)
            continue

        rendered = markdown_to_telegram_html(chunk)
        if len(rendered) > TELEGRAM_MAX_MESSAGE_LENGTH:
            for plain_chunk in split_message(
                chunk, max_length=TELEGRAM_MAX_MESSAGE_LENGTH
            ):
                await message.answer(plain_chunk, parse_mode=None)
            continue

        try:
            await message.answer(rendered, parse_mode=ParseMode.HTML)
        except TelegramBadRequest:
            logger.warning("Telegram HTML parse failed, falling back to plain text")
            await message.answer(chunk, parse_mode=None)


def extract_reply_text(message: types.Message) -> str | None:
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


def build_user_context(
    user: types.User | None,
    chat: types.Chat | None,
    input_mode: Literal["text", "voice"] = "text",
    reply_to_text: str | None = None,
) -> UserContext | None:
    if user is None:
        return None

    return UserContext(
        user_id=user.id,
        full_name=(getattr(user, "full_name", "") or "").strip(),
        username=getattr(user, "username", None),
        language_code=getattr(user, "language_code", None),
        chat_type=getattr(chat, "type", None),
        input_mode=input_mode,
        reply_to_text=reply_to_text,
    )


def format_rate_limit_message(exc: Exception) -> str:
    match = _RETRY_AFTER_TEXT_RE.search(str(exc))
    if match:
        raw_wait = match.group(1).rstrip(".")
        wait_hint = re.sub(r"\.\d+s$", "s", raw_wait)
        return f"Лимит запросов или токенов API (429). Попробуй через {wait_hint}."
    return "Лимит запросов или токенов API (429). Попробуй чуть позже."
