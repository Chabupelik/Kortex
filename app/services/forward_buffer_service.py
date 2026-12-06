from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiogram import types

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ForwardedItem:
    """Single forwarded message normalized for prompt context."""

    sender: str
    sent_at: str | None
    text: str


@dataclass(slots=True)
class PendingForwardBatch:
    """Collected forwarded messages awaiting user instruction or button click."""

    items: list[ForwardedItem] = field(default_factory=list)
    prompt_chat_id: int | None = None
    prompt_message_id: int | None = None
    updated_at: float = field(default_factory=time.monotonic)


class ForwardBufferService:
    """Buffers bursts of forwarded Telegram messages before prompting the user."""

    def __init__(
        self,
        timezone_name: str = "Europe/Moscow",
        debounce_seconds: float = 1.0,
        ttl_seconds: float = 900.0,
        max_chars: int = 6000,
    ) -> None:
        self._tz = self._resolve_timezone(timezone_name)
        self._debounce_seconds = max(0.01, debounce_seconds)
        self._ttl_seconds = ttl_seconds
        self._max_chars = max_chars
        self._staging: dict[int, list[ForwardedItem]] = {}
        self._timers: dict[int, asyncio.Task[None]] = {}
        self._pending: dict[int, PendingForwardBatch] = {}

    @staticmethod
    def _resolve_timezone(timezone_name: str) -> tzinfo | None:
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            return None

    def format_origin(self, message: types.Message) -> tuple[str, str | None]:
        """Extract human-readable sender label and formatted timestamp from forward_origin."""
        origin = getattr(message, "forward_origin", None)
        if origin is None:
            return "Неизвестный источник", None

        sent_at: str | None = None
        origin_date: datetime | None = getattr(origin, "date", None)
        if origin_date is not None:
            local_dt = (
                origin_date.astimezone(self._tz)
                if self._tz is not None
                else origin_date
            )
            sent_at = local_dt.strftime("%d.%m %H:%M")

        if isinstance(origin, types.MessageOriginUser):
            user = origin.sender_user
            sender = user.full_name
            if user.username:
                sender = f"{sender} (@{user.username})"
            return sender, sent_at

        if isinstance(origin, types.MessageOriginHiddenUser):
            return origin.sender_user_name, sent_at

        if isinstance(origin, types.MessageOriginChat):
            title = origin.sender_chat.title or "Чат"
            if origin.author_signature:
                return f"{title} / {origin.author_signature}", sent_at
            return title, sent_at

        if isinstance(origin, types.MessageOriginChannel):
            title = origin.chat.title or "Канал"
            if origin.author_signature:
                return f"{title} / {origin.author_signature}", sent_at
            return title, sent_at

        return "Неизвестный источник", sent_at

    def enqueue(
        self,
        user_id: int,
        chat_id: int,
        item: ForwardedItem,
        on_ready: Callable[[int, int, PendingForwardBatch], Awaitable[None]],
    ) -> None:
        """Add a forwarded item and reset the short burst-collection timer."""
        self._evict_expired(user_id)
        self._staging.setdefault(user_id, []).append(item)

        old_task = self._timers.pop(user_id, None)
        if old_task is not None and not old_task.done():
            old_task.cancel()

        self._timers[user_id] = asyncio.create_task(
            self._flush_after_delay(user_id, chat_id, on_ready)
        )

    async def _flush_after_delay(
        self,
        user_id: int,
        chat_id: int,
        on_ready: Callable[[int, int, PendingForwardBatch], Awaitable[None]],
    ) -> None:
        try:
            await asyncio.sleep(self._debounce_seconds)
            staged = self._staging.pop(user_id, [])
            if not staged:
                return

            batch = self._pending.get(user_id)
            if batch is None:
                batch = PendingForwardBatch(items=staged)
                self._pending[user_id] = batch
            else:
                batch.items.extend(staged)
                batch.updated_at = time.monotonic()

            await on_ready(user_id, chat_id, batch)
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception(
                "Failed to flush forwarded message batch for user_id=%s", user_id
            )
        finally:
            current = asyncio.current_task()
            if self._timers.get(user_id) is current:
                self._timers.pop(user_id, None)

    def set_prompt_message(
        self,
        user_id: int,
        chat_id: int,
        message_id: int,
    ) -> None:
        """Remember the status message ID so buttons can be cleared later."""
        batch = self._pending.get(user_id)
        if batch is not None:
            batch.prompt_chat_id = chat_id
            batch.prompt_message_id = message_id

    def _evict_expired(self, user_id: int) -> None:
        batch = self._pending.get(user_id)
        if batch is None:
            return
        if time.monotonic() - batch.updated_at > self._ttl_seconds:
            self._pending.pop(user_id, None)

    def pop_pending(
        self,
        user_id: int,
    ) -> tuple[str, tuple[int, int] | None] | None:
        """Consume all staged/pending forwarded items and return formatted context."""
        self._evict_expired(user_id)

        timer = self._timers.pop(user_id, None)
        if timer is not None and not timer.done():
            timer.cancel()

        staged = self._staging.pop(user_id, [])
        batch = self._pending.pop(user_id, None)

        items: list[ForwardedItem] = []
        prompt_ref: tuple[int, int] | None = None
        if batch is not None:
            items.extend(batch.items)
            if batch.prompt_chat_id is not None and batch.prompt_message_id is not None:
                prompt_ref = (batch.prompt_chat_id, batch.prompt_message_id)
        items.extend(staged)

        if not items:
            return None

        return self._format_items(items), prompt_ref

    def _format_items(self, items: list[ForwardedItem]) -> str:
        blocks: list[str] = ["[Пересланные сообщения]:"]
        for idx, item in enumerate(items, start=1):
            meta = f"{item.sender}, {item.sent_at}" if item.sent_at else item.sender
            blocks.append(f"{idx}. [{meta}]:\n{item.text}")

        combined = "\n\n".join(blocks)
        if len(combined) > self._max_chars:
            return f"{combined[: self._max_chars].rstrip()}\n…[обрезано]"
        return combined

    def clear(self, user_id: int) -> bool:
        """Discard any buffered or pending forwarded messages for a user."""
        had_data = user_id in self._staging or user_id in self._pending
        timer = self._timers.pop(user_id, None)
        if timer is not None and not timer.done():
            timer.cancel()
        self._staging.pop(user_id, None)
        self._pending.pop(user_id, None)
        return had_data

    async def stop(self) -> None:
        """Cancel all active debounce tasks during application shutdown."""
        tasks = list(self._timers.values())
        self._timers.clear()
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
