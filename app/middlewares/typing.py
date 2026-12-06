from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware, types
from aiogram.dispatcher.flags import get_flag
from aiogram.utils.chat_action import ChatActionSender


class TypingMiddleware(BaseMiddleware):
    async def __call__(
        self,
        handler: Callable[[types.TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: types.TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if (
            not isinstance(event, types.Message)
            or event.bot is None
            or get_flag(data, "skip_typing")
        ):
            return await handler(event, data)

        async with ChatActionSender.typing(bot=event.bot, chat_id=event.chat.id):
            return await handler(event, data)
