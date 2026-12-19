from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from aiogram import BaseMiddleware, types

logger = logging.getLogger(__name__)


class AccessMiddleware(BaseMiddleware):
    def __init__(self, allowed_user_ids: Iterable[int]) -> None:
        self._allowed_user_ids = frozenset(allowed_user_ids)

    async def __call__(
        self,
        handler: Callable[[types.TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: types.TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        from_user = getattr(event, "from_user", None)
        if from_user is None or from_user.is_bot:
            return None

        if from_user.id not in self._allowed_user_ids:
            logger.warning(
                "Unauthorized access blocked: user_id=%s username=%s",
                from_user.id,
                from_user.username,
            )
            if isinstance(event, types.CallbackQuery):
                try:
                    await event.answer("Доступ запрещён", show_alert=True)
                except Exception:
                    logger.debug(
                        "Failed to answer unauthorized callback query for user_id=%s",
                        from_user.id,
                        exc_info=True,
                    )
            return None

        return await handler(event, data)
