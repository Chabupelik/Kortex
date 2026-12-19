from __future__ import annotations

from typing import Any

from aiogram import types
from aiogram.filters import BaseFilter


class ValidBusinessMessageFilter(BaseFilter):
    async def __call__(self, message: types.Message) -> dict[str, Any] | bool:
        from_user = getattr(message, "from_user", None)
        conn_id = getattr(message, "business_connection_id", None)
        if (
            from_user is None
            or bool(getattr(from_user, "is_bot", False))
            or not conn_id
            or getattr(message, "bot", None) is None
            or isinstance(getattr(message, "sender_business_bot", None), types.User)
        ):
            return False
        return {"user": from_user, "conn_id": conn_id}
