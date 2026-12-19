from __future__ import annotations

from aiogram import types
from aiogram.filters import BaseFilter


class HasUserFilter(BaseFilter):
    async def __call__(self, message: types.Message) -> dict[str, types.User] | bool:
        if message.from_user is None:
            return False
        return {"user": message.from_user}
