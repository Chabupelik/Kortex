from __future__ import annotations

from aiogram import Dispatcher

from app.routers import business, callbacks, chat, common


def setup_routers(dp: Dispatcher) -> None:
    dp.include_router(common.router)
    dp.include_router(callbacks.router)
    dp.include_router(business.router)
    dp.include_router(chat.router)
