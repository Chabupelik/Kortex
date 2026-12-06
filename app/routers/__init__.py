"""Telegram bot routers and handlers."""

from __future__ import annotations

from aiogram import Dispatcher

from app.routers import chat, common


def setup_routers(dp: Dispatcher) -> None:
    dp.include_router(common.router)
    dp.include_router(chat.router)
