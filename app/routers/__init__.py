"""Telegram bot routers and handlers."""

from __future__ import annotations

from aiogram import Dispatcher

from app.routers import callbacks, chat, common


def setup_routers(dp: Dispatcher) -> None:
    """Register all Telegram bot routers on the dispatcher."""
    dp.include_router(common.router)
    dp.include_router(callbacks.router)
    # Catch-all assistant chat router must be mounted after command/callback routers.
    dp.include_router(chat.router)
