from __future__ import annotations

from aiogram import Dispatcher

from app.routers import (
    briefing,
    business,
    callbacks,
    chat,
    common,
    notes,
    reminders,
    tasks,
)


def setup_routers(dp: Dispatcher) -> None:
    dp.include_router(common.router)
    dp.include_router(notes.router)
    dp.include_router(tasks.router)
    dp.include_router(reminders.router)
    dp.include_router(briefing.router)
    dp.include_router(callbacks.router)
    dp.include_router(business.router)
    dp.include_router(chat.router)
