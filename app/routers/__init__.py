"""Telegram bot routers and handlers."""

from __future__ import annotations

from aiogram import Dispatcher


def setup_routers(dp: Dispatcher) -> None:
    """Register all Telegram bot routers on the dispatcher."""
    _ = dp
