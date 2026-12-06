from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage

from app.core.config import Settings, get_settings
from app.db.database import engine
from app.db.redis_client import close_redis_client
from app.routers import setup_routers

logger = logging.getLogger(__name__)


def create_dispatcher(settings: Settings | None = None) -> Dispatcher:
    """Build and configure the aiogram Dispatcher."""
    cfg = settings or get_settings()
    dp = Dispatcher(storage=MemoryStorage())
    dp["settings"] = cfg
    setup_routers(dp)
    return dp


async def main() -> None:
    """Application entrypoint for the Kortex Telegram bot."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    settings = get_settings()
    if not settings.bot_token:
        raise RuntimeError("BOT_TOKEN environment variable is required")

    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = create_dispatcher(settings)

    try:
        logger.info("Starting Kortex Telegram bot...")
        await bot.delete_webhook(drop_pending_updates=True)
        await dp.start_polling(bot)
    finally:
        await close_redis_client()
        await engine.dispose()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
