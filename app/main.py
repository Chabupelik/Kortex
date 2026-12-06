from __future__ import annotations

import asyncio
import logging
import sys
from typing import Any

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.db.database import async_session_maker, engine
from app.db.redis_client import close_redis_client
from app.integrations.openai_client import OpenAIClient
from app.middlewares import AccessMiddleware, DbSessionMiddleware, TypingMiddleware
from app.routers import setup_routers
from app.services.assistant_service import AssistantService, LLMClientProtocol
from app.services.forward_buffer_service import ForwardBufferService

logger = logging.getLogger(__name__)


def create_container(
    settings: Settings | None = None,
    openai_client: LLMClientProtocol | None = None,
) -> dict[str, Any]:
    """Assemble application dependencies for Dispatcher injection."""
    cfg = settings or get_settings()
    llm_client: LLMClientProtocol = openai_client or OpenAIClient(cfg)
    assistant_service = AssistantService(
        llm_client=llm_client,
        timezone_name=cfg.timezone,
        default_city=cfg.default_city,
        history_limit=cfg.dialog_history_limit,
        history_max_chars=cfg.dialog_history_max_chars,
    )
    forward_buffer = ForwardBufferService(timezone_name=cfg.timezone)
    return {
        "settings": cfg,
        "openai_client": llm_client,
        "assistant_service": assistant_service,
        "forward_buffer": forward_buffer,
    }


def create_dispatcher(
    settings: Settings | None = None,
    container: dict[str, Any] | None = None,
    session_maker: async_sessionmaker[AsyncSession] | None = None,
) -> Dispatcher:
    """Build and configure the aiogram Dispatcher with middlewares and routers."""
    deps = container or create_container(settings)
    cfg: Settings = deps["settings"]

    dp = Dispatcher(storage=MemoryStorage())
    for key, value in deps.items():
        dp[key] = value

    access_mw = AccessMiddleware(cfg.allowed_user_ids_list)
    db_mw = DbSessionMiddleware(session_maker or async_session_maker)

    dp.message.outer_middleware(access_mw)
    dp.callback_query.outer_middleware(access_mw)
    dp.message.middleware(TypingMiddleware())
    dp.message.middleware(db_mw)
    dp.callback_query.middleware(db_mw)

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

    container = create_container()
    settings: Settings = container["settings"]
    if not settings.bot_token:
        raise RuntimeError("BOT_TOKEN environment variable is required")
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is required")
    if not settings.allowed_user_ids_list:
        logger.warning(
            "ALLOWED_USER_IDS is empty; all incoming users will be denied access"
        )

    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dp = create_dispatcher(settings=settings, container=container)
    openai_client = container["openai_client"]
    forward_buffer: ForwardBufferService = container["forward_buffer"]

    try:
        logger.info("Starting Kortex Telegram bot...")
        await bot.delete_webhook(drop_pending_updates=True)
        await dp.start_polling(bot)
    finally:
        await forward_buffer.stop()
        if isinstance(openai_client, OpenAIClient):
            await openai_client.close()
        await close_redis_client()
        await engine.dispose()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
