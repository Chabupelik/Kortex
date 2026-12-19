from __future__ import annotations

import asyncio
import logging
import sys
from typing import Any

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import BotCommand
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.db.database import async_session_maker, engine
from app.embeddings.local import EmbeddingProviderProtocol, LocalEmbeddingService
from app.integrations.openai_client import OpenAIClient
from app.integrations.weather import WeatherIntegration
from app.integrations.web import WebIntegration
from app.middlewares import AccessMiddleware, TypingMiddleware
from app.routers import setup_routers
from app.services.assistant_service import AssistantService, LLMClientProtocol
from app.services.briefing_service import BriefingService
from app.services.business_buffer_service import BusinessBufferService
from app.services.business_chat_service import BusinessChatService
from app.services.chat_service import ChatService
from app.services.code_runner_service import CodeRunnerService
from app.services.forward_buffer_service import ForwardBufferService
from app.services.memory_service import MemoryService
from app.services.note_service import NoteService
from app.services.reminder_service import ReminderService
from app.services.scheduler_service import SchedulerService
from app.services.task_service import TaskService
from app.tools import (
    ToolRegistry,
    register_code_tools,
    register_memory_tools,
    register_note_tools,
    register_reminder_tools,
    register_task_tools,
    register_web_tools,
)

logger = logging.getLogger(__name__)


def create_container(
    settings: Settings | None = None,
    openai_client: LLMClientProtocol | None = None,
    session_maker: async_sessionmaker[AsyncSession] | None = None,
    embedder: EmbeddingProviderProtocol | None = None,
) -> dict[str, Any]:
    cfg = settings or get_settings()
    maker = session_maker or async_session_maker
    llm_client: LLMClientProtocol = openai_client or OpenAIClient(cfg)
    embedding_service: EmbeddingProviderProtocol = embedder or LocalEmbeddingService(
        model_name=cfg.embedding_model,
        cache_dir=cfg.embedding_cache_dir,
        dim=cfg.embedding_dim,
        idle_unload_seconds=cfg.embedding_idle_unload_seconds,
    )

    memory_service = MemoryService(session_maker=maker, embedder=embedding_service)
    note_service = NoteService(session_maker=maker, timezone_name=cfg.timezone)
    task_service = TaskService(session_maker=maker, timezone_name=cfg.timezone)
    reminder_service = ReminderService(session_maker=maker, timezone_name=cfg.timezone)
    web_integration = WebIntegration(
        tavily_api_key=cfg.tavily_api_key,
        city_rss_urls=cfg.city_rss_urls_list,
        user_language=cfg.user_language,
    )
    weather_integration = WeatherIntegration(
        default_city=cfg.default_city,
        timezone_name=cfg.timezone,
        user_language=cfg.user_language,
    )
    code_runner = CodeRunnerService(timeout_seconds=cfg.python_sandbox_timeout)

    tool_registry = ToolRegistry(max_result_chars=cfg.tool_result_max_chars)
    register_memory_tools(tool_registry, memory_service)
    register_note_tools(tool_registry, note_service)
    register_task_tools(tool_registry, task_service)
    register_reminder_tools(tool_registry, reminder_service)
    register_web_tools(tool_registry, web_integration, weather_integration)
    register_code_tools(tool_registry, code_runner)

    assistant_service = AssistantService(
        llm_client=llm_client,
        timezone_name=cfg.timezone,
        default_city=cfg.default_city,
        history_limit=cfg.dialog_history_limit,
        history_max_chars=cfg.dialog_history_max_chars,
        session_maker=maker,
        memory_service=memory_service,
        tool_registry=tool_registry,
        vision_model=cfg.openai_vision_model,
        enable_intent_router=cfg.intent_router_enabled,
        router_model=cfg.openai_router_model,
        task_service=task_service,
        note_service=note_service,
        user_language=cfg.user_language,
    )
    forward_buffer = ForwardBufferService(timezone_name=cfg.timezone)
    business_buffer = BusinessBufferService(timezone_name=cfg.timezone)
    chat_service = ChatService(
        assistant_service=assistant_service,
        forward_buffer=forward_buffer,
    )
    business_chat_service = BusinessChatService(
        assistant_service=assistant_service,
        business_buffer=business_buffer,
        settings=cfg,
    )
    briefing_service = BriefingService(
        reminder_service=reminder_service,
        task_service=task_service,
        weather_integration=weather_integration,
        web_integration=web_integration,
        llm_client=llm_client,
        timezone_name=cfg.timezone,
        default_city=cfg.default_city,
        user_language=cfg.user_language,
    )
    return {
        "settings": cfg,
        "openai_client": llm_client,
        "embedding_service": embedding_service,
        "memory_service": memory_service,
        "note_service": note_service,
        "task_service": task_service,
        "reminder_service": reminder_service,
        "web_integration": web_integration,
        "weather_integration": weather_integration,
        "code_runner": code_runner,
        "tool_registry": tool_registry,
        "assistant_service": assistant_service,
        "forward_buffer": forward_buffer,
        "business_buffer": business_buffer,
        "chat_service": chat_service,
        "business_chat_service": business_chat_service,
        "briefing_service": briefing_service,
    }


def create_dispatcher(
    settings: Settings | None = None,
    container: dict[str, Any] | None = None,
    session_maker: async_sessionmaker[AsyncSession] | None = None,
) -> Dispatcher:
    deps = container or create_container(settings=settings, session_maker=session_maker)
    cfg: Settings = deps["settings"]

    dp = Dispatcher(storage=MemoryStorage())
    for key, value in deps.items():
        dp[key] = value

    access_mw = AccessMiddleware(cfg.allowed_user_ids_list)
    dp.message.outer_middleware(access_mw)
    dp.callback_query.outer_middleware(access_mw)
    dp.message.middleware(TypingMiddleware())

    setup_routers(dp)
    return dp


async def main() -> None:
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
    if not settings.openai_api_keys_list:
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
    scheduler = SchedulerService(
        bot=bot,
        reminder_service=container["reminder_service"],
        task_service=container["task_service"],
        allowed_user_ids=settings.allowed_user_ids_list,
        timezone_name=settings.timezone,
        poll_seconds=settings.reminder_poll_seconds,
        morning_digest_enabled=settings.morning_digest_enabled,
        morning_digest_cron=settings.morning_digest_cron,
        weather_integration=container["weather_integration"],
        briefing_service=container["briefing_service"],
        default_city=settings.default_city,
    )

    try:
        logger.info("Starting Kortex Telegram bot...")
        await bot.delete_webhook(drop_pending_updates=True)
        await bot.set_my_commands(
            [
                BotCommand(
                    command="briefing", description="Брифинг: погода, планы и новости"
                ),
                BotCommand(command="notes", description="Заметки и идеи"),
                BotCommand(command="reminders", description="Активные напоминания"),
                BotCommand(command="tasks", description="Открытые задачи"),
                BotCommand(command="clear", description="Очистить контекст диалога"),
                BotCommand(command="help", description="Что умеет бот"),
            ]
        )
        scheduler.start()
        await dp.start_polling(bot)
    finally:
        scheduler.stop()
        await forward_buffer.stop()
        if isinstance(container.get("embedding_service"), LocalEmbeddingService):
            container["embedding_service"].close()
        if isinstance(openai_client, OpenAIClient):
            await openai_client.close()
        await engine.dispose()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(main())
