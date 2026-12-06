from __future__ import annotations

import html
import logging
from collections.abc import Iterable
from datetime import UTC, datetime, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiogram import Bot
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from app.integrations.weather import WeatherIntegration
from app.services.briefing_service import BriefingService
from app.services.reminder_service import ReminderService
from app.services.task_service import TaskService
from app.utils.telegram import (
    send_bot_html_long,
    send_bot_media_album,
    send_bot_photo_file,
)

logger = logging.getLogger(__name__)


class SchedulerService:
    def __init__(
        self,
        bot: Bot,
        reminder_service: ReminderService,
        task_service: TaskService,
        allowed_user_ids: Iterable[int],
        timezone_name: str = "Europe/Moscow",
        poll_seconds: int = 15,
        morning_digest_enabled: bool = True,
        morning_digest_cron: str = "0 8 * * *",
        weather_integration: WeatherIntegration | None = None,
        briefing_service: BriefingService | None = None,
        default_city: str = "Moscow",
    ) -> None:
        self._bot = bot
        self._reminder_service = reminder_service
        self._task_service = task_service
        self._briefing = briefing_service or BriefingService(
            reminder_service=reminder_service,
            task_service=task_service,
            weather_integration=weather_integration,
            timezone_name=timezone_name,
            default_city=default_city,
        )
        self._user_ids = list(dict.fromkeys(allowed_user_ids))
        self._tz = self._resolve_timezone(timezone_name)
        self._poll_seconds = max(5, poll_seconds)
        self._morning_digest_enabled = morning_digest_enabled
        self._morning_digest_cron = morning_digest_cron
        self._scheduler = AsyncIOScheduler(timezone=self._tz)

    @staticmethod
    def _resolve_timezone(timezone_name: str) -> tzinfo:
        try:
            return ZoneInfo(timezone_name)
        except ZoneInfoNotFoundError:
            return UTC

    def start(self) -> None:
        self._scheduler.add_job(
            self.process_due_reminders,
            trigger="interval",
            seconds=self._poll_seconds,
            id="due_reminders",
            replace_existing=True,
            max_instances=1,
        )
        if self._morning_digest_enabled and self._user_ids:
            try:
                trigger = CronTrigger.from_crontab(
                    self._morning_digest_cron,
                    timezone=self._tz,
                )
                self._scheduler.add_job(
                    self.send_morning_digest,
                    trigger=trigger,
                    id="morning_digest",
                    replace_existing=True,
                    max_instances=1,
                )
            except ValueError:
                logger.exception(
                    "Invalid MORNING_DIGEST_CRON '%s'", self._morning_digest_cron
                )
        self._scheduler.start()

    def stop(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)

    async def process_due_reminders(self) -> int:
        now = datetime.now(self._tz)
        due = await self._reminder_service.get_due_reminders(now)
        sent_count = 0
        for reminder in due:
            try:
                await self._bot.send_message(
                    chat_id=reminder.user_id,
                    text=f"⏰ <b>Напоминание:</b>\n{html.escape(reminder.text)}",
                )
            except Exception:
                logger.exception(
                    "Failed to send reminder id=%s to user_id=%s",
                    reminder.id,
                    reminder.user_id,
                )
                continue

            await self._reminder_service.finalize_sent(reminder, now)
            sent_count += 1
        return sent_count

    async def send_morning_digest(self) -> None:
        now = datetime.now(self._tz)
        shared_context = await self._briefing.prepare_shared_context(now)
        for user_id in self._user_ids:
            try:
                pkg = await self._briefing.build_briefing_package_for_user(
                    user_id,
                    now=now,
                    shared_context=shared_context,
                )
                if pkg.overview_page is not None or pkg.pages:
                    if pkg.overview_page is not None:
                        try:
                            await send_bot_photo_file(
                                self._bot, user_id, *pkg.overview_page
                            )
                        except Exception:
                            logger.warning(
                                "Failed to send briefing overview photo to user_id=%s, falling back to text",
                                user_id,
                                exc_info=True,
                            )
                            await send_bot_html_long(
                                self._bot, user_id, pkg.summary_html
                            )
                    else:
                        await send_bot_html_long(self._bot, user_id, pkg.summary_html)

                    if pkg.pages:
                        try:
                            await send_bot_media_album(
                                self._bot,
                                user_id,
                                pkg.pages,
                            )
                            continue
                        except Exception:
                            logger.warning(
                                "Failed to send briefing album to user_id=%s, falling back to text",
                                user_id,
                                exc_info=True,
                            )
                    if pkg.news_html:
                        await send_bot_html_long(self._bot, user_id, pkg.news_html)
                    continue
                await send_bot_html_long(self._bot, user_id, pkg.html_fallback)
            except Exception:
                logger.exception("Failed to send morning digest to user_id=%s", user_id)
