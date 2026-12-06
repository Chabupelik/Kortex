from __future__ import annotations

import html
import logging
from collections.abc import Iterable
from datetime import UTC, datetime, time, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from aiogram import Bot
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from app.integrations.weather import WeatherIntegration
from app.services.reminder_service import ReminderService
from app.services.task_service import TaskService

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
    ) -> None:
        self._bot = bot
        self._reminder_service = reminder_service
        self._task_service = task_service
        self._weather = weather_integration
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
        day_start = datetime.combine(now.date(), time.min, tzinfo=self._tz)
        day_end = datetime.combine(now.date(), time.max, tzinfo=self._tz)

        weather_line = await self._weather.format_brief_today() if self._weather else ""
        for user_id in self._user_ids:
            try:
                reminders = await self._reminder_service.get_reminders_between(
                    user_id, day_start, day_end
                )
                tasks = await self._task_service.list_tasks(
                    user_id, status="pending", limit=10
                )
                text = self._format_digest(now, reminders, tasks, weather_line)
                await self._bot.send_message(chat_id=user_id, text=text)
            except Exception:
                logger.exception("Failed to send morning digest to user_id=%s", user_id)

    def _format_digest(
        self,
        now: datetime,
        reminders: list,
        tasks: list,
        weather_line: str = "",
    ) -> str:
        lines = [f"☀️ <b>Утренний брифинг ({now.strftime('%d.%m.%Y')}):</b>"]
        if weather_line:
            lines.append(f"\n{weather_line}")

        if reminders:
            lines.append("\n<b>Напоминания на сегодня:</b>")
            for rem in reminders:
                local_dt = rem.run_at.astimezone(self._tz)
                lines.append(
                    f"• {local_dt.strftime('%H:%M')} — {html.escape(rem.text)}"
                )
        else:
            lines.append("\nНапоминаний на сегодня нет.")

        if tasks:
            lines.append("\n<b>Актуальные задачи:</b>")
            for task in tasks:
                proj = f"[{html.escape(task.project)}] " if task.project else ""
                lines.append(f"• {proj}{html.escape(task.title)}")
        else:
            lines.append("\nОткрытых задач нет.")

        return "\n".join(lines)
