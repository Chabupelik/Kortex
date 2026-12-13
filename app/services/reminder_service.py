from __future__ import annotations

from datetime import datetime, timedelta, tzinfo

from apscheduler.triggers.cron import CronTrigger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.models.reminder import Reminder
from app.repositories.reminder_repo import ReminderRepository
from app.utils.time import resolve_timezone, to_local_datetime


class ReminderService:
    def __init__(
        self,
        session_maker: async_sessionmaker[AsyncSession],
        timezone_name: str = "Europe/Moscow",
    ) -> None:
        self._session_maker = session_maker
        self._tz: tzinfo = resolve_timezone(timezone_name)

    def to_local(self, dt: datetime) -> datetime:
        return to_local_datetime(dt, self._tz)

    def parse_schedule(
        self,
        run_at: str | None,
        repeat_cron: str | None,
        delay_minutes: float | None = None,
    ) -> tuple[datetime, str | None]:
        clean_cron = (
            repeat_cron.strip() if repeat_cron and repeat_cron.strip() else None
        )
        trigger: CronTrigger | None = None
        if clean_cron is not None:
            trigger = CronTrigger.from_crontab(clean_cron, timezone=self._tz)

        if delay_minutes is not None:
            if delay_minutes <= 0:
                raise ValueError("delay_minutes must be greater than 0")
            return (
                datetime.now(self._tz) + timedelta(minutes=delay_minutes),
                clean_cron,
            )

        if run_at and run_at.strip():
            dt = datetime.fromisoformat(run_at.strip())
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=self._tz)
            return dt, clean_cron

        if trigger is not None:
            now = datetime.now(self._tz)
            next_fire = trigger.get_next_fire_time(None, now)
            if next_fire is None:
                raise ValueError("Cron expression has no upcoming run time")
            return next_fire, clean_cron

        raise ValueError(
            "Either delay_minutes, run_at ISO datetime, or repeat_cron is required"
        )

    async def create_reminder(
        self,
        user_id: int,
        text: str,
        run_at: str | None = None,
        repeat_cron: str | None = None,
        delay_minutes: float | None = None,
    ) -> Reminder:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Reminder text cannot be empty")
        scheduled_at, validated_cron = self.parse_schedule(
            run_at, repeat_cron, delay_minutes
        )

        async with self._session_maker() as session:
            repo = ReminderRepository(session)
            reminder = await repo.create_reminder(
                user_id=user_id,
                text=cleaned,
                run_at=scheduled_at,
                repeat_cron=validated_cron,
            )
            await session.commit()
            return reminder

    async def list_reminders(self, user_id: int, limit: int = 20) -> list[Reminder]:
        async with self._session_maker() as session:
            repo = ReminderRepository(session)
            return await repo.list_active_reminders(user_id=user_id, limit=limit)

    async def cancel_reminder(self, user_id: int, reminder_id: int) -> bool:
        async with self._session_maker() as session:
            repo = ReminderRepository(session)
            deleted = await repo.cancel_reminder(
                user_id=user_id, reminder_id=reminder_id
            )
            await session.commit()
            return deleted

    async def get_due_reminders(self, now: datetime | None = None) -> list[Reminder]:
        current = now or datetime.now(self._tz)
        async with self._session_maker() as session:
            repo = ReminderRepository(session)
            return await repo.get_due_reminders(current)

    async def get_reminders_between(
        self,
        user_id: int,
        start: datetime,
        end: datetime,
    ) -> list[Reminder]:
        async with self._session_maker() as session:
            repo = ReminderRepository(session)
            return await repo.get_reminders_between(user_id, start, end)

    async def finalize_sent(
        self,
        reminder: Reminder,
        now: datetime | None = None,
    ) -> None:
        current = now or datetime.now(self._tz)
        next_run: datetime | None = None
        if reminder.repeat_cron:
            trigger = CronTrigger.from_crontab(reminder.repeat_cron, timezone=self._tz)
            next_run = trigger.get_next_fire_time(current, current)

        async with self._session_maker() as session:
            repo = ReminderRepository(session)
            if next_run is not None:
                await repo.update_next_run(reminder.id, next_run)
            else:
                await repo.mark_sent(reminder.id)
            await session.commit()

    async def deactivate_reminder(self, reminder_id: int) -> None:
        async with self._session_maker() as session:
            repo = ReminderRepository(session)
            await repo.mark_sent(reminder_id)
            await session.commit()
