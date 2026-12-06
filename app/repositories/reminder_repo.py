from __future__ import annotations

from datetime import datetime

from sqlalchemy import delete, select, update

from app.models.reminder import Reminder
from app.repositories.base import BaseRepository


class ReminderRepository(BaseRepository[Reminder]):
    model = Reminder

    async def create_reminder(
        self,
        user_id: int,
        text: str,
        run_at: datetime,
        repeat_cron: str | None = None,
    ) -> Reminder:
        reminder = Reminder(
            user_id=user_id,
            text=text,
            run_at=run_at,
            repeat_cron=repeat_cron,
        )
        self.add(reminder)
        await self.flush()
        return reminder

    async def list_active_reminders(
        self,
        user_id: int,
        limit: int = 20,
    ) -> list[Reminder]:
        stmt = (
            select(Reminder)
            .where(Reminder.user_id == user_id, Reminder.is_sent.is_(False))
            .order_by(Reminder.run_at.asc(), Reminder.id.asc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_due_reminders(self, now: datetime) -> list[Reminder]:
        stmt = (
            select(Reminder)
            .where(Reminder.is_sent.is_(False), Reminder.run_at <= now)
            .order_by(Reminder.run_at.asc(), Reminder.id.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_reminders_between(
        self,
        user_id: int,
        start: datetime,
        end: datetime,
    ) -> list[Reminder]:
        stmt = (
            select(Reminder)
            .where(
                Reminder.user_id == user_id,
                Reminder.is_sent.is_(False),
                Reminder.run_at >= start,
                Reminder.run_at <= end,
            )
            .order_by(Reminder.run_at.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def mark_sent(self, reminder_id: int) -> None:
        stmt = update(Reminder).where(Reminder.id == reminder_id).values(is_sent=True)
        await self.session.execute(stmt)

    async def update_next_run(self, reminder_id: int, next_run_at: datetime) -> None:
        stmt = (
            update(Reminder)
            .where(Reminder.id == reminder_id)
            .values(run_at=next_run_at)
        )
        await self.session.execute(stmt)

    async def cancel_reminder(self, user_id: int, reminder_id: int) -> bool:
        stmt = delete(Reminder).where(
            Reminder.id == reminder_id,
            Reminder.user_id == user_id,
        )
        result = await self.session.execute(stmt)
        return bool(getattr(result, "rowcount", 0))
