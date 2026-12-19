from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import delete, select, update

from app.models.note import Note
from app.models.task import Task
from app.repositories.base import BaseRepository


class TaskRepository(BaseRepository[Task]):
    model = Task

    async def create_task(
        self,
        user_id: int,
        title: str,
        project: str | None = None,
        deadline: datetime | None = None,
    ) -> Task:
        task = Task(
            user_id=user_id,
            title=title,
            project=project,
            deadline=deadline,
        )
        self.add(task)
        await self.flush()
        return task

    async def list_tasks(
        self,
        user_id: int,
        project: str | None = None,
        status: str | None = "pending",
        limit: int = 50,
    ) -> list[Task]:
        stmt = select(Task).where(Task.user_id == user_id)
        if status and status != "all":
            stmt = stmt.where(Task.status == status)
        if project:
            stmt = stmt.where(Task.project.ilike(project.strip()))
        stmt = stmt.order_by(Task.deadline.asc().nulls_last(), Task.id.desc()).limit(
            limit
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def complete_task(self, user_id: int, task_id: int) -> Task | None:
        stmt = select(Task).where(Task.id == task_id, Task.user_id == user_id)
        result = await self.session.execute(stmt)
        task = result.scalar_one_or_none()
        if task is None:
            return None
        task.status = "done"
        task.completed_at = datetime.now(UTC)
        await self.flush()
        return task

    async def update_task(
        self,
        user_id: int,
        task_id: int,
        *,
        title: str | None = None,
        project: str | None = None,
        deadline: datetime | None = None,
        update_project: bool = False,
        update_deadline: bool = False,
    ) -> Task | None:
        stmt = select(Task).where(Task.id == task_id, Task.user_id == user_id)
        result = await self.session.execute(stmt)
        task = result.scalar_one_or_none()
        if task is None:
            return None
        if title is not None:
            task.title = title
        if update_project:
            task.project = project
        if update_deadline:
            task.deadline = deadline
        await self.flush()
        return task

    async def get_task(self, user_id: int, task_id: int) -> Task | None:
        stmt = select(Task).where(Task.id == task_id, Task.user_id == user_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def delete_task(self, user_id: int, task_id: int) -> bool:
        await self.session.execute(
            update(Note)
            .where(Note.user_id == user_id, Note.task_id == task_id)
            .values(task_id=None)
        )
        stmt = delete(Task).where(Task.id == task_id, Task.user_id == user_id)
        result = await self.session.execute(stmt)
        return bool(getattr(result, "rowcount", 0))
