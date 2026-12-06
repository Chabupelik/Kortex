from __future__ import annotations

from sqlalchemy import delete, select

from app.models.chat_message import ChatMessage
from app.repositories.base import BaseRepository


class ChatMessageRepository(BaseRepository[ChatMessage]):
    """Data access layer for short-term user dialog history."""

    model = ChatMessage

    async def get_recent_messages(
        self,
        user_id: int,
        limit: int = 12,
    ) -> list[ChatMessage]:
        """Return recent messages for a user in chronological order (oldest first)."""
        if limit <= 0:
            return []

        stmt = (
            select(ChatMessage)
            .where(ChatMessage.user_id == user_id)
            .order_by(ChatMessage.id.desc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        rows = list(result.scalars().all())
        rows.reverse()
        return rows

    async def add_message(
        self,
        user_id: int,
        role: str,
        content: str,
    ) -> ChatMessage:
        """Persist a single dialog message and flush it to the session."""
        msg = ChatMessage(user_id=user_id, role=role, content=content)
        self.add(msg)
        await self.flush()
        return msg

    async def clear_history(self, user_id: int) -> int:
        """Delete all stored dialog history for a user and return deleted count."""
        stmt = delete(ChatMessage).where(ChatMessage.user_id == user_id)
        result = await self.session.execute(stmt)
        return int(getattr(result, "rowcount", 0) or 0)
