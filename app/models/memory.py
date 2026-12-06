from __future__ import annotations

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, BigInteger, Index, String, Text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, BigIntPK, TimestampMixin

EMBEDDING_DIMENSIONS = 384

TagsColumnType = ARRAY(String(64)).with_variant(JSON(), "sqlite")


class Memory(TimestampMixin, Base):
    """Long-term semantic memory entry backed by pgvector embeddings."""

    __tablename__ = "memories"
    __table_args__ = (
        Index(
            "ix_memories_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(BigIntPK, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(BigInteger, index=True, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(
        String(64),
        default="general",
        server_default="general",
        index=True,
        nullable=False,
    )
    tags: Mapped[list[str]] = mapped_column(
        TagsColumnType,
        default=list,
        nullable=False,
    )
    embedding: Mapped[list[float]] = mapped_column(
        Vector(EMBEDDING_DIMENSIONS),
        nullable=False,
    )
