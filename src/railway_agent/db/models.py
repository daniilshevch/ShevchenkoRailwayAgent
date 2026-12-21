"""Таблиці агента в Postgres (аналог сутностей EF Core).

Тут лише наші таблиці. Стан розмов (повідомлення, виклики інструментів, картки) зберігає
checkpointer LangGraph у власних таблицях: їх створює він сам (setup()), а Alembic їх не чіпає.
"""

from datetime import datetime
from uuid import UUID

from sqlalchemy import DateTime, Index, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

TITLE_MAX_CHARS = 120


class Base(DeclarativeBase):
    """Спільна база моделей; її metadata — опис схеми для Alembic (autogenerate)."""


class Chat(Base):
    """Чат користувача: кому належить розмова LangGraph з таким самим id (thread_id)."""

    __tablename__ = "chats"
    # Список чатів користувача — від останнього активного: індекс саме під цей запит
    __table_args__ = (Index("ix_chats_user_id_updated_at", "user_id", "updated_at"),)

    id: Mapped[UUID] = mapped_column(primary_key=True)  # = thread_id у LangGraph
    user_id: Mapped[int]  # id користувача .NET (claim NameIdentifier з JWT)
    title: Mapped[str] = mapped_column(String(TITLE_MAX_CHARS))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
