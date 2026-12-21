"""Репозиторій чатів: усі запити до таблиці chats (аналог репозиторію над DbContext).

Кожен метод відкриває власну сесію (одиницю роботи) і завершує її. Не сесія на весь запит:
відповідь агента — потік SSE, і сесія, відкрита на весь потік, тримала б з'єднання
з базою хвилину-дві. Тут же кожна операція бере з'єднання з пулу на мілісекунди.

Методи, що отримують user_id, повертають лише чати цього користувача: чужий чат
виглядає так само, як відсутній (None / False), щоб не можна було дізнатися, що він існує.
"""

import re
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from railway_agent.db.models import TITLE_MAX_CHARS, Chat

# Назва з першого повідомлення: коротка, щоб уміщалась у списку чатів
AUTO_TITLE_CHARS = 60
MAX_CHATS_LISTED = 100


def make_title(message: str, limit: int = AUTO_TITLE_CHARS) -> str:
    """Назва чату з першого повідомлення: один рядок, обрізаний по межі слова."""
    text = re.sub(r"\s+", " ", message).strip()
    if len(text) <= limit:
        return text or "Новий чат"
    cut = text[:limit].rsplit(" ", 1)[0] or text[:limit]
    return cut.rstrip(" ,.;:-") + "…"


def _now() -> datetime:
    return datetime.now(UTC)


class ChatRepository:
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self._sessions = sessions

    async def list_for_user(self, user_id: int, limit: int = MAX_CHATS_LISTED) -> list[Chat]:
        """Чати користувача, від останнього активного."""
        query = (
            select(Chat)
            .where(Chat.user_id == user_id)
            .order_by(Chat.updated_at.desc())
            .limit(limit)
        )
        async with self._sessions() as session:
            return list(await session.scalars(query))

    async def get_owned(self, chat_id: UUID, user_id: int) -> Chat | None:
        """Чат, лише якщо він належить користувачу."""
        async with self._sessions() as session:
            chat = await session.get(Chat, chat_id)
        return chat if chat is not None and chat.user_id == user_id else None

    async def create(self, chat_id: UUID, user_id: int, title: str) -> Chat:
        now = _now()
        chat = Chat(
            id=chat_id,
            user_id=user_id,
            title=title[:TITLE_MAX_CHARS],
            created_at=now,
            updated_at=now,
        )
        async with self._sessions() as session, session.begin():
            session.add(chat)
        return chat

    async def touch(self, chat_id: UUID) -> None:
        """Нове повідомлення в чаті: піднімає його нагору списку."""
        async with self._sessions() as session, session.begin():
            await session.execute(update(Chat).where(Chat.id == chat_id).values(updated_at=_now()))

    async def rename(self, chat_id: UUID, user_id: int, title: str) -> Chat | None:
        async with self._sessions() as session, session.begin():
            chat = await session.get(Chat, chat_id)
            if chat is None or chat.user_id != user_id:
                return None
            chat.title = title[:TITLE_MAX_CHARS]
        return chat

    async def delete(self, chat_id: UUID, user_id: int) -> bool:
        """True, якщо чат був і належав користувачу."""
        query = delete(Chat).where(Chat.id == chat_id, Chat.user_id == user_id)
        async with self._sessions() as session, session.begin():
            result = await session.execute(query)
        return result.rowcount > 0
