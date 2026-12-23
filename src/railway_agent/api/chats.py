"""Список чатів користувача: перегляд, відкриття, перейменування, видалення (/chats).

Лише для тих, хто увійшов (анонім — 401): анонімні розмови не зберігаються.
Чужий чат для користувача не існує — 404, так само як неіснуючий.

Звідки дані:
- список і назви — наша таблиця chats (SQLAlchemy);
- повідомлення — стан розмови в checkpointer'і LangGraph. Звідти ж картки: це artifact'и
  інструментів, збережені разом із повідомленнями, тож відкритий старий чат виглядає
  так само, як під час розмови.
"""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from pydantic import BaseModel, Field

from railway_agent.agent import tool_group
from railway_agent.agent.purchase import CONFIRMATION_EVENT, pending_proposals, proposal_of
from railway_agent.api.chat import _ui_events
from railway_agent.api.dependencies import get_chat_repository, get_current_user_id
from railway_agent.db import Chat, ChatRepository
from railway_agent.db.models import TITLE_MAX_CHARS

router = APIRouter(prefix="/chats", tags=["chats"])


def require_user(user_id: Annotated[int | None, Depends(get_current_user_id)]) -> int:
    if user_id is None:
        raise HTTPException(401, "Увійдіть, щоб бачити збережені чати")
    return user_id


def require_chats(chats: Annotated[ChatRepository | None, Depends(get_chat_repository)]):
    if chats is None:
        raise HTTPException(503, "Збереження чатів не налаштовано")
    return chats


def get_user_checkpointer(request: Request) -> BaseCheckpointSaver:
    return request.app.state.checkpointers["user"]


UserId = Annotated[int, Depends(require_user)]
Chats = Annotated[ChatRepository, Depends(require_chats)]
Checkpointer = Annotated[BaseCheckpointSaver, Depends(get_user_checkpointer)]


class ChatSummary(BaseModel):
    id: UUID
    title: str
    created_at: datetime
    updated_at: datetime

    @classmethod
    def of(cls, chat: Chat) -> "ChatSummary":
        return cls(
            id=chat.id, title=chat.title, created_at=chat.created_at, updated_at=chat.updated_at
        )


class RenameRequest(BaseModel):
    title: str = Field(min_length=1, max_length=TITLE_MAX_CHARS)


class HistoryStep(BaseModel):
    """Виклик інструмента — як чип над відповіддю."""

    id: str
    tool: str
    group: str
    args: dict
    # stopped — відповідь перервали до результату інструмента;
    # waiting — покупка чекає на підтвердження в картці
    status: Literal["success", "error", "stopped", "waiting"]


class HistoryEvent(BaseModel):
    """Картка для UI — та сама подія, що приходила в SSE (train_cards, ticket_reserved, ...)."""

    event: str
    data: dict


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    steps: list[HistoryStep] = []
    events: list[HistoryEvent] = []


def history_messages(messages: list[BaseMessage]) -> list[HistoryMessage]:
    """Стан розмови LangGraph -> повідомлення чату, як їх бачив користувач.

    Одна відповідь агента = усе між двома репліками користувача: кілька викликів моделі,
    інструменти й текст збираються в одне повідомлення (так само, як під час стрімінгу).
    """
    result: list[HistoryMessage] = []
    answer: HistoryMessage | None = None
    steps: dict[str, HistoryStep] = {}
    for message in messages:
        if isinstance(message, HumanMessage):
            result.append(HistoryMessage(role="user", content=message.text))
            answer = None
            continue
        if answer is None:
            answer = HistoryMessage(role="assistant", content="")
            result.append(answer)
        if isinstance(message, AIMessage):
            answer.content += message.text
            for call in message.tool_calls:
                step = HistoryStep(
                    id=call["id"],
                    tool=call["name"],
                    group=tool_group(call["name"]),
                    args=call["args"],
                    status="stopped",  # стане success / error, коли знайдеться результат
                )
                steps[call["id"]] = step
                answer.steps.append(step)
        elif isinstance(message, ToolMessage):
            step = steps.get(message.tool_call_id)
            if step is not None:
                step.status = "error" if message.status == "error" else "success"
            answer.events.extend(
                HistoryEvent(event=event, data=data) for event, data in _ui_events(message)
            )
    return result


def _add_pending_confirmations(messages: list[HistoryMessage], pending_writes: list) -> None:
    """Граф зупинено на підтвердженні: після перезавантаження сторінки картка має бути жива."""
    interrupts = [i for _, channel, value in pending_writes if channel == "__interrupt__"
                  for i in value]  # fmt: skip
    if not messages:
        return
    for call_id, item in pending_proposals(interrupts).items():
        for step in messages[-1].steps:
            if step.id == call_id:
                step.status = "waiting"
        messages[-1].events.append(
            HistoryEvent(event=CONFIRMATION_EVENT, data=proposal_of(item).model_dump(mode="json"))
        )


@router.get("")
async def list_chats(user_id: UserId, chats: Chats) -> list[ChatSummary]:
    """Чати користувача, від останнього активного."""
    return [ChatSummary.of(chat) for chat in await chats.list_for_user(user_id)]


@router.get("/{chat_id}/messages")
async def chat_messages(
    chat_id: UUID, user_id: UserId, chats: Chats, checkpointer: Checkpointer
) -> list[HistoryMessage]:
    """Повідомлення чату разом із кроками агента і картками."""
    if await chats.get_owned(chat_id, user_id) is None:
        raise HTTPException(404, "Чат не знайдено")
    saved = await checkpointer.aget_tuple({"configurable": {"thread_id": str(chat_id)}})
    if saved is None:  # чат створено, а відповідь ще не почалась
        return []
    messages = history_messages(saved.checkpoint["channel_values"].get("messages", []))
    _add_pending_confirmations(messages, saved.pending_writes or [])
    return messages


@router.patch("/{chat_id}")
async def rename_chat(
    chat_id: UUID, body: RenameRequest, user_id: UserId, chats: Chats
) -> ChatSummary:
    title = " ".join(body.title.split())
    if not title:
        raise HTTPException(422, "Назва чату не може бути порожньою")
    chat = await chats.rename(chat_id, user_id, title)
    if chat is None:
        raise HTTPException(404, "Чат не знайдено")
    return ChatSummary.of(chat)


@router.delete("/{chat_id}", status_code=204)
async def delete_chat(
    chat_id: UUID, user_id: UserId, chats: Chats, checkpointer: Checkpointer
) -> Response:
    """Видаляє і запис у списку, і всю розмову (стан LangGraph)."""
    if await chats.get_owned(chat_id, user_id) is None:
        raise HTTPException(404, "Чат не знайдено")
    await checkpointer.adelete_thread(str(chat_id))
    await chats.delete(chat_id, user_id)
    return Response(status_code=204)
