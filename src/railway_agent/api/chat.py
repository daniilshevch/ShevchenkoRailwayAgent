"""Розмова з агентом: POST /chat (відповідь цілком) і POST /chat/stream (SSE-потік).

Історію розмови зберігає СЕРВЕР (LangGraph checkpointer) під thread_id. Клієнт надсилає
лише нове повідомлення і thread_id; для першого повідомлення thread_id не потрібен —
сервер створить нову розмову й поверне її id (у відповіді /chat або першою подією стріму).

Хто увійшов — розмова зберігається в Postgres і з'являється в його списку чатів (/chats);
продовжити її може лише власник (чужий thread_id — 404). Анонімна розмова живе лише
в пам'яті процесу і в базу не потрапляє.

/chat зручний для Swagger і тестів: відповідь, кроки агента (інструменти) і токени.
/chat/stream — для фронтенду: текст з'являється по мірі генерації, а виклики
інструментів видно одразу ("шукаю поїзди..."), ще до відповіді моделі.
"""

import logging
from collections.abc import AsyncIterator
from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from railway_agent.agent import RECURSION_LIMIT, AgentContext, Cart, CartSeat, tool_group
from railway_agent.agent.graph import AGENT_NODE
from railway_agent.agent.pages import describe_page
from railway_agent.api.dependencies import (
    get_agent_graph,
    get_backend_client,
    get_bearer_token,
    get_chat_repository,
    get_current_user_id,
    get_station_resolver,
)
from railway_agent.backend_client import BackendClient
from railway_agent.db import ChatRepository, make_title
from railway_agent.stations import StationResolver

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

# Обмеження на вхід: захист від випадково (чи навмисно) величезних запитів до LLM.
# Довжину історії обмежує вікно в графі (HISTORY_WINDOW).
MAX_MESSAGE_CHARS = 4000
PREVIEW_CHARS = 300

RECURSION_ERROR_TEXT = "Агент не зміг завершити відповідь за дозволену кількість кроків"

Graph = Annotated[CompiledStateGraph, Depends(get_agent_graph)]
Backend = Annotated[BackendClient, Depends(get_backend_client)]
Stations = Annotated[StationResolver, Depends(get_station_resolver)]
Token = Annotated[str | None, Depends(get_bearer_token)]
UserId = Annotated[int | None, Depends(get_current_user_id)]
Chats = Annotated[ChatRepository | None, Depends(get_chat_repository)]


class CartSeatIn(BaseModel):
    """Місце з кошика сайту: лише те, що потрібно для перевірки ліміту й дублікатів."""

    train_race_id: str = Field(max_length=100)
    carriage: int
    place: int


class ChatRequest(BaseModel):
    """Нове повідомлення користувача в розмові thread_id (без thread_id — нова розмова)."""

    # UUID, а не довільний рядок: id генерує сервер, вгадати чужий практично неможливо
    thread_id: UUID | None = None
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    # Кошик живе в браузері, тому його стан надсилає фронтенд. Моделі він не показується
    cart: list[CartSeatIn] = Field(default=[], max_length=20)
    # Шлях сторінки, яку зараз бачить користувач («/21SH_2026_12_12/Odesa-Holovna/Lviv/carriages»).
    # Моделі йде не він, а опис з describe_page: лише відомі сторінки, без довільного тексту
    page: str | None = Field(default=None, max_length=300)

    model_config = {
        "json_schema_extra": {"examples": [{"message": "Поїзди Львів - Одеса 2 лютого 2026?"}]}
    }


class ToolStep(BaseModel):
    tool: str
    group: str  # глобальна група для інтерфейсу: search / navigation / booking / info
    args: dict
    result_preview: str  # початок того, що інструмент повернув моделі
    # дані для UI (artifact), напр. картки поїздів; моделі не надсилались
    ui: dict | list[dict] | None = None


class TokenUsage(BaseModel):
    input_tokens: int = 0
    # з них узято з кешу провайдера (OpenAI кешує однаковий початок запиту — він дешевший)
    cached_input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0

    def add(self, message: AIMessage) -> None:
        self.model_calls += 1
        if message.usage_metadata:
            self.input_tokens += message.usage_metadata.get("input_tokens", 0)
            self.output_tokens += message.usage_metadata.get("output_tokens", 0)
            details = message.usage_metadata.get("input_token_details") or {}
            self.cached_input_tokens += details.get("cache_read", 0)

    def log(self, thread_id: UUID) -> None:
        """Підсумок однієї відповіді (деталі кожного виклику моделі — у логах графа)."""
        logger.info(
            "Відповідь у розмові %s: викликів моделі %d, токени: вхід %d (кеш %d), вихід %d",
            str(thread_id)[:8],
            self.model_calls,
            self.input_tokens,
            self.cached_input_tokens,
            self.output_tokens,
        )


class ChatResponse(BaseModel):
    thread_id: UUID  # передати в наступному запиті, щоб продовжити розмову
    answer: str
    steps: list[ToolStep]  # кроки лише цієї відповіді
    usage: TokenUsage


async def resolve_thread(request: ChatRequest, user_id: UserId, chats: Chats) -> UUID:
    """thread_id для цієї відповіді: існуючий чат власника або новий.

    Залежність, а не код усередині ендпоінта: так 404 повертається ще ДО початку
    SSE-потоку (після першої події HTTP-статус уже не змінити).
    """
    if user_id is None or chats is None:  # анонім або історію не налаштовано
        return request.thread_id or uuid4()
    if request.thread_id is None:
        thread_id = uuid4()
        await chats.create(thread_id, user_id, make_title(request.message))
        return thread_id
    if await chats.get_owned(request.thread_id, user_id) is None:
        raise HTTPException(404, "Чат не знайдено")
    await chats.touch(request.thread_id)
    return request.thread_id


ThreadId = Annotated[UUID, Depends(resolve_thread)]


def _prepare(
    thread_id: UUID,
    request: ChatRequest,
    backend: BackendClient,
    stations: StationResolver,
    token: str | None,
) -> tuple[dict, AgentContext, dict]:
    """Вхід графа, контекст запиту і конфіг запуску — спільне для обох ендпоінтів.

    Вхід — лише нове повідомлення: checkpointer сам підставить попередній стан розмови.
    JWT іде в context (на один запит), а не в стан: у збереженій історії токенів немає.
    """
    graph_input = {"messages": [HumanMessage(request.message)]}
    cart = Cart([CartSeat(seat.train_race_id, seat.carriage, seat.place) for seat in request.cart])
    page = describe_page(request.page, stations)
    context = AgentContext(backend=backend, stations=stations, token=token, cart=cart, page=page)
    config = {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": str(thread_id)}}
    return graph_input, context, config


def _current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Повідомлення поточної відповіді: усе після останньої репліки користувача."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1 :]
    return messages


def _ui_events(message: ToolMessage) -> list[tuple[str, dict]]:
    """artifact інструмента -> події для UI: [(тип, дані)].

    artifact — {"type": ..., ...дані} (одна подія) або список таких (кілька, напр. кілька
    броней за один виклик). id події — tool_call_id; у списку до нього додається номер,
    щоб фронтенд міг відрізнити картки.
    """
    artifact = message.artifact
    items = artifact if isinstance(artifact, list) else [artifact]
    events = []
    for index, item in enumerate(items):
        if isinstance(item, dict) and isinstance(item.get("type"), str):
            event_id = (
                message.tool_call_id if len(items) == 1 else f"{message.tool_call_id}:{index}"
            )
            payload = {key: value for key, value in item.items() if key != "type"}
            events.append((item["type"], {"id": event_id, **payload}))
    return events


def _collect_steps(new_messages: list[BaseMessage]) -> list[ToolStep]:
    """Зіставляє виклики інструментів моделі з їхніми результатами (за tool_call_id)."""
    results = {m.tool_call_id: m for m in new_messages if isinstance(m, ToolMessage)}
    steps = []
    for message in new_messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                result = results.get(call["id"])
                preview = str(result.content)[:PREVIEW_CHARS] if result else ""
                artifact = result.artifact if result else None
                ui = artifact if isinstance(artifact, dict | list) else None
                steps.append(
                    ToolStep(
                        tool=call["name"],
                        group=tool_group(call["name"]),
                        args=call["args"],
                        result_preview=preview,
                        ui=ui,
                    )
                )
    return steps


@router.post("/chat")
async def chat(
    request: ChatRequest,
    thread_id: ThreadId,
    graph: Graph,
    backend: Backend,
    stations: Stations,
    token: Token,
) -> ChatResponse:
    """Надіслати агенту повідомлення й отримати його відповідь цілком."""
    graph_input, context, config = _prepare(thread_id, request, backend, stations, token)
    try:
        result = await graph.ainvoke(graph_input, context=context, config=config)
    except GraphRecursionError as error:
        logger.warning("Агент перевищив ліміт кроків: %s", error)
        raise HTTPException(500, RECURSION_ERROR_TEXT) from error
    except Exception as error:  # помилки LLM-провайдера: ліміти, мережа, невалідний ключ...
        logger.exception("Помилка під час роботи агента")
        raise HTTPException(502, f"Помилка LLM-провайдера: {type(error).__name__}") from error

    # result["messages"] — уся розмова з пам'яті; кроки й токени рахуємо лише для цієї відповіді
    new_messages = _current_turn(result["messages"])
    usage = TokenUsage()
    for message in new_messages:
        if isinstance(message, AIMessage):
            usage.add(message)
    usage.log(thread_id)
    return ChatResponse(
        thread_id=thread_id,
        answer=str(result["messages"][-1].content),
        steps=_collect_steps(new_messages),
        usage=usage,
    )


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    request: ChatRequest,
    thread_id: ThreadId,
    graph: Graph,
    backend: Backend,
    stations: Stations,
    token: Token,
) -> AsyncIterator[ServerSentEvent]:
    """Те саме, що /chat, але відповідь — потік SSE-подій:

    - `thread`      {thread_id} — завжди першою: id розмови для наступних запитів;
    - `tool_call`   {id, tool, group, args} — агент вирішив викликати інструмент;
    - `tool_result` {id, tool, status, preview} — інструмент відпрацював (success / error);
    - `train_cards` {id, trains} — дані для карток поїздів (моделі не надсилаються);
    - `train_schedule`, `train_carriages` — так само дані для картки розкладу і складу;
    - `ticket_reserved` {id, ticket, ...} — місце заброньовано, квиток треба додати в кошик
      (кілька місць за один виклик — кілька подій з id виду `<tool_call_id>:<номер>`);
    - `navigate`    {id, url, label, requires_login} — відкрити сторінку сайту (адресу будує код);
    - `text`        {delta} — черговий шматок тексту відповіді;
    - `done`        {usage} — відповідь завершено;
    - `error`       {message} — збій посеред відповіді (HTTP-статус уже 200, тому подією).

    Помилки валідації, недійсний токен, чужий чат і відсутність LLM повертаються звичайними
    422 / 401 / 404 / 503, бо перевіряються ДО початку потоку.
    """
    graph_input, context, config = _prepare(thread_id, request, backend, stations, token)
    # Першою подією, ще до моделі: навіть якщо далі буде збій, клієнт знає id розмови
    yield ServerSentEvent(event="thread", data={"thread_id": str(thread_id)})
    usage = TokenUsage()
    try:
        # Два режими одночасно: "messages" — токени моделі по мірі генерації,
        # "updates" — завершені кроки вузлів (повні tool_calls, результати, токени)
        async for mode, chunk in graph.astream(
            graph_input, context=context, config=config, stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                message, metadata = chunk
                # Лише текст моделі з вузла agent (не службові повідомлення інших вузлів).
                # .text — уніфікований текст для будь-якого провайдера.
                if (
                    metadata.get("langgraph_node") == AGENT_NODE
                    and isinstance(message, AIMessageChunk)
                    and message.text
                ):
                    yield ServerSentEvent(event="text", data={"delta": message.text})
                continue

            for update in chunk.values():  # {назва вузла: що він повернув}
                for message in (update or {}).get("messages", []):
                    if isinstance(message, AIMessage):
                        usage.add(message)
                        for call in message.tool_calls:
                            yield ServerSentEvent(
                                event="tool_call",
                                data={
                                    "id": call["id"],
                                    "tool": call["name"],
                                    "group": tool_group(call["name"]),
                                    "args": call["args"],
                                },
                            )
                    elif isinstance(message, ToolMessage):
                        yield ServerSentEvent(
                            event="tool_result",
                            data={
                                "id": message.tool_call_id,
                                "tool": message.name,
                                # error — інструмент упав (виняток); очікувані проблеми
                                # (станцію не знайдено) — це success з поясненням у тексті
                                "status": message.status,
                                "preview": str(message.content)[:PREVIEW_CHARS],
                            },
                        )
                        # Дані для UI (artifact інструмента): тип стає назвою події,
                        # напр. {"type": "train_cards", "trains": [...]} -> event: train_cards
                        for event_type, payload in _ui_events(message):
                            yield ServerSentEvent(event=event_type, data=payload)
    except GraphRecursionError as error:
        logger.warning("Агент перевищив ліміт кроків: %s", error)
        yield ServerSentEvent(event="error", data={"message": RECURSION_ERROR_TEXT})
        return
    except Exception as error:
        logger.exception("Помилка під час стримінгу відповіді агента")
        message = f"Помилка LLM-провайдера: {type(error).__name__}"
        yield ServerSentEvent(event="error", data={"message": message})
        return

    usage.log(thread_id)
    yield ServerSentEvent(event="done", data={"usage": usage.model_dump()})
