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

Купівля квитків зупиняє відповідь подією purchase_confirmation. Рішення з картки надсилають
на POST /chat/confirm, і той самий потік подій триває з місця зупинки.
"""

import logging
from collections.abc import AsyncIterator, Iterator
from typing import Annotated, Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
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
from langgraph.types import Command, Interrupt
from pydantic import BaseModel, Field, ValidationError

from railway_agent.adapters.reservation import CartTicket
from railway_agent.agent import RECURSION_LIMIT, AgentContext, Cart, CartSeat, tool_group
from railway_agent.agent.graph import AGENT_NODE
from railway_agent.agent.pages import describe_page
from railway_agent.agent.purchase import (
    CONFIRMATION_EVENT,
    Passenger,
    PurchaseDecision,
    PurchaseProposal,
    close_unanswered_calls,
    pending_proposals,
    proposal_of,
)
from railway_agent.agent.reply_text import ReplyFilter
from railway_agent.agent.steps import STEP_EVENT, STEPS_EVENT
from railway_agent.api.dependencies import (
    get_agent_graph,
    get_backend_client,
    get_bearer_token,
    get_chat_repository,
    get_current_user_id,
    get_station_resolver,
    get_tracing,
)
from railway_agent.backend_client import BackendClient
from railway_agent.db import ChatRepository, make_title
from railway_agent.stations import StationResolver
from railway_agent.tracing import Tracing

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
Tracer = Annotated[Tracing, Depends(get_tracing)]


class CartSeatIn(BaseModel):
    """Місце з кошика сайту: для ліміту й дублікатів, а заброньоване — ще й для купівлі."""

    train_race_id: str = Field(max_length=100)
    carriage: int
    place: int
    # Квиток у форматі кошика (CartTicket), якщо місце вже заброньовано. Без суворої схеми:
    # через дивний запис у кошику не має падати звичайне питання про розклад
    ticket: dict[str, Any] | None = None

    def to_seat(self) -> CartSeat:
        ticket = None
        if self.ticket is not None:
            try:
                ticket = CartTicket.model_validate(self.ticket)
            except ValidationError as error:
                logger.warning("Квиток з кошика не розібрано: %d помилок", error.error_count())
        return CartSeat(self.train_race_id, self.carriage, self.place, ticket)


class ChatRequest(BaseModel):
    """Нове повідомлення користувача в розмові thread_id (без thread_id — нова розмова)."""

    # UUID, а не довільний рядок: id генерує сервер, вгадати чужий практично неможливо
    thread_id: UUID | None = None
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    # Кошик живе в браузері, тому його стан надсилає фронтенд. Модель бачить лише короткий
    # опис (поїзд, вагон, місце, ціна), без ідентифікаторів броні
    cart: list[CartSeatIn] = Field(default=[], max_length=20)
    # Шлях сторінки, яку зараз бачить користувач («/21SH_2026_12_12/Odesa-Holovna/Lviv/carriages»).
    # Моделі йде не він, а опис з describe_page: лише відомі сторінки, без довільного тексту
    page: str | None = Field(default=None, max_length=300)

    model_config = {
        "json_schema_extra": {"examples": [{"message": "Поїзди Львів - Одеса 2 лютого 2026?"}]}
    }


class PassengerIn(BaseModel):
    ticket_id: int
    name: str = Field(min_length=1, max_length=100)
    surname: str = Field(min_length=1, max_length=100)

    model_config = {"str_strip_whitespace": True}


class ConfirmRequest(BaseModel):
    """Рішення з картки купівлі. Імена пасажирів не зберігаються і моделі не надсилаються."""

    thread_id: UUID
    confirmation_id: str = Field(max_length=200)  # id події purchase_confirmation
    action: Literal["confirm", "cancel"]
    passengers: list[PassengerIn] = Field(default=[], max_length=20)
    cart: list[CartSeatIn] = Field(default=[], max_length=20)
    page: str | None = Field(default=None, max_length=300)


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
    # Агент просить підтвердити покупку; відповідь — через POST /chat/confirm
    confirmation: PurchaseProposal | None = None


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


def _run_config(thread_id: UUID) -> dict:
    return {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": str(thread_id)}}


def _context(
    request: ChatRequest | ConfirmRequest,
    backend: BackendClient,
    stations: StationResolver,
    token: str | None,
    decision: PurchaseDecision | None = None,
) -> AgentContext:
    """JWT та імена пасажирів ідуть у context (на один запит), а не в стан: у збереженій
    історії їх немає."""
    return AgentContext(
        backend=backend,
        stations=stations,
        token=token,
        cart=Cart([seat.to_seat() for seat in request.cart]),
        page=describe_page(request.page, stations),
        decision=decision,
    )


async def message_input(request: ChatRequest, thread_id: ThreadId, graph: Graph) -> dict:
    """Вхід графа — лише нове повідомлення: попередній стан підставить checkpointer.

    Якщо граф чекав на підтвердження покупки, нове повідомлення її скасовує.
    """
    state = await graph.aget_state(_run_config(thread_id))
    closed = close_unanswered_calls(
        state.values.get("messages", []), pending_proposals(state.interrupts)
    )
    return {"messages": [*closed, HumanMessage(request.message)]}


MessageInput = Annotated[dict, Depends(message_input)]


def _single_decision(request: ConfirmRequest, http_request: Request) -> Iterator[None]:
    """Одна покупка — одне рішення: подвійне натискання чи друга вкладка отримають 409.

    Множина в пам'яті процесу: агент працює одним процесом. Між процесами від подвійної
    купівлі захищає сам .NET API (бронь уже не в статусі Booking_In_Progress).
    """
    active: set[str] = http_request.app.state.active_decisions
    if request.confirmation_id in active:
        raise HTTPException(409, "Це підтвердження вже обробляється")
    active.add(request.confirmation_id)
    try:
        yield
    finally:
        active.discard(request.confirmation_id)


async def resolve_decision(
    request: ConfirmRequest,
    graph: Graph,
    user_id: UserId,
    chats: Chats,
    _: Annotated[None, Depends(_single_decision)],
) -> tuple[Interrupt, PurchaseDecision]:
    """Рішення людини разом із пропозицією зі стану графа. Усі відмови — ще до SSE-потоку."""
    if user_id is None:
        raise HTTPException(401, "Увійдіть, щоб купувати квитки")
    if chats is not None:
        if await chats.get_owned(request.thread_id, user_id) is None:
            raise HTTPException(404, "Чат не знайдено")
        await chats.touch(request.thread_id)
    state = await graph.aget_state(_run_config(request.thread_id))
    waiting = pending_proposals(state.interrupts).get(request.confirmation_id)
    if waiting is None:
        raise HTTPException(409, "Ця покупка вже не чекає на підтвердження")
    proposal = proposal_of(waiting)
    confirmed = request.action == "confirm"
    passengers = {p.ticket_id: Passenger(p.name, p.surname) for p in request.passengers}
    if confirmed and any(t.ticket_id not in passengers for t in proposal.tickets):
        raise HTTPException(422, "Вкажіть ім'я та прізвище для кожного квитка")
    return waiting, PurchaseDecision(proposal, confirmed, passengers)


Decision = Annotated[tuple[Interrupt, PurchaseDecision], Depends(resolve_decision)]


def _current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Повідомлення поточної відповіді: усе після останньої репліки користувача."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1 :]
    return messages


def _is_steps(item: object) -> bool:
    """Кроки всередині інструмента: стосуються самого виклику, а не окремої картки."""
    return isinstance(item, dict) and item.get("type") == STEPS_EVENT


def _ui_events(message: ToolMessage) -> list[tuple[str, dict]]:
    """artifact інструмента -> події для UI: [(тип, дані)].

    artifact — {"type": ..., ...дані} (одна подія) або список таких (кілька, напр. кілька
    броней за один виклик). id події — tool_call_id; у списку до нього додається номер,
    щоб фронтенд міг відрізнити картки.
    """
    artifact = message.artifact
    items = artifact if isinstance(artifact, list) else [artifact]
    cards = [item for item in items if not _is_steps(item)]
    events = []
    for index, item in enumerate(items):
        if isinstance(item, dict) and isinstance(item.get("type"), str):
            event_id = (
                message.tool_call_id
                if len(cards) == 1 or _is_steps(item)
                else f"{message.tool_call_id}:{index}"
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
    graph_input: MessageInput,
    graph: Graph,
    backend: Backend,
    stations: Stations,
    token: Token,
    user_id: UserId,
    tracing: Tracer,
) -> ChatResponse:
    """Надіслати агенту повідомлення й отримати його відповідь цілком."""
    context = _context(request, backend, stations, token)
    config = _run_config(thread_id) | tracing.run_config("chat", thread_id, user_id is not None)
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
    waiting = pending_proposals(result.get("__interrupt__", ()))
    return ChatResponse(
        thread_id=thread_id,
        answer=str(result["messages"][-1].content),
        steps=_collect_steps(new_messages),
        usage=usage,
        confirmation=proposal_of(next(iter(waiting.values()))) if waiting else None,
    )


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    request: ChatRequest,
    thread_id: ThreadId,
    graph_input: MessageInput,
    graph: Graph,
    backend: Backend,
    stations: Stations,
    token: Token,
    user_id: UserId,
    tracing: Tracer,
) -> AsyncIterator[ServerSentEvent]:
    """Те саме, що /chat, але відповідь — потік SSE-подій:

    - `thread`      {thread_id} — завжди першою: id розмови для наступних запитів;
    - `tool_call`   {id, tool, group, args} — агент вирішив викликати інструмент;
    - `tool_result` {id, tool, status, preview} — інструмент відпрацював (success / error);
    - `tool_step`   {id, step} — крок усередині інструмента почався або завершився. Його робить
      код, а не модель; id — виклик інструмента, step — {key, title, detail, status};
    - `tool_steps`  {id, steps} — усі кроки виклику разом, коли він завершився;
    - `train_cards` {id, trains} — дані для карток поїздів (моделі не надсилаються);
    - `train_schedule`, `train_carriages` — так само дані для картки розкладу і складу;
    - `ticket_reserved` {id, ticket, ...} — місце заброньовано, квиток треба додати в кошик
      (кілька місць за один виклик — кілька подій з id виду `<tool_call_id>:<номер>`);
    - `navigate`    {id, url, label, requires_login} — відкрити сторінку сайту (адресу будує код);
    - `purchase_confirmation` {id, tickets, total} — граф зупинено: показати картку купівлі,
      рішення надіслати на POST /chat/confirm;
    - `purchase_result` {id, status, tickets, total} — підсумок для тієї самої картки:
      purchased / cancelled / failed / unknown;
    - `text`        {delta} — черговий шматок тексту відповіді;
    - `done`        {usage} — відповідь завершено;
    - `error`       {message} — збій посеред відповіді (HTTP-статус уже 200, тому подією).

    Помилки валідації, недійсний токен, чужий чат і відсутність LLM повертаються звичайними
    422 / 401 / 404 / 503, бо перевіряються ДО початку потоку.
    """
    # Першою подією, ще до моделі: навіть якщо далі буде збій, клієнт знає id розмови
    yield ServerSentEvent(event="thread", data={"thread_id": str(thread_id)})
    context = _context(request, backend, stations, token)
    trace = tracing.run_config("chat", thread_id, user_id is not None)
    async for event in _stream_run(graph, graph_input, context, thread_id, trace):
        yield event


@router.post("/chat/confirm", response_class=EventSourceResponse)
async def confirm_purchase(
    request: ConfirmRequest,
    decision: Decision,
    graph: Graph,
    backend: Backend,
    stations: Stations,
    token: Token,
    user_id: UserId,
    tracing: Tracer,
) -> AsyncIterator[ServerSentEvent]:
    """Рішення з картки купівлі: граф іде далі з місця зупинки. Події — як у /chat/stream.

    Купуються рівно ті квитки, що були в картці (пропозиція береться зі стану графа).
    401 — не увійшов, 404 — чужий чат, 409 — покупка вже не чекає або обробляється,
    422 — бракує імен пасажирів.
    """
    waiting, purchase = decision
    context = _context(request, backend, stations, token, purchase)
    resume = Command(resume={waiting.id: request.action})
    trace = tracing.run_config("confirm-purchase", request.thread_id, user_id is not None)
    async for event in _stream_run(graph, resume, context, request.thread_id, trace):
        yield event


async def _stream_run(
    graph: CompiledStateGraph,
    graph_input: dict | Command,
    context: AgentContext,
    thread_id: UUID,
    trace: dict[str, Any],
) -> AsyncIterator[ServerSentEvent]:
    """Один запуск графа -> події SSE (спільне для нового повідомлення і підтвердження)."""
    usage = TokenUsage()
    reply = ReplyFilter()  # JSON на початку відповіді користувачу не показуємо
    try:
        # Три режими одночасно: "messages" — токени моделі по мірі генерації,
        # "updates" — завершені кроки вузлів (повні tool_calls, результати, токени),
        # "custom" — що інструмент повідомляє сам, поки працює (кроки всередині нього)
        async for mode, chunk in graph.astream(
            graph_input,
            context=context,
            config=_run_config(thread_id) | trace,
            stream_mode=["messages", "updates", "custom"],
        ):
            if mode == "messages":
                message, metadata = chunk
                # Лише текст моделі з вузла agent (не службові повідомлення інших вузлів).
                # .text — уніфікований текст для будь-якого провайдера.
                if (
                    metadata.get("langgraph_node") == AGENT_NODE
                    and isinstance(message, AIMessageChunk)
                    and message.text
                    and (delta := reply.feed(message.text))
                ):
                    yield ServerSentEvent(event="text", data={"delta": delta})
                continue

            if mode == "custom":
                if chunk.get("type") == STEP_EVENT:
                    data = {"id": chunk["id"], "step": chunk["step"]}
                    yield ServerSentEvent(event=STEP_EVENT, data=data)
                continue

            if "__interrupt__" in chunk:  # граф зупинено: чекаємо на рішення людини
                for item in pending_proposals(chunk["__interrupt__"]).values():
                    payload = proposal_of(item).model_dump(mode="json")
                    yield ServerSentEvent(event=CONFIRMATION_EVENT, data=payload)
                continue

            for update in chunk.values():  # {назва вузла: що він повернув}
                for message in (update or {}).get("messages", []):
                    if isinstance(message, AIMessage):
                        usage.add(message)
                        if rest := reply.finish():
                            yield ServerSentEvent(event="text", data={"delta": rest})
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
