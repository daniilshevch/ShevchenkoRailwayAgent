"""Розмова з агентом: POST /chat (відповідь цілком) і POST /chat/stream (SSE-потік).

Історію розмови зберігає клієнт і надсилає щоразу повністю (stateless-сервер).
Пізніше її замінить LangGraph checkpointer з thread_id.

/chat зручний для Swagger і тестів: відповідь, кроки агента (інструменти) і токени.
/chat/stream — для фронтенду: текст з'являється по мірі генерації, а виклики
інструментів видно одразу ("шукаю поїзди..."), ще до відповіді моделі.
"""

import logging
from collections.abc import AsyncIterator
from typing import Annotated, Literal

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
from pydantic import BaseModel, Field, field_validator

from railway_agent.agent import RECURSION_LIMIT, AgentContext
from railway_agent.agent.graph import AGENT_NODE
from railway_agent.api.dependencies import (
    get_agent_graph,
    get_backend_client,
    get_bearer_token,
    get_station_resolver,
)
from railway_agent.backend_client import BackendClient
from railway_agent.stations import StationResolver

logger = logging.getLogger(__name__)
router = APIRouter(tags=["chat"])

# Обмеження на вхід: захист від випадково (чи навмисно) величезних запитів до LLM
MAX_MESSAGES = 40
MAX_MESSAGE_CHARS = 4000
PREVIEW_CHARS = 300

RECURSION_ERROR_TEXT = "Агент не зміг завершити відповідь за дозволену кількість кроків"

Graph = Annotated[CompiledStateGraph, Depends(get_agent_graph)]
Backend = Annotated[BackendClient, Depends(get_backend_client)]
Stations = Annotated[StationResolver, Depends(get_station_resolver)]
Token = Annotated[str | None, Depends(get_bearer_token)]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    """Уся розмова: попередні репліки + нове повідомлення користувача останнім."""

    messages: list[ChatMessage] = Field(min_length=1, max_length=MAX_MESSAGES)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"messages": [{"role": "user", "content": "Поїзди Львів - Одеса 2 лютого 2026?"}]}
            ]
        }
    }

    @field_validator("messages")
    @classmethod
    def last_message_is_from_user(cls, messages: list[ChatMessage]) -> list[ChatMessage]:
        if messages[-1].role != "user":
            raise ValueError("останнє повідомлення має бути від користувача")
        return messages


class ToolStep(BaseModel):
    tool: str
    args: dict
    result_preview: str  # початок того, що інструмент повернув моделі


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0

    def add(self, message: AIMessage) -> None:
        self.model_calls += 1
        if message.usage_metadata:
            self.input_tokens += message.usage_metadata.get("input_tokens", 0)
            self.output_tokens += message.usage_metadata.get("output_tokens", 0)


class ChatResponse(BaseModel):
    answer: str
    steps: list[ToolStep]
    usage: TokenUsage


def _to_langchain(message: ChatMessage) -> BaseMessage:
    return HumanMessage(message.content) if message.role == "user" else AIMessage(message.content)


def _prepare(
    request: ChatRequest, backend: BackendClient, stations: StationResolver, token: str | None
) -> tuple[dict, AgentContext, dict]:
    """Вхід графа, контекст запиту і конфіг запуску — однакові для обох ендпоінтів."""
    graph_input = {"messages": [_to_langchain(m) for m in request.messages]}
    context = AgentContext(backend=backend, stations=stations, token=token)
    return graph_input, context, {"recursion_limit": RECURSION_LIMIT}


def _collect_steps(new_messages: list[BaseMessage]) -> list[ToolStep]:
    """Зіставляє виклики інструментів моделі з їхніми результатами (за tool_call_id)."""
    results = {m.tool_call_id: m for m in new_messages if isinstance(m, ToolMessage)}
    steps = []
    for message in new_messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                result = results.get(call["id"])
                preview = str(result.content)[:PREVIEW_CHARS] if result else ""
                steps.append(ToolStep(tool=call["name"], args=call["args"], result_preview=preview))
    return steps


@router.post("/chat")
async def chat(
    request: ChatRequest, graph: Graph, backend: Backend, stations: Stations, token: Token
) -> ChatResponse:
    """Надіслати агенту розмову й отримати його відповідь цілком."""
    graph_input, context, config = _prepare(request, backend, stations, token)
    try:
        result = await graph.ainvoke(graph_input, context=context, config=config)
    except GraphRecursionError as error:
        logger.warning("Агент перевищив ліміт кроків: %s", error)
        raise HTTPException(500, RECURSION_ERROR_TEXT) from error
    except Exception as error:  # помилки LLM-провайдера: ліміти, мережа, невалідний ключ...
        logger.exception("Помилка під час роботи агента")
        raise HTTPException(502, f"Помилка LLM-провайдера: {type(error).__name__}") from error

    new_messages = result["messages"][len(graph_input["messages"]) :]
    usage = TokenUsage()
    for message in new_messages:
        if isinstance(message, AIMessage):
            usage.add(message)
    return ChatResponse(
        answer=str(result["messages"][-1].content),
        steps=_collect_steps(new_messages),
        usage=usage,
    )


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(
    request: ChatRequest, graph: Graph, backend: Backend, stations: Stations, token: Token
) -> AsyncIterator[ServerSentEvent]:
    """Те саме, що /chat, але відповідь — потік SSE-подій:

    - `tool_call`   {id, tool, args} — агент вирішив викликати інструмент;
    - `tool_result` {id, tool, preview} — інструмент відпрацював;
    - `text`        {delta} — черговий шматок тексту відповіді;
    - `done`        {usage} — відповідь завершено;
    - `error`       {message} — збій посеред відповіді (HTTP-статус уже 200, тому подією).

    Помилки валідації та відсутність LLM повертаються звичайними 422 / 503,
    бо перевіряються ДО початку потоку.
    """
    graph_input, context, config = _prepare(request, backend, stations, token)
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
                                data={"id": call["id"], "tool": call["name"], "args": call["args"]},
                            )
                    elif isinstance(message, ToolMessage):
                        yield ServerSentEvent(
                            event="tool_result",
                            data={
                                "id": message.tool_call_id,
                                "tool": message.name,
                                "preview": str(message.content)[:PREVIEW_CHARS],
                            },
                        )
    except GraphRecursionError as error:
        logger.warning("Агент перевищив ліміт кроків: %s", error)
        yield ServerSentEvent(event="error", data={"message": RECURSION_ERROR_TEXT})
        return
    except Exception as error:
        logger.exception("Помилка під час стримінгу відповіді агента")
        message = f"Помилка LLM-провайдера: {type(error).__name__}"
        yield ServerSentEvent(event="error", data={"message": message})
        return

    yield ServerSentEvent(event="done", data={"usage": usage.model_dump()})
