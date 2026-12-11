"""POST /chat — розмова з агентом (поки без стримінгу: відповідь приходить цілком).

Історію розмови зберігає клієнт і надсилає щоразу повністю (stateless-сервер).
Пізніше її замінить LangGraph checkpointer з thread_id, а відповідь — SSE-стрім.

У відповіді, окрім тексту, є кроки агента (які інструменти він викликав) і токени:
у Swagger одразу видно, що відбувалось усередині.
"""

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field, field_validator

from railway_agent.agent import RECURSION_LIMIT, AgentContext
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


class ChatResponse(BaseModel):
    answer: str
    steps: list[ToolStep]
    usage: TokenUsage


def _to_langchain(message: ChatMessage) -> BaseMessage:
    return HumanMessage(message.content) if message.role == "user" else AIMessage(message.content)


def _collect_steps(new_messages: list[BaseMessage]) -> list[ToolStep]:
    """Зіставляє виклики інструментів моделі з їхніми результатами (за tool_call_id)."""
    results = {m.tool_call_id: m for m in new_messages if isinstance(m, ToolMessage)}
    steps = []
    for message in new_messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                result = results.get(call["id"])
                preview = str(result.content)[:300] if result else ""
                steps.append(ToolStep(tool=call["name"], args=call["args"], result_preview=preview))
    return steps


def _collect_usage(new_messages: list[BaseMessage]) -> TokenUsage:
    usage = TokenUsage()
    for message in new_messages:
        if isinstance(message, AIMessage):
            usage.model_calls += 1
            if message.usage_metadata:
                usage.input_tokens += message.usage_metadata.get("input_tokens", 0)
                usage.output_tokens += message.usage_metadata.get("output_tokens", 0)
    return usage


@router.post("/chat")
async def chat(
    request: ChatRequest,
    graph: Annotated[CompiledStateGraph, Depends(get_agent_graph)],
    backend: Annotated[BackendClient, Depends(get_backend_client)],
    stations: Annotated[StationResolver, Depends(get_station_resolver)],
    token: Annotated[str | None, Depends(get_bearer_token)],
) -> ChatResponse:
    """Надіслати агенту розмову й отримати його відповідь."""
    history = [_to_langchain(m) for m in request.messages]
    context = AgentContext(backend=backend, stations=stations, token=token)
    try:
        result = await graph.ainvoke(
            {"messages": history},
            context=context,
            config={"recursion_limit": RECURSION_LIMIT},
        )
    except GraphRecursionError as error:
        logger.warning("Агент перевищив ліміт кроків: %s", error)
        raise HTTPException(
            500, "Агент не зміг завершити відповідь за дозволену кількість кроків"
        ) from error
    except Exception as error:  # помилки LLM-провайдера: ліміти, мережа, невалідний ключ...
        logger.exception("Помилка під час роботи агента")
        raise HTTPException(502, f"Помилка LLM-провайдера: {type(error).__name__}") from error

    new_messages = result["messages"][len(history) :]
    return ChatResponse(
        answer=str(result["messages"][-1].content),
        steps=_collect_steps(new_messages),
        usage=_collect_usage(new_messages),
    )
