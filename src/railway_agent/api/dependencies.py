"""Залежності для ендпоінтів (аналог інжекції сервісів у конструктор контролера).

Об'єкти створюються один раз у lifespan (main.py) і лежать в app.state;
ендпоінти отримують їх через Depends(...). У тестах їх легко підмінити
через app.dependency_overrides.
"""

import logging
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from railway_agent.agent import build_agent_graph
from railway_agent.auth import InvalidTokenError, user_id_from_token
from railway_agent.backend_client import BackendClient
from railway_agent.db import ChatRepository
from railway_agent.llm import create_chat_model
from railway_agent.stations import StationResolver
from railway_agent.tracing import Tracing

logger = logging.getLogger(__name__)


def get_backend_client(request: Request) -> BackendClient:
    return request.app.state.backend_client


def get_station_resolver(request: Request) -> StationResolver:
    return request.app.state.station_resolver


def get_tracing(request: Request) -> Tracing:
    return request.app.state.tracing


def get_chat_model(request: Request) -> BaseChatModel:
    """Чат-модель створюється ліниво, при першому зверненні, і далі перевикористовується.

    Не в lifespan, бо без ключа провайдера модель не створюється взагалі: тоді сервіс
    не стартував би, а так /health, debug і тести працюють, падає лише сам чат.
    """
    state = request.app.state
    if getattr(state, "chat_model", None) is None:
        try:
            state.chat_model = create_chat_model(state.settings)
        except Exception as error:  # тип помилки залежить від провайдера (немає ключа, пакета...)
            logger.exception("Не вдалося створити чат-модель %s", state.settings.model)
            raise HTTPException(503, f"LLM не налаштовано ({state.settings.model})") from error
    return state.chat_model


def get_bearer_token(request: Request) -> str | None:
    """JWT користувача із заголовка Authorization (якщо є) — для передачі в .NET API."""
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    return token if scheme.lower() == "bearer" and token else None


def get_current_user_id(
    request: Request, token: Annotated[str | None, Depends(get_bearer_token)]
) -> int | None:
    """id користувача з JWT; None — анонім. Недійсний чи прострочений токен — 401:
    інакше користувач, який думає, що увійшов, мовчки отримав би анонімний чат."""
    try:
        return user_id_from_token(token, request.app.state.settings)
    except InvalidTokenError as error:
        logger.info("Недійсний JWT: %s", error)
        raise HTTPException(401, "Сесія недійсна або закінчилась: увійдіть знову") from error


def get_chat_repository(request: Request) -> ChatRepository | None:
    """Репозиторій чатів; None — Postgres не налаштовано, історія не зберігається."""
    return request.app.state.chat_repository


def get_agent_graph(
    request: Request,
    model: Annotated[BaseChatModel, Depends(get_chat_model)],
    user_id: Annotated[int | None, Depends(get_current_user_id)],
) -> CompiledStateGraph:
    """Граф для цього користувача: анонімам — з пам'яттю процесу, тим, хто увійшов, —
    з Postgres. Логіка однакова, різниться лише сховище стану (checkpointer).

    Обидва компілюються один раз (ліниво, як і модель) і обслуговують усі запити.
    Розмова аноніма й розмова користувача живуть у різних сховищах, тож чужий
    thread_id з іншого «світу» просто не знайдеться.
    """
    state = request.app.state
    if getattr(state, "agent_graphs", None) is None:
        state.agent_graphs = {
            kind: build_agent_graph(model, saver) for kind, saver in state.checkpointers.items()
        }
    return state.agent_graphs["anonymous" if user_id is None else "user"]
