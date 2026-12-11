"""Залежності для ендпоінтів (аналог інжекції сервісів у конструктор контролера).

Об'єкти створюються один раз у lifespan (main.py) і лежать в app.state;
ендпоінти отримують їх через Depends(...). У тестах їх легко підмінити
через app.dependency_overrides.
"""

from fastapi import Request
from langchain_core.language_models import BaseChatModel

from railway_agent.backend_client import BackendClient
from railway_agent.llm import create_chat_model
from railway_agent.stations import StationResolver


def get_backend_client(request: Request) -> BackendClient:
    return request.app.state.backend_client


def get_station_resolver(request: Request) -> StationResolver:
    return request.app.state.station_resolver


def get_chat_model(request: Request) -> BaseChatModel:
    """Чат-модель створюється ліниво, при першому зверненні, і далі перевикористовується.

    Не в lifespan, бо без ключа провайдера модель не створюється взагалі: тоді сервіс
    не стартував би, а так /health, debug і тести працюють, падає лише сам чат.
    """
    state = request.app.state
    if getattr(state, "chat_model", None) is None:
        state.chat_model = create_chat_model(state.settings)
    return state.chat_model


def get_bearer_token(request: Request) -> str | None:
    """JWT користувача із заголовка Authorization (якщо є) — для передачі в .NET API."""
    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    return token if scheme.lower() == "bearer" and token else None
