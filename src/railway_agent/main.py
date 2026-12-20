"""Точка входу: створює FastAPI-застосунок і підключає роутери (аналог Program.cs).

Запуск локально:  uv run uvicorn railway_agent.main:app --reload --port 8000
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver

from railway_agent.api.chat import router as chat_router
from railway_agent.api.debug import router as debug_router
from railway_agent.api.health import router as health_router
from railway_agent.api.trains import router as trains_router
from railway_agent.backend_client import BackendClient
from railway_agent.config import Settings, get_settings
from railway_agent.stations import StationResolver


def _configure_logging() -> None:
    """INFO-логи нашого пакета (напр. витрата токенів) — у stdout контейнера.

    Uvicorn налаштовує лише власні логери, тож без цього logger.info з railway_agent
    нікуди б не виводився (за замовчуванням Python показує тільки WARNING і вище).
    """
    package_logger = logging.getLogger("railway_agent")
    if not package_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        package_logger.addHandler(handler)
        package_logger.setLevel(logging.INFO)
        package_logger.propagate = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Що живе весь час роботи сервісу: створюється при старті, закривається при зупинці."""
    settings: Settings = app.state.settings
    app.state.backend_client = BackendClient.create(
        settings.backend_base_url, settings.backend_timeout_seconds
    )
    app.state.station_resolver = StationResolver.from_package_data()
    yield
    await app.state.backend_client.aclose()


def create_app(settings: Settings | None = None) -> FastAPI:
    """settings можна передати явно (у тестах); інакше — з env-змінних."""
    settings = settings or get_settings()
    _configure_logging()
    app = FastAPI(title=settings.app_name, root_path=settings.root_path, lifespan=lifespan)
    app.state.settings = settings
    # Пам'ять розмов (стан графа за thread_id). Поки що в пам'яті процесу: після
    # перезапуску розмови зникають. Заміна на Postgres — лише в цьому рядку.
    app.state.checkpointer = InMemorySaver()
    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(trains_router)
    if settings.debug_endpoints:
        app.include_router(debug_router)
    return app


app = create_app()
