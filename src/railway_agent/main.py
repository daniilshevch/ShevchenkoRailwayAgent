"""Точка входу: створює FastAPI-застосунок і підключає роутери (аналог Program.cs).

Запуск локально:  uv run uvicorn railway_agent.main:app --reload --port 8000
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from railway_agent.api.chat import router as chat_router
from railway_agent.api.chats import router as chats_router
from railway_agent.api.debug import router as debug_router
from railway_agent.api.health import router as health_router
from railway_agent.api.trains import router as trains_router
from railway_agent.backend_client import BackendClient
from railway_agent.config import Settings, get_settings
from railway_agent.db import ChatRepository
from railway_agent.db.migrate import run_migrations
from railway_agent.stations import StationResolver
from railway_agent.tracing import Tracing

logger = logging.getLogger("railway_agent.main")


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
    async with AsyncExitStack() as cleanup:
        cleanup.push_async_callback(app.state.backend_client.aclose)
        # shutdown чекає на мережу, тому в окремому потоці
        cleanup.push_async_callback(asyncio.to_thread, app.state.tracing.shutdown)
        if settings.history_enabled:
            await _connect_history(app, settings, cleanup)
        yield


async def _connect_history(app: FastAPI, settings: Settings, cleanup: AsyncExitStack) -> None:
    """Postgres для чатів тих, хто увійшов: міграції, checkpointer LangGraph, репозиторій."""
    # 1. Наша схема (таблиця chats) — міграції Alembic
    await asyncio.to_thread(run_migrations, settings.database_url)

    # 2. Стан розмов. Налаштування з'єднань — як вимагає AsyncPostgresSaver: autocommit
    # (він сам керує транзакціями), dict_row, без prepared statements
    pool = AsyncConnectionPool(
        settings.postgres_conninfo,
        max_size=10,
        open=False,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    await pool.open()
    cleanup.push_async_callback(pool.close)
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()  # власні таблиці LangGraph (checkpoints, ...) — створює він сам
    app.state.checkpointers["user"] = checkpointer

    # 3. Таблиця chats через SQLAlchemy (pool_pre_ping — перевіряти з'єднання після простою)
    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    cleanup.push_async_callback(engine.dispose)
    sessions = async_sessionmaker(engine, expire_on_commit=False)
    app.state.chat_repository = ChatRepository(sessions)
    logger.info("Історія чатів: Postgres %s/%s", settings.db_host, settings.db_name)


def create_app(settings: Settings | None = None) -> FastAPI:
    """settings можна передати явно (у тестах); інакше — з env-змінних."""
    settings = settings or get_settings()
    _configure_logging()
    app = FastAPI(title=settings.app_name, root_path=settings.root_path, lifespan=lifespan)
    app.state.settings = settings
    app.state.tracing = Tracing(settings)
    # Пам'ять розмов (стан графа за thread_id). Анонімні розмови — лише в пам'яті процесу
    # (після перезапуску зникають, у базу не потрапляють). Розмови тих, хто увійшов, —
    # у Postgres, якщо він налаштований (lifespan замінить "user"); інакше теж у пам'яті.
    app.state.checkpointers = {"anonymous": InMemorySaver(), "user": InMemorySaver()}
    app.state.chat_repository = None
    app.state.active_decisions = set()  # підтвердження покупок, що виконуються зараз
    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(chats_router)
    app.include_router(trains_router)
    if settings.debug_endpoints:
        app.include_router(debug_router)
    return app


app = create_app()
