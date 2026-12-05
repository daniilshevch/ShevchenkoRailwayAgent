"""Точка входу: створює FastAPI-застосунок і підключає роутери (аналог Program.cs).

Запуск локально:  uv run uvicorn railway_agent.main:app --reload --port 8000
"""

from fastapi import FastAPI

from railway_agent.api.health import router as health_router
from railway_agent.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name)
    app.include_router(health_router)
    return app


app = create_app()
