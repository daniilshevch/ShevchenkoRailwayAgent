"""Застосування міграцій Alembic під час старту сервісу (аналог Database.Migrate() в EF Core).

Міграції лежать усередині пакета (railway_agent/db/migrations), тож потрапляють
в образ Docker разом з кодом. alembic.ini у корені репозиторію — лише для розробника:
створити нову міграцію (`uv run alembic revision --autogenerate -m "..."`).
"""

from alembic import command
from alembic.config import Config
from sqlalchemy import URL

SCRIPT_LOCATION = "railway_agent.db:migrations"


def alembic_config(database_url: URL) -> Config:
    config = Config()
    config.set_main_option("script_location", SCRIPT_LOCATION)
    # Об'єкт URL, а не рядок: пароль не проходить через текст конфігурації
    config.attributes["database_url"] = database_url
    return config


def run_migrations(database_url: URL) -> None:
    """Довести схему до останньої версії. Синхронна: у lifespan її запускають в окремому
    потоці (asyncio.to_thread), щоб не блокувати event loop."""
    command.upgrade(alembic_config(database_url), "head")
