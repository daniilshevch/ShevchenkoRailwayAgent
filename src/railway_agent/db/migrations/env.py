"""Як Alembic підключається до бази й що вважає «нашою» схемою.

Підключення синхронне (той самий драйвер psycopg): міграції виконуються один раз
при старті, асинхронність тут нічого не дає.
"""

from alembic import context
from sqlalchemy import create_engine

from railway_agent.config import get_settings
from railway_agent.db.models import Base

config = context.config
target_metadata = Base.metadata


def include_name(name: str | None, type_: str, parent_names: object) -> bool:
    """Лише таблиці з наших моделей. У тій самій базі є таблиці checkpointer'а LangGraph
    (checkpoints, checkpoint_writes, ...): без цього фільтра autogenerate запропонував би
    їх видалити, бо в моделях їх немає."""
    if type_ == "table":
        return name in target_metadata.tables
    return True


def _database_url():
    # З коду (migrate.py) приходить готовий URL; з консолі (alembic ...) — з налаштувань
    return config.attributes.get("database_url") or get_settings().database_url


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: згенерувати SQL без підключення до бази."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        include_name=include_name,
        literal_binds=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_database_url())
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=target_metadata, include_name=include_name
        )
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
