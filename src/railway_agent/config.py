"""Налаштування сервісу з env-змінних (аналог appsettings + IOptions у .NET).

Кожне поле класу Settings читається зі змінної оточення з префіксом AGENT_,
наприклад backend_base_url <- AGENT_BACKEND_BASE_URL. Якщо змінної немає,
береться значення за замовчуванням. Pydantic перевіряє типи при старті,
тож помилка в конфігурації видно одразу, а не під час першого запиту.
"""

from functools import lru_cache
from typing import Literal

from psycopg.conninfo import make_conninfo
from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENT_", env_file=".env", extra="ignore")

    app_name: str = "Shevchenko Railway Agent"
    # Адреса .NET API всередині docker-мережі compose
    backend_base_url: str = "http://backend:8080"
    # Скільки чекати відповіді .NET API, перш ніж вважати його недоступним
    backend_timeout_seconds: float = 15.0
    # Префікс, під яким сервіс доступний ззовні (nginx: /agent/...). Потрібен Swagger,
    # щоб він шукав схему за /agent/openapi.json. Локально без nginx — порожній.
    root_path: str = ""
    # Відлагоджувальні ендпоінти /debug/... (сирі відповіді бекенду). У продакшні вимкнено.
    debug_endpoints: bool = False

    # LLM у форматі "провайдер:модель", напр. "openai:gpt-5.4-mini" або "anthropic:claude-...".
    # Зміна провайдера = інше значення тут + пакет langchain-<провайдер> + його ключ.
    # Ключі тут НЕ зберігаються: кожен SDK сам читає свою змінну
    # (OPENAI_API_KEY, GOOGLE_API_KEY, ...).
    model: str = "openai:gpt-5.4-mini"
    # Скільки чекати відповіді LLM і скільки разів повторити запит при збої мережі / 429 / 5xx
    model_timeout_seconds: float = 60.0
    model_max_retries: int = 2
    # Скільки моделі «думати» перед відповіддю (reasoning_effort — спільна назва в LangChain
    # для OpenAI gpt-5.x і Gemini 3+). None — як за замовчуванням у провайдера.
    # Gemini 3.5 Flash за замовчуванням думає довго: ~22 с на простий виклик пошуку проти
    # ~3 с з "low". Агенту глибокі роздуми не потрібні: дані дають інструменти.
    model_reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = None

    # JWT користувача: той самий ключ, видавець і аудиторія, що й у .NET бекенду.
    # Агент сам перевіряє підпис і бере з токена id користувача (власника чатів).
    # Без ключа всі вважаються анонімами: історія чатів не зберігається.
    jwt_secret_key: SecretStr | None = None
    jwt_issuer: str = "RailwayCore"
    jwt_audience: str = "RailwayAPI"

    # Postgres агента (історія чатів). Без db_host історія живе в пам'яті процесу (як у тестах)
    db_host: str | None = None
    db_port: int = 5432
    db_name: str = "railway_agent"
    db_user: str = "agent"
    db_password: SecretStr | None = None

    # Трейси в Langfuse (tracing.py). Без обох ключів нічого назовні не надсилається
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"  # регіон ЄС
    langfuse_environment: str = "development"

    @field_validator(
        "model_reasoning_effort",
        "jwt_secret_key",
        "db_host",
        "db_password",
        "langfuse_public_key",
        "langfuse_secret_key",
        mode="before",
    )
    @classmethod
    def _empty_is_default(cls, value: object) -> object:
        # docker compose передає незадану змінну як порожній рядок
        return value or None

    @property
    def history_enabled(self) -> bool:
        """Чи зберігати чати користувачів у Postgres."""
        return self.db_host is not None

    def _password(self) -> str | None:
        return self.db_password.get_secret_value() if self.db_password else None

    @property
    def database_url(self) -> URL:
        """Адреса для SQLAlchemy й Alembic. URL.create сам екранує спецсимволи в паролі."""
        return URL.create(
            "postgresql+psycopg",
            username=self.db_user,
            password=self._password(),
            host=self.db_host,
            port=self.db_port,
            database=self.db_name,
        )

    @property
    def postgres_conninfo(self) -> str:
        """Те саме підключення у форматі psycopg — для checkpointer'а LangGraph."""
        return make_conninfo(
            host=self.db_host or "",
            port=self.db_port,
            dbname=self.db_name,
            user=self.db_user,
            password=self._password() or "",
        )


@lru_cache
def get_settings() -> Settings:
    """Один екземпляр налаштувань на процес (аналог singleton у DI)."""
    return Settings()
