"""Налаштування сервісу з env-змінних (аналог appsettings + IOptions у .NET).

Кожне поле класу Settings читається зі змінної оточення з префіксом AGENT_,
наприклад backend_base_url <- AGENT_BACKEND_BASE_URL. Якщо змінної немає,
береться значення за замовчуванням. Pydantic перевіряє типи при старті,
тож помилка в конфігурації видно одразу, а не під час першого запиту.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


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


@lru_cache
def get_settings() -> Settings:
    """Один екземпляр налаштувань на процес (аналог singleton у DI)."""
    return Settings()
