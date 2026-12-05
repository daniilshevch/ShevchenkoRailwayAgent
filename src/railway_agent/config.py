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


@lru_cache
def get_settings() -> Settings:
    """Один екземпляр налаштувань на процес (аналог singleton у DI)."""
    return Settings()
