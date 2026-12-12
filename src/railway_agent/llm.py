"""Створення чат-моделі — ЄДИНЕ місце в коді, яке знає, який провайдер LLM використовується.

init_chat_model з LangChain за рядком "провайдер:модель" повертає об'єкт з однаковим
інтерфейсом для будь-якого провайдера (OpenAI, Anthropic, ...). Граф, інструменти й
ендпоінти працюють лише з цим інтерфейсом (BaseChatModel), тож провайдер міняється
налаштуванням AGENT_MODEL, без змін у коді.
"""

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from railway_agent.config import Settings


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Кидає помилку провайдера, якщо немає ключа (напр. OPENAI_API_KEY) або пакета."""
    extra = {}
    if settings.model_reasoning_effort:
        extra["reasoning_effort"] = settings.model_reasoning_effort
    return init_chat_model(
        settings.model,
        timeout=settings.model_timeout_seconds,
        max_retries=settings.model_max_retries,
        **extra,
    )
