"""Помилки клієнта .NET API.

Інструменти агента ловлять їх і перетворюють на зрозуміле повідомлення для LLM,
замість того щоб показувати їй сирі HTTP-коди.
"""


class BackendError(Exception):
    """Базова помилка звернення до .NET API."""


class BackendNotFoundError(BackendError):
    """404: напр. станцію не знайдено (бекенд повертає порожнє тіло)."""


class BackendAuthError(BackendError):
    """401/403: немає токена, він прострочений або бракує прав."""


class BackendUnavailableError(BackendError):
    """5xx, таймаут або бекенд недоступний по мережі."""
