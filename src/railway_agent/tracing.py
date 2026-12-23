"""Трейси в Langfuse: що саме агент зробив у кожній відповіді (аналог Application Insights).

Один запуск графа — один трейс: виклики моделі (промпт, токени, ціна, час) та інструменти
вкладені так, як їх виконав LangGraph. Усі трейси однієї розмови об'єднує session.

Langfuse — зовнішній сервіс, тому дані спершу проходять через mask_spans. JWT та імена
пасажирів живуть лише в AgentContext і в трейс не потрапляють узагалі; маскування прибирає
те, що користувач міг сам написати в чат (пошта, телефон, номер картки), і дані карток.

Без ключів трейсингу немає: агент працює так само, назовні нічого не йде.
"""

import json
import logging
import re
from typing import Any
from uuid import UUID

from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch
from opentelemetry.sdk.trace.export import SpanExporter

from railway_agent.config import Settings

logger = logging.getLogger(__name__)

_SECRETS = [
    (re.compile(r"eyJ[\w-]+\.[\w-]+\.[\w-]+"), "[токен]"),
    (re.compile(r"(?<!\w)sk-[\w-]{16,}"), "[ключ]"),
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[пошта]"),
    (re.compile(r"(?<![\w-])\d{4}(?:[ -]?\d{4}){3}(?![\w-])"), "[картка]"),
    # +380 67 123 45 67, 067-123-45-67, (067) 1234567
    (
        re.compile(r"(?<![\w-])(?:\+?38[\s-]?\(?0[\s-]?\(?|\(?0)\d{2}\)?(?:[\s-]?\d){7}(?![\w-])"),
        "[телефон]",
    ),
    # Зупинку перед купівлею LangGraph записує в статус кроку як repr пропозиції
    (re.compile(r"""(['"]ticket_id['"]: )\d+"""), r"\1[id]"),
]
# artifact — дані карток для фронтенду (id броні, користувача). Модель їх не бачить,
# тож і для розбору її роботи вони не потрібні. ticket_id — внутрішній id броні
_DROPPED_KEYS = {"artifact", "ticket_id"}


def mask_text(text: str) -> str:
    for pattern, replacement in _SECRETS:
        text = pattern.sub(replacement, text)
    return text


def _mask(value: Any) -> Any:
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, dict):
        return {key: _mask(item) for key, item in value.items() if key not in _DROPPED_KEYS}
    if isinstance(value, list):
        return [_mask(item) for item in value]
    return value


def _mask_attribute(value: str) -> str:
    """Входи, виходи й метадані лежать в атрибутах як JSON, решта — звичайним текстом."""
    try:
        data = json.loads(value)
    except ValueError:
        return mask_text(value)
    masked = _mask(data)
    return value if masked == data else json.dumps(masked, ensure_ascii=False)


def mask_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult:
    """Останній крок перед відправкою. Якщо тут станеться помилка, Langfuse відкине всю
    порцію даних, а не надішле її без маскування."""
    patches = {}
    for identifier, span in params.spans.items():
        changed = {
            key: masked
            for key, value in span.attributes.items()
            if isinstance(value, str) and (masked := _mask_attribute(value)) != value
        }
        if changed:
            patches[identifier] = OtelSpanPatch(set_attributes=changed)
    return MaskOtelSpansResult(span_patches=patches)


class Tracing:
    """Один на застосунок. Без ключів Langfuse run_config порожній, тобто нічого не робить."""

    def __init__(self, settings: Settings, span_exporter: SpanExporter | None = None) -> None:
        self._client: Langfuse | None = None
        self._public_key = settings.langfuse_public_key
        if self._public_key is None or settings.langfuse_secret_key is None:
            return
        self._client = Langfuse(
            public_key=self._public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
            environment=settings.langfuse_environment,
            mask_otel_spans=mask_spans,
            span_exporter=span_exporter,  # у тестах — збирати в пам'ять, а не надсилати
        )
        logger.info("Трейсинг: Langfuse %s", settings.langfuse_base_url)

    def run_config(self, name: str, thread_id: UUID, signed_in: bool) -> dict[str, Any]:
        """Додаток до config графа. Обробник новий на кожен запуск: він зберігає його стан."""
        if self._client is None:
            return {}
        return {
            "run_name": name,
            "callbacks": [CallbackHandler(public_key=self._public_key)],
            "metadata": {
                "langfuse_trace_name": name,
                "langfuse_session_id": str(thread_id),
                # Лише ознака, без id користувача: для розбору відповідей він не потрібен
                "langfuse_tags": ["signed-in" if signed_in else "anonymous"],
            },
        }

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()

    def shutdown(self) -> None:
        """Дослати накопичене. Дані йдуть порціями у фоні, тож відповідь на них не чекає."""
        if self._client is not None:
            self._client.shutdown()
