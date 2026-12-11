"""Спільні фейки для тестів."""

from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import BaseMessage


class ScriptedModel(GenericFakeChatModel):
    """Фейкова LLM: повертає задані відповіді по черзі й запам'ятовує, що отримала на вхід.

    Використання: ScriptedModel(messages=iter([AIMessage(...), ...]), received=[])
    """

    received: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self  # схеми інструментів фейковій моделі не потрібні

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.received.append(list(messages))
        return super()._generate(messages, *args, **kwargs)
