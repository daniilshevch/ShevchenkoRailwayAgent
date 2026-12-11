"""Спільні фейки для тестів."""

import json
import re
from collections.abc import Iterator
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk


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

    def _stream(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> Iterator[ChatGenerationChunk]:
        """Стрімінг як у справжньої моделі: текст по словах, tool_calls — окремим шматком.

        Батьківський GenericFakeChatModel стримить лише текст і губить tool_calls.
        """
        message = self._generate(messages, *args, **kwargs).generations[0].message
        assert isinstance(message, AIMessage)
        if message.tool_calls:
            tool_call_chunks = [
                {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
                for i, c in enumerate(message.tool_calls)
            ]
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content=message.content, id=message.id, tool_call_chunks=tool_call_chunks
                )
            )
            return
        for token in re.split(r"(\s)", str(message.content)):
            yield ChatGenerationChunk(message=AIMessageChunk(content=token, id=message.id))
