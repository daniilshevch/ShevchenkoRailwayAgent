"""Тести графа агента: модель — фейкова зі сценарієм, бекенд — MockTransport.

Справжню LLM у тестах не викликаємо: це повільно, платно і недетерміновано.
Тут перевіряється ПРОВОДКА графа: маршрутизація, виконання інструментів, контекст,
системний промпт. Якість відповідей справжньої моделі — завдання evals, не unit-тестів.
"""

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from railway_agent.agent import RECURSION_LIMIT, AgentContext, build_agent_graph
from railway_agent.agent.prompts import build_system_prompt
from railway_agent.backend_client import BackendClient
from railway_agent.stations import StationResolver

FIXTURE = Path(__file__).parent / "fixtures" / "search_lviv_odesa_2026_02_02.json"


class ScriptedModel(GenericFakeChatModel):
    """Повертає заздалегідь задані відповіді по черзі й запам'ятовує, що отримала на вхід."""

    received: list[list[BaseMessage]] = []

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedModel":
        return self  # схеми інструментів фейковій моделі не потрібні

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> Any:
        self.received.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def make_context(token: str | None = None) -> tuple[AgentContext, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text=FIXTURE.read_text("utf-8"))

    http = httpx.AsyncClient(base_url="http://backend:8080", transport=httpx.MockTransport(handler))
    return AgentContext(BackendClient(http), StationResolver.from_package_data(), token), requests


SEARCH_CALL = {
    "name": "search_trains",
    "args": {"from_station": "Львів", "to_station": "Одеса", "departure_date": "2026-02-02"},
    "id": "call_1",
}


async def test_tool_call_cycle_ends_with_final_answer() -> None:
    model = ScriptedModel(
        messages=iter(
            [
                AIMessage(content="", tool_calls=[SEARCH_CALL]),
                AIMessage(content="Є поїзд 8SH о 23:39."),
            ]
        ),
        received=[],
    )
    ctx, requests = make_context(token="jwt-123")

    result = await build_agent_graph(model).ainvoke(
        {"messages": [HumanMessage("Поїзди Львів - Одеса 2 лютого?")]},
        context=ctx,
        config={"recursion_limit": RECURSION_LIMIT},
    )

    kinds = [type(m).__name__ for m in result["messages"]]
    assert kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]

    tool_message = result["messages"][2]
    assert isinstance(tool_message, ToolMessage) and tool_message.tool_call_id == "call_1"
    assert json.loads(tool_message.content)["to"] == "Одеса-Головна"
    assert result["messages"][-1].content == "Є поїзд 8SH о 23:39."

    # інструмент отримав контекст запиту: JWT дійшов до бекенду
    assert requests[0].headers["Authorization"] == "Bearer jwt-123"
    # друге звернення до моделі бачило результат інструмента
    assert isinstance(model.received[1][-1], ToolMessage)


async def test_answer_without_tools_skips_tools_node() -> None:
    model = ScriptedModel(messages=iter([AIMessage(content="Привіт!")]), received=[])
    ctx, requests = make_context()

    result = await build_agent_graph(model).ainvoke(
        {"messages": [HumanMessage("Привіт")]}, context=ctx
    )

    assert [type(m).__name__ for m in result["messages"]] == ["HumanMessage", "AIMessage"]
    assert requests == []


async def test_system_prompt_is_sent_first_but_not_stored_in_state() -> None:
    model = ScriptedModel(messages=iter([AIMessage(content="Привіт!")]), received=[])
    ctx, _ = make_context()

    result = await build_agent_graph(model).ainvoke(
        {"messages": [HumanMessage("Привіт")]}, context=ctx
    )

    first = model.received[0][0]
    assert isinstance(first, SystemMessage) and "Shevchenko Railway" in first.content
    assert not any(isinstance(m, SystemMessage) for m in result["messages"])


def test_system_prompt_contains_today_in_kyiv_words() -> None:
    prompt = build_system_prompt(date(2026, 12, 11))
    assert "11 грудня 2026, п'ятниця (2026-12-11)" in prompt
