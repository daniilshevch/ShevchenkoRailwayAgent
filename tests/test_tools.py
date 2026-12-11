"""Тести інструмента search_trains: ядро викликається напряму, бекенд — MockTransport."""

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import httpx
import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from railway_agent.agent import AgentContext, search_trains, search_trains_for_llm
from railway_agent.backend_client import BackendClient
from railway_agent.stations import StationResolver

FIXTURE = Path(__file__).parent / "fixtures" / "search_lviv_odesa_2026_02_02.json"
DAY = date(2026, 2, 2)
Handler = Callable[[httpx.Request], httpx.Response]


def make_ctx(handler: Handler, token: str | None = None) -> AgentContext:
    http = httpx.AsyncClient(base_url="http://backend:8080", transport=httpx.MockTransport(handler))
    return AgentContext(BackendClient(http), StationResolver.from_package_data(), token)


def fixture_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, text=FIXTURE.read_text("utf-8"))


def must_not_call(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"бекенд не мав викликатися: {request.url}")


async def test_returns_compact_json_and_forwards_token() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return fixture_response(request)

    result = await search_trains_for_llm(make_ctx(handler, token="jwt-123"), "Львів", "Одеса", DAY)

    data = json.loads(result)
    assert (data["from"], data["to"]) == ("Львів", "Одеса-Головна")
    assert [t["train_number"] for t in data["trains"]] == ["108SH", "8SH"]
    assert seen[0].url.path.endswith("/Lviv/Odesa-Holovna")
    assert seen[0].headers["Authorization"] == "Bearer jwt-123"


async def test_unknown_station_returns_suggestion_without_calling_backend() -> None:
    # "Тернопіл" не підходить: це префікс, і резолвер його знайде; тут потрібен справжній одрук
    result = await search_trains_for_llm(make_ctx(must_not_call), "Тернопль", "Львів", DAY)
    assert "не знайдено" in result and "Тернопіль" in result


async def test_ambiguous_station_asks_to_clarify() -> None:
    result = await search_trains_for_llm(make_ctx(must_not_call), "Ка", "Львів", DAY)
    assert "кілька станцій" in result


async def test_same_station_is_rejected() -> None:
    result = await search_trains_for_llm(make_ctx(must_not_call), "Львів", "lviv", DAY)
    assert "однакові" in result


async def test_no_trains_is_explicit_text() -> None:
    ctx = make_ctx(lambda request: httpx.Response(200, json=[]))
    result = await search_trains_for_llm(ctx, "Львів", "Одеса", DAY)
    assert result == "Поїздів Львів → Одеса-Головна на 2026-02-02 немає."


@pytest.mark.parametrize(
    ("status", "expected"),
    [(404, "не знає станцію"), (401, "увійти"), (500, "тимчасово недоступна")],
)
async def test_backend_errors_become_text(status: int, expected: str) -> None:
    ctx = make_ctx(lambda request: httpx.Response(status))
    result = await search_trains_for_llm(ctx, "Львів", "Одеса", DAY)
    assert expected in result


def test_model_sees_only_business_arguments() -> None:
    """runtime (контекст із JWT) підставляє LangGraph: у схемі для моделі його бути не може."""
    schema = convert_to_openai_tool(search_trains)["function"]
    assert schema["name"] == "search_trains"
    arguments = set(schema["parameters"]["properties"])
    assert arguments == {"from_station", "to_station", "departure_date"}
