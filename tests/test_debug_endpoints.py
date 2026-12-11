"""Тести /debug/search-trains: бекенд підмінено через dependency_overrides + MockTransport."""

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from railway_agent.api.dependencies import get_backend_client
from railway_agent.backend_client import BackendClient
from railway_agent.config import Settings
from railway_agent.main import create_app

FIXTURE = Path(__file__).parent / "fixtures" / "search_lviv_odesa_2026_02_02.json"
Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def make_api() -> Iterator[Callable[[Handler], TestClient]]:
    clients: list[TestClient] = []

    def factory(handler: Handler) -> TestClient:
        app = create_app(Settings(debug_endpoints=True))
        fake = BackendClient(
            httpx.AsyncClient(
                base_url="http://backend:8080", transport=httpx.MockTransport(handler)
            )
        )
        app.dependency_overrides[get_backend_client] = lambda: fake
        client = TestClient(app)
        client.__enter__()  # запускає lifespan (створює StationResolver)
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


def test_search_resolves_ukrainian_names(make_api) -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json=json.loads(FIXTURE.read_text("utf-8")))

    api = make_api(handler)
    response = api.get(
        "/debug/search-trains", params={"from": "Львів", "to": "Одеса", "date": "2026-02-02"}
    )

    assert response.status_code == 200
    assert paths[0].endswith("/Lviv/Odesa-Holovna")  # у бекенд пішли англійські назви
    assert [r["train_route_id"] for r in response.json()] == ["108SH", "8SH"]


def test_bearer_token_is_forwarded(make_api) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("Authorization", ""))
        return httpx.Response(200, json=[])

    make_api(handler).get(
        "/debug/search-trains",
        params={"from": "Львів", "to": "Тернопіль", "date": "2026-02-02"},
        headers={"Authorization": "Bearer abc"},
    )
    assert seen == ["Bearer abc"]


def test_unknown_station_gives_suggestions(make_api) -> None:
    api = make_api(lambda _: httpx.Response(200, json=[]))
    response = api.get(
        "/debug/search-trains", params={"from": "Тернопль", "to": "Львів", "date": "2026-02-02"}
    )

    assert response.status_code == 404
    assert "Тернопіль" in response.json()["detail"]["suggestions"]


def test_ambiguous_station_is_409(make_api) -> None:
    api = make_api(lambda _: httpx.Response(200, json=[]))
    response = api.get(
        "/debug/search-trains", params={"from": "Ка", "to": "Львів", "date": "2026-02-02"}
    )
    assert response.status_code == 409


def test_backend_down_is_502(make_api) -> None:
    api = make_api(lambda _: httpx.Response(500))
    response = api.get(
        "/debug/search-trains", params={"from": "Львів", "to": "Одеса", "date": "2026-02-02"}
    )
    assert response.status_code == 502


def test_debug_endpoints_are_off_by_default() -> None:
    with TestClient(create_app(Settings())) as api:
        assert api.get("/debug/search-trains").status_code == 404
