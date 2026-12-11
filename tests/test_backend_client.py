"""Тести клієнта без живого бекенду: httpx.MockTransport підміняє мережу.

Фікстура — реальна відповідь .NET API (Львів -> Одеса-Головна, 2026-02-02):
два рейси, 108SH без вагонів і 8SH з вагонами.
"""

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import httpx
import pytest

from railway_agent.backend_client import (
    BackendAuthError,
    BackendClient,
    BackendNotFoundError,
    BackendUnavailableError,
)

FIXTURE = Path(__file__).parent / "fixtures" / "search_lviv_odesa_2026_02_02.json"


def make_client(handler: Callable[[httpx.Request], httpx.Response]) -> BackendClient:
    http = httpx.AsyncClient(base_url="http://backend:8080", transport=httpx.MockTransport(handler))
    return BackendClient(http)


async def test_search_parses_real_response() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=json.loads(FIXTURE.read_text("utf-8")))

    client = make_client(handler)
    races = await client.search_trains("Lviv", "Odesa-Holovna", date(2026, 2, 2))

    # Запит пішов туди, куди треба
    sent = requests[0]
    assert sent.url.path == (
        "/Client-API/TrainSearch/Search-Train-Routes-Between-Stations-With-Bookings-Without-Places"
        "/Lviv/Odesa-Holovna"
    )
    assert sent.url.params["departure_date"] == "2026-02-02"
    assert "Authorization" not in sent.headers  # без токена заголовка немає

    # Відповідь розібрана в моделі
    assert [r.train_route_id for r in races] == ["108SH", "8SH"]
    without_carriages, with_carriages = races
    assert without_carriages.grouped_carriage_statistics_list == {}
    coupe = with_carriages.grouped_carriage_statistics_list["Coupe"]
    assert (coupe.free_places, coupe.min_price, coupe.max_price) == (255, 621, 1242)
    assert with_carriages.trip_starting_station_departure_time.isoformat() == "2026-02-02T23:39:00"
    assert sum(stop.is_part_of_trip for stop in with_carriages.train_schedule) > 1


async def test_token_is_forwarded() -> None:
    seen: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("Authorization", "")
        return httpx.Response(200, json=[])

    await make_client(handler).search_trains("Lviv", "Ternopil", date(2026, 2, 2), token="abc")
    assert seen["auth"] == "Bearer abc"


async def test_no_trains_returns_empty_list() -> None:
    client = make_client(lambda _: httpx.Response(200, json=[]))
    assert await client.search_trains("Lviv", "Ternopil", date(2026, 12, 10)) == []


async def test_station_with_space_is_escaped_in_path() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.raw_path.decode())
        return httpx.Response(200, json=[])

    await make_client(handler).search_trains("Some Station", "Lviv", date(2026, 2, 2))
    assert "/Some%20Station/Lviv" in paths[0]


@pytest.mark.parametrize(
    ("status", "error_type"),
    [
        (404, BackendNotFoundError),  # невідома станція: бекенд дає 404 з порожнім тілом
        (401, BackendAuthError),
        (403, BackendAuthError),
        (500, BackendUnavailableError),
    ],
)
async def test_http_errors_are_mapped(status: int, error_type: type[Exception]) -> None:
    client = make_client(lambda _: httpx.Response(status))
    with pytest.raises(error_type):
        await client.search_trains("Lviv", "Nowhere", date(2026, 2, 2))


async def test_network_failure_is_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(BackendUnavailableError):
        await make_client(handler).search_trains("Lviv", "Ternopil", date(2026, 2, 2))
