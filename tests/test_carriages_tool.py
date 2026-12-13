"""Тести інструмента get_train_carriages: ядро викликається напряму, бекенд — MockTransport.

Бекенд відповідає за адресою: пошук -> фікстура пошуку (поїзди 108SH і 8SH),
повна інформація про рейс -> фікстура складу 21SH (Одеса → Львів, 12.12.2026).
У фікстурі на зайнятих місцях є passenger_trip_info з ВИГАДАНИМИ даними («Тестове»):
справжній бекенд віддає там дані інших пасажирів, і вони не мають нікуди потрапити.
"""

import json
from datetime import date
from pathlib import Path

import httpx
from test_tools import FIXTURE as SEARCH_FIXTURE
from test_tools import make_ctx, must_not_call

from railway_agent.adapters.carriages import _ranges
from railway_agent.agent import run_get_train_carriages

CARRIAGES_FIXTURE = Path(__file__).parent / "fixtures" / "carriages_21sh_odesa_lviv_2026_12_12.json"
DAY = date(2026, 2, 2)


def backend(request: httpx.Request) -> httpx.Response:
    is_full_info = "get-full-train-race-info" in request.url.path
    fixture = CARRIAGES_FIXTURE if is_full_info else SEARCH_FIXTURE
    return httpx.Response(200, text=fixture.read_text("utf-8"))


def by_number(carriages: list[dict]) -> dict[int, dict]:
    return {c["number"]: c for c in carriages}


async def test_finds_train_by_number_and_returns_compact_carriages() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return backend(request)

    output = await run_get_train_carriages(
        make_ctx(handler, token="jwt-1"), "8Ш", "Одеса", "Львів", DAY
    )

    data = json.loads(output.text)
    assert data["train_number"] == "21Ш"
    assert (data["trip_from"], data["trip_to"]) == ("Одеса-Головна", "Львів")
    assert data["departure"] == "2026-12-12 20:33"
    assert data["free_total"] == 54 + 34 + 36 + 36 + 40 + 31
    carriages = by_number(data["carriages"])
    assert list(carriages) == [2, 3, 4, 5, 6, 30]

    platskart = carriages[2]
    assert (platskart["type"], platskart["carriage_class"]) == ("Плацкарт", "C")
    assert platskart["free_places"] == "1-54"
    assert platskart["free_lower"] == 27  # непарні з 54
    assert platskart["amenities"] == ["кондиціонер", "харчування"]

    coupe = carriages[30]
    assert (coupe["type"], coupe["price"], coupe["free"], coupe["total"]) == ("Купе", 454, 31, 36)
    assert coupe["free_places"] == "1-2, 4, 6-26, 29-31, 33-36"  # зайняті 3, 5, 27, 28, 32
    assert coupe["free_lower"] == 18 - 3  # зайняті непарні: 3, 5, 27
    assert "amenities" not in carriages[4]  # зручностей немає — поля немає

    search, full_info = seen
    assert "Search-Train-Routes" in search.url.path
    # id рейсу взято з результатів пошуку за номером, а не від моделі
    assert full_info.url.path.endswith(
        "/get-full-train-race-info-with-bookings/8SH_2026_02_02/Odesa-Holovna/Lviv"
    )
    assert full_info.headers["Authorization"] == "Bearer jwt-1"


async def test_compact_json_is_small_and_has_no_noise() -> None:
    output = await run_get_train_carriages(make_ctx(backend), "8Ш", "Одеса", "Львів", DAY)

    raw_size = len(CARRIAGES_FIXTURE.read_text("utf-8"))
    assert len(output.text) < raw_size / 20  # ~87 КБ -> кілька сотень символів
    for noise in ["train_schedule", "station_id", "grouped", "place_in_carriage", "train_race_id"]:
        assert noise not in output.text


async def test_other_passengers_data_never_leaves_the_agent() -> None:
    assert "Тестове" in CARRIAGES_FIXTURE.read_text("utf-8")  # у фікстурі вони є

    output = await run_get_train_carriages(make_ctx(backend), "8Ш", "Одеса", "Львів", DAY)

    everything = output.text + json.dumps(output.ui, ensure_ascii=False)
    for personal in ["Тестове", "Прізвище", "passenger", "full_ticket_id", "user_id"]:
        assert personal not in everything


async def test_carriages_card_for_ui() -> None:
    output = await run_get_train_carriages(make_ctx(backend), "8Ш", "Одеса", "Львів", DAY)

    card = output.ui
    assert card["type"] == "train_carriages"
    assert (card["train_race_id"], card["train_number"]) == ("21SH_2026_12_12", "21SH")
    assert (card["trip_from_id"], card["trip_to_id"]) == ("Odesa-Holovna", "Lviv")
    assert card["duration"] == "10 год 45 хв"
    carriages = by_number(card["carriages"])
    assert carriages[3]["occupied"] == [1, 3]
    assert carriages[30]["occupied"] == [3, 5, 27, 28, 32]
    assert carriages[2]["carriage_type"] == "Platskart"
    assert carriages[3]["amenities"] == ["air_conditioning", "shower"]


async def test_missing_train_is_not_substituted() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return backend(request)

    output = await run_get_train_carriages(make_ctx(handler), "21Ш", "Одеса", "Львів", DAY)

    assert output.ui is None
    assert "21Ш" in output.text and "немає" in output.text
    assert "108Ш, 8Ш" in output.text
    assert not any("get-full-train-race-info" in path for path in seen)


async def test_train_without_carriages() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "get-full-train-race-info" not in request.url.path:
            return backend(request)
        data = json.loads(CARRIAGES_FIXTURE.read_text("utf-8"))
        data["carriage_statistics_list"] = []
        return httpx.Response(200, json=data)

    output = await run_get_train_carriages(make_ctx(handler), "8Ш", "Одеса", "Львів", DAY)

    assert output.ui is None
    assert "немає вагонів" in output.text


async def test_backend_down_becomes_text() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "get-full-train-race-info" in request.url.path:
            return httpx.Response(503)
        return backend(request)

    output = await run_get_train_carriages(make_ctx(handler), "8Ш", "Одеса", "Львів", DAY)

    assert output.ui is None
    assert "недоступна" in output.text and "склад поїзда" in output.text


async def test_unknown_station_does_not_call_backend() -> None:
    output = await run_get_train_carriages(make_ctx(must_not_call), "8Ш", "Атлантида", "Львів", DAY)

    assert output.ui is None
    assert "Атлантида" in output.text


def test_ranges() -> None:
    assert _ranges([]) == ""
    assert _ranges([7]) == "7"
    assert _ranges([1, 2, 3, 5, 7, 8]) == "1-3, 5, 7-8"
