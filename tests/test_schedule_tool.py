"""Тести інструмента get_train_schedule: ядро викликається напряму, бекенд — MockTransport.

Бекенд відповідає за адресою: пошук -> фікстура пошуку (поїзди 108SH і 8SH),
розклад -> фікстура розкладу 8SH.
"""

import json
from datetime import date
from pathlib import Path

import httpx
from test_tools import FIXTURE as SEARCH_FIXTURE
from test_tools import make_ctx, must_not_call

from railway_agent.agent import run_get_train_schedule

SCHEDULE_FIXTURE = Path(__file__).parent / "fixtures" / "schedule_8sh_odesa_lviv_2026_12_12.json"
DAY = date(2026, 2, 2)


def backend(request: httpx.Request) -> httpx.Response:
    fixture = SCHEDULE_FIXTURE if "get-train-schedule" in request.url.path else SEARCH_FIXTURE
    return httpx.Response(200, text=fixture.read_text("utf-8"))


async def test_finds_train_by_number_and_returns_compact_schedule() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return backend(request)

    ctx = make_ctx(handler, token="jwt-1")
    output = await run_get_train_schedule(ctx, "8Ш", "Одеса", "Львів", DAY)

    data = json.loads(output.text)
    assert data["train_number"] == "8Ш"
    assert (data["trip_from"], data["trip_to"]) == ("Одеса-Головна", "Львів")
    first, *_, last = data["stops"]
    # початкова станція без прибуття, кінцева без відправлення; поза поїздкою — без trip
    assert "arrival" not in first and "trip" not in first and first["km"] == 0
    assert "departure" not in last
    assert [s["trip"] for s in data["stops"] if "trip" in s] == ["start", "on", "on", "on", "end"]
    odesa = data["stops"][6]
    assert (odesa["departure"], odesa["stop_min"]) == ("2026-12-12 23:39", 13)
    # зайве для моделі не передаємо
    assert "station_id" not in output.text and "is_part_of_trip" not in output.text
    assert "train_race_id" not in output.text

    search, schedule = seen
    assert "Search-Train-Routes" in search.url.path
    # id рейсу взято з результатів пошуку за номером, а не від моделі
    assert schedule.url.path.endswith("/get-train-schedule-for-train-race/8SH_2026_02_02")
    assert schedule.url.params["starting_station_title"] == "Odesa-Holovna"
    assert schedule.url.params["ending_station_title"] == "Lviv"
    assert schedule.headers["Authorization"] == "Bearer jwt-1"


async def test_train_number_spelling_is_normalized() -> None:
    for spelling in ["8ш", "8 Ш", "8SH", "8sh"]:
        output = await run_get_train_schedule(make_ctx(backend), spelling, "Одеса", "Львів", DAY)
        assert output.ui is not None, spelling


async def test_missing_train_is_not_substituted() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        return backend(request)

    output = await run_get_train_schedule(make_ctx(handler), "21Ш", "Одеса", "Львів", DAY)

    assert output.ui is None
    assert "21Ш" in output.text and "немає" in output.text
    assert "108Ш, 8Ш" in output.text  # які поїзди є насправді
    assert not any("get-train-schedule" in path for path in seen)  # розклад не запитували


async def test_schedule_card_for_ui() -> None:
    output = await run_get_train_schedule(make_ctx(backend), "8Ш", "Одеса", "Львів", DAY)

    card = output.ui
    assert card["type"] == "train_schedule"
    assert (card["train_race_id"], card["train_number"]) == ("8SH_2026_02_02", "8SH")
    assert card["train_class"] and card["trip_date"] == "2026-12-12"
    assert card["trip_duration"] == "6 год 42 хв"  # 23:39 -> 06:21
    assert card["intermediate_stops"] == 3  # Жмеринка, Хмельницький, Тернопіль
    stops = card["stops"]
    assert len(stops) == 15
    assert [s["trip_role"] for s in stops if s["trip_role"]] == ["start", "end"]
    lviv = stops[10]
    assert (lviv["arrival_time"], lviv["day_offset"], lviv["in_trip"]) == ("06:21", 1, True)
    assert stops[0]["day_offset"] == 0 and stops[0]["arrival_time"] is None


async def test_unknown_station_does_not_call_backend() -> None:
    output = await run_get_train_schedule(make_ctx(must_not_call), "8Ш", "Атлантида", "Львів", DAY)

    assert output.ui is None
    assert "Атлантида" in output.text
