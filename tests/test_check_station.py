"""«Чи зупиняється 8Ш у Стрию?», «які йдуть через Тернопіль?» — перевіряє код, а не модель."""

import json

import httpx
import pytest

from railway_agent.agent.tools import run_get_train_schedule, run_search_trains
from tests.test_schedule_tool import DAY, backend
from tests.test_tools import FIXTURE as SEARCH_FIXTURE
from tests.test_tools import make_ctx, must_not_call


async def schedule_check(station: str) -> dict:
    output = await run_get_train_schedule(
        make_ctx(backend), "8Ш", "Одеса", "Львів", DAY, check_station=station
    )
    assert output.ui["type"] == "train_schedule"  # картка розкладу лишається
    return json.loads(output.text)["check"]


async def test_stop_on_the_way_has_time() -> None:
    check = await schedule_check("Тернопіль")
    assert (check["station"], check["stops"], check["where"]) == ("Тернопіль", True, "дорогою")
    assert check["arrival"] < check["departure"] and check["stop_min"] > 0


async def test_absent_station_is_a_clear_no() -> None:
    assert await schedule_check("Стрий") == {"station": "Стрий", "stops": False}


@pytest.mark.parametrize(
    ("station", "where"),
    [
        ("Ізмаїл", "до посадки користувача"),
        ("Одеса", "посадка"),
        ("Львів", "висадка"),
        ("Чернівці", "після висадки користувача"),
    ],
)
async def test_position_relative_to_trip(station: str, where: str) -> None:
    assert (await schedule_check(station))["where"] == where


async def test_schedule_without_question_has_no_check() -> None:
    output = await run_get_train_schedule(make_ctx(backend), "8Ш", "Одеса", "Львів", DAY)
    assert "check" not in json.loads(output.text)


async def test_station_outside_directory_is_a_no_when_all_stops_are_known() -> None:
    """Києва в довіднику немає, але всі зупинки поїзда відомі — отже, він там не зупиняється."""
    assert await schedule_check("Київ") == {"station": "Київ", "stops": False}


async def test_no_guessing_when_schedule_has_unknown_stops() -> None:
    def with_unknown_stop(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=backend(request).text.replace("Ternopil", "Kyiv-Pas"))

    for run in (
        run_get_train_schedule(make_ctx(with_unknown_stop), "8Ш", "Одеса", "Львів", DAY, "Київ"),
        run_search_trains(make_ctx(with_unknown_stop), "Львів", "Одеса", DAY, "Київ"),
    ):
        output = await run
        assert output.ui is None and "Не вдалося перевірити" in output.text


async def test_misspelled_station_is_clarified() -> None:
    for run in (
        run_get_train_schedule(make_ctx(must_not_call), "8Ш", "Одеса", "Львів", DAY, "Тернополь"),
        run_search_trains(make_ctx(must_not_call), "Львів", "Одеса", DAY, "Тернополь"),
    ):
        output = await run
        assert output.ui is None and "Схожі назви: Тернопіль" in output.text


def search_backend(request: httpx.Request) -> httpx.Response:
    """Фікстура пошуку, де Тернопіль лишився тільки в 8Ш."""
    races = json.loads(SEARCH_FIXTURE.read_text("utf-8"))
    for race in races:
        if race["train_race_id"].startswith("108SH"):
            race["train_schedule"] = [
                s for s in race["train_schedule"] if s["station_title"] != "Ternopil"
            ]
    return httpx.Response(200, json=races)


async def test_search_keeps_only_trains_that_stop_there() -> None:
    output = await run_search_trains(make_ctx(search_backend), "Львів", "Одеса", DAY, "Тернопіль")
    data = json.loads(output.text)
    assert [t["train_number"] for t in data["trains"]] == ["8Ш"]
    assert data["trains"][0]["check"]["stops"] is True
    assert data["trains_not_stopping"] == ["108Ш"]
    assert [card["train_number"] for card in output.ui["trains"]] == ["8SH"]


async def test_search_says_when_no_train_stops_there() -> None:
    output = await run_search_trains(make_ctx(search_backend), "Львів", "Одеса", DAY, "Вінниця")
    assert output.ui is None
    assert "108Ш, 8Ш" in output.text and "Жоден не зупиняється" in output.text
