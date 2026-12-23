import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from railway_agent.adapters import compact_search
from railway_agent.adapters.search import _format_duration
from railway_agent.backend_client import TrainRaceSearchResult
from railway_agent.stations import StationResolver

FIXTURE = Path(__file__).parent / "fixtures" / "search_lviv_odesa_2026_02_02.json"


@pytest.fixture(scope="module")
def compact():
    races = TypeAdapter(list[TrainRaceSearchResult]).validate_json(FIXTURE.read_text("utf-8"))
    resolver = StationResolver.from_package_data()
    return compact_search(races, "Lviv", "Odesa-Holovna", date(2026, 2, 2), resolver)


def test_trip_stations_are_on_top_level_in_ukrainian(compact) -> None:
    data = json.loads(compact.to_llm_json())
    assert (data["from"], data["to"], data["date"]) == ("Львів", "Одеса-Головна", "2026-02-02")


def test_train_fields(compact) -> None:
    train = json.loads(compact.to_llm_json())["trains"][1]
    assert train["train_race_id"] == "8SH_2026_02_02"
    assert train["train_number"] == "8Ш"  # українською, як пише користувач
    # станції користувача — посередині: без них модель вважала, що поїзд їх оминає
    assert train["route"] == "Чернівці → Львів → Одеса-Головна → Ізмаїл"
    assert (train["departure"], train["arrival"]) == ("2026-02-02 23:39", "2026-02-03 06:21")
    assert train["duration"] == "6 год 42 хв"
    assert train["on_sale"] is True
    assert "train_schedule" not in train  # розклад — окремим запитом
    # прапорці з бекенду помилкові (108SH без вагонів — "найдешевший"), моделі їх не даємо
    assert "is_cheapest" not in train and "is_fastest" not in train


def test_seats_are_grouped_and_merged(compact) -> None:
    seats = {s["carriage_type"]: s for s in json.loads(compact.to_llm_json())["trains"][1]["seats"]}
    coupe, sv = seats["Купе"], seats["СВ"]
    assert (coupe["free"], coupe["price_from"], coupe["price_to"]) == (255, 621, 1242)
    assert [c["carriage_class"] for c in coupe["classes"]] == ["A", "B", "C"]
    assert "carriage_class" not in coupe  # класів кілька — вони в списку classes
    # один клас з однаковою ціною: лише літера класу, без списку; ціна одна
    assert (sv["carriage_class"], sv["price"]) == ("S", 3313)
    assert "classes" not in sv and "price_from" not in sv


def test_train_without_carriages_has_no_seats_key(compact) -> None:
    train = json.loads(compact.to_llm_json())["trains"][0]
    assert train["train_number"] == "108Ш"
    assert train["on_sale"] is False  # явно: квитки не продаються
    assert "seats" not in train  # null-поля не серіалізуються


def test_compact_is_much_smaller(compact) -> None:
    raw = FIXTURE.read_text("utf-8")
    assert len(compact.to_llm_json()) < len(raw) * 0.4


@pytest.mark.parametrize(
    ("timespan", "expected"),
    [
        ("06:42:00", "6 год 42 хв"),
        ("10:00:00", "10 год"),
        ("1.02:05:00", "26 год 5 хв"),
        ("garbage", "garbage"),
    ],
)
def test_format_duration(timespan: str, expected: str) -> None:
    assert _format_duration(timespan) == expected


def test_train_number_is_ukrainian() -> None:
    from railway_agent.adapters.search import ukrainian_train_number

    assert [ukrainian_train_number(n) for n in ["8SH", "108SH", "2K", "743"]] == [
        "8Ш",
        "108Ш",
        "2К",
        "743",
    ]
