"""Адаптер складу рейсу: вагони з .NET API -> компактний JSON для LLM і картка для UI.

Відповідь бекенду (get-full-train-race-info-with-bookings) дуже надлишкова: ~45 КБ на рейс.
Що прибираємо для моделі і чому:
- train_schedule — розклад має свій інструмент;
- grouped_carriage_statistics_list — ті самі вагони вдруге, згруповані за типом і класом;
- places_availability_list — об'єкт на КОЖНЕ місце -> рядок діапазонів вільних місць
  ("1-12, 15, 18-36") і кількість вільних нижніх полиць;
- п'ять булевих зручностей -> список лише наявних (["кондиціонер", "Wi-Fi"]);
- passenger_trip_info (дані інших пасажирів) відкидається ще моделлю клієнта.
"""

from datetime import datetime

from pydantic import BaseModel

from railway_agent.adapters.search import (
    CARRIAGE_TYPES_UA,
    _format_duration,
    ukrainian_train_number,
)
from railway_agent.backend_client import Carriage, TrainRaceCarriages
from railway_agent.stations import StationResolver

# Ключ для фронтенду (іконка) -> назва для моделі
_AMENITIES = {
    "air_conditioning": "кондиціонер",
    "wifi": "Wi-Fi",
    "food": "харчування",
    "shower": "душ",
    "inclusive": "інклюзивний",
}

# Типи, де полиці бувають нижні й верхні: непарні місця — нижні, парні — верхні
# (у плацкарті й для бокових 37–54). У СВ усі місця нижні.
_HAS_UPPER_BERTHS = {"Coupe", "Platskart"}


def berth_of(carriage_type: str, place: int) -> str | None:
    """«нижнє» / «верхнє» для місця; None — тип вагона нам невідомий."""
    if carriage_type in _HAS_UPPER_BERTHS:
        return "нижнє" if place % 2 == 1 else "верхнє"
    return "нижнє" if carriage_type == "SV" else None


def _amenity_keys(carriage: Carriage) -> list[str]:
    flags = {
        "air_conditioning": carriage.air_conditioning,
        "wifi": carriage.wifi_availability,
        "food": carriage.food_availability,
        "shower": carriage.shower_availability,
        "inclusive": carriage.is_inclusive,
    }
    return [key for key, available in flags.items() if available]


def free_numbers(carriage: Carriage) -> list[int]:
    return sorted(p.place_in_carriage for p in carriage.places_availability_list if p.is_free)


def ranges(numbers: list[int]) -> str:
    """[1, 2, 3, 5, 7, 8] -> "1-3, 5, 7-8": так модель бачить усі вільні місця коротко."""
    parts: list[str] = []
    start = prev = None
    for n in numbers:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            parts.append(f"{start}-{prev}" if prev != start else str(start))
            start = prev = n
    if start is not None:
        parts.append(f"{start}-{prev}" if prev != start else str(start))
    return ", ".join(parts)


def _format_dt(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M")


# ---------- Для LLM ----------


class CompactCarriage(BaseModel):
    number: int  # номер вагона в поїзді
    type: str  # Купе / СВ / Плацкарт
    carriage_class: str | None = None
    price: int  # грн за квиток на поїздку користувача
    free: int
    total: int
    free_lower: int | None = None  # вільні нижні полиці (купе, плацкарт)
    free_places: str | None = None  # "1-12, 15, 18-36"; немає — вільних місць немає
    amenities: list[str] | None = None  # лише наявні зручності


class CompactCarriages(BaseModel):
    train_number: str  # українською: "21Ш"
    trip_from: str
    trip_to: str
    departure: str  # "2026-12-12 20:33", київський час
    arrival: str
    free_total: int
    carriages: list[CompactCarriage]

    def to_llm_json(self) -> str:
        return self.model_dump_json(exclude_none=True)


def _compact_carriage(carriage: Carriage) -> CompactCarriage:
    free = free_numbers(carriage)
    return CompactCarriage(
        number=carriage.carriage_position_in_squad,
        type=CARRIAGE_TYPES_UA.get(carriage.carriage_type, carriage.carriage_type),
        carriage_class=carriage.carriage_quality_class,
        price=round(carriage.ticket_price),
        free=carriage.free_places,
        total=carriage.total_places,
        free_lower=(
            sum(1 for n in free if n % 2 == 1)
            if carriage.carriage_type in _HAS_UPPER_BERTHS
            else None
        ),
        free_places=ranges(free) or None,
        amenities=[_AMENITIES[key] for key in _amenity_keys(carriage)] or None,
    )


def _sorted_carriages(race: TrainRaceCarriages) -> list[Carriage]:
    return sorted(race.carriage_statistics_list, key=lambda c: c.carriage_position_in_squad)


def compact_carriages(race: TrainRaceCarriages, stations: StationResolver) -> CompactCarriages:
    carriages = _sorted_carriages(race)
    return CompactCarriages(
        train_number=ukrainian_train_number(race.train_route_id),
        trip_from=stations.to_ukrainian(race.trip_starting_station_title),
        trip_to=stations.to_ukrainian(race.trip_ending_station_title),
        departure=_format_dt(race.trip_starting_station_departure_time),
        arrival=_format_dt(race.trip_ending_station_arrival_time),
        free_total=sum(c.free_places for c in carriages),
        carriages=[_compact_carriage(c) for c in carriages],
    )


# ---------- Картка для UI (artifact, моделі не надсилається) ----------


class CardCarriage(BaseModel):
    number: int
    carriage_type: str  # Coupe / SV / Platskart — ключ для схеми місць і словника фронтенду
    carriage_class: str | None = None
    price: int
    free: int
    total: int
    amenities: list[str]  # ключі: air_conditioning, wifi, food, shower, inclusive
    occupied: list[int]  # зайняті місця (їх зазвичай мало); решта до total — вільні


class CarriagesCard(BaseModel):
    train_race_id: str
    train_number: str  # як у бекенді ("21SH"); українською перекладає фронтенд
    name: str | None = None
    train_class: str | None = None
    trip_from: str
    trip_to: str
    # англійські назви станцій — для посилання на сторінку вагонів сайту
    trip_from_id: str
    trip_to_id: str
    departure: datetime
    arrival: datetime
    duration: str  # "10 год 45 хв"
    carriages: list[CardCarriage]


def carriages_card(race: TrainRaceCarriages, stations: StationResolver) -> CarriagesCard:
    return CarriagesCard(
        train_race_id=race.train_race_id,
        train_number=race.train_route_id,
        name=race.train_route_branded_name,
        train_class=race.train_route_class,
        trip_from=stations.to_ukrainian(race.trip_starting_station_title),
        trip_to=stations.to_ukrainian(race.trip_ending_station_title),
        trip_from_id=race.trip_starting_station_title,
        trip_to_id=race.trip_ending_station_title,
        departure=race.trip_starting_station_departure_time,
        arrival=race.trip_ending_station_arrival_time,
        duration=_format_duration(race.total_trip_duration),
        carriages=[
            CardCarriage(
                number=c.carriage_position_in_squad,
                carriage_type=c.carriage_type,
                carriage_class=c.carriage_quality_class,
                price=round(c.ticket_price),
                free=c.free_places,
                total=c.total_places,
                amenities=_amenity_keys(c),
                occupied=sorted(
                    p.place_in_carriage for p in c.places_availability_list if not p.is_free
                ),
            )
            for c in _sorted_carriages(race)
        ],
    )
