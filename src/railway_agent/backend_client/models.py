"""Pydantic-моделі відповідей .NET API — дзеркало його DTO (snake_case, як у бекенді).

Тут лише те, ЩО повертає бекенд, без жодного стискання для LLM: цим займеться адаптер.
Поля, яких тут немає, Pydantic просто ігнорує (extra="ignore" за замовчуванням),
тому нові поля в бекенді нічого не зламають.
"""

from datetime import datetime

from pydantic import BaseModel


class TrainStop(BaseModel):
    """Одна зупинка з розкладу рейсу (ExternalSingleTrainStopDto)."""

    station_id: int
    station_title: str
    arrival_time: datetime | None  # None для початкової станції маршруту
    departure_time: datetime | None  # None для кінцевої станції маршруту
    stop_duration: str | None  # TimeSpan з .NET, напр. "00:10:00"
    is_part_of_trip: bool  # чи входить зупинка в поїздку пасажира
    is_start_trip_stop: bool
    is_final_trip_stop: bool
    distance_from_full_route_starting_station: float


class CarriageClassStatistics(BaseModel):
    """Статистика за класом вагона (A/B/C/S) в межах одного типу."""

    free_places: int
    total_places: int
    min_price: float
    max_price: float


class CarriageTypeStatistics(BaseModel):
    """Статистика за типом вагона (Coupe / SV / Platskart)."""

    free_places: int
    total_places: int
    min_price: float
    max_price: float
    carriage_quality_class_dictionary: dict[str, CarriageClassStatistics] = {}


class TrainRaceSearchResult(BaseModel):
    """Один рейс у результатах пошуку (ExternalTrainRaceWithBookingsInfoDto, без схем місць)."""

    train_race_id: str  # напр. "8SH_2026_02_02" — ідентифікатор для подальших запитів
    train_route_id: str  # номер поїзда, напр. "8SH"
    train_route_branded_name: str | None
    train_route_class: str | None
    train_route_trip_type: str | None = None

    trip_starting_station_title: str
    trip_starting_station_ukrainian_title: str | None
    trip_ending_station_title: str
    trip_ending_station_ukrainian_title: str | None
    trip_starting_station_departure_time: datetime
    trip_ending_station_arrival_time: datetime
    total_trip_duration: str  # TimeSpan з .NET: "06:42:00" або "1.02:00:00"
    average_speed_on_trip: float  # км/год

    full_route_starting_station_title: str
    full_route_ending_station_title: str

    is_cheapest: bool  # баг у бекенді: адаптер ці прапорці моделі поки не передає
    is_fastest: bool

    # Ключ — тип вагона ("Coupe", "SV", "Platskart"); порожньо, якщо у рейсу немає вагонів
    grouped_carriage_statistics_list: dict[str, CarriageTypeStatistics] = {}
    train_schedule: list[TrainStop] = []
