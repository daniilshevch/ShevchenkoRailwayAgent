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


class CarriagePlace(BaseModel):
    """Одне місце у вагоні.

    passenger_trip_info (ім'я, прізвище, номер квитка пасажира на зайнятому місці) тут
    НАВМИСНО відсутнє: Pydantic відкидає невідомі поля під час розбору, тож персональні
    дані інших пасажирів не потрапляють ні в модель, ні в UI, ні в логи.
    """

    place_in_carriage: int
    is_free: bool


class Carriage(BaseModel):
    """Вагон у складі рейсу з вільними місцями для відрізка поїздки пасажира."""

    carriage_position_in_squad: int  # номер вагона в поїзді
    carriage_type: str  # Coupe / SV / Platskart
    carriage_quality_class: str | None
    ticket_price: float  # ціна квитка на відрізок поїздки, грн
    free_places: int
    total_places: int
    air_conditioning: bool = False
    shower_availability: bool = False
    food_availability: bool = False
    wifi_availability: bool = False
    is_inclusive: bool = False
    places_availability_list: list[CarriagePlace] = []


class TrainRaceCarriages(TrainRaceSearchResult):
    """Повна інформація про рейс зі складом (ExternalTrainRaceWithBookingsInfoDto).

    Беремо лише плаский список вагонів: grouped_carriage_statistics_list дублює ті самі
    вагони (з місцями) всередині груп, а train_schedule — окремий інструмент.
    """

    carriage_statistics_list: list[Carriage] = []


class TicketReservation(BaseModel):
    """Тимчасова бронь місця (ExternalOutputMediatorTicketBookingDto).

    Час броні лишаємо рядком: кошик сайту надсилає його назад у .NET, тож формат міняти не можна.
    """

    id: int
    full_ticket_id: str
    user_id: int
    passenger_carriage_id: str
    place_in_carriage: int
    booking_initialization_time: str | None = None
    booking_expiration_time: str
