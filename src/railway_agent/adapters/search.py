"""Адаптер пошуку: стискає відповідь .NET API до того, що потрібно LLM для першої відповіді.

Що прибираємо і чому:
- train_schedule (повний розклад, ~45% відповіді) — завантажується окремим інструментом
  за train_race_id, лише коли користувач питає про зупинки;
- станції поїздки — однакові для всіх рейсів (це і є запит), тому винесені на верхній рівень;
- *_ukrainian_title / english-назви — лишаємо одну назву, українську (зі словника);
- null-поля — не серіалізуються зовсім (exclude_none);
- is_cheapest / is_fastest — поки прибрані через баг у бекенді (див. CompactTrain);
- статистика вагонів: якщо клас у типі один — лише його літера (carriage_class),
  бо цифри класу дублюють цифри типу; якщо класів кілька — список classes;
  min/max ціни зливаються в одну "price", якщо вони однакові.
"""

from datetime import date, datetime

from pydantic import BaseModel, Field

from railway_agent.adapters.stops import StationCheck
from railway_agent.backend_client import CarriageTypeStatistics, TrainRaceSearchResult
from railway_agent.stations import StationResolver

CARRIAGE_TYPES_UA = {"Coupe": "Купе", "SV": "СВ", "Platskart": "Плацкарт"}

# Літерні суфікси номерів поїздів у бекенді — латиницею ("8SH", "2K")
_TRAIN_NUMBER_SUFFIXES_UA = {"SH": "Ш", "K": "К"}


def ukrainian_train_number(train_route_id: str) -> str:
    """ "8SH" -> "8Ш", "2K" -> "2К" (кирилицею).

    Моделі даємо номер так, як його пише користувач: інакше на «а що з 8Ш?» вона
    мусить сама переводити «8Ш» -> «8SH» і, бувало, підставляла інший поїзд.
    Той самий словник, що й TrainRoutesDictionary.js на фронтенді.
    """
    for suffix in sorted(_TRAIN_NUMBER_SUFFIXES_UA, key=len, reverse=True):
        if train_route_id.endswith(suffix):
            return train_route_id[: -len(suffix)] + _TRAIN_NUMBER_SUFFIXES_UA[suffix]
    return train_route_id


class SeatClass(BaseModel):
    carriage_class: str  # A / B / C / S — клас комфорту в межах типу вагона
    free: int
    total: int
    price: int | None = None  # одна ціна, якщо min == max
    price_from: int | None = None
    price_to: int | None = None


class SeatType(BaseModel):
    carriage_type: str  # Купе / СВ / Плацкарт
    carriage_class: str | None = None  # якщо клас у типі один — одразу тут, без списку classes
    free: int
    total: int
    price: int | None = None
    price_from: int | None = None
    price_to: int | None = None
    classes: list[SeatClass] | None = None  # лише якщо класів більше одного


class CompactTrain(BaseModel):
    train_race_id: str  # ідентифікатор рейсу для наступних запитів (розклад, місця)
    train_number: str  # українською: "8Ш" (див. ukrainian_train_number)
    name: str | None = None
    train_class: str | None = None
    route: str  # "Рахів → Львів → Одеса-Головна → Ізмаїл" (див. _route_through_trip)
    departure: str  # "2026-02-02 23:39" — відправлення зі станції пасажира
    arrival: str
    duration: str  # "6 год 42 хв"
    average_speed_kmh: int
    check: StationCheck | None = None  # зупинка на станції, про яку питали
    # is_cheapest / is_fastest з бекенду свідомо НЕ передаємо: там баг (рейс без вагонів
    # позначається найдешевшим і найшвидшим), а модель цим прапорцям повірила б.
    # Порівняти ціни й тривалість модель може сама. Повернути після виправлення в .NET.
    # false — у рейсу немає вагонів, квитки не продаються. Явне поле, бо саму лише
    # відсутність seats модель читала як «даних немає», а не «квитків немає».
    on_sale: bool
    # None (і поле не серіалізується) — коли on_sale=false
    seats: list[SeatType] | None = None


class CompactSearchResult(BaseModel):
    from_station: str = Field(serialization_alias="from")
    to_station: str = Field(serialization_alias="to")
    date: date
    # Питали про станцію: trains — лише поїзди, що там зупиняються, решта — номерами тут
    trains_not_stopping: list[str] | None = None
    trains: list[CompactTrain]

    def to_llm_json(self) -> str:
        """Компактний JSON для LLM: без null-полів, без відступів, кирилиця як є."""
        return self.model_dump_json(by_alias=True, exclude_none=True)


def _price_fields(min_price: float, max_price: float) -> dict[str, int]:
    low, high = round(min_price), round(max_price)
    return {"price": low} if low == high else {"price_from": low, "price_to": high}


def _format_dt(value: datetime) -> str:
    return value.strftime("%Y-%m-%d %H:%M")


def _format_duration(timespan: str) -> str:
    """.NET TimeSpan ("06:42:00" або "1.02:05:00") -> "6 год 42 хв" / "26 год 5 хв"."""
    try:
        days, clock = 0, timespan
        if "." in timespan.split(":")[0]:  # є дні: "1.02:05:00"
            day_part, clock = timespan.split(".", 1)
            days = int(day_part)
        hours_part, minutes_part, _seconds = clock.split(":")
        hours, minutes = int(hours_part) + days * 24, int(minutes_part)
    except ValueError:
        return timespan  # невідомий формат — краще віддати як є, ніж впасти
    return f"{hours} год {minutes} хв" if minutes else f"{hours} год"


def _seat_type(name: str, stats: CarriageTypeStatistics) -> SeatType:
    classes, single_class = None, None
    if len(stats.carriage_quality_class_dictionary) == 1:
        # один клас: його цифри збігаються з цифрами типу, тож даємо лише літеру
        single_class = next(iter(stats.carriage_quality_class_dictionary))
    elif len(stats.carriage_quality_class_dictionary) > 1:
        classes = [
            SeatClass(
                carriage_class=cls,
                free=c.free_places,
                total=c.total_places,
                **_price_fields(c.min_price, c.max_price),
            )
            for cls, c in sorted(stats.carriage_quality_class_dictionary.items())
        ]
    return SeatType(
        carriage_type=CARRIAGE_TYPES_UA.get(name, name),
        carriage_class=single_class,
        free=stats.free_places,
        total=stats.total_places,
        classes=classes,
        **_price_fields(stats.min_price, stats.max_price),
    )


def _route_through_trip(race: TrainRaceSearchResult, stations: StationResolver) -> str:
    """Маршрут поїзда разом зі станціями користувача: «Ізмаїл → Одеса-Головна → Львів → Чернівці».

    Лише з кінцевими («Ізмаїл → Чернівці») модель вирішувала, що поїзд не йде до Львова,
    і відраджувала від нього. Пояснення в промпті допомагало не завжди, а так це видно з даних.
    """
    titles = [
        race.full_route_starting_station_title,
        race.trip_starting_station_title,
        race.trip_ending_station_title,
        race.full_route_ending_station_title,
    ]
    return " → ".join(stations.to_ukrainian(title) for title in dict.fromkeys(titles))


def compact_train(
    race: TrainRaceSearchResult, stations: StationResolver, check: StationCheck | None = None
) -> CompactTrain:
    groups = race.grouped_carriage_statistics_list
    return CompactTrain(
        train_race_id=race.train_race_id,
        train_number=ukrainian_train_number(race.train_route_id),
        name=race.train_route_branded_name,
        train_class=race.train_route_class,
        route=_route_through_trip(race, stations),
        departure=_format_dt(race.trip_starting_station_departure_time),
        arrival=_format_dt(race.trip_ending_station_arrival_time),
        duration=_format_duration(race.total_trip_duration),
        average_speed_kmh=round(race.average_speed_on_trip),
        check=check,
        on_sale=bool(groups),
        seats=[_seat_type(name, s) for name, s in groups.items()] if groups else None,
    )


# ---------- Картки для UI ----------
# Окремо від компактного вигляду для LLM: картці потрібні інші поля (англійські назви
# для посилання на сторінку пошуку, мінімальна ціна, сума вільних місць), а моделі вони ні до чого.
# Картки йдуть у фронтенд як artifact інструмента і НЕ надсилаються моделі (0 токенів).


class CardStation(BaseModel):
    english: str  # для посилання /search-trips/{english}/...
    ukrainian: str


class CardSeatClass(BaseModel):
    carriage_class: str  # A / B / C / S
    free: int
    price_from: int


class CardSeatType(BaseModel):
    carriage_type: str  # Купе / СВ / Плацкарт
    free: int
    total: int
    price_from: int
    # порядок класів — як у бекенді (так само їх показує сторінка пошуку)
    classes: list[CardSeatClass] = []


class TrainCard(BaseModel):
    train_race_id: str
    train_number: str  # як у бекенді ("8SH"); українською ("8Ш") перекладає фронтенд
    name: str | None = None  # фірмова назва англійською; переклад — словник фронтенду
    train_class: str | None = None  # клас поїзда: S / A / B / C
    route: str
    from_station: CardStation
    to_station: CardStation
    search_date: date  # дата пошуку — для переходу на сторінку з цим рейсом
    departure_time: str  # "23:39"
    arrival_time: str
    arrival_next_day: bool
    duration: str
    average_speed_kmh: int
    on_sale: bool
    free_places: int  # сума по всіх типах вагонів
    price_from: int | None = None  # мінімальна ціна серед усіх типів; None — не продається
    seat_types: list[CardSeatType] = []


def train_cards(
    races: list[TrainRaceSearchResult],
    from_title: str,
    to_title: str,
    departure_date: date,
    stations: StationResolver,
) -> list[TrainCard]:
    """Дані для карток поїздів у чаті. from_title / to_title — англійські назви з запиту."""
    from_station = CardStation(english=from_title, ukrainian=stations.to_ukrainian(from_title))
    to_station = CardStation(english=to_title, ukrainian=stations.to_ukrainian(to_title))
    cards = []
    for race in races:
        groups = race.grouped_carriage_statistics_list
        seat_types = [
            CardSeatType(
                carriage_type=CARRIAGE_TYPES_UA.get(name, name),
                free=stats.free_places,
                total=stats.total_places,
                price_from=round(stats.min_price),
                classes=[
                    CardSeatClass(
                        carriage_class=cls, free=c.free_places, price_from=round(c.min_price)
                    )
                    for cls, c in stats.carriage_quality_class_dictionary.items()
                ],
            )
            for name, stats in groups.items()
        ]
        departure = race.trip_starting_station_departure_time
        arrival = race.trip_ending_station_arrival_time
        cards.append(
            TrainCard(
                train_race_id=race.train_race_id,
                train_number=race.train_route_id,
                name=race.train_route_branded_name,
                train_class=race.train_route_class,
                route=(
                    f"{stations.to_ukrainian(race.full_route_starting_station_title)} → "
                    f"{stations.to_ukrainian(race.full_route_ending_station_title)}"
                ),
                from_station=from_station,
                to_station=to_station,
                search_date=departure_date,
                departure_time=departure.strftime("%H:%M"),
                arrival_time=arrival.strftime("%H:%M"),
                arrival_next_day=arrival.date() > departure.date(),
                duration=_format_duration(race.total_trip_duration),
                average_speed_kmh=round(race.average_speed_on_trip),
                on_sale=bool(groups),
                free_places=sum(s.free for s in seat_types),
                price_from=min((s.price_from for s in seat_types), default=None),
                seat_types=seat_types,
            )
        )
    return cards


def compact_search(
    races: list[TrainRaceSearchResult],
    from_title: str,
    to_title: str,
    departure_date: date,
    stations: StationResolver,
    checks: dict[str, StationCheck] | None = None,
    not_stopping: list[str] | None = None,
) -> CompactSearchResult:
    """from_title / to_title — англійські назви, з якими робився запит до API.

    checks — {train_race_id: зупинка на станції, про яку питали}, not_stopping — номери решти.
    """
    checks = checks or {}
    return CompactSearchResult(
        from_station=stations.to_ukrainian(from_title),
        to_station=stations.to_ukrainian(to_title),
        date=departure_date,
        trains_not_stopping=not_stopping,
        trains=[compact_train(race, stations, checks.get(race.train_race_id)) for race in races],
    )
