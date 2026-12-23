"""Адаптер розкладу рейсу: зупинки з .NET API -> компактний JSON для LLM і картка для UI.

Що прибираємо для моделі і чому:
- station_id, англійські назви — лишаємо одну назву, українську (зі словника);
- три булеві прапорці поїздки (is_part_of_trip / is_start / is_final) — зливаються
  в одне поле trip: "start" / "on" / "end"; поза поїздкою пасажира поля немає зовсім;
- stop_duration — TimeSpan "00:03:00" -> ціле число хвилин stop_min;
- null-поля (немає прибуття на початковій станції, відправлення на кінцевій) — не серіалізуються.
"""

from datetime import date, datetime

from pydantic import BaseModel

from railway_agent.adapters.search import ukrainian_train_number
from railway_agent.adapters.stops import StationCheck
from railway_agent.backend_client import TrainRaceSearchResult, TrainStop
from railway_agent.stations import StationResolver


def _format_dt(value: datetime | None) -> str | None:
    return value.strftime("%Y-%m-%d %H:%M") if value else None


def _minutes_between(start: datetime | None, end: datetime | None) -> int | None:
    if start is None or end is None:
        return None
    return round((end - start).total_seconds() / 60)


def _format_minutes(total: int) -> str:
    hours, minutes = divmod(total, 60)
    if not hours:
        return f"{minutes} хв"
    return f"{hours} год {minutes} хв" if minutes else f"{hours} год"


def _trip_role(stop: TrainStop) -> str | None:
    if stop.is_start_trip_stop:
        return "start"
    if stop.is_final_trip_stop:
        return "end"
    return "on" if stop.is_part_of_trip else None


# ---------- Для LLM ----------


class CompactStop(BaseModel):
    station: str
    arrival: str | None = None  # "2026-12-13 02:47"; немає на початковій станції маршруту
    departure: str | None = None  # немає на кінцевій станції маршруту
    stop_min: int | None = None  # тривалість стоянки, хв
    km: int  # відстань від початкової станції маршруту
    trip: str | None = None  # start / on / end — відрізок поїздки пасажира; інакше поля немає


class CompactSchedule(BaseModel):
    train_number: str  # українською: "8Ш"
    # Відповідь на «чи зупиняється на станції X»; стоїть перед зупинками, щоб її не проґавити
    check: StationCheck | None = None
    route: str  # повний маршрут: "Ізмаїл → Чернівці"
    trip_from: str | None = None  # станції поїздки пасажира, якщо вони є в маршруті
    trip_to: str | None = None
    stops: list[CompactStop]

    def to_llm_json(self) -> str:
        return self.model_dump_json(exclude_none=True)


def compact_schedule(
    race: TrainRaceSearchResult,
    stops: list[TrainStop],
    stations: StationResolver,
    check: StationCheck | None = None,
) -> CompactSchedule:
    """race — рейс із пошуку (номер, назва), stops — його розклад."""
    names = [stations.to_ukrainian(stop.station_title) for stop in stops]
    roles = [_trip_role(stop) for stop in stops]
    return CompactSchedule(
        train_number=ukrainian_train_number(race.train_route_id),
        check=check,
        route=f"{names[0]} → {names[-1]}",
        trip_from=next((n for n, r in zip(names, roles, strict=True) if r == "start"), None),
        trip_to=next((n for n, r in zip(names, roles, strict=True) if r == "end"), None),
        stops=[
            CompactStop(
                station=name,
                arrival=_format_dt(stop.arrival_time),
                departure=_format_dt(stop.departure_time),
                stop_min=_minutes_between(stop.arrival_time, stop.departure_time),
                km=round(stop.distance_from_full_route_starting_station),
                trip=role,
            )
            for stop, name, role in zip(stops, names, roles, strict=True)
        ],
    )


# ---------- Картка для UI (artifact, моделі не надсилається) ----------


class CardStop(BaseModel):
    station: str
    arrival_time: str | None = None  # "02:47"
    departure_time: str | None = None
    # різниця в днях з датою поїздки (посадки): фронтенд ставить розділювач, де змінюється дата;
    # від’ємна — зупинка ще попереднього дня (маршрут почався напередодні)
    day_offset: int = 0
    stop_minutes: int | None = None
    km: int
    in_trip: bool  # зупинка на відрізку поїздки пасажира
    trip_role: str | None = None  # start / end — посадка й висадка


class ScheduleCard(BaseModel):
    train_race_id: str
    train_number: str  # як у бекенді ("8SH"); українською перекладає фронтенд
    name: str | None = None  # фірмова назва англійською; переклад — словник фронтенду
    train_class: str | None = None  # S / A / B / C
    route: str
    trip_from: str | None = None
    trip_to: str | None = None
    trip_date: date  # дата відправлення зі станції посадки (або з початку маршруту)
    trip_duration: str | None = None  # "6 год 42 хв" — від посадки до висадки
    intermediate_stops: int  # проміжні зупинки між посадкою й висадкою
    stops: list[CardStop]


def schedule_card(
    race: TrainRaceSearchResult, stops: list[TrainStop], stations: StationResolver
) -> ScheduleCard:
    compact = compact_schedule(race, stops, stations)
    start = next((s for s in stops if s.is_start_trip_stop), None)
    end = next((s for s in stops if s.is_final_trip_stop), None)
    # маршрут завжди починається з відправлення, тож stops[0].departure_time є
    trip_start_time = (start.departure_time if start else None) or stops[0].departure_time
    base_day = (trip_start_time or stops[0].arrival_time or datetime.min).date()

    def day_offset(stop: TrainStop) -> int:
        moment = stop.arrival_time or stop.departure_time
        return (moment.date() - base_day).days if moment else 0

    trip_minutes = _minutes_between(
        start.departure_time if start else None, end.arrival_time if end else None
    )
    in_trip = sum(1 for s in stops if s.is_part_of_trip)
    return ScheduleCard(
        train_race_id=race.train_race_id,
        train_number=race.train_route_id,
        name=race.train_route_branded_name,
        train_class=race.train_route_class,
        route=compact.route,
        trip_from=compact.trip_from,
        trip_to=compact.trip_to,
        trip_date=base_day,
        trip_duration=_format_minutes(trip_minutes) if trip_minutes is not None else None,
        intermediate_stops=max(in_trip - 2, 0) if start and end else max(len(stops) - 2, 0),
        stops=[
            CardStop(
                station=c.station,
                arrival_time=s.arrival_time.strftime("%H:%M") if s.arrival_time else None,
                departure_time=s.departure_time.strftime("%H:%M") if s.departure_time else None,
                day_offset=day_offset(s),
                stop_minutes=c.stop_min,
                km=c.km,
                in_trip=s.is_part_of_trip,
                trip_role=c.trip if c.trip in ("start", "end") else None,
            )
            for s, c in zip(stops, compact.stops, strict=True)
        ],
    )
