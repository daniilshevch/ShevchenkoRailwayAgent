"""Чи зупиняється поїзд на конкретній станції — відповідь дає код, а не модель.

Маленька модель, маючи повний розклад, на «21Ш зупиняється у Стрию?» могла відповісти «так»,
хоча Стрия серед зупинок немає. Тому шукаємо станцію самі, а моделі віддаємо готовий висновок.
"""

from collections.abc import Collection
from datetime import datetime

from pydantic import BaseModel

from railway_agent.backend_client import TrainStop
from railway_agent.stations import Station


class StationCheck(BaseModel):
    station: str
    stops: bool
    arrival: str | None = None  # "2026-12-13 05:02"; немає на початковій станції маршруту
    departure: str | None = None  # немає на кінцевій станції маршруту
    stop_min: int | None = None
    where: str | None = None  # де станція відносно поїздки користувача


def _format_dt(value: datetime | None) -> str | None:
    return value.strftime("%Y-%m-%d %H:%M") if value else None


def _where(stops: list[TrainStop], index: int) -> str | None:
    start = next((i for i, stop in enumerate(stops) if stop.is_start_trip_stop), None)
    end = next((i for i, stop in enumerate(stops) if stop.is_final_trip_stop), None)
    if start is None or end is None:
        return None
    if index == start:
        return "посадка"
    if index == end:
        return "висадка"
    if index < start:
        return "до посадки користувача"
    return "дорогою" if index < end else "після висадки користувача"


def check_station(stops: list[TrainStop], wanted: Collection[Station]) -> StationCheck:
    """wanted — станція, а якщо назва неточна, то всі, яким вона відповідає («Білгород»)."""
    by_title = {station.english: station for station in wanted}
    for index, stop in enumerate(stops):
        if (station := by_title.get(stop.station_title)) is None:
            continue
        minutes = None
        if stop.arrival_time and stop.departure_time:
            minutes = round((stop.departure_time - stop.arrival_time).total_seconds() / 60)
        return StationCheck(
            station=station.ukrainian,
            stops=True,
            arrival=_format_dt(stop.arrival_time),
            departure=_format_dt(stop.departure_time),
            stop_min=minutes,
            where=_where(stops, index),
        )
    return StationCheck(station=" / ".join(s.ukrainian for s in wanted), stops=False)
