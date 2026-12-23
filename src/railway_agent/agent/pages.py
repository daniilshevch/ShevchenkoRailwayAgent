"""Сторінки сайту для агента: куди можна перейти і що користувач бачить зараз.

Адреси будує лише код за фіксованим списком: модель обирає сторінку й передає параметри,
але не пише URL — тож не може вигадати неіснуючу адресу чи відкрити адмінку.

Поточну сторінку фронтенд надсилає шляхом з браузера. Моделі йде не він, а опис,
розібраний за відомими шаблонами: довільний текст з адресного рядка в промпт не потрапляє.
"""

import re
from datetime import date
from urllib.parse import parse_qs, quote, unquote, urlsplit

from railway_agent.adapters.search import ukrainian_train_number
from railway_agent.stations import StationResolver

# Розділи головної сторінки (id секцій на HomePage.jsx)
HOME_SECTIONS = {"пошук": "ticket-search", "розклад": "schedule-board", "сервіси": "services"}

# Тип вагона для фільтра сторінки вагонів (?type=), як у пошуку сайту
CARRIAGE_TYPE_FILTERS = {"Купе": "Coupe", "СВ": "SV", "Плацкарт": "Platskart"}

TICKET_TABS = {"активні": "active", "архів": "archived"}

CART_URL = "/user-ticket-bookings/in-progress"
PROFILE_URL = "/profile"

_MONTHS_GENITIVE = [
    "січня", "лютого", "березня", "квітня", "травня", "червня",
    "липня", "серпня", "вересня", "жовтня", "листопада", "грудня",
]  # fmt: skip

_RACE_ID = re.compile(r"^(?P<number>[A-Za-z0-9]+)_(?P<y>\d{4})_(?P<m>\d{2})_(?P<d>\d{2})$")


def day_month(value: date) -> str:
    """12 грудня"""
    return f"{value.day} {_MONTHS_GENITIVE[value.month - 1]}"


def _segment(value: str) -> str:
    return quote(value, safe="")


def home_url(section: str | None = None) -> str:
    anchor = HOME_SECTIONS.get(section or "")
    return f"/#{anchor}" if anchor else "/"


def search_url(from_english: str, to_english: str, day: date) -> str:
    return (
        f"/search-trips/{_segment(from_english)}/{_segment(to_english)}"
        f"?departure-date={day.isoformat()}"
    )


def carriages_url(
    train_race_id: str, from_english: str, to_english: str, carriage_type: str | None = None
) -> str:
    url = f"/{_segment(train_race_id)}/{_segment(from_english)}/{_segment(to_english)}/carriages"
    type_filter = CARRIAGE_TYPE_FILTERS.get(carriage_type or "")
    return f"{url}?type={type_filter}" if type_filter else url


def tickets_url(tab: str | None = None) -> str:
    return f"/user-ticket-bookings/{TICKET_TABS.get(tab or '', 'active')}"


def _human_date(day: date) -> str:
    return f"{day.day} {_MONTHS_GENITIVE[day.month - 1]} {day.year}"


def _race_description(train_race_id: str) -> str | None:
    """ "21SH_2026_12_12" -> "поїзд 21Ш, відправлення 12 грудня 2026"."""
    match = _RACE_ID.match(train_race_id)
    if not match:
        return None
    try:
        day = date(int(match["y"]), int(match["m"]), int(match["d"]))
    except ValueError:
        return None
    return f"поїзд {ukrainian_train_number(match['number'])}, відправлення {_human_date(day)}"


def describe_page(path: str | None, stations: StationResolver) -> str | None:
    """Шлях з браузера -> опис сторінки для моделі; None — сторінка невідома."""
    if not path:
        return None
    parts = urlsplit(path)
    segments = [unquote(segment) for segment in parts.path.split("/") if segment]
    query = parse_qs(parts.query)

    if not segments:
        return "головна сторінка (пошук квитків, розклад руху)"
    if segments[0] == "search-trips" and len(segments) == 3:
        start, end = (stations.known_ukrainian(s) for s in segments[1:3])
        if start and end:
            days = query.get("departure-date", [])
            on_day = ""
            if days:
                try:
                    on_day = f" на {_human_date(date.fromisoformat(days[0]))}"
                except ValueError:
                    on_day = ""
            return f"результати пошуку поїздів {start} → {end}{on_day}"
    if len(segments) == 4 and segments[3] == "carriages":
        race = _race_description(segments[0])
        start, end = (stations.known_ukrainian(s) for s in segments[1:3])
        if race and start and end:
            return f"схема вагонів і вибір місць: {race}, поїздка {start} → {end}"
    if segments[0] == "user-ticket-bookings":
        tab = segments[1] if len(segments) > 1 else "active"
        return {
            "in-progress": "кошик (обрані й тимчасово заброньовані квитки)",
            "active": "мої квитки: активні",
            "archived": "мої квитки: архів поїздок",
        }.get(tab)
    return {
        ("ticket-booking",): "оформлення квитків (дані пасажирів і купівля)",
        ("ticket-booking-completion",): "результат купівлі квитків",
        ("profile",): "профіль користувача",
        ("login",): "вхід в акаунт",
        ("register",): "реєстрація",
    }.get(tuple(segments))
