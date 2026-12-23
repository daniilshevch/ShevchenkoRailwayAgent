"""Підбір місця за побажаннями користувача — звичайний код, без LLM і без звернень до бекенду.

Модель лише передає побажання (тип, клас, нижнє/верхнє, вагон, місце), а відповідність
УСІМ умовам гарантує код: модель могла б помилитися з парністю місця чи класом вагона.
Саму бронь робить .NET: тут тільки обираємо, який вагон і місце йому надіслати.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from railway_agent.adapters.carriages import CARRIAGE_TYPES_UA, berth_of, free_numbers, ranges
from railway_agent.backend_client import Carriage

_CLASS_TO_LATIN = str.maketrans("АВСЅ", "ABCS")  # кирилиця, схожа на латиницю
# Бокові місця плацкарту: гірші за інші, тож за однакової ціни обираються останніми
_FIRST_SIDE_PLACE = 37


@dataclass(frozen=True)
class SeatWish:
    """Побажання до місця; None — байдуже. Типи й полиці — українською, як їх передає модель."""

    carriage_type: str | None = None  # Купе / СВ / Плацкарт
    carriage_class: str | None = None  # A / B / C / S
    berth: str | None = None  # нижнє / верхнє
    carriage_number: int | None = None
    place: int | None = None
    # «найдешевше», «байдуже який»: тип не названо, але й питати не треба — беремо найдешевший
    cheapest: bool = False

    def matches_carriage(self, carriage: Carriage) -> bool:
        wanted_class = (self.carriage_class or "").strip().upper().translate(_CLASS_TO_LATIN)
        return (
            (self.carriage_type is None or _type_ua(carriage) == self.carriage_type)
            and (not wanted_class or carriage.carriage_quality_class == wanted_class)
            and (
                self.carriage_number is None
                or carriage.carriage_position_in_squad == self.carriage_number
            )
        )

    def matches_place(self, carriage: Carriage, place: int) -> bool:
        return (self.place is None or place == self.place) and (
            self.berth is None or berth_of(carriage.carriage_type, place) == self.berth
        )

    def describe(self) -> str:
        parts = [
            self.carriage_type,
            f"клас {self.carriage_class}" if self.carriage_class else None,
            f"{self.berth} місце" if self.berth else None,
            f"вагон {self.carriage_number}" if self.carriage_number is not None else None,
            f"місце {self.place}" if self.place is not None else None,
        ]
        return ", ".join(part for part in parts if part) or "будь-яке місце"


@dataclass(frozen=True)
class Seat:
    carriage: Carriage
    place: int


def _type_ua(carriage: Carriage) -> str:
    return CARRIAGE_TYPES_UA.get(carriage.carriage_type, carriage.carriage_type)


def matching_seats(
    carriages: Iterable[Carriage], wish: SeatWish, taken: set[tuple[int, int]]
) -> list[Seat]:
    """Усі вільні місця, що відповідають усім умовам.

    taken — (вагон, місце), які вже лежать у кошику користувача: для бекенду вони ще
    можуть бути вільними, але брати їх удруге не можна.
    """
    return [
        Seat(carriage, place)
        for carriage in carriages
        if wish.matches_carriage(carriage)
        for place in free_numbers(carriage)
        if wish.matches_place(carriage, place)
        and (carriage.carriage_position_in_squad, place) not in taken
    ]


def pick_seat(
    carriages: Iterable[Carriage], wish: SeatWish, taken: set[tuple[int, int]]
) -> Seat | None:
    """Найдешевше вільне місце, що відповідає всім умовам; None — такого немає."""

    def preference(seat: Seat) -> tuple[float, bool, int, int]:
        is_side = seat.carriage.carriage_type == "Platskart" and seat.place >= _FIRST_SIDE_PLACE
        carriage_number = seat.carriage.carriage_position_in_squad
        return seat.carriage.ticket_price, is_side, carriage_number, seat.place

    return min(matching_seats(carriages, wish, taken), key=preference, default=None)


# Місць у купе (відсіку): купе 1 — місця 1-4, купе 2 — 5-8 ...; у СВ по два
_COMPARTMENT_SIZE = {"Coupe": 4, "Platskart": 4, "SV": 2}


def compartment_of(carriage_type: str, place: int) -> int | None:
    """Номер купе (відсіку) місця; None — тип невідомий або бокове місце плацкарту.

    Бокові місця плацкарту (37+) нумеруються окремо від відсіків, тож до групи «разом»
    не входять.
    """
    size = _COMPARTMENT_SIZE.get(carriage_type)
    if size is None or (carriage_type == "Platskart" and place >= _FIRST_SIDE_PLACE):
        return None
    return (place - 1) // size + 1


def compartment_name(carriage: Carriage) -> str:
    return "відсік" if carriage.carriage_type == "Platskart" else "купе"


def _free_by_compartment(
    carriages: Iterable[Carriage], wish: SeatWish, taken: set[tuple[int, int]]
) -> dict[tuple[int, int], list[Seat]]:
    """{(вагон, купе): вільні місця за побажанням}, крім тих, що вже в кошику."""
    groups: dict[tuple[int, int], list[Seat]] = {}
    for carriage in carriages:
        if not wish.matches_carriage(carriage):
            continue
        number = carriage.carriage_position_in_squad
        for place in free_numbers(carriage):
            compartment = compartment_of(carriage.carriage_type, place)
            if (
                compartment is not None
                and wish.matches_place(carriage, place)
                and (number, place) not in taken
            ):
                groups.setdefault((number, compartment), []).append(Seat(carriage, place))
    return groups


def pick_compartment(
    carriages: Iterable[Carriage], wish: SeatWish, taken: set[tuple[int, int]], count: int
) -> list[Seat] | None:
    """count вільних місць за побажанням в ОДНОМУ купе; None — такого купе немає.

    Купе — у найдешевшому вагоні, далі з меншим номером; у купе спершу нижні місця.
    """
    groups = _free_by_compartment(carriages, wish, taken)
    fitting = [(key, seats) for key, seats in groups.items() if len(seats) >= count]
    if not fitting:
        return None
    _, seats = min(fitting, key=lambda item: (item[1][0].carriage.ticket_price, item[0]))
    lower_first = sorted(seats, key=lambda seat: (seat.place % 2 == 0, seat.place))
    return sorted(lower_first[:count], key=lambda seat: seat.place)


def describe_compartments(
    carriages: Iterable[Carriage], wish: SeatWish, taken: set[tuple[int, int]], limit: int = 3
) -> str:
    """Купе з найбільшою кількістю вільних місць за побажанням: «вагон 5, купе 2: 6, 8»."""
    groups = sorted(
        _free_by_compartment(carriages, wish, taken).items(),
        key=lambda item: (-len(item[1]), item[1][0].carriage.ticket_price, item[0]),
    )
    return "; ".join(
        f"вагон {number}, {compartment_name(seats[0].carriage)} {compartment}: "
        f"місця {', '.join(str(seat.place) for seat in seats)}"
        for (number, compartment), seats in groups[:limit]
    )


def free_types(carriages: Iterable[Carriage], wish: SeatWish) -> dict[str, int]:
    """Типи вагонів, де є місця за побажанням: {"Купе": мінімальна ціна, ...}."""
    prices: dict[str, int] = {}
    for carriage in carriages:
        if wish.matches_carriage(carriage) and any(
            wish.matches_place(carriage, place) for place in free_numbers(carriage)
        ):
            price = round(carriage.ticket_price)
            name = _type_ua(carriage)
            prices[name] = min(price, prices.get(name, price))
    return prices


def describe_alternatives(carriages: Iterable[Carriage], wish: SeatWish) -> str:
    """Що вільно поруч із побажанням: спершу ті самі вагони, інакше — решта поїзда."""
    with_free = [c for c in carriages if free_numbers(c)]
    same = [c for c in with_free if wish.matches_carriage(c)]
    options = [
        f"вагон {c.carriage_position_in_squad} ({_type_ua(c)}, "
        f"клас {c.carriage_quality_class or '—'}, {round(c.ticket_price)} грн): "
        f"місця {ranges(free_numbers(c))}"
        for c in (same or with_free)
    ]
    return "; ".join(options)
