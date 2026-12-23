"""Тести інструмента reserve_seat: ядро викликається напряму, бекенд — MockTransport.

Склад поїзда — фікстура 21SH.
FakeBackend пам'ятає заброньовані місця й, як справжній, більше не віддає їх вільними.
"""

import asyncio
import json
import re
from datetime import date

import httpx
import pytest
from test_carriages_tool import CARRIAGES_FIXTURE
from test_carriages_tool import backend as read_only_backend
from test_tools import make_ctx, must_not_call

from railway_agent.agent import AgentContext, Cart, CartSeat, SeatWish, run_reserve_seat
from railway_agent.agent.seats import compartment_of, pick_seat
from railway_agent.backend_client import TrainRaceCarriages

DAY = date(2026, 2, 2)
RACE_IN_SEARCH = "8SH_2026_02_02"
RACE = TrainRaceCarriages.model_validate_json(CARRIAGES_FIXTURE.read_text("utf-8"))
CARRIAGES = RACE.carriage_statistics_list


class FakeBackend:
    def __init__(self, status: int = 201) -> None:
        self.status = status
        self.bookings: list[dict] = []
        self.tokens: list[str | None] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            assert request.url.path.endswith("/Initialize-Ticket-Booking")
            self.tokens.append(request.headers.get("Authorization"))
            if self.status != 201:
                return httpx.Response(self.status, text="refused")
            body = json.loads(request.content)
            self.bookings.append(body)
            return httpx.Response(
                201,
                json=body
                | {
                    "id": 500 + len(self.bookings),
                    "full_ticket_id": "guid-secret",
                    "user_id": 42,
                    "passenger_carriage_id": "car-1",
                    "ticket_status": "Booking_In_Progress",
                    "booking_initialization_time": "2026-12-12T14:30:00.1234567+02:00",
                    "booking_expiration_time": "2026-12-12T14:35:00.1234567+02:00",
                },
            )
        response = read_only_backend(request)
        if "get-full-train-race-info" not in request.url.path:
            return response
        data = response.json()
        booked = {(b["passenger_carriage_position_in_squad"], b["place_in_carriage"])
                  for b in self.bookings}  # fmt: skip
        for carriage in data["carriage_statistics_list"]:
            for place in carriage["places_availability_list"]:
                seat = (carriage["carriage_position_in_squad"], place["place_in_carriage"])
                if seat in booked:
                    place["is_free"] = False
        return httpx.Response(200, json=data)


def logged_in(backend, *cart: CartSeat) -> AgentContext:
    ctx = make_ctx(backend, token="jwt-1")
    return AgentContext(ctx.backend, ctx.stations, ctx.token, Cart(list(cart)))


async def reserve(
    ctx: AgentContext, train: str = "8Ш", count: int = 1, same_compartment: bool = False, **wish
):
    return await run_reserve_seat(
        ctx, train, "Одеса", "Львів", DAY, SeatWish(**wish), count, same_compartment
    )


async def test_exact_seat_is_reserved_with_user_token() -> None:
    backend = FakeBackend()
    output = await reserve(logged_in(backend), carriage_number=3, place=5)

    assert backend.tokens == ["Bearer jwt-1"]
    assert backend.bookings == [
        {
            "train_route_on_date_id": RACE_IN_SEARCH,
            "passenger_carriage_position_in_squad": 3,
            "starting_station_title": "Odesa-Holovna",
            "ending_station_title": "Lviv",
            "place_in_carriage": 5,
        }
    ]
    data = json.loads(output.text)
    assert (data["status"], data["carriage"], data["place"]) == ("reserved", 3, 5)
    assert (data["berth"], data["reserved_until"]) == ("нижнє", "14:35")


async def test_ids_go_to_cart_ticket_but_not_to_model() -> None:
    output = await reserve(logged_in(FakeBackend()), carriage_number=3, place=5)

    for private in ["guid-secret", "full_ticket_id", "user_id", "car-1", "train_race_id"]:
        assert private not in output.text
    assert output.ui["type"] == "ticket_reserved"
    ticket = output.ui["ticket"]
    assert ticket["ticket_status"] == "RESERVED"
    assert (ticket["id"], ticket["full_ticket_id"], ticket["user_id"]) == (501, "guid-secret", 42)
    assert (ticket["trip_starting_station"], ticket["trip_ending_station"]) == (
        "Odesa-Holovna",
        "Lviv",
    )
    # час броні — рядок у рядок як у бекенді: кошик надсилає його назад під час купівлі
    assert ticket["booking_expiration_time"] == "2026-12-12T14:35:00.1234567+02:00"


async def test_anonymous_user_is_asked_to_log_in() -> None:
    output = await reserve(make_ctx(must_not_call), carriage_number=3, place=5)
    assert output.ui is None
    assert "увійти" in output.text


async def test_taken_seat_is_not_replaced() -> None:
    backend = FakeBackend()
    output = await reserve(logged_in(backend), carriage_number=30, place=3)  # зайняте у фікстурі
    assert backend.bookings == [] and output.ui is None
    assert "вагон 30" in output.text and "1-2, 4, 6-26" in output.text


async def test_unnamed_carriage_type_is_clarified() -> None:
    backend = FakeBackend()
    output = await reserve(logged_in(backend))
    assert backend.bookings == [] and output.ui is None
    assert "Купе" in output.text and "Плацкарт" in output.text


async def test_cheapest_does_not_ask_for_type_and_takes_lowest_price() -> None:
    backend = FakeBackend()
    options = (await reserve(logged_in(backend))).text  # «Плацкарт (від N грн), Купе (від ...)»
    lowest = min(int(price) for price in re.findall(r"від (\d+) грн", options))
    output = await reserve(logged_in(backend), cheapest=True)
    assert json.loads(output.text)["price"] == lowest
    assert len(backend.bookings) == 1


async def test_cheapest_group_does_not_turn_compartment_into_platskart() -> None:
    backend = FakeBackend()
    ctx = logged_in(backend)
    output = await reserve(ctx, count=2, same_compartment=True, cheapest=True)
    assert backend.bookings == [] and "carriage_type" in output.text
    wish = {"carriage_type": "Купе", "cheapest": True}
    output = await reserve(ctx, count=2, same_compartment=True, **wish)
    assert len(backend.bookings) == 2


async def test_word_instead_of_train_number_is_not_a_missing_train() -> None:
    backend = FakeBackend()
    for wrong in ("найдешевший", ""):
        output = await reserve(logged_in(backend), wrong)
        assert "має бути номером" in output.text and "8Ш" in output.text
    assert backend.bookings == []


async def test_missing_train_is_not_substituted() -> None:
    backend = FakeBackend()
    output = await reserve(logged_in(backend), train="21Ш", carriage_number=3, place=5)
    assert backend.bookings == [] and "немає" in output.text


async def test_full_cart_stops_before_backend() -> None:
    cart = [CartSeat("other", 1, place) for place in range(4)]
    output = await reserve(logged_in(must_not_call, *cart), carriage_number=3, place=5)
    assert output.ui is None and "максимум" in output.text


async def test_seat_from_cart_is_skipped_or_reported() -> None:
    in_cart = CartSeat(RACE_IN_SEARCH, 3, 5)
    backend = FakeBackend()

    exact = await reserve(logged_in(backend, in_cart), carriage_number=3, place=5)
    assert backend.bookings == [] and "вже в кошику" in exact.text

    await reserve(logged_in(backend, in_cart), carriage_number=3, berth="нижнє")
    assert backend.bookings[0]["place_in_carriage"] == 7  # 1 і 3 зайняті, 5 — у кошику


async def test_parallel_reservations_take_different_seats_and_respect_limit() -> None:
    backend = FakeBackend()
    ctx = logged_in(backend, CartSeat("other", 1, 1), CartSeat("other", 1, 2))
    outputs = await asyncio.gather(*(reserve(ctx, carriage_number=3) for _ in range(3)))

    assert [b["place_in_carriage"] for b in backend.bookings] == [2, 4]
    assert [o.ui is not None for o in outputs] == [True, True, False]
    assert "максимум" in outputs[2].text


async def test_count_reserves_several_seats_in_one_call() -> None:
    backend = FakeBackend()
    ctx = logged_in(backend)
    output = await reserve(ctx, count=2, carriage_number=3, berth="нижнє")

    assert [b["place_in_carriage"] for b in backend.bookings] == [5, 7]  # 1 і 3 зайняті
    assert [seat.place for seat in ctx.cart.seats] == [5, 7]
    assert [card["ticket"]["place_in_carriage"] for card in output.ui] == [5, 7]
    assert {card["type"] for card in output.ui} == {"ticket_reserved"}
    assert output.text.startswith("Заброньовано 2 з 2 місць")
    places = [json.loads(line)["place"] for line in output.text.splitlines()[1:]]
    assert places == [5, 7]


async def test_count_stops_at_first_failure_and_reports_part() -> None:
    backend = FakeBackend()
    cart = [CartSeat("other", 1, place) for place in range(3)]
    output = await reserve(logged_in(backend, *cart), count=2, carriage_number=3)

    assert len(backend.bookings) == 1 and len(output.ui) == 1
    assert "Заброньовано 1 з 2" in output.text
    assert "Решту НЕ заброньовано" in output.text and "максимум" in output.text


async def test_count_with_named_place_is_rejected() -> None:
    output = await reserve(logged_in(must_not_call), count=2, carriage_number=3, place=5)
    assert output.ui is None and "окремий виклик" in output.text


def booked_places(backend: FakeBackend) -> list[int]:
    return [b["place_in_carriage"] for b in backend.bookings]


async def test_same_compartment_keeps_group_together() -> None:
    # вагон 30: зайняті 3, 5, 27, 28, 32 — у купе 1 і 2 вільно лише по три місця
    together, apart = FakeBackend(), FakeBackend()
    await reserve(logged_in(together), count=4, same_compartment=True, carriage_number=30)
    await reserve(logged_in(apart), count=4, carriage_number=30)

    assert booked_places(together) == [9, 10, 11, 12]  # перше повністю вільне купе
    assert booked_places(apart) == [1, 2, 4, 6]  # без умови — найменші номери


async def test_same_compartment_respects_berth() -> None:
    backend = FakeBackend()
    output = await reserve(
        logged_in(backend), count=2, same_compartment=True, carriage_number=30, berth="нижнє"
    )
    assert booked_places(backend) == [9, 11]  # у купе 1 і 2 нижні 3 і 5 зайняті
    assert output.text.startswith("Заброньовано 2 з 2")


async def test_same_compartment_prefers_lower_berths_and_skips_cart() -> None:
    backend = FakeBackend()
    in_cart = CartSeat(RACE_IN_SEARCH, 30, 9)
    await reserve(logged_in(backend, in_cart), count=2, same_compartment=True, carriage_number=30)
    # купе 1 (1, 2, 4): спершу нижнє 1, далі 2 — місце з кошика (9) не чіпаємо
    assert booked_places(backend) == [1, 2]


async def test_impossible_group_reserves_nothing() -> None:
    backend = FakeBackend()
    output = await reserve(
        logged_in(backend), count=3, same_compartment=True, carriage_number=30, berth="нижнє"
    )
    assert backend.bookings == [] and output.ui is None
    assert "немає купе" in output.text and "вагон 30, купе" in output.text


async def test_group_that_does_not_fit_cart_is_not_split() -> None:
    cart = [CartSeat("other", 1, place) for place in range(3)]
    output = await reserve(
        logged_in(must_not_call, *cart), count=2, same_compartment=True, carriage_number=30
    )
    assert output.ui is None and "лише для 1" in output.text


def test_compartment_numbers() -> None:
    assert [compartment_of("Coupe", place) for place in (1, 4, 5, 36)] == [1, 1, 2, 9]
    assert [compartment_of("SV", place) for place in (1, 2, 3, 18)] == [1, 1, 2, 9]
    assert compartment_of("Platskart", 8) == 2
    assert compartment_of("Platskart", 40) is None  # бокове
    assert compartment_of("Unknown", 1) is None


@pytest.mark.parametrize(
    ("status", "expected"),
    [(400, "відмовила"), (409, "відмовила"), (401, "увійти"), (500, "не підтвердила")],
)
async def test_backend_refusal_becomes_text(status: int, expected: str) -> None:
    ctx = logged_in(FakeBackend(status))
    output = await reserve(ctx, carriage_number=3, place=5)
    assert output.ui is None and expected in output.text
    assert ctx.cart.seats == []


def test_pick_seat_respects_every_condition() -> None:
    wish = SeatWish(carriage_type="Купе", berth="верхнє")
    seat = pick_seat(CARRIAGES, wish, set())
    cheapest = min(c.ticket_price for c in CARRIAGES if c.carriage_type == "Coupe")
    assert seat.carriage.carriage_type == "Coupe"
    assert seat.carriage.ticket_price == cheapest and seat.place % 2 == 0

    classes = {c.carriage_quality_class for c in CARRIAGES if c.carriage_type == "Coupe"}
    for carriage_class in classes:
        picked = pick_seat(CARRIAGES, SeatWish("Купе", carriage_class, "нижнє"), set())
        assert picked.carriage.carriage_quality_class == carriage_class
        assert picked.place % 2 == 1


def test_pick_seat_accepts_cyrillic_class_and_rejects_impossible() -> None:
    assert pick_seat(CARRIAGES, SeatWish("Плацкарт", "с"), set()).carriage.carriage_position_in_squad == 2  # fmt: skip  # noqa: E501
    assert pick_seat(CARRIAGES, SeatWish("Плацкарт", carriage_number=3), set()) is None


def test_side_places_are_taken_last() -> None:
    regular = {(2, place) for place in range(1, 37)}
    assert pick_seat(CARRIAGES, SeatWish("Плацкарт"), set()).place == 1
    assert pick_seat(CARRIAGES, SeatWish("Плацкарт"), regular).place == 37
