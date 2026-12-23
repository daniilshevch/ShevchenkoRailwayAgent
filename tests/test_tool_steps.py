"""Кроки всередині reserve_seat: що бачить користувач і скільки запитів робить код."""

from datetime import date

from langchain_core.messages import AIMessage, ToolMessage

from railway_agent.agent.context import CartSeat
from railway_agent.agent.seats import SeatWish
from railway_agent.agent.steps import StepLog
from railway_agent.agent.tools import run_reserve_seat
from railway_agent.api.chats import history_messages
from tests.test_reserve_tool import RACE_IN_SEARCH, FakeBackend, logged_in


class CountingBackend(FakeBackend):
    def __init__(self, status: int = 201) -> None:
        super().__init__(status)
        self.paths: list[str] = []

    def __call__(self, request):
        self.paths.append(request.url.path)
        return super().__call__(request)

    def count(self, part: str) -> int:
        return sum(part.lower() in path.lower() for path in self.paths)


async def reserve(backend, *cart, train="8Ш", count=1, same_compartment=False, **wish):
    seen: list[dict] = []
    steps = StepLog(seen.append)
    await run_reserve_seat(
        logged_in(backend, *cart), train, "Одеса", "Львів", date(2026, 2, 2),
        SeatWish(**wish), count, same_compartment, steps,
    )  # fmt: skip
    final = (steps.artifact() or {"steps": []})["steps"]
    return seen, {s["key"]: (s["status"], s["detail"]) for s in final}


async def test_race_is_searched_once_but_seats_are_reloaded() -> None:
    backend = CountingBackend()
    seen, final = await reserve(backend, count=2, carriage_number=3, berth="нижнє")

    assert backend.count("Search-Train-Routes") == 1
    assert backend.count("get-full-train-race-info") == 2
    assert final["seat"] == ("done", "вагон 3, місця 5, 7 · найдешевші")
    assert final["booking"] == ("done", "діє до 14:35")
    booking = [(s["status"], s["detail"]) for s in seen if s["key"] == "booking"]
    assert booking == [("running", "1 з 2"), ("running", "2 з 2"), ("done", "діє до 14:35")]


async def test_group_searches_race_once() -> None:
    backend = CountingBackend()
    _, final = await reserve(backend, count=2, same_compartment=True, carriage_number=30)
    assert backend.count("Search-Train-Routes") == 1
    assert final["seat"][1].endswith("· в одному купе")


async def test_steps_run_in_order_and_all_finish() -> None:
    seen, final = await reserve(CountingBackend(), carriage_number=3, place=5)
    assert list(final) == ["race", "carriages", "seat", "booking"]
    assert {status for status, _ in final.values()} == {"done"}
    assert final["race"][1].startswith("8Ш, 2 лютого о ")
    assert final["carriages"][1] == "підходить вагонів: 1, вільних місць: 1"
    assert final["seat"][1] == "вагон 3, місце 5"  # місце назвав користувач, не «найдешевше»
    assert [s["status"] for s in seen if s["key"] == "race"] == ["running", "done"]


async def test_failed_step_is_the_last_one() -> None:
    _, no_train = await reserve(CountingBackend(), train="99Ш", carriage_number=3)
    assert list(no_train) == ["race"] and no_train["race"][0] == "failed"

    _, no_type = await reserve(CountingBackend())
    assert no_type["seat"] == ("failed", "треба уточнити тип вагона") and "booking" not in no_type

    _, refused = await reserve(CountingBackend(400), carriage_number=3, place=5)
    assert refused["booking"][0] == "failed"

    in_cart = CartSeat(RACE_IN_SEARCH, 3, 5)
    _, duplicate = await reserve(CountingBackend(), in_cart, carriage_number=3, place=5)
    assert duplicate["seat"] == ("failed", "це місце вже в кошику")


async def test_partial_reservation_is_not_shown_as_success() -> None:
    cart = [CartSeat("other", 1, place) for place in range(3)]
    _, final = await reserve(CountingBackend(), *cart, count=2, carriage_number=3)
    assert final["booking"] == ("failed", "лише 1 з 2")


def test_saved_chat_keeps_steps_and_card_ids() -> None:
    call = {"id": "c1", "name": "reserve_seat", "args": {}, "type": "tool_call"}
    card, steps = {"type": "ticket_reserved"}, {"type": "tool_steps", "steps": [{"key": "race"}]}

    def ids(artifact: list[dict]) -> list[tuple[str, str]]:
        result = ToolMessage("ok", tool_call_id="c1", name="reserve_seat", artifact=artifact)
        (answer,) = history_messages([AIMessage("", tool_calls=[call]), result])
        return [(event.event, event.data["id"]) for event in answer.events]

    assert ids([card, steps]) == [("ticket_reserved", "c1"), ("tool_steps", "c1")]
    assert ids([card, card, steps]) == [
        ("ticket_reserved", "c1:0"),
        ("ticket_reserved", "c1:1"),
        ("tool_steps", "c1"),
    ]
