"""Номер поїзда без літери: «8» — це «8Ш», а перепитуємо лише коли таких кілька."""

import pytest

from railway_agent.adapters.reservation import CartTicket
from railway_agent.agent.context import CartSeat
from railway_agent.agent.tools import _matching_numbers, _select_for_purchase
from tests.test_purchase_tool import ticket
from tests.test_tool_steps import CountingBackend, reserve

NUMBERS = ["7Ш", "107Ш", "21Ш", "2К"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("7", ["7Ш"]),  # не 107Ш
        ("№ 7", ["7Ш"]),
        ("2", ["2К"]),  # не 21Ш
        ("7ш", ["7Ш"]),
        ("7SH", ["7Ш"]),
        ("7К", []),  # літеру названо — іншим поїздом не підміняємо
        ("99", []),
        ("", []),
    ],
)
def test_number_without_letter(query: str, expected: list[str]) -> None:
    assert _matching_numbers(query, NUMBERS) == expected


def test_same_digits_with_different_letters_are_ambiguous() -> None:
    assert _matching_numbers("7", ["7Ш", "7К"]) == ["7Ш", "7К"]
    assert _matching_numbers("7К", ["7Ш", "7К"]) == ["7К"]


async def test_reservation_accepts_number_without_letter() -> None:
    backend = CountingBackend()
    _, final = await reserve(backend, train="8", carriage_number=3, place=5)
    assert len(backend.bookings) == 1
    assert final["race"][1].startswith("8Ш, ")  # показуємо справжній номер


def test_purchase_accepts_number_without_letter_unless_ambiguous() -> None:
    def seat(train: str, place: int) -> CartSeat:
        data = CartTicket.model_validate(
            ticket(place, place) | {"train_race_id": f"{train}_2026_02_02"}
        )
        return CartSeat(data.train_race_id, 3, place, data)

    chosen = _select_for_purchase([seat("8SH", 5), seat("108SH", 6)], None, "8")
    assert [s.place for s in chosen] == [5]
    ambiguous = _select_for_purchase([seat("8SH", 5), seat("8K", 6)], None, "8")
    assert "уточни" in ambiguous.text
