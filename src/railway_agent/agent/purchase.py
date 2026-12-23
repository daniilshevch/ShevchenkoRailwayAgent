"""Купівля квитків з підтвердженням людини: що показати, що зупинило граф, що надіслати в .NET.

Модель лише ПРОПОНУЄ покупку. Далі працює код:

    purchase_tickets -> interrupt(пропозиція) -> граф зупинено, стан у checkpointer'і
    картка в чаті -> POST /chat/confirm -> Command(resume=...) -> купівля в .NET API

Імена пасажирів ідуть з картки в AgentContext (живе один запит) і одразу в .NET API:
їх немає ні в аргументах інструмента, ні в стані розмови, ні в тексті для моделі.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.types import Interrupt
from pydantic import BaseModel

from railway_agent.adapters.carriages import CARRIAGE_TYPES_UA, berth_of
from railway_agent.adapters.reservation import CartTicket
from railway_agent.adapters.search import ukrainian_train_number
from railway_agent.stations import StationResolver

# Подія (SSE та історія чату), за якою фронтенд показує картку підтвердження
CONFIRMATION_EVENT = "purchase_confirmation"
# Подія з підсумком: картка переходить у стан «куплено» / «скасовано» / «не вдалося»
RESULT_EVENT = "purchase_result"

# unknown — відповіді від .NET немає або вона неоднозначна: квитки могли бути куплені
PurchaseStatus = Literal["purchased", "cancelled", "failed", "unknown"]


class PurchaseTicket(BaseModel):
    """Квиток у картці підтвердження. Імені пасажира тут немає навмисно: це потрапляє в стан."""

    ticket_id: int
    train_race_id: str
    train_number: str
    train_class: str | None = None  # у чатах, збережених раніше, цього поля немає
    # англійські назви — за ними (разом з рейсом, вагоном і місцем) картка знаходить квиток у кошику
    trip_from_id: str
    trip_to_id: str
    trip_from: str
    trip_to: str
    departure: datetime
    arrival: datetime
    carriage: int
    carriage_type: str
    carriage_class: str | None
    place: int
    berth: str | None
    price: int
    expires_at: str  # до котрої діє бронь, рядком як у .NET API


class PurchaseProposal(BaseModel):
    """Що саме підтверджує людина. Зберігається в стані графа, поки він чекає на рішення."""

    id: str  # tool_call_id: одна картка — один виклик інструмента
    tickets: list[PurchaseTicket]
    total: int


@dataclass(frozen=True)
class Passenger:
    name: str
    surname: str


@dataclass(frozen=True)
class PurchaseDecision:
    """Рішення людини щодо пропозиції (з POST /chat/confirm)."""

    proposal: PurchaseProposal  # зі збереженого стану, а не з браузера: купуємо саме показане
    confirmed: bool
    passengers: dict[int, Passenger] = field(default_factory=dict)  # ticket_id -> пасажир


def reservation_expired(ticket: CartTicket) -> bool:
    expires = datetime.fromisoformat(ticket.booking_expiration_time)
    return expires <= datetime.now(expires.tzinfo)


_RACE_ID = re.compile(r"([0-9A-Z]{1,8})_(\d{4})_(\d{2})_(\d{2})")


def describe_cart_seat(
    train_race_id: str,
    carriage: int,
    place: int,
    ticket: CartTicket | None,
    stations: StationResolver,
) -> str | None:
    """Місце з кошика словами для моделі; None — запис незнайомого вигляду.

    Кошик надсилає браузер, тому в промпт ідуть лише числа, розпізнаний id рейсу і станції
    з довідника, а не довільний текст.
    """
    race = _RACE_ID.fullmatch(train_race_id)
    if race is None:
        return None
    train, year, month, day = race.groups()
    parts = [f"поїзд {ukrainian_train_number(train)}", f"рейс {year}-{month}-{day}"]
    if ticket is not None:
        start = stations.known_ukrainian(ticket.trip_starting_station)
        end = stations.known_ukrainian(ticket.trip_ending_station)
        if start and end:
            parts.append(f"{start} → {end}")
    parts += [f"вагон {carriage}", f"місце {place}"]
    if ticket is None:
        parts.append("лише обрано, не заброньовано")
    else:
        berth = berth_of(ticket.carriage_type, place)
        if berth:
            parts.append(berth)
        parts.append(f"{round(ticket.price)} грн")
        parts.append("бронь спливла" if reservation_expired(ticket) else "заброньовано")
    return ", ".join(parts)


def make_proposal(
    call_id: str, tickets: list[CartTicket], stations: StationResolver
) -> PurchaseProposal:
    items = [
        PurchaseTicket(
            ticket_id=ticket.id,
            train_race_id=ticket.train_race_id,
            train_number=ukrainian_train_number(ticket.train_race_id.split("_")[0]),
            train_class=ticket.train_route_quality_class,
            trip_from_id=ticket.trip_starting_station,
            trip_to_id=ticket.trip_ending_station,
            trip_from=stations.to_ukrainian(ticket.trip_starting_station),
            trip_to=stations.to_ukrainian(ticket.trip_ending_station),
            departure=ticket.trip_starting_station_departure_time,
            arrival=ticket.trip_ending_station_arrival_time,
            carriage=ticket.carriage_position_in_squad,
            carriage_type=CARRIAGE_TYPES_UA.get(ticket.carriage_type, ticket.carriage_type),
            carriage_class=ticket.carriage_quality_class,
            place=ticket.place_in_carriage,
            berth=berth_of(ticket.carriage_type, ticket.place_in_carriage),
            price=round(ticket.price),
            expires_at=ticket.booking_expiration_time,
        )
        for ticket in tickets
    ]
    return PurchaseProposal(id=call_id, tickets=items, total=sum(item.price for item in items))


def completion_payload(ticket: CartTicket, passenger: Passenger) -> dict[str, Any]:
    """Один квиток для Complete-Multiple-Ticket-Bookings-As-Transaction."""
    return {
        "mediator_ticket_booking": {
            "id": ticket.id,
            "full_ticket_id": ticket.full_ticket_id,
            "user_id": ticket.user_id,
            "train_route_on_date_id": ticket.train_race_id,
            "passenger_carriage_id": ticket.passenger_carriage_id,
            "passenger_carriage_position_in_squad": ticket.carriage_position_in_squad,
            "place_in_carriage": ticket.place_in_carriage,
            "starting_station_title": ticket.trip_starting_station,
            "ending_station_title": ticket.trip_ending_station,
            "ticket_status": "Booking_In_Progress",
            "booking_initialization_time": ticket.booking_initialization_time
            or ticket.booking_expiration_time,
            "booking_expiration_time": ticket.booking_expiration_time,
        },
        "passenger_info": {
            "passenger_name": passenger.name,
            "passenger_surname": passenger.surname,
        },
    }


def result_artifact(status: PurchaseStatus, proposal: PurchaseProposal) -> dict[str, Any]:
    data = proposal.model_dump(mode="json", exclude={"id"})  # id додасть подія (tool_call_id)
    return {"type": RESULT_EVENT, "status": status, **data}


def pending_proposals(interrupts: list[Interrupt] | tuple[Interrupt, ...]) -> dict[str, Interrupt]:
    """Пропозиції, на які граф чекає рішення: {id картки: Interrupt}."""
    return {
        item.value["id"]: item
        for item in interrupts
        if isinstance(item.value, dict) and item.value.get("type") == CONFIRMATION_EVENT
    }


def proposal_of(item: Interrupt) -> PurchaseProposal:
    return PurchaseProposal.model_validate(item.value)


def close_unanswered_calls(
    messages: list[BaseMessage], pending: dict[str, Interrupt]
) -> list[ToolMessage]:
    """Користувач замість кнопки написав нове повідомлення: покупка скасовується.

    Граф стоїть між викликом інструмента і його результатом. Дописуємо результат самі:
    модель знатиме, що покупки не було, а картка в історії чату буде скасованою.
    """
    last = messages[-1] if messages else None
    if not pending or not isinstance(last, AIMessage):
        return []
    closed = []
    for call in last.tool_calls:
        item = pending.get(call["id"])
        if item is not None:
            text = (
                "Нічого не куплено: користувач не підтвердив покупку, а написав нове "
                "повідомлення. Бронь діє до свого часу. Відповідай на нове повідомлення; "
                "купівля знову — лише новим викликом purchase_tickets."
            )
            artifact = result_artifact("cancelled", proposal_of(item))
        else:  # інший інструмент з того самого кроку: його результат не дійшов до стану
            text, artifact = "Виклик перервано, результат невідомий.", None
        closed.append(
            ToolMessage(text, tool_call_id=call["id"], name=call["name"], artifact=artifact)
        )
    return closed
