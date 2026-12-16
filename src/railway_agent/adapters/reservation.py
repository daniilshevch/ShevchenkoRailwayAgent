"""Адаптер резервації: відповідь Initialize-Ticket-Booking -> текст для LLM і квиток для кошика.

Ідентифікатори броні (id, full_ticket_id, user_id) потрібні лише кошику сайту: з ними він
скасовує бронь або завершує купівлю. Моделі вони не передаються.
"""

from datetime import datetime

from pydantic import BaseModel

from railway_agent.adapters.carriages import CARRIAGE_TYPES_UA, berth_of
from railway_agent.adapters.search import ukrainian_train_number
from railway_agent.backend_client import Carriage, TicketReservation, TrainRaceCarriages
from railway_agent.stations import StationResolver


class CompactReservation(BaseModel):
    status: str = "reserved"
    train_number: str
    trip_from: str
    trip_to: str
    departure: str
    carriage: int
    carriage_type: str
    carriage_class: str | None = None
    place: int
    berth: str | None = None  # нижнє / верхнє
    price: int
    reserved_until: str  # "14:35", київський час

    def to_llm_json(self) -> str:
        return self.model_dump_json(exclude_none=True)


class CartTicket(BaseModel):
    """Квиток у форматі кошика сайту (potentialTicketsList у TicketBookingProcessingService.js)."""

    train_race_id: str
    train_route_quality_class: str | None
    carriage_position_in_squad: int
    carriage_type: str
    carriage_quality_class: str | None
    place_in_carriage: int
    trip_starting_station: str
    trip_ending_station: str
    trip_starting_station_departure_time: datetime
    trip_ending_station_arrival_time: datetime
    full_route_starting_station: str
    full_route_ending_station: str
    price: float
    ticket_status: str = "RESERVED"
    id: int
    full_ticket_id: str
    user_id: int
    passenger_carriage_id: str
    booking_initialization_time: str | None
    booking_expiration_time: str


class ReservationCard(BaseModel):
    trip_from: str  # українською, для картки в чаті
    trip_to: str
    berth: str | None
    ticket: CartTicket


def compact_reservation(
    race: TrainRaceCarriages,
    carriage: Carriage,
    reservation: TicketReservation,
    stations: StationResolver,
) -> CompactReservation:
    return CompactReservation(
        train_number=ukrainian_train_number(race.train_route_id),
        trip_from=stations.to_ukrainian(race.trip_starting_station_title),
        trip_to=stations.to_ukrainian(race.trip_ending_station_title),
        departure=race.trip_starting_station_departure_time.strftime("%Y-%m-%d %H:%M"),
        carriage=carriage.carriage_position_in_squad,
        carriage_type=CARRIAGE_TYPES_UA.get(carriage.carriage_type, carriage.carriage_type),
        carriage_class=carriage.carriage_quality_class,
        place=reservation.place_in_carriage,
        berth=berth_of(carriage.carriage_type, reservation.place_in_carriage),
        price=round(carriage.ticket_price),
        reserved_until=datetime.fromisoformat(reservation.booking_expiration_time).strftime(
            "%H:%M"
        ),
    )


def reservation_card(
    race: TrainRaceCarriages,
    carriage: Carriage,
    reservation: TicketReservation,
    stations: StationResolver,
) -> ReservationCard:
    return ReservationCard(
        trip_from=stations.to_ukrainian(race.trip_starting_station_title),
        trip_to=stations.to_ukrainian(race.trip_ending_station_title),
        berth=berth_of(carriage.carriage_type, reservation.place_in_carriage),
        ticket=CartTicket(
            train_race_id=race.train_race_id,
            train_route_quality_class=race.train_route_class,
            carriage_position_in_squad=carriage.carriage_position_in_squad,
            carriage_type=carriage.carriage_type,
            carriage_quality_class=carriage.carriage_quality_class,
            place_in_carriage=reservation.place_in_carriage,
            trip_starting_station=race.trip_starting_station_title,
            trip_ending_station=race.trip_ending_station_title,
            trip_starting_station_departure_time=race.trip_starting_station_departure_time,
            trip_ending_station_arrival_time=race.trip_ending_station_arrival_time,
            full_route_starting_station=race.full_route_starting_station_title,
            full_route_ending_station=race.full_route_ending_station_title,
            price=carriage.ticket_price,
            id=reservation.id,
            full_ticket_id=reservation.full_ticket_id,
            user_id=reservation.user_id,
            passenger_carriage_id=reservation.passenger_carriage_id,
            booking_initialization_time=reservation.booking_initialization_time,
            booking_expiration_time=reservation.booking_expiration_time,
        ),
    )
