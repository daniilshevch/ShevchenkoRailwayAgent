"""Асинхронний клієнт .NET API.

Один екземпляр на весь застосунок (створюється в lifespan у main.py): httpx.AsyncClient
тримає пул з'єднань, і перевикористовувати його набагато дешевше, ніж створювати
на кожен запит (аналог IHttpClientFactory у .NET).

JWT користувача передається в кожен метод явно (token=...): агент діє рівно з правами
користувача, і в клієнті немає глобального стану "поточного користувача".
"""

from datetime import date
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import TypeAdapter

from railway_agent.backend_client.errors import (
    BackendAuthError,
    BackendError,
    BackendNotFoundError,
    BackendUnavailableError,
)
from railway_agent.backend_client.models import (
    TicketReservation,
    TrainRaceCarriages,
    TrainRaceSearchResult,
    TrainStop,
)

_SEARCH_RESULTS = TypeAdapter(list[TrainRaceSearchResult])
_SCHEDULE = TypeAdapter(list[TrainStop])

# Купівля довша за решту запитів: .NET API перед відповіддю ще надсилає квитки на пошту
PURCHASE_TIMEOUT_SECONDS = 60.0


def _segment(value: str) -> str:
    """Екранує значення для частини шляху URL (назви станцій ідуть у шлях, а не в query)."""
    return quote(value, safe="")


class BackendClient:
    def __init__(self, http: httpx.AsyncClient):
        self._http = http

    @classmethod
    def create(cls, base_url: str, timeout_seconds: float) -> "BackendClient":
        # trust_env=False: ігноруємо проксі та SSL-змінні хоста (HTTP_PROXY, SSLKEYLOGFILE...).
        # Бекенд — внутрішній сервіс у docker-мережі, а SSLKEYLOGFILE від антивірусу
        # на Windows взагалі валить процес (OPENSSL_Applink).
        return cls(httpx.AsyncClient(base_url=base_url, timeout=timeout_seconds, trust_env=False))

    async def aclose(self) -> None:
        await self._http.aclose()

    async def search_trains(
        self,
        starting_station: str,
        ending_station: str,
        departure_date: date,
        token: str | None = None,
    ) -> list[TrainRaceSearchResult]:
        """Рейси між станціями на дату, з цінами та вільними місцями за типами вагонів.

        Станції — англійські назви з API ("Lviv", "Odesa-Holovna"), див. StationResolver.
        Використовуємо варіант Without-Places: він без схем місць (у 5 разів менший)
        і не містить персональних даних інших пасажирів.
        Порожній список — поїздів на цю дату немає. Невідома станція -> BackendNotFoundError.
        """
        path = (
            "/Client-API/TrainSearch/Search-Train-Routes-Between-Stations-With-Bookings-Without-Places"
            f"/{_segment(starting_station)}/{_segment(ending_station)}"
        )
        data = await self._get(
            path, params={"departure_date": departure_date.isoformat()}, token=token
        )
        return _SEARCH_RESULTS.validate_python(data)

    async def get_train_schedule(
        self,
        train_race_id: str,
        starting_station: str,
        ending_station: str,
        token: str | None = None,
    ) -> list[TrainStop]:
        """Повний розклад рейсу: усі зупинки від початку до кінця маршруту.

        starting_station / ending_station — англійські назви станцій поїздки пасажира:
        бекенд позначає ними відрізок поїздки (is_part_of_trip, is_start/final_trip_stop).
        Невідомий train_race_id -> BackendNotFoundError.
        """
        path = (
            f"/Client-API/TrainSearch/get-train-schedule-for-train-race/{_segment(train_race_id)}"
        )
        params = {
            "starting_station_title": starting_station,
            "ending_station_title": ending_station,
        }
        data = await self._get(path, params=params, token=token)
        return _SCHEDULE.validate_python(data)

    async def get_train_carriages(
        self,
        train_race_id: str,
        starting_station: str,
        ending_station: str,
        token: str | None = None,
    ) -> TrainRaceCarriages:
        """Склад рейсу: вагони з цінами, зручностями й вільними місцями на відрізку поїздки.

        Увага: бекенд віддає тут і дані пасажирів на зайнятих місцях (passenger_trip_info);
        модель TrainRaceCarriages їх не містить, тож вони відкидаються під час розбору.
        Невідомий train_race_id або станція -> BackendNotFoundError.
        """
        path = (
            "/Client-API/TrainSearch/get-full-train-race-info-with-bookings"
            f"/{_segment(train_race_id)}/{_segment(starting_station)}/{_segment(ending_station)}"
        )
        data = await self._get(path, params={}, token=token)
        return TrainRaceCarriages.model_validate(data)

    async def reserve_ticket(
        self,
        train_race_id: str,
        starting_station: str,
        ending_station: str,
        carriage_number: int,
        place: int,
        token: str,
    ) -> TicketReservation:
        """Тимчасово бронює місце за власником токена; через кілька хвилин бронь спливає сама.

        Місце вже зайняте -> BackendError (4xx). BackendUnavailableError не гарантує, що броні
        немає: запит міг виконатися, а відповідь — загубитися. Тому автоматично не повторюємо.
        """
        data = await self._request(
            "POST",
            "/Client-API/CompleteTicketBookingProcessing/Initialize-Ticket-Booking",
            token=token,
            json={
                "train_route_on_date_id": train_race_id,
                "passenger_carriage_position_in_squad": carriage_number,
                "starting_station_title": starting_station,
                "ending_station_title": ending_station,
                "place_in_carriage": place,
            },
        )
        return TicketReservation.model_validate(data)

    async def complete_tickets(self, completions: list[dict[str, Any]], token: str) -> None:
        """Купує заброньовані квитки однією транзакцією: або всі, або жодного.

        BackendError / BackendAuthError — точно нічого не куплено. BackendUnavailableError —
        НЕВІДОМО: запит міг виконатися, а відповідь загубитися, або впала вже пошта після
        збереження квитків. Тому автоматично не повторюємо.
        """
        try:
            await self._request(
                "POST",
                "/Client-API/CompleteTicketBookingProcessing/Complete-Multiple-Ticket-Bookings-As-Transaction",
                token=token,
                json={"ticket_completion_info_list": completions},
                timeout=PURCHASE_TIMEOUT_SECONDS,
            )
        except BackendUnavailableError as error:
            # Відмову (бронь спливла тощо) .NET API теж віддає як 500, але з цим текстом:
            # транзакцію відкочено. Виняток — «вже куплено»: це міг бути наш попередній запит
            text = str(error)
            if "Ticket bookings transaction failed" in text and "already been booked" not in text:
                raise BackendError(text) from error
            raise

    async def _get(self, path: str, params: dict[str, str], token: str | None) -> Any:
        return await self._request("GET", path, token=token, params=params)

    async def _request(self, method: str, path: str, token: str | None, **kwargs: Any) -> Any:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            response = await self._http.request(method, path, headers=headers, **kwargs)
        except httpx.TimeoutException as error:
            raise BackendUnavailableError(f"Бекенд не відповів вчасно: {path}") from error
        except httpx.TransportError as error:
            raise BackendUnavailableError(f"Бекенд недоступний: {error}") from error

        self._raise_for_status(response)
        return response.json()

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        status = response.status_code
        if status < 400:
            return
        detail = response.text.strip() or response.reason_phrase
        if status == 404:
            raise BackendNotFoundError(detail)
        if status in (401, 403):
            raise BackendAuthError(f"{status}: {detail}")
        if status >= 500:
            raise BackendUnavailableError(f"{status}: {detail}")
        raise BackendError(f"{status}: {detail}")
