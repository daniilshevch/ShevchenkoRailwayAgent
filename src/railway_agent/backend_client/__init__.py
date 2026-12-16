"""Клієнт .NET API: HTTP-виклики, моделі відповідей і помилки."""

from railway_agent.backend_client.client import BackendClient
from railway_agent.backend_client.errors import (
    BackendAuthError,
    BackendError,
    BackendNotFoundError,
    BackendUnavailableError,
)
from railway_agent.backend_client.models import (
    Carriage,
    CarriageClassStatistics,
    CarriagePlace,
    CarriageTypeStatistics,
    TicketReservation,
    TrainRaceCarriages,
    TrainRaceSearchResult,
    TrainStop,
)

__all__ = [
    "BackendAuthError",
    "BackendClient",
    "BackendError",
    "BackendNotFoundError",
    "BackendUnavailableError",
    "Carriage",
    "CarriagePlace",
    "CarriageClassStatistics",
    "CarriageTypeStatistics",
    "TicketReservation",
    "TrainRaceCarriages",
    "TrainRaceSearchResult",
    "TrainStop",
]
