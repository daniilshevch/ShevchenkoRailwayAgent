"""Відлагоджувальні ендпоінти: подивитися в Swagger, що повертають клієнт і адаптер.

Підключаються лише при AGENT_DEBUG_ENDPOINTS=true (див. create_app у main.py).
"""

from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import TypeAdapter

from railway_agent.adapters import compact_search
from railway_agent.api.dependencies import (
    get_backend_client,
    get_bearer_token,
    get_station_resolver,
)
from railway_agent.backend_client import (
    BackendAuthError,
    BackendClient,
    BackendError,
    BackendNotFoundError,
    TrainRaceSearchResult,
)
from railway_agent.stations import (
    AmbiguousStationError,
    Station,
    StationNotResolvedError,
    StationResolver,
)

router = APIRouter(prefix="/debug", tags=["debug"])

_RAW_RESULTS = TypeAdapter(list[TrainRaceSearchResult])

FromQuery = Annotated[str, Query(alias="from", examples=["Львів"])]
ToQuery = Annotated[str, Query(alias="to", examples=["Одеса"])]
DateQuery = Annotated[date, Query(alias="date", examples=["2026-02-02"])]
Client = Annotated[BackendClient, Depends(get_backend_client)]
Resolver = Annotated[StationResolver, Depends(get_station_resolver)]
Token = Annotated[str | None, Depends(get_bearer_token)]


def _resolve(resolver: StationResolver, query: str) -> Station:
    """Помилки пошуку станції -> HTTP-відповіді з підказками."""
    try:
        return resolver.resolve(query)
    except StationNotResolvedError as error:
        raise HTTPException(
            404, {"message": str(error), "suggestions": error.suggestions}
        ) from error
    except AmbiguousStationError as error:
        candidates = [c.ukrainian for c in error.candidates]
        raise HTTPException(409, {"message": str(error), "candidates": candidates}) from error


async def _search(
    client: BackendClient,
    resolver: StationResolver,
    from_station: str,
    to_station: str,
    departure_date: date,
    token: str | None,
) -> tuple[Station, Station, list[TrainRaceSearchResult]]:
    start = _resolve(resolver, from_station)
    end = _resolve(resolver, to_station)
    try:
        races = await client.search_trains(start.english, end.english, departure_date, token)
    except BackendNotFoundError as error:
        raise HTTPException(404, f"Бекенд не знайшов станцію: {error}") from error
    except BackendAuthError as error:
        raise HTTPException(401, str(error)) from error
    except BackendError as error:  # у т.ч. BackendUnavailableError (5xx, таймаут, мережа)
        raise HTTPException(502, str(error)) from error
    return start, end, races


@router.get("/search-trains")
async def search_trains(
    from_station: FromQuery,
    to_station: ToQuery,
    departure_date: DateQuery,
    client: Client,
    resolver: Resolver,
    token: Token,
) -> list[TrainRaceSearchResult]:
    """Сира відповідь .NET API на пошук поїздів (назви станцій — українською або англійською)."""
    _, _, races = await _search(client, resolver, from_station, to_station, departure_date, token)
    return races


@router.get("/search-trains/compact")
async def search_trains_compact(
    from_station: FromQuery,
    to_station: ToQuery,
    departure_date: DateQuery,
    client: Client,
    resolver: Resolver,
    token: Token,
) -> dict[str, Any]:
    """Те саме, але після адаптера — саме це побачить LLM. Плюс порівняння розмірів."""
    start, end, races = await _search(
        client, resolver, from_station, to_station, departure_date, token
    )
    compact = compact_search(races, start.english, end.english, departure_date, resolver)

    llm_json = compact.to_llm_json()
    # Розмір відповіді бекенду після розбору в моделі (без пробілів, кирилиця як є)
    raw_json = _RAW_RESULTS.dump_json(races).decode()
    return {
        "size": {
            "backend_chars": len(raw_json),
            "compact_chars": len(llm_json),
            "saved_percent": round(100 * (1 - len(llm_json) / len(raw_json)), 1),
        },
        "result": compact.model_dump(mode="json", by_alias=True, exclude_none=True),
    }
