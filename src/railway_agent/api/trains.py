"""GET /trains/{train_race_id}/carriages: свіжий склад поїзда для картки в чаті — без LLM.

Ті самі клієнт і адаптер, що в інструмента get_train_carriages, тож відповідь має той самий
формат, що й подія train_carriages у стрімі чату. Фронтенд викликає його кнопкою «Оновити»
на картці складу і після броні агентом, щоб місця на схемі одразу стали зайнятими.
Пам'ять моделі це не змінює: для броні й нових запитань агент і так бере свіжі дані.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query

from railway_agent.adapters import CarriagesCard, carriages_card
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
)
from railway_agent.stations import StationResolver

router = APIRouter(tags=["trains"])

# Станції — англійські назви з картки (trip_from_id / trip_to_id), як їх знає бекенд
_STATION = {"min_length": 1, "max_length": 100, "pattern": r"^[A-Za-z0-9' .()-]+$"}


@router.get("/trains/{train_race_id}/carriages")
async def train_carriages(
    train_race_id: Annotated[
        str, Path(max_length=100, pattern=r"^[A-Za-z0-9_-]+$", examples=["21SH_2026_12_12"])
    ],
    from_station: Annotated[str, Query(alias="from", examples=["Odesa-Holovna"], **_STATION)],
    to_station: Annotated[str, Query(alias="to", examples=["Lviv"], **_STATION)],
    client: Annotated[BackendClient, Depends(get_backend_client)],
    stations: Annotated[StationResolver, Depends(get_station_resolver)],
    token: Annotated[str | None, Depends(get_bearer_token)],
) -> CarriagesCard:
    try:
        full = await client.get_train_carriages(train_race_id, from_station, to_station, token)
    except BackendNotFoundError as error:
        raise HTTPException(404, "Рейс або станцію не знайдено") from error
    except BackendAuthError as error:
        raise HTTPException(401, "Бекенд відхилив авторизацію") from error
    except BackendError as error:
        raise HTTPException(502, "Система бронювання тимчасово недоступна") from error
    return carriages_card(full, stations)
