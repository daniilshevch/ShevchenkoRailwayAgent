"""Інструменти агента.

Кожен інструмент складається з двох частин:
- ядро (`run_*`) — звичайна async-функція без LangChain: резолвер -> клієнт -> адаптер.
  Повертає ToolOutput: ТЕКСТ для моделі + (необов'язково) дані для UI.
  Очікувані помилки (невідома станція, бекенд недоступний) теж стають текстом
  з підказкою, що робити далі, — модель має пояснити це людині або перепитати;
- обгортка `@tool` — опис і схема аргументів для моделі + отримання контексту запиту.

response_format="content_and_artifact": інструмент повертає пару (content, artifact).
content потрапляє до моделі (ToolMessage.content), artifact лише зберігається
в ToolMessage.artifact — модель його НЕ бачить, а стрім віддає його фронтенду (картки).

Опис інструмента (docstring обгортки) і описи аргументів (Field(description=...))
модель читає, щоб вирішити, коли і як його викликати, — це фактично частина промпта.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import date
from enum import StrEnum
from typing import Any, Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import tool
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from railway_agent.adapters import (
    carriages_card,
    compact_carriages,
    compact_reservation,
    compact_schedule,
    compact_search,
    reservation_card,
    schedule_card,
    train_cards,
)
from railway_agent.adapters.search import ukrainian_train_number
from railway_agent.adapters.stops import StationCheck
from railway_agent.adapters.stops import check_station as find_stop
from railway_agent.agent.context import AgentContext, CartSeat
from railway_agent.agent.pages import (
    CART_URL,
    PROFILE_URL,
    carriages_url,
    day_month,
    home_url,
    search_url,
    tickets_url,
)
from railway_agent.agent.purchase import (
    CONFIRMATION_EVENT,
    PurchaseDecision,
    completion_payload,
    make_proposal,
    reservation_expired,
    result_artifact,
)
from railway_agent.agent.seats import (
    SeatWish,
    describe_alternatives,
    describe_compartments,
    free_types,
    matching_seats,
    pick_compartment,
    pick_seat,
)
from railway_agent.agent.steps import STEP_EVENT, StepLog
from railway_agent.backend_client import (
    BackendAuthError,
    BackendError,
    BackendNotFoundError,
    BackendUnavailableError,
    Carriage,
    TrainRaceCarriages,
    TrainRaceSearchResult,
    TrainStop,
)
from railway_agent.stations import AmbiguousStationError, Station, StationNotResolvedError


@dataclass(frozen=True)
class ToolOutput:
    text: str  # для моделі
    # для фронтенду (artifact): словник — одна подія, список — кілька; None — нічого
    ui: dict[str, Any] | list[dict[str, Any]] | None = None


def _resolve_trip(
    ctx: AgentContext, from_station: str, to_station: str
) -> tuple[Station, Station] | ToolOutput:
    """Назви станцій від моделі -> станції довідника, або текст-пояснення для моделі."""
    try:
        start = ctx.stations.resolve(from_station)
        end = ctx.stations.resolve(to_station)
    except StationNotResolvedError as error:
        if error.suggestions:
            hint = f"Схожі назви: {', '.join(error.suggestions)}. Уточни в користувача, яку саме."
        else:
            hint = "Схожих назв немає. Попроси користувача уточнити назву станції."
        return ToolOutput(f"Станцію «{error.query}» не знайдено в довіднику. {hint}")
    except AmbiguousStationError as error:
        names = ", ".join(c.ukrainian for c in error.candidates)
        return ToolOutput(
            f"Назві «{error.query}» відповідає кілька станцій: {names}. "
            "Запитай користувача, яку саме він має на увазі."
        )
    if start == end:
        return ToolOutput(
            f"Станції відправлення й прибуття однакові ({start.ukrainian}). Уточни маршрут."
        )
    return start, end


def _stations_to_check(ctx: AgentContext, name: str) -> list[Station] | ToolOutput:
    """Станція, про яку питають. Неточну назву не уточнюємо: решту відсіє розклад поїзда."""
    try:
        return [ctx.stations.resolve(name)]
    except AmbiguousStationError as error:
        return list(error.candidates)
    except StationNotResolvedError as error:
        if error.suggestions:  # схоже на одрук
            return ToolOutput(
                f"Станції «{error.query}» не знайдено. Схожі назви: "
                f"{', '.join(error.suggestions)}. Уточни, яку з них мав на увазі користувач."
            )
        # Нічого схожого («Київ»): такої зупинки немає в жодного поїзда, чиї зупинки ми
        # всі знаємо. Чи справді всі — перевіряє _cannot_check, коли розклад уже є.
        return [Station(english=error.query, ukrainian=error.query)]


def _cannot_check(
    ctx: AgentContext, wanted: list[Station], schedules: list[list[TrainStop]]
) -> ToolOutput | None:
    """Станції немає в довіднику, а в розкладі є незнайомі назви: «ні» було б здогадкою."""
    if any(ctx.stations.known_ukrainian(station.english) for station in wanted):
        return None
    titles = {stop.station_title for stops in schedules for stop in stops}
    if all(ctx.stations.known_ukrainian(title) for title in titles):
        return None
    return ToolOutput(
        f"Не вдалося перевірити, чи є зупинка «{wanted[0].ukrainian}»: такої назви немає в "
        "довіднику. Скажи про це користувачу, сам нічого не стверджуй."
    )


async def run_search_trains(
    ctx: AgentContext,
    from_station: str,
    to_station: str,
    departure_date: date,
    check_station: str | None = None,
) -> ToolOutput:
    """Пошук поїздів -> компактний JSON + картки, або текстове пояснення, чому результату немає.

    check_station — лишити тільки поїзди, що зупиняються на цій станції. Окремих запитів це
    не потребує: зупинки кожного поїзда .NET надсилає разом із пошуком.
    """
    trip = _resolve_trip(ctx, from_station, to_station)
    if isinstance(trip, ToolOutput):
        return trip
    start, end = trip
    wanted = _stations_to_check(ctx, check_station) if check_station else None
    if isinstance(wanted, ToolOutput):
        return wanted

    try:
        races = await ctx.backend.search_trains(
            start.english, end.english, departure_date, ctx.token
        )
    except BackendNotFoundError:
        return ToolOutput(
            f"Система бронювання не знає станцію «{start.ukrainian}» або «{end.ukrainian}». "
            "Повідом користувача, що пошук за цим маршрутом зараз неможливий."
        )
    except BackendAuthError:
        return ToolOutput(
            "Система бронювання відхилила запит через авторизацію. Попроси користувача увійти."
        )
    except BackendError:
        return ToolOutput(
            "Система бронювання тимчасово недоступна. Не вигадуй розклад і ціни: "
            "повідом користувача і запропонуй спробувати пізніше."
        )

    if not races:
        return ToolOutput(
            f"Поїздів {start.ukrainian} → {end.ukrainian} на {departure_date.isoformat()} немає."
        )
    checks: dict[str, StationCheck] = {}
    not_stopping: list[str] | None = None
    if wanted:
        if problem := _cannot_check(ctx, wanted, [race.train_schedule for race in races]):
            return problem
        checks = {race.train_race_id: find_stop(race.train_schedule, wanted) for race in races}
        numbers = {r.train_race_id: ukrainian_train_number(r.train_route_id) for r in races}
        not_stopping = [numbers[race_id] for race_id, c in checks.items() if not c.stops]
        races = [race for race in races if checks[race.train_race_id].stops]
        if not races:
            names = " / ".join(station.ukrainian for station in wanted)
            return ToolOutput(
                f"Перевірено всі поїзди {start.ukrainian} → {end.ukrainian} на "
                f"{departure_date.isoformat()}: {', '.join(not_stopping)}. "
                f"Жоден не зупиняється на станції {names}."
            )
    args = (races, start.english, end.english, departure_date, ctx.stations)
    cards = [card.model_dump(mode="json") for card in train_cards(*args)]
    return ToolOutput(
        text=compact_search(*args, checks, not_stopping).to_llm_json(),
        ui={"type": "train_cards", "trains": cards},
    )


class SearchTrainsArgs(BaseModel):
    from_station: str = Field(
        description="Станція відправлення в називному відмінку, напр. «Львів» (не «Львова»)"
    )
    to_station: str = Field(description="Станція прибуття в називному відмінку, напр. «Одеса»")
    departure_date: date = Field(description="Дата відправлення у форматі YYYY-MM-DD")
    check_station: str | None = Field(
        default=None,
        description="Лише якщо питають, які з поїздів ідуть через певну станцію або до неї: "
        "назва цієї станції в називному відмінку, напр. «Тернопіль»",
    )


@tool("search_trains", args_schema=SearchTrainsArgs, response_format="content_and_artifact")
async def search_trains(
    from_station: str,
    to_station: str,
    departure_date: date,
    runtime: ToolRuntime[AgentContext],
    check_station: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Шукає поїзди між двома станціями на конкретну дату: час, тривалість, вільні місця й ціни.

    Назви станцій передавай у називному відмінку («зі Львова» -> «Львів»), без власних
    здогадок про точну назву: «Одеса» достатньо, інструмент сам знайде «Одеса-Головна»,
    а при одруку чи кількох варіантах поверне підказку.
    Відносні дати («завтра», «у п'ятницю») переведи в YYYY-MM-DD сам.
    Показує дані карткою в ЧАТІ й сторінку сайту не відкриває. Якщо користувач просить
    відкрити сторінку чи перейти на неї («відкрий», «перейди», «на сайті») — navigate_to.
    «Які з них ідуть через Тернопіль?» — виклич із check_station, навіть якщо ці поїзди вже
    знайдено: інструмент сам перевірить розклад кожного. Маршрут і дату бери з розмови.

    Відповідь — JSON:
    - з check_station: trains[] — ЛИШЕ поїзди, що там зупиняються, trains_not_stopping —
      номери решти; check у поїзда — час на цій станції і де вона відносно поїздки (where);
    - from / to / date — станції та дата запиту;
    - trains[] — рейси:
      - train_race_id — ідентифікатор рейсу для подальших запитів про нього;
      - train_number — номер українською («8Ш»), як його пише користувач;
        name, train_class — фірмова назва і клас поїзда;
      - route — маршрут поїзда від першої до останньої станції через станції користувача
        (проміжні пропущено). Користувач їде лише свою частину, без пересадок;
      - departure / arrival — відправлення й прибуття для станцій користувача (час київський);
      - duration — тривалість поїздки, average_speed_kmh — середня швидкість;
      - on_sale — чи продаються квитки. false: у рейсу немає вагонів, купити квиток
        на нього неможливо (так і скажи користувачу), seats тоді відсутнє;
      - seats[] — вільні місця за типами вагонів (Купе, СВ, Плацкарт): free (вільні),
        total (усього), ціна в гривнях (price або price_from–price_to);
        carriage_class — клас вагона, якщо він один у типі, інакше classes[] з розбивкою.

    Якщо замість JSON прийшов текст — це пояснення, чому результату немає, і що робити далі.
    """
    output = await run_search_trains(
        runtime.context, from_station, to_station, departure_date, check_station
    )
    return output.text, output.ui


def _normalize_train_number(value: str) -> str:
    """«8ш», «8 Ш», «8SH» -> «8Ш»: користувач може написати номер як завгодно."""
    return ukrainian_train_number(re.sub(r"[\W_]", "", value).upper())


def _matching_numbers(query: str, numbers: Iterable[str]) -> list[str]:
    """Які з номерів поїздів назвав користувач: «8Ш» — лише точний збіг, «8» — будь-яка літера.

    Зазвичай результат один. Кілька означає, що цифр замало («7Ш» і «7К»): тоді не вгадуємо,
    а перепитуємо. Названу літеру не ігноруємо: «7К» — це не «7Ш».
    """
    wanted = _normalize_train_number(query)
    unique = list(dict.fromkeys(numbers))
    if wanted in unique:
        return [wanted]
    if not wanted.isdigit():
        return []
    return [n for n in unique if re.fullmatch(rf"{wanted}\D*", n)]


async def _find_race(
    ctx: AgentContext,
    train_number: str,
    start: Station,
    end: Station,
    departure_date: date,
    steps: StepLog | None = None,
) -> TrainRaceSearchResult | ToolOutput:
    """Рейс за номером поїзда серед результатів пошуку, або текст «такого немає».

    Рейс шукаємо В КОДІ за номером, який назвав користувач, а не просимо модель
    передати train_race_id: модель (gpt-5.4-mini) на «а які зупинки у 8Ш?» підставляла
    id іншого знайденого поїзда. Збіг номера тут — детермінований запобіжник:
    якщо такого поїзда немає, модель отримає «немає» і список наявних номерів.
    Помилки бекенду (Backend*Error) летять далі — їх перетворює на текст виклик.
    """
    races = await ctx.backend.search_trains(start.english, end.english, departure_date, ctx.token)
    wanted = _normalize_train_number(train_number)
    by_number = {ukrainian_train_number(r.train_route_id): r for r in races}
    matches = _matching_numbers(train_number, by_number)
    if len(matches) == 1:
        race = by_number[matches[0]]
        if steps is not None:
            departure = race.trip_starting_station_departure_time
            steps.done(
                "race",
                f"{matches[0]}, {day_month(departure)} о {departure:%H:%M} · "
                f"поїздів на маршруті: {len(races)}",
            )
        return race
    if matches:
        if steps is not None:
            steps.fail("кілька поїздів з таким номером")
        return ToolOutput(
            f"Номеру {wanted} відповідає кілька поїздів: {', '.join(matches)}. "
            "Запитай користувача, який саме йому потрібен."
        )
    if steps is not None:
        steps.fail("такого поїзда на цю дату немає")
    available = ", ".join(by_number)
    if available and not any(char.isdigit() for char in wanted):
        # Модель передала не номер («», «найдешевший»): це її помилка, а не відсутній поїзд
        return ToolOutput(
            f"train_number має бути номером поїзда. Є поїзди: {available}. Якщо користувач просив "
            "найдешевший чи найшвидший — сам обери ОДИН за результатами пошуку й повтори виклик "
            "з його номером. Якщо поїзд не названо і побажань немає — запитай, який потрібен."
        )
    return ToolOutput(
        f"Поїзда {wanted} {start.ukrainian} → {end.ukrainian} на "
        f"{departure_date.isoformat()} немає. "
        + (f"Є поїзди: {available}. " if available else "Поїздів на цю дату немає. ")
        + "Скажи про це користувачу і НЕ підміняй іншим поїздом."
    )


def _backend_error_text(error: BackendError, what: str) -> str:
    """Текст для моделі про збій бекенду; what — «розклад», «склад поїзда»."""
    if isinstance(error, BackendNotFoundError):
        return (
            "Система бронювання не знає одну зі станцій чи цей рейс. "
            f"Повідом користувача, що {what} зараз отримати неможливо."
        )
    if isinstance(error, BackendAuthError):
        return "Система бронювання відхилила запит через авторизацію. Попроси користувача увійти."
    return (
        f"Система бронювання тимчасово недоступна. Не вигадуй {what}: "
        "повідом користувача і запропонуй спробувати пізніше."
    )


async def run_get_train_schedule(
    ctx: AgentContext,
    train_number: str,
    from_station: str,
    to_station: str,
    departure_date: date,
    check_station: str | None = None,
) -> ToolOutput:
    """Розклад поїзда -> компактний JSON + картка розкладу, або текстове пояснення.

    Рейс знаходить код за номером поїзда (див. _find_race), а не модель. Так само код
    перевіряє, чи є серед зупинок check_station.
    """
    trip = _resolve_trip(ctx, from_station, to_station)
    if isinstance(trip, ToolOutput):
        return trip
    start, end = trip
    wanted = _stations_to_check(ctx, check_station) if check_station else None
    if isinstance(wanted, ToolOutput):
        return wanted

    try:
        race = await _find_race(ctx, train_number, start, end, departure_date)
        if isinstance(race, ToolOutput):
            return race
        stops = await ctx.backend.get_train_schedule(
            race.train_race_id, start.english, end.english, ctx.token
        )
    except BackendError as error:
        return ToolOutput(_backend_error_text(error, "розклад"))

    if not stops:
        number = ukrainian_train_number(race.train_route_id)
        return ToolOutput(f"Для поїзда {number} розклад порожній.")
    if wanted and (problem := _cannot_check(ctx, wanted, [stops])):
        return problem
    card = schedule_card(race, stops, ctx.stations).model_dump(mode="json")
    return ToolOutput(
        text=compact_schedule(
            race, stops, ctx.stations, find_stop(stops, wanted) if wanted else None
        ).to_llm_json(),
        ui={"type": "train_schedule", **card},
    )


class GetTrainScheduleArgs(BaseModel):
    train_number: str = Field(
        description="Номер поїзда так, як його назвав користувач або як він є в результатах "
        "пошуку, напр. «8Ш» або просто «8». Не замінюй його номером іншого поїзда"
    )
    from_station: str = Field(description="Станція посадки пасажира в називному відмінку")
    to_station: str = Field(description="Станція висадки пасажира в називному відмінку")
    departure_date: date = Field(
        description="Дата відправлення зі станції посадки у форматі YYYY-MM-DD"
    )
    check_station: str | None = Field(
        default=None,
        description="Лише якщо питають про одну конкретну станцію (чи зупиняється там поїзд, "
        "о котрій, скільки стоїть): її назва в називному відмінку, напр. «Стрий»",
    )


@tool(
    "get_train_schedule",
    args_schema=GetTrainScheduleArgs,
    response_format="content_and_artifact",
)
async def get_train_schedule(
    train_number: str,
    from_station: str,
    to_station: str,
    departure_date: date,
    runtime: ToolRuntime[AgentContext],
    check_station: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Розклад конкретного поїзда: усі зупинки маршруту з часом прибуття, відправлення й стоянки.

    Викликай, коли користувач питає про зупинки, проміжні станції, стоянки чи час
    прибуття на певну станцію. Станції й дату бери з розмови (зазвичай — з попереднього
    пошуку). Інструмент сам знайде поїзд за номером; якщо такого немає — поверне текст
    зі списком наявних номерів.
    Показує дані карткою в ЧАТІ й сторінку сайту не відкриває. Якщо користувач просить
    відкрити сторінку чи перейти на неї («відкрий», «перейди», «на сайті») — navigate_to.

    Відповідь — JSON:
    - check — є, якщо передано check_station: stops — чи зупиняється там поїзд (false —
      точно ні), час, стоянка і де станція відносно поїздки користувача (where);
    - train_number, route — номер поїзда і його повний маршрут;
    - trip_from / trip_to — станції поїздки користувача;
    - stops[] — зупинки по порядку: station, arrival / departure (час київський),
      stop_min — стоянка в хвилинах, km — відстань від початку маршруту,
      trip — start (посадка) / on (дорогою) / end (висадка); без trip — зупинка
      поза поїздкою користувача.

    Якщо замість JSON прийшов текст — це пояснення, чому результату немає, і що робити далі.
    """
    output = await run_get_train_schedule(
        runtime.context, train_number, from_station, to_station, departure_date, check_station
    )
    return output.text, output.ui


async def run_get_train_carriages(
    ctx: AgentContext,
    train_number: str,
    from_station: str,
    to_station: str,
    departure_date: date,
) -> ToolOutput:
    """Склад поїзда -> компактний JSON + картка вагонів, або текстове пояснення.

    Рейс знаходить код за номером поїзда (див. _find_race). Вільні місця бекенд рахує
    для відрізка поїздки пасажира, тож станції тут — посадка й висадка користувача.
    """
    trip = _resolve_trip(ctx, from_station, to_station)
    if isinstance(trip, ToolOutput):
        return trip
    start, end = trip

    try:
        race = await _find_race(ctx, train_number, start, end, departure_date)
        if isinstance(race, ToolOutput):
            return race
        full = await ctx.backend.get_train_carriages(
            race.train_race_id, start.english, end.english, ctx.token
        )
    except BackendError as error:
        return ToolOutput(_backend_error_text(error, "склад поїзда"))

    if not full.carriage_statistics_list:
        number = ukrainian_train_number(race.train_route_id)
        return ToolOutput(
            f"У поїзда {number} на цю дату немає вагонів у продажу: квиток купити неможливо."
        )
    card = carriages_card(full, ctx.stations).model_dump(mode="json")
    return ToolOutput(
        text=compact_carriages(full, ctx.stations).to_llm_json(),
        ui={"type": "train_carriages", **card},
    )


class GetTrainCarriagesArgs(BaseModel):
    train_number: str = Field(
        description="Номер поїзда так, як його назвав користувач або як він є в результатах "
        "пошуку, напр. «21Ш» або просто «21». Не замінюй його номером іншого поїзда"
    )
    from_station: str = Field(description="Станція посадки пасажира в називному відмінку")
    to_station: str = Field(description="Станція висадки пасажира в називному відмінку")
    departure_date: date = Field(
        description="Дата відправлення зі станції посадки у форматі YYYY-MM-DD"
    )


@tool(
    "get_train_carriages",
    args_schema=GetTrainCarriagesArgs,
    response_format="content_and_artifact",
)
async def get_train_carriages(
    train_number: str,
    from_station: str,
    to_station: str,
    departure_date: date,
    runtime: ToolRuntime[AgentContext],
) -> tuple[str, dict[str, Any] | None]:
    """Склад конкретного поїзда: вагони, їх тип і клас, ціна, зручності та вільні місця.

    Викликай, коли користувач питає про вагони, конкретні місця (нижні / верхні, номери),
    зручності (кондиціонер, душ, Wi-Fi) або хоче обрати місце. Станції й дату бери
    з розмови (зазвичай — з попереднього пошуку). Інструмент сам знайде поїзд за номером;
    якщо такого немає — поверне текст зі списком наявних номерів.
    Показує дані карткою в ЧАТІ й сторінку сайту не відкриває. Якщо користувач просить
    відкрити сторінку чи перейти на неї («відкрий», «перейди», «на сайті») — navigate_to.

    Відповідь — JSON:
    - train_number, trip_from / trip_to, departure / arrival (час київський);
    - free_total — усього вільних місць у поїзді на цю поїздку;
    - carriages[] — вагони за номером:
      - number — номер вагона, type — Купе / СВ / Плацкарт, carriage_class — клас вагона;
      - price — ціна квитка в гривнях; free / total — вільні та всі місця;
      - free_lower — вільні нижні полиці (у купе й плацкарті нижні — непарні місця,
        верхні — парні; у плацкарті місця 37–54 бокові; у СВ усі місця нижні);
      - free_places — номери вільних місць діапазонами («1-12, 15»); немає — вільних немає;
      - amenities — наявні зручності; немає поля — зручностей немає.

    Вагони користувач бачить карткою: не переписуй їх усі, а відповідай на питання
    або коротко підсумуй. Якщо замість JSON прийшов текст — це пояснення, чому
    результату немає, і що робити далі.
    """
    output = await run_get_train_carriages(
        runtime.context, train_number, from_station, to_station, departure_date
    )
    return output.text, output.ui


# Ліміт кошика сайту (maxTicketsInCart у TicketBookingProcessingService.js)
MAX_CART_TICKETS = 4


async def run_reserve_seat(
    ctx: AgentContext,
    train_number: str,
    from_station: str,
    to_station: str,
    departure_date: date,
    wish: SeatWish,
    count: int = 1,
    same_compartment: bool = False,
    steps: StepLog | None = None,
) -> ToolOutput:
    """Тимчасова бронь місць -> короткий JSON + квитки для кошика сайту, або пояснення.

    Рейс і місця знаходить код (_find_race, pick_seat), модель передає лише побажання
    й кількість: скільки разів бронювати, рахує код, а не LLM. Рейс шукаємо один раз, а
    вільні місця перечитуємо перед кожною бронню: їх могли щойно зайняти.
    """
    steps = steps or StepLog()
    if count > 1 and wish.place is not None:
        return ToolOutput(
            "Нічого не заброньовано: конкретний номер місця (place) передають лише з count=1. "
            "Для кількох названих місць зроби окремий виклик на кожне."
        )
    if ctx.token is None:
        return ToolOutput(
            "Користувач не увійшов в акаунт, тому бронювання неможливе. Нічого не заброньовано. "
            "Попроси його увійти на сайті (кнопка входу вгорі) і повторити прохання."
        )
    trip = _resolve_trip(ctx, from_station, to_station)
    if isinstance(trip, ToolOutput):
        return trip
    grouped = same_compartment and count > 1
    async with ctx.cart.lock:  # паралельні броні — по черзі, див. Cart
        problem = _no_room_for_group(ctx, count) if grouped else _cart_is_full(ctx)
        if problem is not None:
            return problem

        steps.start("race", "Пошук рейсу", train_number)
        try:
            race = await _find_race(ctx, train_number, *trip, departure_date, steps)
        except BackendError as error:
            steps.fail("система бронювання не відповіла")
            return ToolOutput(_backend_error_text(error, "вільні місця"))
        if isinstance(race, ToolOutput):
            return race

        booking = _Booking(race, *trip, count, steps, grouped)
        wishes = [wish] * count
        if grouped:
            # спершу код обирає купе, далі бронює саме ці місця тим самим шляхом, що й одне
            group = await _plan_compartment(ctx, booking, wish)
            if isinstance(group, ToolOutput):
                return group
            wishes = group
        reserved: list[ToolOutput] = []
        for seat_wish in wishes:
            output = await _reserve(ctx, booking, seat_wish)
            if output.ui is None:  # не вдалося — далі не пробуємо, пояснення передаємо моделі
                if reserved:
                    steps.update("booking", f"лише {len(reserved)} з {count}", "failed")
                return _combine(reserved, count, output)
            reserved.append(output)
        return _combine(reserved, count)


@dataclass
class _Booking:
    """Бронь одного виклику: знайдений рейс, поїздка і вже заброньовані місця (для кроків)."""

    race: TrainRaceSearchResult
    start: Station
    end: Station
    count: int
    steps: StepLog
    grouped: bool
    seats: list[tuple[int, int]] = field(default_factory=list)  # (вагон, місце)
    carriages_loaded: bool = False

    def describe_seats(self, wish: SeatWish) -> str:
        """«вагон 3, місця 2, 4 · найдешевші» — місця й те, чому обрано саме їх."""
        by_carriage: dict[int, list[int]] = {}
        for carriage, place in self.seats:
            by_carriage.setdefault(carriage, []).append(place)
        text = "; ".join(
            f"вагон {carriage}, {'місце' if len(places) == 1 else 'місця'} "
            + ", ".join(map(str, places))
            for carriage, places in by_carriage.items()
        )
        if self.grouped:
            return f"{text} · в одному купе"
        if wish.place is not None:  # місце назвав користувач, код нічого не обирав
            return text
        return f"{text} · {'найдешевше' if len(self.seats) == 1 else 'найдешевші'}"


def _combine(
    reserved: list[ToolOutput], count: int, failure: ToolOutput | None = None
) -> ToolOutput:
    """Результати кількох броней -> одна відповідь: усі JSON для моделі, усі картки для UI."""
    if not reserved:
        assert failure is not None  # хоча б одна спроба була: або бронь, або пояснення
        return failure
    if count == 1:
        return reserved[0]
    lines = [f"Заброньовано {len(reserved)} з {count} місць:"]
    lines += [output.text for output in reserved]
    if failure is not None:
        lines.append(f"Решту НЕ заброньовано: {failure.text}")
    return ToolOutput("\n".join(lines), ui=[output.ui for output in reserved])


def _cart_is_full(ctx: AgentContext) -> ToolOutput | None:
    if len(ctx.cart.seats) < MAX_CART_TICKETS:
        return None
    return ToolOutput(
        f"У кошику користувача вже {MAX_CART_TICKETS} квитки — це максимум. Нічого не "
        "заброньовано. Запропонуй оформити їх або прибрати зайвий з кошика."
    )


def _no_room_for_group(ctx: AgentContext, count: int) -> ToolOutput | None:
    """Група не розбивається: якщо всі місця не влазять у кошик, нічого не бронюється."""
    room = MAX_CART_TICKETS - len(ctx.cart.seats)
    if room >= count:
        return None
    return ToolOutput(
        f"Нічого не заброньовано: у кошику місце лише для {room} квитків "
        f"(максимум {MAX_CART_TICKETS}), а треба {count} разом. Запропонуй оформити "
        "квитки з кошика або прибрати зайві."
    )


async def _reserve(ctx: AgentContext, booking: _Booking, wish: SeatWish) -> ToolOutput:
    """Свіжі вільні місця -> найкраще за побажанням -> бронь у .NET."""
    if (problem := _cart_is_full(ctx)) is not None:
        return problem
    race, steps = booking.race, booking.steps
    full = await _load_carriages(ctx, booking, wish)
    if isinstance(full, ToolOutput):
        return full
    carriages = full.carriage_statistics_list
    in_cart = _in_cart(ctx, race.train_race_id)
    if not booking.seats:
        steps.start("seat", "Вибір місця")
    if (wish.carriage_number, wish.place) in in_cart:
        steps.fail("це місце вже в кошику")
        return ToolOutput(
            f"Місце {wish.place} у вагоні {wish.carriage_number} вже в кошику користувача. "
            "Запропонуй перейти до оформлення."
        )

    question = _type_question(carriages, wish)
    if question is not None:
        steps.fail("треба уточнити тип вагона")
        return question

    seat = pick_seat(carriages, wish, in_cart)
    if seat is None:
        steps.fail("вільних місць за умовами немає")
        alternatives = describe_alternatives(carriages, wish)
        return ToolOutput(
            f"Нічого не заброньовано: вільного місця за умовами ({wish.describe()}) немає. "
            + (f"Вільно: {alternatives}. " if alternatives else "Вільних місць у поїзді немає. ")
            + "Запропонуй варіанти, але НЕ бронюй інше місце без згоди користувача."
        )

    number = seat.carriage.carriage_position_in_squad
    if not booking.seats:
        steps.done("seat", f"вагон {number}, місце {seat.place}")
    progress = f"{len(booking.seats) + 1} з {booking.count}" if booking.count > 1 else ""
    steps.start("booking", "Бронь", progress)
    try:
        reservation = await ctx.backend.reserve_ticket(
            race.train_race_id,
            booking.start.english,
            booking.end.english,
            number,
            seat.place,
            ctx.token,
        )
    except BackendAuthError:
        steps.fail("потрібно увійти ще раз")
        return ToolOutput(
            "Нічого не заброньовано: вхід користувача недійсний або прострочений. "
            "Попроси його увійти на сайті ще раз."
        )
    except BackendUnavailableError:
        steps.fail("система не підтвердила бронь")
        return ToolOutput(
            f"Система бронювання не підтвердила бронь місця {seat.place} у вагоні {number}. "
            "Не стверджуй, що місце заброньовано, і не повторюй спробу сам: запропонуй "
            "спробувати за кілька хвилин."
        )
    except BackendError:
        steps.fail("система відмовила, місце могли щойно зайняти")
        return ToolOutput(
            f"Нічого не заброньовано: система відмовила в броні місця {seat.place} у вагоні "
            f"{number}, найімовірніше його щойно зайняли. Запропонуй обрати інше."
        )

    args = (full, seat.carriage, reservation, ctx.stations)
    card = reservation_card(*args)
    compact = compact_reservation(*args)
    ctx.cart.seats.append(CartSeat(race.train_race_id, number, seat.place, card.ticket))
    booking.seats.append((number, seat.place))
    steps.done("seat", booking.describe_seats(wish))
    if len(booking.seats) == booking.count:  # інакше крок триває: попереду ще місця
        steps.done("booking", f"діє до {compact.reserved_until}")
    return ToolOutput(
        text=compact.to_llm_json(),
        ui={"type": "ticket_reserved", **card.model_dump(mode="json")},
    )


async def _load_carriages(
    ctx: AgentContext, booking: _Booking, wish: SeatWish
) -> TrainRaceCarriages | ToolOutput:
    """Свіжий склад рейсу з вільними місцями, або пояснення для моделі.

    Крок показуємо лише для першого завантаження: далі це та сама перевірка перед бронню.
    """
    steps = booking.steps
    is_first = not booking.carriages_loaded
    if is_first:
        steps.start("carriages", "Вагони й місця")
    try:
        full = await ctx.backend.get_train_carriages(
            booking.race.train_race_id, booking.start.english, booking.end.english, ctx.token
        )
    except BackendError as error:
        steps.fail("система бронювання не відповіла")
        return ToolOutput(_backend_error_text(error, "вільні місця"))
    if is_first:
        booking.carriages_loaded = True
        in_cart = _in_cart(ctx, booking.race.train_race_id)
        seats = matching_seats(full.carriage_statistics_list, wish, in_cart)
        numbers = {seat.carriage.carriage_position_in_squad for seat in seats}
        steps.done("carriages", f"підходить вагонів: {len(numbers)}, вільних місць: {len(seats)}")
    return full


def _in_cart(ctx: AgentContext, train_race_id: str) -> set[tuple[int, int]]:
    return {(s.carriage, s.place) for s in ctx.cart.seats if s.train_race_id == train_race_id}


def _type_question(
    carriages: list[Carriage], wish: SeatWish, grouped: bool = False
) -> ToolOutput | None:
    """Тип вагона не названо, а в поїзді їх кілька — спершу треба запитати користувача."""
    if wish.cheapest and not grouped:
        return None
    types = free_types(carriages, wish)
    if wish.carriage_type is None and wish.carriage_number is None and len(types) > 1:
        options = ", ".join(f"{name} (від {price} грн)" for name, price in types.items())
        if wish.cheapest:
            # «Найдешевше в одному купе»: без типу код узяв би дешевший відсік плацкарту
            return ToolOutput(
                f"Нічого не заброньовано: для місць разом назви carriage_type. Є {options}. "
                "Користувач сказав «купе» — повтори виклик із «Купе»; тип не згадував — із "
                "найдешевшим. Користувача не перепитуй."
            )
        return ToolOutput(
            f"Нічого не заброньовано: тип вагона не названо, а в поїзді є {options}. "
            "Запитай користувача, який тип обрати. Якщо він уже сказав, що байдуже або "
            "найдешевше, — не питай, а виклич інструмент ще раз із cheapest=True."
        )
    return None


async def _plan_compartment(
    ctx: AgentContext, booking: _Booking, wish: SeatWish
) -> list[SeatWish] | ToolOutput:
    """Кілька місць в одному купе -> побажання з точними вагоном і місцем, або пояснення.

    Група не розбивається: якщо такого купе немає, нічого не бронюється.
    """
    full = await _load_carriages(ctx, booking, wish)
    if isinstance(full, ToolOutput):
        return full
    carriages = full.carriage_statistics_list
    booking.steps.start("seat", "Вибір місця")
    question = _type_question(carriages, wish, grouped=True)
    if question is not None:
        booking.steps.fail("треба уточнити тип вагона")
        return question

    in_cart = _in_cart(ctx, booking.race.train_race_id)
    seats = pick_compartment(carriages, wish, in_cart, booking.count)
    if seats is None:
        booking.steps.fail(f"немає купе, де вільно {booking.count} місць разом")
        best = describe_compartments(carriages, wish, in_cart)
        return ToolOutput(
            f"Нічого не заброньовано: немає купе, де вільно {booking.count} місць разом за "
            f"умовами ({wish.describe()}). "
            + (f"Найбільше вільних місць разом: {best}. " if best else "")
            + "Запропонуй варіанти (інші умови або місця в сусідніх купе), але НЕ бронюй "
            "без згоди користувача."
        )
    return [
        replace(wish, carriage_number=seat.carriage.carriage_position_in_squad, place=seat.place)
        for seat in seats
    ]


class ReserveSeatArgs(GetTrainCarriagesArgs):
    carriage_type: Literal["Купе", "СВ", "Плацкарт"] | None = Field(
        default=None, description="Тип вагона, якщо користувач його назвав"
    )
    carriage_class: str | None = Field(
        default=None, description="Клас вагона (A, B, C, S), якщо користувач його назвав"
    )
    berth: Literal["нижнє", "верхнє"] | None = Field(
        default=None, description="Нижнє чи верхнє місце, якщо це важливо користувачу"
    )
    carriage_number: int | None = Field(
        default=None, description="Номер вагона, якщо користувач його назвав"
    )
    place: int | None = Field(default=None, description="Номер місця, якщо користувач його назвав")
    count: int = Field(
        default=1,
        ge=1,
        le=MAX_CART_TICKETS,
        description="Скільки місць з цими умовами забронювати («2 нижніх» -> 2)",
    )
    same_compartment: bool = Field(
        default=False,
        description="True, якщо всі місця мають бути в одному купе (відсіку): «в одному купе», "
        "«разом», «поруч»",
    )
    cheapest: bool = Field(
        default=False,
        description="True, якщо користувач просить найдешевше або йому байдуже, який вагон: "
        "тоді тип і клас (якщо їх не названо) інструмент обере сам і не перепитає",
    )


# Маленька модель часто зупинялася на броні, хоча просили купити. Нагадування поруч із
# результатом діє краще, ніж правило в довгому промпті
_AFTER_RESERVATION = (
    "\nДалі: якщо користувач просив КУПИТИ — зараз же виклич purchase_tickets для цих місць, "
    "без запитань. Якщо просив лише забронювати — purchase_tickets не викликай."
)


@tool("reserve_seat", args_schema=ReserveSeatArgs, response_format="content_and_artifact")
async def reserve_seat(
    train_number: str,
    from_station: str,
    to_station: str,
    departure_date: date,
    runtime: ToolRuntime[AgentContext],
    carriage_type: str | None = None,
    carriage_class: str | None = None,
    berth: str | None = None,
    carriage_number: int | None = None,
    place: int | None = None,
    count: int = 1,
    same_compartment: bool = False,
    cheapest: bool = False,
) -> tuple[str, dict[str, Any] | list[dict[str, Any]] | None]:
    """Тимчасово бронює місця в поїзді й кладе квитки в кошик користувача на сайті.

    Викликай ЛИШЕ коли користувач прямо просить забронювати, зарезервувати, взяти або купити
    місце. Якщо просили купити («придбай 2 квитки»), після броні одразу виклич purchase_tickets.
    На питання про вільні місця чи ціни не викликай. Додаткове підтвердження не потрібне:
    бронь безкоштовна і сама спливає за кілька хвилин. Це ще не купівля.

    Передавай усі умови, які назвав користувач, і лише їх: місце під ці умови підбере
    інструмент (найдешевше). Не вигадуй вагон чи номер місця. Виняток — побажання, для яких
    немає параметра («з кондиціонером», «поруч»): тоді обери вагон і місце зі складу поїзда.
    Кількість: «2 нижніх у вагоні 5» — ОДИН виклик з count=2, carriage_number=5,
    berth="нижнє". Бронюй усю названу кількість одразу, не питай про кожне місце окремо.
    Конкретні номери місць («5 і 7») — окремий виклик на кожне, з place і без count.
    «Найдешевше», «байдуже» — cheapest=True; поїзд обери сам із результатів пошуку.
    «В одному купе», «разом», «поруч» — додай same_compartment=True: інструмент знайде
    купе (відсік), де вільно стільки місць, або нічого не бронюватиме.

    Відповідь — JSON зі status "reserved" на кожне місце: вагон, місце, полиця (berth),
    ціна в гривнях і reserved_until — до котрої години діє бронь. Місце без такого JSON
    НЕ заброньоване; текст пояснює чому і що робити далі (частину могли забронювати).
    """
    steps = StepLog(
        lambda step: runtime.stream_writer(
            {"type": STEP_EVENT, "id": runtime.tool_call_id, "step": step}
        )
    )
    wish = SeatWish(carriage_type, carriage_class, berth, carriage_number, place, cheapest)
    output = await run_reserve_seat(
        runtime.context,
        train_number,
        from_station,
        to_station,
        departure_date,
        wish,
        count,
        same_compartment,
        steps,
    )
    # Кроки — останніми: у збереженому чаті вони з'являться з того самого artifact'а
    cards = output.ui if isinstance(output.ui, list) else [output.ui]
    events = [event for event in (*cards, steps.artifact()) if event is not None]
    is_complete = sum(card is not None for card in cards) == count
    return output.text + (_AFTER_RESERVATION if is_complete else ""), events or None


class SeatRef(BaseModel):
    carriage_number: int = Field(description="Номер вагона")
    place: int = Field(description="Номер місця")


def _describe_seat(seat: CartSeat) -> str:
    number = ukrainian_train_number(seat.train_race_id.split("_")[0])
    return f"поїзд {number}, вагон {seat.carriage}, місце {seat.place}"


def _select_for_purchase(
    cart: list[CartSeat], seats: list[SeatRef] | None, train_number: str | None
) -> list[CartSeat] | ToolOutput:
    """Які квитки з кошика купувати, або пояснення для моделі."""
    if not cart:
        return ToolOutput(
            "Купувати нічого: кошик порожній. Запропонуй спершу знайти поїзд і забронювати місце."
        )
    reserved = [s for s in cart if s.ticket is not None and not reservation_expired(s.ticket)]
    if not reserved:
        return ToolOutput(
            "Купити зараз не можна: місця в кошику лише обрані або їх бронь уже спливла. "
            "Скажи відкрити кошик і натиснути «Оформити», щоб забронювати їх."
        )
    chosen = reserved
    if train_number is not None:
        by_seat = [ukrainian_train_number(s.train_race_id.split("_")[0]) for s in reserved]
        matches = _matching_numbers(train_number, by_seat)
        # кілька різних поїздів з такими цифрами — не купуємо, нижче попросимо уточнити
        chosen = [
            s for s, n in zip(reserved, by_seat, strict=True) if len(matches) == 1 and n in matches
        ]
    if seats:
        wanted_seats = {(s.carriage_number, s.place) for s in seats}
        chosen = [s for s in chosen if (s.carriage, s.place) in wanted_seats]
        if {(s.carriage, s.place) for s in chosen} != wanted_seats:
            chosen = []  # частину не знайдено: не купуємо «майже те»
    if not chosen:
        available = "; ".join(_describe_seat(s) for s in reserved)
        return ToolOutput(
            f"Таких заброньованих квитків у кошику немає. Заброньовано: {available}. "
            "Якщо користувач просить купити нове місце (інший поїзд, дата чи умови) — спершу "
            "reserve_seat. Якщо йдеться про квитки з кошика — уточни, які саме купувати."
        )
    return chosen


async def run_purchase_tickets(
    ctx: AgentContext,
    call_id: str,
    seats: list[SeatRef] | None = None,
    train_number: str | None = None,
) -> ToolOutput:
    """Пропозиція покупки -> зупинка графа -> (після кнопки в картці) купівля в .NET API.

    Функція виконується ДВІЧІ: перший раз зупиняється на interrupt, а після рішення людини
    LangGraph запускає її з початку. Тому до interrupt немає жодних дій, лише перевірки.
    """
    decision = ctx.decision if ctx.decision and ctx.decision.proposal.id == call_id else None
    if decision is not None:
        proposal = decision.proposal
    else:
        if ctx.token is None:
            return ToolOutput(
                "Користувач не увійшов в акаунт, тому купівля неможлива. Попроси його увійти "
                "на сайті (кнопка входу вгорі) і повторити прохання."
            )
        chosen = _select_for_purchase(ctx.cart.seats, seats, train_number)
        if isinstance(chosen, ToolOutput):
            return chosen
        proposal = make_proposal(call_id, [s.ticket for s in chosen], ctx.stations)

    # Тут граф зупиняється, а пропозиція йде в чат карткою. Рішення читаємо з контексту, а не
    # з результату interrupt: той зберігся б у стані, а в рішенні є імена пасажирів
    interrupt({"type": CONFIRMATION_EVENT, **proposal.model_dump(mode="json")})
    if decision is None or not decision.confirmed:
        return ToolOutput(
            "Нічого не куплено: користувач скасував покупку. Бронь діє до свого часу, квитки "
            "лишились у кошику. Коротко підтверди це.",
            result_artifact("cancelled", proposal),
        )
    return await _complete_purchase(ctx, decision)


async def _complete_purchase(ctx: AgentContext, decision: PurchaseDecision) -> ToolOutput:
    proposal = decision.proposal
    in_cart = {s.ticket.id: s for s in ctx.cart.seats if s.ticket is not None}
    approved = [in_cart.get(item.ticket_id) for item in proposal.tickets]
    if any(s is None or reservation_expired(s.ticket) for s in approved):
        return ToolOutput(
            "Нічого не куплено: поки користувач підтверджував, бронь спливла або квиток "
            "прибрали з кошика. Запропонуй забронювати місце ще раз.",
            result_artifact("failed", proposal),
        )
    completions = [
        completion_payload(seat.ticket, decision.passengers[seat.ticket.id]) for seat in approved
    ]
    try:
        await ctx.backend.complete_tickets(completions, ctx.token)
    except BackendAuthError:
        return ToolOutput(
            "Нічого не куплено: вхід користувача недійсний або прострочений. "
            "Попроси його увійти на сайті ще раз.",
            result_artifact("failed", proposal),
        )
    except BackendUnavailableError:
        return ToolOutput(
            "Результат купівлі НЕВІДОМИЙ: система не дала чіткої відповіді, квитки могли бути "
            "куплені. Не стверджуй ні того, ні іншого і не повторюй купівлю: попроси перевірити "
            "«Мої квитки».",
            result_artifact("unknown", proposal),
        )
    except BackendError:
        return ToolOutput(
            "Нічого не куплено: система відмовила, найімовірніше бронь одного з квитків "
            "спливла. Купівля йде однією транзакцією, тож не куплено жодного квитка.",
            result_artifact("failed", proposal),
        )
    ctx.cart.seats[:] = [s for s in ctx.cart.seats if s not in approved]
    bought = "; ".join(_describe_seat(s) for s in approved)
    return ToolOutput(
        f'status "purchased": {bought}. Разом {proposal.total} грн. Квитки — у розділі '
        "«Мої квитки» і на пошті. Імена пасажирів тобі невідомі, це нормально.",
        result_artifact("purchased", proposal),
    )


class PurchaseTicketsArgs(BaseModel):
    seats: list[SeatRef] | None = Field(
        default=None,
        description="Які саме місця з кошика купити. Не передавай, якщо користувач просить "
        "купити квитки без уточнення: тоді купуються всі заброньовані",
    )
    train_number: str | None = Field(
        default=None, description="Номер поїзда, якщо купити треба квитки лише на нього"
    )


@tool("purchase_tickets", args_schema=PurchaseTicketsArgs, response_format="content_and_artifact")
async def purchase_tickets(
    runtime: ToolRuntime[AgentContext],
    seats: list[SeatRef] | None = None,
    train_number: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Купує вже ЗАБРОНЬОВАНІ квитки з кошика після підтвердження користувача.

    Викликай ЛИШЕ коли користувач прямо просить купити, оформити чи оплатити квитки.
    Інструмент сам показує картку підтвердження: там користувач вводить імена пасажирів
    і натискає кнопку. Тому НЕ питай дозволу в тексті й не проси імен у чаті.
    Якщо місце ще не заброньоване, спершу виклич reserve_seat, дочекайся status "reserved"
    і лише наступним кроком — цей інструмент (не разом в одному кроці).

    Куплено лише тоді, коли результат містить status "purchased". Інакше текст пояснює,
    що сталося і що робити далі.
    """
    output = await run_purchase_tickets(runtime.context, runtime.tool_call_id, seats, train_number)
    return output.text, output.ui


# Сторінки, на які можна перейти; адресу кожної будує код (agent/pages.py)
NavigationPage = Literal["home", "search_results", "carriages", "cart", "my_tickets", "profile"]
_PAGES_NEED_LOGIN = {"my_tickets", "profile"}


async def run_navigate_to(
    ctx: AgentContext,
    page: str,
    *,
    section: str | None = None,
    train_number: str | None = None,
    from_station: str | None = None,
    to_station: str | None = None,
    departure_date: date | None = None,
    carriage_type: str | None = None,
    tickets: str | None = None,
) -> ToolOutput:
    """Сторінка сайту -> адреса для фронтенду (подія navigate) + коротке підтвердження моделі.

    Модель обирає сторінку з фіксованого списку, а адресу складає код: рейс для сторінки
    вагонів знаходить той самий _find_race, станції — довідник.
    """
    if page == "home":
        url, label = home_url(section), "Головна" + (f" · {section}" if section else "")
    elif page == "cart":
        url, label = CART_URL, "Кошик"
    elif page == "my_tickets":
        url, label = tickets_url(tickets), "Мої квитки" + (" · архів" if tickets == "архів" else "")
    elif page == "profile":
        url, label = PROFILE_URL, "Профіль"
    elif page in ("search_results", "carriages"):
        wanted = [("станції відправлення", from_station), ("станції прибуття", to_station),
                  ("дати", departure_date)]  # fmt: skip
        if page == "carriages":
            wanted.insert(0, ("номера поїзда", train_number))
        missing = [name for name, value in wanted if not value]
        if missing:
            return ToolOutput(
                f"Сторінку не відкрито: бракує {', '.join(missing)}. Візьми їх з розмови, "
                "а якщо там їх немає — запитай користувача."
            )
        trip = _resolve_trip(ctx, from_station, to_station)
        if isinstance(trip, ToolOutput):
            return trip
        start, end = trip
        if page == "search_results":
            url = search_url(start.english, end.english, departure_date)
            label = f"Пошук {start.ukrainian} → {end.ukrainian}"
        else:
            try:
                race = await _find_race(ctx, train_number, start, end, departure_date)
            except BackendError as error:
                return ToolOutput(_backend_error_text(error, "сторінку вагонів"))
            if isinstance(race, ToolOutput):
                return race
            url = carriages_url(race.train_race_id, start.english, end.english, carriage_type)
            number = ukrainian_train_number(race.train_route_id)
            label = f"Вагони {number}" + (f" · {carriage_type}" if carriage_type else "")
    else:
        return ToolOutput(f"Сторінки «{page}» немає. Відкрити можна лише сторінки зі списку.")

    needs_login = page in _PAGES_NEED_LOGIN
    ui = {"type": "navigate", "url": url, "label": label, "requires_login": needs_login}
    if needs_login and ctx.token is None:
        text = (
            f"Користувач не увійшов, тому відкрито сторінку входу; після входу він потрапить "
            f"на «{label}». Коротко скажи про це."
        )
    else:
        text = (
            f"Відкрито сторінку «{label}». Її вмісту ти не бачиш: не описуй його, "
            "лише коротко підтверди перехід."
        )
    return ToolOutput(text, ui)


class NavigateArgs(BaseModel):
    page: NavigationPage = Field(
        description="Сторінка: home — головна; search_results — результати пошуку поїздів; "
        "carriages — схема вагонів поїзда з вибором місць; cart — кошик; "
        "my_tickets — куплені квитки; profile — профіль"
    )
    section: Literal["пошук", "розклад", "сервіси"] | None = Field(
        default=None, description="Розділ головної сторінки, якщо його названо"
    )
    train_number: str | None = Field(
        default=None, description="Для carriages: номер поїзда так, як його назвав користувач"
    )
    from_station: str | None = Field(
        default=None, description="Для search_results і carriages: станція відправлення"
    )
    to_station: str | None = Field(
        default=None, description="Для search_results і carriages: станція прибуття"
    )
    departure_date: date | None = Field(
        default=None, description="Для search_results і carriages: дата відправлення"
    )
    carriage_type: Literal["Купе", "СВ", "Плацкарт"] | None = Field(
        default=None, description="Для carriages: показати лише вагони цього типу"
    )
    tickets: Literal["активні", "архів"] | None = Field(
        default=None, description="Для my_tickets: активні (за замовчуванням) чи архів поїздок"
    )


@tool("navigate_to", args_schema=NavigateArgs, response_format="content_and_artifact")
async def navigate_to(
    page: str,
    runtime: ToolRuntime[AgentContext],
    section: str | None = None,
    train_number: str | None = None,
    from_station: str | None = None,
    to_station: str | None = None,
    departure_date: date | None = None,
    carriage_type: str | None = None,
    tickets: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """Відкриває сторінку САЙТУ: браузер користувача одразу переходить на неї.

    Викликай ЛИШЕ коли користувач просить відкрити сторінку чи перейти на неї: «відкрий»,
    «перейди», «покажи на сайті», «на сторінку», «відкрий кошик / мої квитки».
    Даних у чат цей інструмент не показує. Якщо користувач просто питає («які поїзди?»,
    «покажи розклад», «які є вагони?», «де нижні місця?») — це search_trains,
    get_train_schedule чи get_train_carriages: вони показують картку в чаті.

    Станції, дату й номер поїзда бери з розмови або з поточної сторінки. Сторінку
    оформлення купівлі не відкривай: на неї веде кнопка «Оформити».
    """
    output = await run_navigate_to(
        runtime.context,
        page,
        section=section,
        train_number=train_number,
        from_station=from_station,
        to_station=to_station,
        departure_date=departure_date,
        carriage_type=carriage_type,
        tickets=tickets,
    )
    return output.text, output.ui


TOOLS = [
    search_trains,
    get_train_schedule,
    get_train_carriages,
    reserve_seat,
    purchase_tickets,
    navigate_to,
]


class ToolGroup(StrEnum):
    """Глобальні групи інструментів для інтерфейсу (верхній рівень класифікації).

    Підгрупа — це сам інструмент: пошук поїздів, розкладу, складу — усе група SEARCH,
    а різняться вони назвою інструмента (фронтенд показує свою іконку й підпис).
    Модель груп не бачить — це лише підпис для людини, що саме робив агент.
    """

    SEARCH = "search"  # пошук даних: поїзди, розклад, склад поїзда (вагони й місця)
    NAVIGATION = "navigation"  # перехід на сторінки сайту: пошук, вагони, кошик, квитки
    BOOKING = "booking"  # бронь і купівля; далі — мої квитки, повернення
    INFO = "info"  # довідка: правила, пільги, багаж (далі — RAG)


# Кожен інструмент з TOOLS має тут групу (перевіряє тест)
TOOL_GROUPS: dict[str, ToolGroup] = {
    search_trains.name: ToolGroup.SEARCH,
    get_train_schedule.name: ToolGroup.SEARCH,
    get_train_carriages.name: ToolGroup.SEARCH,
    reserve_seat.name: ToolGroup.BOOKING,
    purchase_tickets.name: ToolGroup.BOOKING,
    navigate_to.name: ToolGroup.NAVIGATION,
}


def tool_group(name: str) -> str:
    """Група інструмента за назвою; "other" — для невідомих (не має траплятися)."""
    group = TOOL_GROUPS.get(name)
    return group.value if group else "other"
