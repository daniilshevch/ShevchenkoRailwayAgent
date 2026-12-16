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

from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any, Literal

from langchain.tools import ToolRuntime
from langchain_core.tools import tool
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
from railway_agent.agent.context import AgentContext, CartSeat
from railway_agent.agent.seats import SeatWish, describe_alternatives, free_types, pick_seat
from railway_agent.backend_client import (
    BackendAuthError,
    BackendError,
    BackendNotFoundError,
    BackendUnavailableError,
    TrainRaceSearchResult,
)
from railway_agent.stations import AmbiguousStationError, Station, StationNotResolvedError


@dataclass(frozen=True)
class ToolOutput:
    text: str  # для моделі
    ui: dict[str, Any] | None = None  # для фронтенду (artifact); None — показувати нічого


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


async def run_search_trains(
    ctx: AgentContext, from_station: str, to_station: str, departure_date: date
) -> ToolOutput:
    """Пошук поїздів -> компактний JSON + картки, або текстове пояснення, чому результату немає."""
    trip = _resolve_trip(ctx, from_station, to_station)
    if isinstance(trip, ToolOutput):
        return trip
    start, end = trip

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
    args = (races, start.english, end.english, departure_date, ctx.stations)
    cards = [card.model_dump(mode="json") for card in train_cards(*args)]
    return ToolOutput(
        text=compact_search(*args).to_llm_json(),
        ui={"type": "train_cards", "trains": cards},
    )


class SearchTrainsArgs(BaseModel):
    from_station: str = Field(
        description="Станція відправлення в називному відмінку, напр. «Львів» (не «Львова»)"
    )
    to_station: str = Field(description="Станція прибуття в називному відмінку, напр. «Одеса»")
    departure_date: date = Field(description="Дата відправлення у форматі YYYY-MM-DD")


@tool("search_trains", args_schema=SearchTrainsArgs, response_format="content_and_artifact")
async def search_trains(
    from_station: str,
    to_station: str,
    departure_date: date,
    runtime: ToolRuntime[AgentContext],
) -> tuple[str, dict[str, Any] | None]:
    """Шукає поїзди між двома станціями на конкретну дату: час, тривалість, вільні місця й ціни.

    Назви станцій передавай у називному відмінку («зі Львова» -> «Львів»), без власних
    здогадок про точну назву: «Одеса» достатньо, інструмент сам знайде «Одеса-Головна»,
    а при одруку чи кількох варіантах поверне підказку.
    Відносні дати («завтра», «у п'ятницю») переведи в YYYY-MM-DD сам.

    Відповідь — JSON:
    - from / to / date — станції та дата запиту;
    - trains[] — рейси:
      - train_race_id — ідентифікатор рейсу для подальших запитів про нього;
      - train_number — номер українською («8Ш»), як його пише користувач;
        name, train_class — фірмова назва і клас поїзда;
      - route — повний маршрут поїзда (може бути довшим за поїздку користувача);
      - departure / arrival — відправлення й прибуття для станцій користувача (час київський);
      - duration — тривалість поїздки, average_speed_kmh — середня швидкість;
      - on_sale — чи продаються квитки. false: у рейсу немає вагонів, купити квиток
        на нього неможливо (так і скажи користувачу), seats тоді відсутнє;
      - seats[] — вільні місця за типами вагонів (Купе, СВ, Плацкарт): free (вільні),
        total (усього), ціна в гривнях (price або price_from–price_to);
        carriage_class — клас вагона, якщо він один у типі, інакше classes[] з розбивкою.

    Якщо замість JSON прийшов текст — це пояснення, чому результату немає, і що робити далі.
    """
    output = await run_search_trains(runtime.context, from_station, to_station, departure_date)
    return output.text, output.ui


def _normalize_train_number(value: str) -> str:
    """«8ш», «8 Ш», «8SH» -> «8Ш»: користувач може написати номер як завгодно."""
    return ukrainian_train_number(value.replace(" ", "").upper())


async def _find_race(
    ctx: AgentContext, train_number: str, start: Station, end: Station, departure_date: date
) -> TrainRaceSearchResult | ToolOutput:
    """Рейс за номером поїзда серед результатів пошуку, або текст «такого немає».

    Рейс шукаємо В КОДІ за номером, який назвав користувач, а не просимо модель
    передати train_race_id: модель (gpt-5.4-mini) на «а які зупинки у 8Ш?» підставляла
    id іншого знайденого поїзда. Точний збіг номера тут — детермінований запобіжник:
    якщо такого поїзда немає, модель отримає «немає» і список наявних номерів.
    Помилки бекенду (Backend*Error) летять далі — їх перетворює на текст виклик.
    """
    races = await ctx.backend.search_trains(start.english, end.english, departure_date, ctx.token)
    wanted = _normalize_train_number(train_number)
    race = next((r for r in races if ukrainian_train_number(r.train_route_id) == wanted), None)
    if race is not None:
        return race
    available = ", ".join(ukrainian_train_number(r.train_route_id) for r in races)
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
) -> ToolOutput:
    """Розклад поїзда -> компактний JSON + картка розкладу, або текстове пояснення.

    Рейс знаходить код за номером поїзда (див. _find_race), а не модель.
    """
    trip = _resolve_trip(ctx, from_station, to_station)
    if isinstance(trip, ToolOutput):
        return trip
    start, end = trip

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
    card = schedule_card(race, stops, ctx.stations).model_dump(mode="json")
    return ToolOutput(
        text=compact_schedule(race, stops, ctx.stations).to_llm_json(),
        ui={"type": "train_schedule", **card},
    )


class GetTrainScheduleArgs(BaseModel):
    train_number: str = Field(
        description="Номер поїзда так, як його назвав користувач або як він є в результатах "
        "пошуку, напр. «8Ш». Не замінюй його номером іншого поїзда"
    )
    from_station: str = Field(description="Станція посадки пасажира в називному відмінку")
    to_station: str = Field(description="Станція висадки пасажира в називному відмінку")
    departure_date: date = Field(
        description="Дата відправлення зі станції посадки у форматі YYYY-MM-DD"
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
) -> tuple[str, dict[str, Any] | None]:
    """Розклад конкретного поїзда: усі зупинки маршруту з часом прибуття, відправлення й стоянки.

    Викликай, коли користувач питає про зупинки, проміжні станції, стоянки чи час
    прибуття на певну станцію. Станції й дату бери з розмови (зазвичай — з попереднього
    пошуку). Інструмент сам знайде поїзд за номером; якщо такого немає — поверне текст
    зі списком наявних номерів.

    Відповідь — JSON:
    - train_number, route — номер поїзда і його повний маршрут;
    - trip_from / trip_to — станції поїздки користувача;
    - stops[] — зупинки по порядку: station, arrival / departure (час київський),
      stop_min — стоянка в хвилинах, km — відстань від початку маршруту,
      trip — start (посадка) / on (дорогою) / end (висадка); без trip — зупинка
      поза поїздкою користувача.

    Якщо замість JSON прийшов текст — це пояснення, чому результату немає, і що робити далі.
    """
    output = await run_get_train_schedule(
        runtime.context, train_number, from_station, to_station, departure_date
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
        "пошуку, напр. «21Ш». Не замінюй його номером іншого поїзда"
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
) -> ToolOutput:
    """Тимчасова бронь місця -> короткий JSON + квиток для кошика сайту, або пояснення.

    Рейс і місце знаходить код (_find_race, pick_seat), модель передає лише побажання.
    """
    if ctx.token is None:
        return ToolOutput(
            "Користувач не увійшов в акаунт, тому бронювання неможливе. Нічого не заброньовано. "
            "Попроси його увійти на сайті (кнопка входу вгорі) і повторити прохання."
        )
    trip = _resolve_trip(ctx, from_station, to_station)
    if isinstance(trip, ToolOutput):
        return trip
    async with ctx.cart.lock:  # паралельні броні — по черзі, див. Cart
        return await _reserve(ctx, train_number, *trip, departure_date, wish)


async def _reserve(
    ctx: AgentContext,
    train_number: str,
    start: Station,
    end: Station,
    departure_date: date,
    wish: SeatWish,
) -> ToolOutput:
    if len(ctx.cart.seats) >= MAX_CART_TICKETS:
        return ToolOutput(
            f"У кошику користувача вже {MAX_CART_TICKETS} квитки — це максимум. Нічого не "
            "заброньовано. Запропонуй оформити їх або прибрати зайвий з кошика."
        )
    try:
        race = await _find_race(ctx, train_number, start, end, departure_date)
        if isinstance(race, ToolOutput):
            return race
        full = await ctx.backend.get_train_carriages(
            race.train_race_id, start.english, end.english, ctx.token
        )
    except BackendError as error:
        return ToolOutput(_backend_error_text(error, "вільні місця"))

    carriages = full.carriage_statistics_list
    in_cart = {
        (s.carriage, s.place) for s in ctx.cart.seats if s.train_race_id == race.train_race_id
    }
    if (wish.carriage_number, wish.place) in in_cart:
        return ToolOutput(
            f"Місце {wish.place} у вагоні {wish.carriage_number} вже в кошику користувача. "
            "Запропонуй перейти до оформлення."
        )

    types = free_types(carriages, wish)
    if wish.carriage_type is None and wish.carriage_number is None and len(types) > 1:
        options = ", ".join(f"{name} (від {price} грн)" for name, price in types.items())
        return ToolOutput(
            f"Нічого не заброньовано: тип вагона не названо, а в поїзді є {options}. "
            "Запитай користувача, який тип обрати. Якщо він уже сказав, що байдуже або "
            "найдешевше, — виклич інструмент ще раз із найдешевшим типом."
        )

    seat = pick_seat(carriages, wish, in_cart)
    if seat is None:
        alternatives = describe_alternatives(carriages, wish)
        return ToolOutput(
            f"Нічого не заброньовано: вільного місця за умовами ({wish.describe()}) немає. "
            + (f"Вільно: {alternatives}. " if alternatives else "Вільних місць у поїзді немає. ")
            + "Запропонуй варіанти, але НЕ бронюй інше місце без згоди користувача."
        )

    number = seat.carriage.carriage_position_in_squad
    try:
        reservation = await ctx.backend.reserve_ticket(
            race.train_race_id, start.english, end.english, number, seat.place, ctx.token
        )
    except BackendAuthError:
        return ToolOutput(
            "Нічого не заброньовано: вхід користувача недійсний або прострочений. "
            "Попроси його увійти на сайті ще раз."
        )
    except BackendUnavailableError:
        return ToolOutput(
            f"Система бронювання не підтвердила бронь місця {seat.place} у вагоні {number}. "
            "Не стверджуй, що місце заброньовано, і не повторюй спробу сам: запропонуй "
            "спробувати за кілька хвилин."
        )
    except BackendError:
        return ToolOutput(
            f"Нічого не заброньовано: система відмовила в броні місця {seat.place} у вагоні "
            f"{number}, найімовірніше його щойно зайняли. Запропонуй обрати інше."
        )

    ctx.cart.seats.append(CartSeat(race.train_race_id, number, seat.place))
    args = (full, seat.carriage, reservation, ctx.stations)
    return ToolOutput(
        text=compact_reservation(*args).to_llm_json(),
        ui={"type": "ticket_reserved", **reservation_card(*args).model_dump(mode="json")},
    )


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
) -> tuple[str, dict[str, Any] | None]:
    """Тимчасово бронює ОДНЕ місце в поїзді й кладе квиток у кошик користувача на сайті.

    Викликай ЛИШЕ коли користувач прямо просить забронювати, зарезервувати або взяти місце.
    На питання про вільні місця чи ціни не викликай. Додаткове підтвердження не потрібне:
    бронь безкоштовна і сама спливає за кілька хвилин. Це ще не купівля.

    Передавай усі умови, які назвав користувач, і лише їх: місце під ці умови підбере
    інструмент (найдешевше). Не вигадуй вагон чи номер місця. Виняток — побажання, для яких
    немає параметра («з кондиціонером», «поруч»): тоді обери вагон і місце зі складу поїзда.
    Для кількох місць зроби окремий виклик на кожне.

    Відповідь — JSON зі status "reserved": вагон, місце, полиця (berth), ціна в гривнях
    і reserved_until — до котрої години діє бронь. Якщо замість JSON прийшов текст —
    місце НЕ заброньовано; там пояснення і що робити далі.
    """
    wish = SeatWish(carriage_type, carriage_class, berth, carriage_number, place)
    output = await run_reserve_seat(
        runtime.context, train_number, from_station, to_station, departure_date, wish
    )
    return output.text, output.ui


TOOLS = [search_trains, get_train_schedule, get_train_carriages, reserve_seat]


class ToolGroup(StrEnum):
    """Глобальні групи інструментів для інтерфейсу (верхній рівень класифікації).

    Підгрупа — це сам інструмент: пошук поїздів, розкладу, складу — усе група SEARCH,
    а різняться вони назвою інструмента (фронтенд показує свою іконку й підпис).
    Модель груп не бачить — це лише підпис для людини, що саме робив агент.
    """

    SEARCH = "search"  # пошук даних: поїзди, розклад, склад поїзда (вагони й місця)
    NAVIGATION = "navigation"  # перехід на сторінки сайту: рейс, схема вагонів
    BOOKING = "booking"  # тимчасова бронь; далі — мої квитки, повернення
    INFO = "info"  # довідка: правила, пільги, багаж (далі — RAG)


# Кожен інструмент з TOOLS має тут групу (перевіряє тест)
TOOL_GROUPS: dict[str, ToolGroup] = {
    search_trains.name: ToolGroup.SEARCH,
    get_train_schedule.name: ToolGroup.SEARCH,
    get_train_carriages.name: ToolGroup.SEARCH,
    reserve_seat.name: ToolGroup.BOOKING,
}


def tool_group(name: str) -> str:
    """Група інструмента за назвою; "other" — для невідомих (не має траплятися)."""
    group = TOOL_GROUPS.get(name)
    return group.value if group else "other"
