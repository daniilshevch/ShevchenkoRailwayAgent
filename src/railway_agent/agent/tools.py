"""Інструменти агента.

Кожен інструмент складається з двох частин:
- ядро (`*_for_llm`) — звичайна async-функція без LangChain: резолвер -> клієнт -> адаптер.
  Повертає ТЕКСТ для моделі. Очікувані помилки (невідома станція, бекенд недоступний)
  теж стають текстом з підказкою, що робити далі, — модель має пояснити це людині
  або перепитати, а не "впасти";
- обгортка `@tool` — опис і схема аргументів для моделі + отримання контексту запиту.

Опис інструмента (docstring обгортки) і описи аргументів (Field(description=...))
модель читає, щоб вирішити, коли і як його викликати, — це фактично частина промпта.
"""

from datetime import date

from langchain.tools import ToolRuntime
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from railway_agent.adapters import compact_search
from railway_agent.agent.context import AgentContext
from railway_agent.backend_client import (
    BackendAuthError,
    BackendError,
    BackendNotFoundError,
)
from railway_agent.stations import AmbiguousStationError, StationNotResolvedError


async def search_trains_for_llm(
    ctx: AgentContext, from_station: str, to_station: str, departure_date: date
) -> str:
    """Пошук поїздів -> компактний JSON або текстове пояснення, чому результату немає."""
    try:
        start = ctx.stations.resolve(from_station)
        end = ctx.stations.resolve(to_station)
    except StationNotResolvedError as error:
        if error.suggestions:
            hint = f"Схожі назви: {', '.join(error.suggestions)}. Уточни в користувача, яку саме."
        else:
            hint = "Схожих назв немає. Попроси користувача уточнити назву станції."
        return f"Станцію «{error.query}» не знайдено в довіднику. {hint}"
    except AmbiguousStationError as error:
        names = ", ".join(c.ukrainian for c in error.candidates)
        return (
            f"Назві «{error.query}» відповідає кілька станцій: {names}. "
            "Запитай користувача, яку саме він має на увазі."
        )

    if start == end:
        return f"Станції відправлення й прибуття однакові ({start.ukrainian}). Уточни маршрут."

    try:
        races = await ctx.backend.search_trains(
            start.english, end.english, departure_date, ctx.token
        )
    except BackendNotFoundError:
        return (
            f"Система бронювання не знає станцію «{start.ukrainian}» або «{end.ukrainian}». "
            "Повідом користувача, що пошук за цим маршрутом зараз неможливий."
        )
    except BackendAuthError:
        return "Система бронювання відхилила запит через авторизацію. Попроси користувача увійти."
    except BackendError:
        return (
            "Система бронювання тимчасово недоступна. Не вигадуй розклад і ціни: "
            "повідом користувача і запропонуй спробувати пізніше."
        )

    if not races:
        return (
            f"Поїздів {start.ukrainian} → {end.ukrainian} на {departure_date.isoformat()} немає."
        )
    compact = compact_search(races, start.english, end.english, departure_date, ctx.stations)
    return compact.to_llm_json()


class SearchTrainsArgs(BaseModel):
    from_station: str = Field(
        description="Станція відправлення в називному відмінку, напр. «Львів» (не «Львова»)"
    )
    to_station: str = Field(description="Станція прибуття в називному відмінку, напр. «Одеса»")
    departure_date: date = Field(description="Дата відправлення у форматі YYYY-MM-DD")


@tool("search_trains", args_schema=SearchTrainsArgs)
async def search_trains(
    from_station: str,
    to_station: str,
    departure_date: date,
    runtime: ToolRuntime[AgentContext],
) -> str:
    """Шукає поїзди між двома станціями на конкретну дату: час, тривалість, вільні місця й ціни.

    Назви станцій передавай у називному відмінку («зі Львова» -> «Львів»), без власних
    здогадок про точну назву: «Одеса» достатньо, інструмент сам знайде «Одеса-Головна»,
    а при одруку чи кількох варіантах поверне підказку.
    Відносні дати («завтра», «у п'ятницю») переведи в YYYY-MM-DD сам.

    Відповідь — JSON:
    - from / to / date — станції та дата запиту;
    - trains[] — рейси:
      - train_race_id — ідентифікатор рейсу для подальших запитів про нього;
      - train_number, name, train_class — номер, фірмова назва, клас поїзда;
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
    return await search_trains_for_llm(runtime.context, from_station, to_station, departure_date)


TOOLS = [search_trains]
