# Shevchenko Railway — AI Agent

**Українська** · [English](#english)

AI-помічник для системи продажу залізничних квитків **Shevchenko Railway**. Відповідає на питання про поїзди природною мовою (насамперед українською), викликає справжнє API бронювання через інструменти і стримить відповідь у веб-чат разом з UI-картками (поїзди, розклад, склад поїзда).

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?logo=langchain)
![LangGraph](https://img.shields.io/badge/LangGraph-1.x-1C3C3C?logo=langgraph)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--5.4--mini-412991?logo=openai)
![Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=googlegemini&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

> Бекенд (.NET): [ShevchenkoRailwayBackEnd](https://github.com/daniilshevch/ShevchenkoRailwayBackEnd) · Фронтенд (React + Vite): [ShevchenkoRailwayFrontEnd](https://github.com/daniilshevch/ShevchenkoRailwayFrontEnd)

> Статус: робочий прототип, розвивається поетапно. README доповнюється разом з проєктом.

<!-- TODO: скріншоти чату (картки поїздів, розкладу і складу поїзда, чипи інструментів) -->

---

## Зміст

- [Можливості](#можливості)
- [Технології](#технології)
- [Архітектура](#архітектура)
- [Інструменти](#інструменти)
- [API](#api)
- [Конфігурація](#конфігурація)
- [Запуск](#запуск)
- [Тести](#тести)
- [Структура проєкту](#структура-проєкту)
- [Обмеження і плани](#обмеження-і-плани)

---

## Можливості

- **Пошук поїздів** між станціями на дату: час, тривалість, вільні місця і ціни за типом і класом вагона.
- **Розклад поїзда**: усі зупинки з прибуттям, відправленням, стоянкою і кілометражем; ділянка пасажира виділена.
- **Склад поїзда**: вагони з типом, класом, ціною, зручностями й вільними місцями (зокрема нижніми); у картці — мініатюрна схема місць і перехід на сторінку вагонів сайту.
- **Тимчасова бронь місця** на прохання користувача: за типом, класом, полицею або конкретним місцем. Квиток одразу з'являється в кошику сайту з таймером.
- **Купівля з підтвердженням людини**: агент готує покупку й зупиняється. У картці користувач перевіряє квитки, вводить імена пасажирів і підтверджує. Слово «так» у чаті нічого не купує.
- **Навігація по сайту**: «відкрий вагони 21Ш», «перейди в кошик» — сайт сам переходить на сторінку. Агент знає, яку сторінку зараз бачить користувач, тож розуміє «цей поїзд».
- **Пам'ять розмови**: на уточнення («а який найдешевший у купе?») агент відповідає з попередніх результатів, без повторного пошуку.
- **Історія чатів**: у кого є акаунт, розмови зберігаються в Postgres. Їх можна відкрити з картками, перейменувати чи видалити. Анонімний чат тимчасовий, про що попереджає смужка вгорі панелі.
- **Пояснює, а не переписує**: дані показують UI-картки, модель додає короткий коментар і відповідає на конкретні питання.

Приклад діалогу:

```
Користувач: Поїзди Одеса → Львів на 12 грудня
Агент:      [search_trains] → 5 карток поїздів + «Найшвидші — 107Ш і 7Ш (6 год 42 хв), найдешевший — 21Ш (від 155 грн).»
Користувач: Які зупинки у 8Ш?
Агент:      [get_train_schedule] → «Поїзда 8Ш на цю дату немає. Є: 21Ш, 29Ш, 2К, 107Ш, 7Ш.»
Користувач: А у 21Ш?
Агент:      [get_train_schedule] → картка розкладу + «15 зупинок, найдовші стоянки — Тернопіль (17 хв) і Жмеринка (15 хв).»
```

---

## Технології

| Шар | Технології |
|---|---|
| API | FastAPI, Server-Sent Events, Pydantic, pydantic-settings |
| Агент | LangGraph (`StateGraph`, `ToolNode`, checkpointer), LangChain tools |
| LLM | `init_chat_model`: OpenAI (gpt-5.4-mini за замовчуванням), Google Gemini |
| Інтеграція | async httpx-клієнт .NET API; JWT користувача перевіряється (PyJWT) і передається далі |
| Дані | PostgreSQL: SQLAlchemy 2.0 (async) + Alembic для своїх таблиць, `AsyncPostgresSaver` для стану розмов |
| Спостережуваність | Langfuse (трейси графа, моделі та інструментів) |
| Розробка | uv, pytest + pytest-asyncio, ruff |
| Запуск | Docker (multi-stage, uv), Docker Compose, nginx (`/agent/`) |

---

## Архітектура

```mermaid
flowchart LR
    UI["React-віджет чату"] -- "POST /chat/stream (SSE)" --> API["FastAPI"]
    API --> G["LangGraph-агент"]
    G <--> LLM["LLM (OpenAI / Gemini)"]
    G --> T["Інструменти"]
    T --> R["Резолвер станцій"]
    T --> C["Клієнт бекенду (httpx)"]
    C --> NET[".NET API"]
    G <--> M[("Checkpointer: пам'ять розмови<br/>Postgres / пам'ять процесу")]
    API --> CH[("chats: власник і назва<br/>SQLAlchemy")]
```

Агент — написаний вручну LangGraph `StateGraph`, класичний цикл виклику інструментів:

```
START → agent ──(tool_calls)──→ tools → agent → … ──(фінальна відповідь)──→ END
```

- **Вузол `agent`** надсилає моделі системний промпт і останню історію (з прив'язаними схемами інструментів).
- **Вузол `tools`** (`ToolNode`) виконує запитані виклики: кожен — окрема задача (`Send`), кілька йдуть паралельно.
- **Купівля зупиняє граф** (`interrupt`): стан чекає в checkpointer'і, поки `POST /chat/confirm` не продовжить його через `Command(resume=…)`. Для тих, хто увійшов, пауза переживає перезапуск сервісу.
- **`RECURSION_LIMIT = 12`** обмежує кількість кроків на запит (захист від зациклення і зайвих витрат).

### Ключові рішення

| Рішення | Навіщо |
|---|---|
| **Дані для UI не йдуть у модель.** Інструмент повертає `(content, artifact)`: компактний JSON для LLM і окремі дані для карток (`response_format="content_and_artifact"`). | Картки коштують 0 токенів, а числа, які малює код, модель не може перекрутити. |
| **Адаптери стискають відповіді бекенду** (без ID і null, об'єднані прапорці, одна назва станції). | Менший контекст — менша ціна і менше помилок. |
| **Ідентифікатори знаходить код, а не модель.** Інструменти розкладу і складу приймають номер поїзда так, як його назвав користувач («8Ш»), і спільна функція шукає рейс за номером. Літеру можна пропустити («8» → «8Ш»); якщо таких поїздів кілька, агент перепитує, а іншою літерою не підміняє. | Менша модель непомітно підставляла ID іншого поїзда. Детермінована перевірка надійніша за правило в промпті. |
| **Персональні дані відкидаються на межі системи.** Моделі клієнта бекенду описують лише потрібні поля, решта зникає під час розбору відповіді (це перевіряє тест). | Дані інших пасажирів не потрапляють ні до LLM-провайдера, ні в UI. |
| **Очікувані збої стають текстом для моделі** (невідома станція, немає поїздів, бекенд недоступний) з підказкою, що робити далі. | Модель пояснює проблему або перепитує, а не падає й не вигадує дані. |
| **Залежності запиту** (`AgentContext`: клієнт бекенду, резолвер станцій, JWT) передаються через `context` LangGraph, а не в стані. | Модель не бачить і не змінює токен; агент діє рівно з правами користувача. |
| **Тимчасова бронь — без підтвердження людиною.** Вона безкоштовна, спливає сама й скасовується з кошика. | Підтвердження потрібне там, де дія незворотна, тобто для купівлі. |
| **Купівля — лише кнопкою в картці.** Куплено буде рівно ті квитки, що були показані: пропозиція береться зі стану графа, а не з браузера. | Модель пропонує, людина вирішує, код виконує. |
| **Імена пасажирів ідуть повз модель**: з картки в контекст одного запиту і одразу в .NET API. | Їх немає ні в LLM-провайдера, ні в базі агента (перевіряє тест). |
| **Кожен виклик інструмента — окрема задача графа.** Після `interrupt` LangGraph виконує перервану задачу з початку. | Підтвердження покупки не повторить сусідню бронь. |
| **«Відмовлено» і «невідомо» — різні результати купівлі.** Після тайм-ауту запит не повторюється, а користувача просять перевірити «Мої квитки». | Немає ні подвійної купівлі, ні хибного «не куплено». |
| **Паралельні броні виконуються по черзі** (lock у контексті запиту), а кошик надсилає фронтенд. | Два виклики не оберуть те саме місце й не перевищать ліміт кошика. |
| **Пам'ять на сервері** через checkpointer за `thread_id`; модель бачить вікно з 40 останніх повідомлень. | Уточнення використовують попередні результати, а вартість довгого чату обмежена. |
| **Два сховища стану розмов**: Postgres для тих, хто увійшов, пам'ять процесу для анонімів. Граф той самий, різниться лише checkpointer. | Анонімні розмови не засмічують базу, а чужий `thread_id` з іншого сховища просто не знаходиться. |
| **Власника чату визначає JWT**, який агент перевіряє сам (той самий ключ, видавець і аудиторія, що в бекенду). Чужий чат повертає 404, як неіснуючий. | Без запиту до .NET на кожне повідомлення; `thread_id` уже не єдиний захист розмови. |
| **Окремий Postgres агента**, а не MySQL бекенду. | Схемою MySQL керують міграції .NET; LangGraph офіційно підтримує Postgres; там же буде pgvector для RAG. |
| **Модель не прив'язана до провайдера**: `init_chat_model("provider:model")`. | Перемикання OpenAI ↔ Gemini — одна змінна оточення. |
| **Системний промпт збирається на кожен запит** із сьогоднішньою датою (київський час). | Модель розуміє «завтра» і «в п'ятницю». |

---

## Інструменти

Інструменти згруповані для UI. **Глобальна група** (пошук / навігація / бронювання / довідка) задає колір чипа, **сам інструмент** — підгрупа (іконка і підпис у чипі). Модель групи не бачить.

| Інструмент | Група | Що робить |
|---|---|---|
| `search_trains(from_station, to_station, departure_date, check_station?)` | пошук | Поїзди між станціями на дату, з місцями і цінами. З `check_station` («які йдуть через Тернопіль?») код сам перевіряє розклад кожного поїзда й лишає тільки ті, що там зупиняються. UI-артефакт: `train_cards`. |
| `get_train_schedule(train_number, from_station, to_station, departure_date, check_station?)` | пошук | Усі зупинки поїзда. З `check_station` код додає готову відповідь, чи зупиняється поїзд на цій станції. Рейс знаходиться за номером у результатах пошуку. UI-артефакт: `train_schedule`. |
| `get_train_carriages(train_number, from_station, to_station, departure_date)` | пошук | Вагони поїзда з цінами, зручностями й вільними місцями на відрізку поїздки. Відповідь бекенду (~45 КБ) стискається приблизно до 1 КБ: вільні місця — діапазонами («1-12, 15»), плюс кількість вільних нижніх. UI-артефакт: `train_carriages`. |
| `reserve_seat(train_number, from_station, to_station, departure_date, carriage_type?, carriage_class?, berth?, carriage_number?, place?, count?, same_compartment?, cheapest?)` | бронювання | Тимчасова бронь місць (потрібен вхід). `cheapest` («найдешевше») — тип вагона обирає код, без уточнення. Модель передає лише побажання й кількість (`count`, «2 нижніх» → 2), а найдешевші місця, що відповідають усім умовам, обирає код у циклі; з `same_compartment` — лише в одному купе (відсіку), а якщо такого немає, нічого не бронює; бронює .NET. Якщо такого місця немає, іншим не підміняє. UI-артефакт: `ticket_reserved`. |
| `purchase_tickets(seats?, train_number?)` | бронювання | Купівля заброньованих квитків з кошика, усіх або названих (потрібен вхід). Зупиняє граф до рішення людини; бекенд купує однією транзакцією. UI-події: `purchase_confirmation`, `purchase_result`. |
| `navigate_to(page, section?, train_number?, from_station?, to_station?, departure_date?, carriage_type?, tickets?)` | навігація | Відкриває сторінку сайту: головну (з розділом), результати пошуку, вагони поїзда (з фільтром типу), кошик, мої квитки, профіль. Модель обирає сторінку зі списку, адресу будує код (рейс — тим самим `_find_race`); адмінку чи довільний URL відкрити неможливо. Приватні сторінки для анонімного користувача ведуть на вхід. Даних у чат не показує: «покажи» — картка в чаті, «відкрий / перейди» — сторінка. UI-артефакт: `navigate`. |

Назви станцій розпізнаються українською й англійською, зокрема скорочені («Одеса» → «Odesa-Holovna»). На одруки агент пропонує схожі назви, на неоднозначні — перепитує.

---

## API

| Метод | Шлях | Опис |
|---|---|---|
| `POST` | `/chat` | Надіслати повідомлення й отримати повну відповідь: `{thread_id, answer, steps, usage}`. |
| `POST` | `/chat/stream` | Те саме потоком Server-Sent Events (використовує веб-чат). |
| `POST` | `/chat/confirm` | Рішення з картки купівлі: `{thread_id, confirmation_id, action: confirm / cancel, passengers: [{ticket_id, name, surname}], cart}`. Відповідь — той самий потік SSE з місця зупинки. `409` — покупка вже не чекає або обробляється. |
| `GET` | `/trains/{train_race_id}/carriages?from=&to=` | Свіжий склад поїзда в тому ж форматі, що й подія `train_carriages`, без LLM. Кнопка «Оновити» на картці складу і автооновлення після броні. |
| `GET` | `/chats` | Збережені чати користувача, від останнього активного (потрібен вхід). |
| `GET` | `/chats/{id}/messages` | Повідомлення чату з кроками агента і картками (ті самі події, що в SSE). |
| `PATCH` | `/chats/{id}` | Перейменувати чат: `{title}`. |
| `DELETE` | `/chats/{id}` | Видалити чат разом зі станом розмови. |
| `GET` | `/health` | Перевірка, що сервіс живий (Docker healthcheck). |
| `GET` | `/debug/search-trains`, `/debug/search-trains/compact` | Сира і стиснута відповідь бекенду. Лише з `AGENT_DEBUG_ENDPOINTS=true`. |

Тіло запиту: `{"message": "…", "thread_id": "<uuid> | null", "cart": [{"train_race_id", "carriage", "place", "ticket"?}], "page": "/…"}`. `cart` необов'язковий: це місця з кошика сайту для перевірки ліміту й дублікатів, а `ticket` (дані броні) — для купівлі. Модель бачить лише поїзд, вагон, місце й ціну. `page` — шлях сторінки, яку бачить користувач; моделі йде не він, а опис відомої сторінки (довільний текст з адреси в промпт не потрапляє). Без `thread_id` починається нова розмова; щоб продовжити її, передайте отриманий `thread_id`. JWT користувача із заголовка `Authorization` передається до .NET API. Якщо користувач увійшов, перше повідомлення створює чат у його списку (назва — початок повідомлення), а продовжити чат може лише власник (інакше 404). Недійсний чи прострочений токен дає 401, а не анонімний чат.

**SSE-події `/chat/stream`:**

| Подія | Дані | Значення |
|---|---|---|
| `thread` | `{thread_id}` | Завжди перша: id розмови. |
| `tool_call` | `{id, tool, group, args}` | Модель вирішила викликати інструмент. |
| `tool_result` | `{id, tool, status, preview}` | Інструмент завершився (`success` / `error`). |
| `tool_step` | `{id, step: {key, title, detail, status}}` | Крок усередині інструмента (зараз `reserve_seat`): рейс → вагони → вибір місця → бронь. Ці кроки виконує код без участі моделі, тому в чаті вони показані під викликом інструмента, а не як окремі виклики. |
| `tool_steps` | `{id, steps}` | Усі кроки виклику разом; з артефакту, тож видно й у збереженому чаті. |
| `train_cards`, `train_schedule`, `train_carriages` | `{id, …}` | Дані для UI з артефакту інструмента. |
| `ticket_reserved` | `{id, ticket, …}` | Місце заброньовано; `ticket` — у форматі кошика сайту. Кілька місць за один виклик — кілька подій з `id` виду `<tool_call_id>:<номер>`. |
| `purchase_confirmation` | `{id, tickets, total}` | Граф зупинено: показати картку купівлі. |
| `purchase_result` | `{id, status, tickets, total}` | Підсумок картки: `purchased` / `cancelled` / `failed` / `unknown`. |
| `navigate` | `{id, url, label, requires_login}` | Відкрити сторінку сайту; адресу будує код. |
| `text` | `{delta}` | Наступний шматок тексту відповіді. |
| `done` | `{usage}` | Кінець: токени (вхідні, кешовані, вихідні) і кількість викликів моделі. |
| `error` | `{message}` | Збій посеред потоку. |

Swagger: `/docs`. За nginx сайту — `http://localhost:50994/agent/docs`.

---

## Конфігурація

Усі налаштування — змінні оточення з префіксом `AGENT_` (див. `config.py`). API-ключі SDK провайдерів читають самі.

| Змінна | За замовчуванням | Опис |
|---|---|---|
| `AGENT_MODEL` | `openai:gpt-5.4-mini` | `provider:model`, напр. `openai:gpt-5.4-nano`, `google_genai:gemini-3.5-flash`. |
| `AGENT_MODEL_REASONING_EFFORT` | — (як у провайдера) | `minimal` / `low` / `medium` / `high`. Передається як `reasoning_effort` (OpenAI gpt-5.x, Gemini 3+). |
| `AGENT_MODEL_TIMEOUT_SECONDS` | `60` | Тайм-аут запиту до LLM. |
| `AGENT_MODEL_MAX_RETRIES` | `2` | Повтори при збоях мережі, 429 і 5xx. |
| `AGENT_BACKEND_BASE_URL` | `http://backend:8080` | Адреса .NET API. |
| `AGENT_BACKEND_TIMEOUT_SECONDS` | `15` | Тайм-аут .NET API. |
| `AGENT_ROOT_PATH` | — | Зовнішній префікс шляху (`/agent` за nginx). |
| `AGENT_DEBUG_ENDPOINTS` | `false` | Вмикає `/debug/*`. |
| `OPENAI_API_KEY` / `GOOGLE_API_KEY` | — | Ключ обраного провайдера. |
| `AGENT_JWT_SECRET_KEY` | — | Ключ підпису JWT бекенду (compose передає `JWT_SECRET_KEY`). Без нього всі вважаються анонімами. |
| `AGENT_JWT_ISSUER` / `AGENT_JWT_AUDIENCE` | `RailwayCore` / `RailwayAPI` | Очікувані видавець і аудиторія токена. |
| `AGENT_LANGFUSE_PUBLIC_KEY` / `AGENT_LANGFUSE_SECRET_KEY` | — | Ключі проєкту Langfuse (compose передає `LANGFUSE_*`). Без них трейсинг вимкнено. |
| `AGENT_LANGFUSE_BASE_URL` / `AGENT_LANGFUSE_ENVIRONMENT` | `https://cloud.langfuse.com` / `development` | Регіон Langfuse і мітка середовища в трейсах. |
| `AGENT_DB_HOST` | — | Postgres для історії чатів (`agent-db` у compose). Без нього розмови живуть лише в пам'яті процесу. |
| `AGENT_DB_PORT` / `AGENT_DB_NAME` / `AGENT_DB_USER` / `AGENT_DB_PASSWORD` | `5432` / `railway_agent` / `agent` / — | Решта підключення до Postgres. |

### Трейси в Langfuse

Кожна відповідь — окремий трейс: виклики моделі (промпт, токени, час) та інструменти з їхніми аргументами й результатами. Трейси однієї розмови об'єднує session.

Перед відправкою дані маскуються (`tracing.py`): пошта, телефони, номери карток, токени. JWT та імена пасажирів із картки купівлі в трейси не потрапляють узагалі, як і дані карток (`artifact`), id користувача та id броні. Пропозицію купівлі (поїзд, вагон, місце, ціна) у трейсі видно: на ній граф зупиняється. Решта тексту, який користувач пише в чат, надсилається як є.

### Перевірені моделі

Перевірено вручну на однакових сценаріях діалогу (пошук, уточнення з пам'яті, відсутній поїзд, розклад, час на конкретній зупинці, дві дати):

| Модель | Виклики інструментів | Факти в тексті | Примітки |
|---|---|---|---|
| `openai:gpt-5.4-mini` | ✓ | ✓ | За замовчуванням. Швидка; 75–97% вхідних токенів кешуються. |
| `openai:gpt-5.4-nano` | ✓ | ✗ помилилась у кількості поїздів, вигадала час на зупинці | Дешевша, але ненадійна з числами. |
| `google_genai:gemini-3.5-flash` | ✓ | ✓ | Потрібен `AGENT_MODEL_REASONING_EFFORT=low` (за замовчуванням ~22 с на виклик, з low ~3 с). Безкоштовний тариф: 5 запитів на хвилину і 20 на день. |

---

## Запуск

Агент працює як частина стеку Shevchenko Railway (Docker Compose з MySQL, .NET-бекендом і фронтендом за nginx). З кореня стеку:

```bash
docker compose up -d --build agent
docker compose logs agent -f      # токени логуються на кожен виклик моделі
```

Локально (Python 3.12, [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
uv run uvicorn railway_agent.main:app --reload --port 8000
```

Задайте `AGENT_BACKEND_BASE_URL` на запущений бекенд і ключ обраного провайдера. Змінні можна покласти й у локальний `.env`.

---

## Тести

```bash
uv run pytest        # без мережі: бекенд замоканий, LLM — фейк зі сценарієм
uv run ruff check .
uv run ruff format --check .
```

Тести покривають інструменти (розпізнавання, тексти помилок, компактний JSON, UI-картки), адаптери, клієнт бекенду, граф (вікно історії, незавершені виклики інструментів), ендпоінти чату (пам'ять, порядок SSE-подій, помилки), історію чатів (власник, чужий чат — 404, аноніми не зберігаються; таблиця chats на SQLite), перевірку JWT і налаштування моделі.

Нова міграція після зміни моделей у `db/models.py` (потрібен запущений Postgres, змінні `AGENT_DB_*`):

```bash
uv run alembic revision --autogenerate -m "add something"
uv run alembic check   # схема в базі збігається з моделями
```

---

## Структура проєкту

```
src/railway_agent/
├── main.py              # FastAPI-застосунок, lifespan, логування (≈ Program.cs)
├── config.py            # налаштування зі змінних AGENT_*
├── auth.py              # id користувача з JWT бекенду
├── tracing.py           # трейси в Langfuse і маскування особистих даних
├── llm.py               # єдине місце, де створюється модель
├── agent/
│   ├── graph.py         # граф LangGraph, вікно історії, логування токенів
│   ├── tools.py         # інструменти: функції run_* + обгортки @tool, групи
│   ├── prompts.py       # системний промпт (з сьогоднішньою датою)
│   ├── pages.py         # сторінки сайту: адреси для навігації й опис поточної сторінки
│   ├── seats.py         # підбір місця за побажаннями
│   └── context.py       # AgentContext: залежності запиту, кошик
├── adapters/            # відповідь бекенду → компактний JSON для LLM + UI-картки
│   ├── search.py
│   ├── schedule.py
│   ├── carriages.py
│   └── reservation.py
├── backend_client/      # async httpx-клієнт .NET API, моделі, помилки
├── stations/            # резолвер назв станцій (+ station_names.json)
├── db/                  # Postgres: модель Chat, ChatRepository, міграції Alembic
└── api/                 # /chat, /chat/stream, /chats, /trains, /health, /debug
tests/                   # pytest; бекенд через httpx.MockTransport, LLM — фейк зі сценарієм
```

---

## Обмеження і плани

**Відомі обмеження:**

- Анонімні розмови живуть у пам'яті процесу: зникають після перезапуску, а давні не видаляються автоматично.
- `station_names.json` — ручна копія словника з бекенду.
- Агент бронює місця й купує квитки після підтвердження людиною; скасування броні й повернення квитків — на сайті.
- Кілька місць бронюються окремими запитами до бекенду, а не однією транзакцією: якщо місце займуть між запитами, буде заброньовано частину, і агент так і скаже.
- Коли провайдер обмежує запити (429), користувач бачить загальне повідомлення про помилку.

**Плани:**

- [ ] Зрозуміле повідомлення про ліміт запитів LLM.
- [ ] Evals: автоматичний набір сценаріїв діалогу на справжній моделі (порівняння моделей і змін промпту).
- [x] Інструменти навігації (пошук, вагони поїзда, кошик, мої квитки, профіль) і поточна сторінка в контексті агента.
- [x] Історія чатів у Postgres для тих, хто увійшов: список, відкриття з картками, перейменування, видалення.
- [ ] Автоочищення давніх анонімних розмов у пам'яті.
- [x] Спостережуваність (трейси в Langfuse) з маскуванням особистих даних.
- [x] Тимчасова резервація місця з чату: квиток потрапляє в кошик сайту.
- [x] Купівля квитка з підтвердженням людиною (LangGraph `interrupt`).
- [ ] Відповіді про правила і FAQ через RAG (повернення, багаж, знижки).

---

## Автор

**Daniil Shevchenko** — [@daniilshevch](https://github.com/daniilshevch)

<br>

---

<a id="english"></a>

# Shevchenko Railway — AI Agent (English)

[Українська](#shevchenko-railway--ai-agent) · **English**

An AI assistant for the **Shevchenko Railway** ticket service. It answers questions about trains in natural language (Ukrainian first), calls the real booking API through tools, and streams the answer to the web chat together with UI cards (train results, schedules).

Built with **FastAPI + LangGraph + LangChain** as a separate service next to the existing .NET backend and React frontend.

> Status: working prototype, developed step by step. This README grows with the project.

## What it can do

- **Find trains** between two stations on a date: times, duration, free seats and prices by carriage type and class.
- **Show a train's schedule**: all stops with arrival, departure, stop duration and distance; the passenger's part of the route is highlighted.
- **Show a train's carriages**: type, class, price, amenities and free places (including lower berths), with a mini seat map and a link to the site's carriage page.
- **Reserve a seat temporarily** on request: by type, class, berth or exact place. The ticket appears in the site's cart with a timer.
- **Navigate the site**: "open the carriages of 21Ш", "go to the cart": the site opens the page itself. The agent knows which page the user is on, so it understands "this train".
- **Remember the conversation**: follow-up questions ("which one is cheapest in a coupe?") are answered from earlier results without searching again.
- **Chat history**: for signed-in users, conversations are stored in Postgres and can be reopened with their cards, renamed or deleted. An anonymous chat is temporary, and a strip at the top of the panel says so.
- **Explain, not re-list**: the data is shown by the UI as cards; the model adds a short comment and answers specific questions.

## Tech stack

FastAPI with Server-Sent Events · LangGraph (`StateGraph`, `ToolNode`, checkpointer) · LangChain tools · `init_chat_model` with OpenAI (gpt-5.4-mini by default) or Google Gemini · async httpx client for the .NET API · PostgreSQL with SQLAlchemy 2.0 (async), Alembic and `AsyncPostgresSaver` · PyJWT · uv, pytest, ruff · Docker multi-stage build, Docker Compose, nginx.

## Architecture

The agent is a hand-written LangGraph `StateGraph`, a classic tool-calling loop (see the diagram in the Ukrainian part):

```
START → agent ──(tool_calls)──→ tools → agent → … ──(final answer)──→ END
```

- The **`agent` node** sends the system prompt and recent history to the model, with tool schemas bound.
- The **`tools` node** (`ToolNode`) runs every requested tool call, in parallel when there are several.
- **`RECURSION_LIMIT = 12`** caps the steps per request.
- **Two stores for conversation state**: Postgres for signed-in users, process memory for anonymous ones. The graph is the same; only the checkpointer differs.
- **The chat owner comes from the JWT**, which the agent verifies itself with the backend's key, issuer and audience. Someone else's chat returns 404, like a missing one.
- **A separate Postgres for the agent**, not the backend's MySQL: .NET migrations own that schema, LangGraph officially supports Postgres, and pgvector for RAG will live there too.

### Key design decisions

| Decision | Why |
|---|---|
| **Data for the UI never goes to the model.** Tools return `(content, artifact)`: compact JSON for the LLM and a separate payload for the cards. | Cards cost 0 tokens, and the model cannot misquote numbers that the UI renders by code. |
| **Adapters compact backend responses** (drop IDs and nulls, merge flags, keep one station name). | Smaller context, which means lower cost and fewer mistakes. |
| **Identifiers are resolved in code, not chosen by the model.** The schedule and carriage tools take the train number as the user said it ("8Ш"), and a shared function finds the race by number. The letter may be omitted ("8" → "8Ш"); if several trains match, the agent asks, and a different letter is never substituted. | A smaller model used to silently substitute another train's ID. A deterministic check beats a prompt rule. |
| **Personal data is dropped at the boundary.** The backend client models describe only the fields the agent needs; everything else disappears while parsing (covered by a test). | Other passengers' data reaches neither the LLM provider nor the UI. |
| **Expected failures become text for the model** (unknown station, no trains, backend down), with a hint what to do next. | The model explains the problem or asks the user instead of failing or inventing data. |
| **Per-request dependencies** (`AgentContext`: backend client, station resolver, user JWT) go through LangGraph `context`, not state. | The model cannot see or change the token; the agent acts with exactly the user's permissions. |
| **A temporary reservation needs no human confirmation.** It is free, expires by itself and can be cancelled from the cart. | Confirmation belongs to irreversible actions, that is, the purchase. |
| **Buying takes a button in a card**, using LangGraph `interrupt` / `Command(resume=…)`. Exactly the tickets shown are bought: the proposal comes from the graph state, not the browser. | The model proposes, a human decides, code executes. |
| **Passenger names bypass the model**: they go from the card into the context of one request and straight to the .NET API. | Neither the LLM provider nor the agent database ever sees them (covered by a test). |
| **"Refused" and "unknown" are different purchase results.** After a timeout the request is never repeated. | No double purchase and no false "not bought". |
| **Parallel reservations run one at a time** (a lock in the request context), and the frontend sends the cart. | Two calls cannot pick the same seat or exceed the cart limit. |
| **Server-side memory** via a checkpointer keyed by `thread_id`; the model sees the last 40 messages. | Follow-ups use earlier tool results, and the cost of a long chat stays bounded. |
| **Provider-agnostic model** via `init_chat_model("provider:model")`. | Switching OpenAI ↔ Gemini is one environment variable. |
| **The system prompt is built per request** with today's date (Kyiv time). | The model can resolve "tomorrow" or "on Friday". |

## Tools

| Tool | Group | What it does |
|---|---|---|
| `search_trains(from_station, to_station, departure_date, check_station?)` | search | Trains between stations on a date, with seats and prices. With `check_station` ("which ones go through Ternopil?") code checks every train's stops and keeps only those that stop there. UI artifact: `train_cards`. |
| `get_train_schedule(train_number, from_station, to_station, departure_date, check_station?)` | search | Full stop list of a train, found by train number in the search results. With `check_station` code adds a ready answer on whether the train stops there. UI artifact: `train_schedule`. |
| `get_train_carriages(train_number, from_station, to_station, departure_date)` | search | Carriages with prices, amenities and free places for the passenger's trip. The ~45 KB backend response is compacted to about 1 KB (free places as ranges). UI artifact: `train_carriages`. |
| `reserve_seat(train_number, from_station, to_station, departure_date, carriage_type?, carriage_class?, berth?, carriage_number?, place?, count?, same_compartment?, cheapest?)` | booking | Temporary reservation of seats (login required). With `cheapest` code picks the carriage type instead of asking. The model passes only the wishes and the number (`count`, "2 lower berths" → 2); code picks the cheapest seats that meet all of them in a loop; with `same_compartment` only within one compartment, otherwise nothing is reserved. .NET reserves them. A missing seat is never replaced with another. UI artifact: `ticket_reserved`. |
| `purchase_tickets(seats?, train_number?)` | booking | Buys the reserved tickets from the cart, all or the named ones (login required). Pauses the graph until the user decides; the backend buys them in one transaction. |
| `navigate_to(page, section?, train_number?, from_station?, to_station?, departure_date?, carriage_type?, tickets?)` | navigation | Opens a site page: home (with a section), search results, a train's carriages (with a type filter), the cart, my tickets, profile. The model picks a page from a fixed list and code builds the URL (the race through the same `_find_race`), so it cannot open the admin panel or an arbitrary URL. Private pages send an anonymous user to the login page. It shows no data in the chat: "show" means a chat card, "open / go to" means the page. UI artifact: `navigate`. |

The group (search / navigation / booking / info) colors the UI chip; the tool itself is the subgroup. Station names are resolved from Ukrainian or English, including short forms, with suggestions for typos.

## API

- `POST /chat` returns the full answer.
- `POST /chat/stream` streams it as Server-Sent Events: `thread`, `tool_call`, `tool_step` (a step inside a tool, run by code without the model), `tool_steps`, `tool_result`, `train_cards`, `train_schedule`, `train_carriages`, `ticket_reserved`, `purchase_confirmation`, `purchase_result`, `navigate`, `text`, `done`, `error`.
- `POST /chat/confirm` sends the decision from the purchase card (`confirm` / `cancel` with passenger names) and resumes the paused graph; the response is the same SSE stream.
- `GET /trains/{train_race_id}/carriages?from=&to=` returns a fresh train composition in the `train_carriages` format, without the LLM: the refresh button on the chat card and the auto-refresh after a reservation use it.
- `GET /chats`, `GET /chats/{id}/messages`, `PATCH /chats/{id}`, `DELETE /chats/{id}`: the signed-in user's saved chats (list, messages with cards, rename, delete).
- `GET /health` is the liveness check.

Request body: `{"message": "…", "thread_id": "<uuid> | null", "cart": [{"train_race_id", "carriage", "place", "ticket"?}], "page": "/…"}`; `cart` is optional and lists the seats in the site's cart; `page` is the path the user is on, and the model gets only a description of a known page. The user's JWT is forwarded to the .NET API. Swagger is at `/docs` (`http://localhost:50994/agent/docs` behind nginx). The Ukrainian part has the full tables.

## Configuration

Environment variables with the `AGENT_` prefix: `AGENT_MODEL` (default `openai:gpt-5.4-mini`), `AGENT_MODEL_REASONING_EFFORT`, `AGENT_MODEL_TIMEOUT_SECONDS`, `AGENT_MODEL_MAX_RETRIES`, `AGENT_BACKEND_BASE_URL`, `AGENT_BACKEND_TIMEOUT_SECONDS`, `AGENT_ROOT_PATH`, `AGENT_DEBUG_ENDPOINTS`, `AGENT_JWT_SECRET_KEY` / `AGENT_JWT_ISSUER` / `AGENT_JWT_AUDIENCE`, `AGENT_DB_HOST` / `AGENT_DB_PORT` / `AGENT_DB_NAME` / `AGENT_DB_USER` / `AGENT_DB_PASSWORD`, `AGENT_LANGFUSE_PUBLIC_KEY` / `AGENT_LANGFUSE_SECRET_KEY` / `AGENT_LANGFUSE_BASE_URL` / `AGENT_LANGFUSE_ENVIRONMENT`, plus the provider key (`OPENAI_API_KEY` or `GOOGLE_API_KEY`).

With Langfuse keys set, every answer is traced: model calls, tokens, tool arguments and results, grouped by conversation. Emails, phone numbers, card numbers and tokens are masked before export; JWTs, user ids, reservation ids and the passenger names entered in the purchase card are never included. Any other text the user types into the chat is sent as is. Without keys, tracing is off.

Models tried on the same dialog scenarios:

- **gpt-5.4-mini** (the default): correct and fast.
- **gpt-5.4-nano**: correct tool calls, but unreliable numbers in the text.
- **gemini-3.5-flash**: correct. It needs `AGENT_MODEL_REASONING_EFFORT=low` (about 3 s per call instead of about 22 s), and its free tier allows only 5 requests per minute and 20 per day.

## Running and tests

```bash
docker compose up -d --build agent                         # from the stack root
uv sync && uv run uvicorn railway_agent.main:app --reload   # local development
uv run pytest && uv run ruff check .                        # no network needed
```

## Limitations and roadmap

**Known limitations:**

- Anonymous conversations live in process memory: they are lost on restart, and old ones are not cleaned up automatically.
- The station dictionary is a manual copy of the backend one.
- The agent reserves seats and buys tickets once the user confirms; cancelling a reservation and returning tickets happen on the site.
- Several seats are reserved with separate backend requests, not one transaction: if a seat is taken in between, only part is reserved, and the agent says so.
- When the LLM provider rate-limits, the user sees a generic error message.

**Next steps:** a clear rate-limit message, evals, and RAG over the rules and FAQ.

## Author

**Daniil Shevchenko** — [@daniilshevch](https://github.com/daniilshevch)
