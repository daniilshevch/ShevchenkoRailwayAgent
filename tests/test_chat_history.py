"""Історія чатів: власник, список, відкриття, перейменування, видалення, аноніми.

Таблиця chats — у файлі SQLite (той самий репозиторій SQLAlchemy, інша база);
стан розмов — InMemorySaver, як у тестах графа. Postgres перевіряється окремо, наживо.
"""

from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest
from fakes import ScriptedModel
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from sqlalchemy import create_engine
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from test_auth import KEY, make_token

from railway_agent.api.chats import history_messages
from railway_agent.api.dependencies import get_chat_model, get_chat_repository
from railway_agent.config import Settings
from railway_agent.db import Base, ChatRepository, make_title
from railway_agent.main import create_app

ALICE = {"Authorization": f"Bearer {make_token(1)}"}
BOB = {"Authorization": f"Bearer {make_token(2)}"}


@pytest.fixture
def repository(tmp_path: Path) -> ChatRepository:
    url = f"sqlite:///{tmp_path / 'chats.db'}"
    Base.metadata.create_all(create_engine(url))
    engine = create_async_engine(url.replace("sqlite", "sqlite+aiosqlite", 1))
    return ChatRepository(async_sessionmaker(engine, expire_on_commit=False))


@pytest.fixture
def model() -> ScriptedModel:
    answers = [AIMessage(content=f"Відповідь {number}.") for number in range(1, 10)]
    return ScriptedModel(messages=iter(answers), received=[])


@pytest.fixture
def client(repository: ChatRepository, model: ScriptedModel) -> Iterator[TestClient]:
    app = create_app(Settings(jwt_secret_key=KEY))
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_chat_repository] = lambda: repository
    with TestClient(app) as test_client:
        yield test_client


def say(client: TestClient, message: str, headers: dict, thread_id: str | None = None):
    return client.post("/chat", json={"message": message, "thread_id": thread_id}, headers=headers)


def test_first_message_creates_chat_with_title(client: TestClient) -> None:
    thread_id = say(client, "Поїзди Львів - Одеса на завтра", ALICE).json()["thread_id"]

    chats = client.get("/chats", headers=ALICE).json()
    assert [(chat["id"], chat["title"]) for chat in chats] == [
        (thread_id, "Поїзди Львів - Одеса на завтра")
    ]


def test_owner_continues_chat_and_sees_messages(client: TestClient, model) -> None:
    thread_id = say(client, "Привіт", ALICE).json()["thread_id"]
    assert say(client, "Ще питання", ALICE, thread_id).status_code == 200
    # модель бачила попередню репліку: розмова та сама
    assert "Привіт" in [m.content for m in model.received[-1]]

    messages = client.get(f"/chats/{thread_id}/messages", headers=ALICE).json()
    assert [(m["role"], m["content"]) for m in messages] == [
        ("user", "Привіт"),
        ("assistant", "Відповідь 1."),
        ("user", "Ще питання"),
        ("assistant", "Відповідь 2."),
    ]


def test_new_message_moves_chat_to_top(client: TestClient) -> None:
    first = say(client, "Перший", ALICE).json()["thread_id"]
    second = say(client, "Другий", ALICE).json()["thread_id"]
    say(client, "Знову перший", ALICE, first)

    assert [chat["id"] for chat in client.get("/chats", headers=ALICE).json()] == [first, second]


def test_foreign_chat_looks_missing(client: TestClient) -> None:
    thread_id = say(client, "Мій чат", ALICE).json()["thread_id"]

    assert say(client, "Підглянути", BOB, thread_id).status_code == 404
    assert client.get(f"/chats/{thread_id}/messages", headers=BOB).status_code == 404
    patch = client.patch(f"/chats/{thread_id}", json={"title": "Чуже"}, headers=BOB)
    assert patch.status_code == 404
    assert client.delete(f"/chats/{thread_id}", headers=BOB).status_code == 404
    assert client.get("/chats", headers=BOB).json() == []
    assert client.get("/chats", headers=ALICE).json()[0]["title"] == "Мій чат"


def test_foreign_chat_is_rejected_before_stream_starts(client: TestClient) -> None:
    thread_id = say(client, "Мій чат", ALICE).json()["thread_id"]
    response = client.post(
        "/chat/stream", json={"message": "Підглянути", "thread_id": thread_id}, headers=BOB
    )
    assert response.status_code == 404


def test_rename_and_delete(client: TestClient) -> None:
    thread_id = say(client, "Чат", ALICE).json()["thread_id"]

    renamed = client.patch(
        f"/chats/{thread_id}", json={"title": "  Поїздка   до моря "}, headers=ALICE
    )
    assert renamed.json()["title"] == "Поїздка до моря"

    assert client.delete(f"/chats/{thread_id}", headers=ALICE).status_code == 204
    assert client.get("/chats", headers=ALICE).json() == []
    # стан розмови теж видалено: продовжити її не можна
    assert say(client, "Ще", ALICE, thread_id).status_code == 404


def test_anonymous_chat_is_not_saved(client: TestClient, repository) -> None:
    body = say(client, "Я без акаунта", {}).json()

    assert say(client, "Друге питання", {}, body["thread_id"]).status_code == 200
    assert client.get("/chats").status_code == 401
    assert client.get("/chats", headers=ALICE).json() == []


def test_anonymous_thread_is_not_visible_after_login(client: TestClient) -> None:
    """Розмова аноніма — в іншому сховищі: увійшовши, її не продовжиш і не відкриєш."""
    thread_id = say(client, "Анонімне", {}).json()["thread_id"]
    assert say(client, "Тепер з акаунтом", ALICE, thread_id).status_code == 404


def test_invalid_token_is_401_not_anonymous(client: TestClient) -> None:
    expired = {"Authorization": f"Bearer {make_token(1, expires_in=timedelta(hours=-1))}"}
    assert say(client, "Привіт", expired).status_code == 401
    assert say(client, "Привіт", {"Authorization": "Bearer garbage"}).status_code == 401


def test_without_database_users_chat_without_history(model: ScriptedModel) -> None:
    app = create_app(Settings(jwt_secret_key=KEY))
    app.dependency_overrides[get_chat_model] = lambda: model
    with TestClient(app) as client:
        assert say(client, "Привіт", ALICE).status_code == 200
        assert client.get("/chats", headers=ALICE).status_code == 503


def test_history_rebuilds_steps_and_cards() -> None:
    search = {"name": "search_trains", "args": {"from_station": "Львів"}, "id": "call_1"}
    stopped = {"name": "get_train_schedule", "args": {"train_number": "8Ш"}, "id": "call_2"}
    messages = [
        HumanMessage("Поїзди?"),
        AIMessage(content="", tool_calls=[search]),
        ToolMessage(
            content="{...}",
            tool_call_id="call_1",
            name="search_trains",
            artifact={"type": "train_cards", "trains": [{"number": "8Ш"}]},
        ),
        AIMessage(content="Є 8Ш."),
        HumanMessage("А розклад?"),
        AIMessage(content="", tool_calls=[stopped]),  # відповідь перервали
    ]

    first, answer, second, interrupted = history_messages(messages)

    assert (first.role, second.role) == ("user", "user")
    assert answer.content == "Є 8Ш."
    assert [(s.tool, s.group, s.status) for s in answer.steps] == [
        ("search_trains", "search", "success")
    ]
    assert [(e.event, e.data) for e in answer.events] == [
        ("train_cards", {"id": "call_1", "trains": [{"number": "8Ш"}]})
    ]
    assert [s.status for s in interrupted.steps] == ["stopped"]


@pytest.mark.parametrize(
    ("message", "title"),
    [
        ("  Поїзди\nЛьвів  -  Одеса ", "Поїзди Львів - Одеса"),
        ("слово " * 20, "слово слово слово слово слово слово слово слово слово слово…"),
        ("   ", "Новий чат"),
    ],
)
def test_make_title(message: str, title: str) -> None:
    assert make_title(message) == title


def test_waiting_purchase_card_survives_reload(repository: ChatRepository) -> None:
    from test_purchase_tool import BUY, DONE, cart, ticket

    app = create_app(Settings(jwt_secret_key=KEY))
    model = ScriptedModel(messages=iter([BUY, DONE]), received=[])
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_chat_repository] = lambda: repository
    with TestClient(app) as client:
        body = {"message": "Купи квитки", "cart": cart(ticket(1, 5))}
        first = client.post("/chat", json=body, headers=ALICE).json()
        assert first["confirmation"]["id"] == "buy_1"
        url = f"/chats/{first['thread_id']}/messages"
        answer = client.get(url, headers=ALICE).json()[-1]
        assert answer["steps"][0]["status"] == "waiting"
        assert [e["event"] for e in answer["events"]] == ["purchase_confirmation"]

        decision = {"thread_id": first["thread_id"], "confirmation_id": "buy_1", "action": "cancel"}
        assert client.post("/chat/confirm", json=decision, headers=BOB).status_code == 404
        assert client.post("/chat/confirm", json=decision, headers=ALICE).status_code == 200
        answer = client.get(url, headers=ALICE).json()[-1]
        assert [(e["event"], e["data"]["status"]) for e in answer["events"]] == [
            ("purchase_result", "cancelled")
        ]
