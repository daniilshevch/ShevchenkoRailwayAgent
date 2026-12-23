"""Модель зрідка починає відповідь з JSON: користувач і збережена розмова його не бачать."""

import json

import httpx
import pytest
from fakes import ScriptedModel
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from test_chat_endpoint import ask, stream

from railway_agent.agent.reply_text import ReplyFilter, clean_reply
from railway_agent.api.dependencies import get_backend_client, get_chat_model
from railway_agent.backend_client import BackendClient
from railway_agent.config import Settings
from railway_agent.main import create_app

LEAK = json.dumps({"message": "Найдешевше купе — {21Ш}."}, ensure_ascii=False)
TEXT = "Найдешевше купе — на 21Ш.\n\nЗабронювати?"

CASES = [
    (TEXT, TEXT),  # звичайна відповідь не змінюється
    (f"{LEAK}\n{TEXT}", TEXT),
    (f"{LEAK}{LEAK}\n{TEXT}", TEXT),
    (LEAK, "Найдешевше купе — {21Ш}."),  # крім JSON, нічого немає — беремо текст із нього
    ('{"foo": 1}', '{"foo": 1}'),  # незнайоме краще показати, ніж порожню відповідь
    ("{обірвано", "{обірвано"),
    (f'Ось: {{"message": 1}} {TEXT}', f'Ось: {{"message": 1}} {TEXT}'),
    ("", ""),
]


@pytest.mark.parametrize(("raw", "expected"), CASES)
def test_clean_reply(raw: str, expected: str) -> None:
    assert clean_reply(raw) == expected


@pytest.mark.parametrize("size", [1, 3, 7, 1000])
@pytest.mark.parametrize(("raw", "expected"), CASES)
def test_stream_gives_the_same_text_for_any_chunks(raw: str, expected: str, size: int) -> None:
    reply = ReplyFilter()
    shown = [reply.feed(raw[i : i + size]) for i in range(0, len(raw), size)]
    assert "".join([*shown, reply.finish()]) == expected


def test_plain_text_is_not_delayed() -> None:
    reply = ReplyFilter()
    assert [reply.feed(part) for part in ("Знай", "дено", " {5}")] == ["Знай", "дено", " {5}"]


def test_leaked_json_reaches_neither_user_nor_saved_history() -> None:
    model = ScriptedModel(
        messages=iter([AIMessage(content=f"{LEAK}\n{TEXT}"), AIMessage(content="Добре.")]),
        received=[],
    )
    app = create_app(Settings())
    app.dependency_overrides[get_chat_model] = lambda: model
    app.dependency_overrides[get_backend_client] = lambda: BackendClient(httpx.AsyncClient())
    with TestClient(app) as client:
        events = stream(client, {"message": "Купи найдешевший"})
        thread_id = events[0][1]["thread_id"]
        ask(client, "Так", thread_id=thread_id)

    assert "".join(data["delta"] for name, data in events if name == "text") == TEXT
    assert model.received[1][2].content == TEXT  # модель у пам'яті теж бачить чистий текст
