"""Трейси Langfuse: що надсилається, що маскується. Замість мережі — збирання в пам'ять."""

import json
from collections.abc import Iterator
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_purchase_tool import ALICE, BUY, DONE, PurchaseBackend, start, ticket  # noqa: F401

from railway_agent.config import Settings
from railway_agent.tracing import Tracing, mask_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("пиши на ivan.test+1@example.com.ua", "пиши на [пошта]"),
        ("мій номер +380 67 123 45 67", "мій номер [телефон]"),
        ("+38 (067) 123-45-67, +380671234567", "[телефон], [телефон]"),
        ("дзвони 067-123-45-67.", "дзвони [телефон]."),
        ("тел (067) 1234567", "тел [телефон]"),
        ("картка 4111 1111 1111 1111", "картка [картка]"),
        ("Bearer eyJhbGci.eyJzdWIi.c2ln-_x", "Bearer [токен]"),
    ],
)
def test_personal_data_is_masked(text: str, expected: str) -> None:
    assert mask_text(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "поїзд 8Ш, вагон 3, місця 5 6 7 8, 1200 грн",
        "рейс 21SH_2026_12_12, 2026-12-12T20:33:00+02:00",
        "вільні місця: 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18",
        "2026-12-12 20:33 - 04:54, 0 грн, 100 200 300",
        "b1946ac9-2492-4234-8234-123412341234",
    ],
)
def test_train_data_is_not_masked(text: str) -> None:
    """Зайве маскування зіпсувало б саме те, заради чого трейси потрібні."""
    assert mask_text(text) == text


class Traces:
    def __init__(self, tracing: Tracing, exporter: InMemorySpanExporter) -> None:
        self.tracing, self._exporter = tracing, exporter

    def spans(self) -> list:
        self.tracing.flush()
        return list(self._exporter.get_finished_spans())

    def text(self) -> str:
        """Усе, що пішло б у Langfuse, з розкодованою кирилицею."""
        values = []
        for span in self.spans():
            for value in (span.attributes or {}).values():
                try:
                    value = json.dumps(json.loads(value), ensure_ascii=False)
                except (TypeError, ValueError):
                    pass
                values.append(str(value))
        return "\n".join(values)


@pytest.fixture
def traces() -> Iterator[Traces]:
    exporter = InMemorySpanExporter()
    # Клієнт Langfuse один на ключ, тож кожному тесту — свій ключ
    settings = Settings(langfuse_public_key=f"pk-{uuid4()}", langfuse_secret_key="sk-test")
    tracing = Tracing(settings, span_exporter=exporter)
    yield Traces(tracing, exporter)
    tracing.shutdown()


def test_purchase_trace_has_steps_but_no_personal_data(start, traces) -> None:  # noqa: F811
    chat = start(PurchaseBackend(), BUY, DONE)
    chat.client.app.state.tracing = traces.tracing
    chat.say("Купи, моя пошта ivan@example.com", ticket(987654, 5))
    chat.decide("confirm", ticket(987654, 5))

    spans = traces.spans()
    names = {span.name for span in spans}
    assert {"chat", "confirm-purchase", "purchase_tickets"} <= names
    # обидва запуски — одна розмова
    assert {span.attributes.get("session.id") for span in spans} == {chat.thread_id}

    sent = traces.text()
    assert "Купи, моя пошта [пошта]" in sent
    assert "purchased" in sent
    assert "'train_number': '8Ш'" in sent  # що саме запропонували купити — видно
    token = ALICE["Authorization"].removeprefix("Bearer ")
    secrets = ("ivan@example.com", "Тестина", "Вигадана", "guid-secret", "987654", "artifact")
    for secret in (*secrets, token):
        assert secret not in sent


def test_model_error_is_traced(start, traces) -> None:  # noqa: F811
    chat = start(PurchaseBackend())  # відповідей у моделі немає — виклик упаде
    chat.client.app.state.tracing = traces.tracing
    assert dict(chat.say("Привіт"))["error"]
    levels = {span.attributes.get("langfuse.observation.level") for span in traces.spans()}
    assert "ERROR" in levels


def test_without_keys_nothing_is_traced(start) -> None:  # noqa: F811
    assert Tracing(Settings()).run_config("chat", uuid4(), signed_in=False) == {}
    assert (
        Tracing(Settings(langfuse_public_key="pk", langfuse_secret_key="")).run_config(
            "chat", uuid4(), signed_in=False
        )
        == {}
    )
    chat = start(PurchaseBackend(), AIMessage(content="Вітаю"))
    assert dict(chat.say("Привіт"))["done"]
