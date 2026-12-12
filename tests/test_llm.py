"""Створення моделі з налаштувань: без мережі, лише перевіряємо параметри об'єкта моделі."""

import pytest

from railway_agent.config import Settings
from railway_agent.llm import create_chat_model


@pytest.fixture(autouse=True)
def fake_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    # Справжні ключі не потрібні: модель лише створюється, запитів немає
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")


def test_reasoning_effort_is_passed_to_gemini() -> None:
    settings = Settings(model="google_genai:gemini-3.5-flash", model_reasoning_effort="low")

    assert create_chat_model(settings).reasoning_effort == "low"


def test_reasoning_effort_is_passed_to_openai() -> None:
    settings = Settings(model="openai:gpt-5.4-mini", model_reasoning_effort="minimal")

    assert create_chat_model(settings).reasoning_effort == "minimal"


def test_empty_reasoning_effort_keeps_provider_default(monkeypatch: pytest.MonkeyPatch) -> None:
    # так docker compose передає незадану змінну
    monkeypatch.setenv("AGENT_MODEL_REASONING_EFFORT", "")
    settings = Settings(model="google_genai:gemini-3.5-flash")

    assert settings.model_reasoning_effort is None
    assert create_chat_model(settings).reasoning_effort is None


def test_unknown_reasoning_effort_is_rejected() -> None:
    with pytest.raises(ValueError):
        Settings(model_reasoning_effort="turbo")
