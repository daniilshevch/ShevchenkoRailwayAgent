"""Кроки всередині одного інструмента: що код зробив сам, без участі моделі.

Модель викликає reserve_seat один раз, а далі код шукає рейс, дивиться вагони, обирає місце
й бронює. Ці кроки користувач бачить під чипом інструмента:
- під час роботи — подією `tool_step` на кожну зміну (через stream_writer LangGraph);
- у збереженому чаті — подією `tool_steps` з artifact'а інструмента, де лежить підсумок.

У тексті для моделі кроків немає: результат вона й так отримує.
"""

from collections.abc import Callable
from typing import Any, Literal

STEP_EVENT = "tool_step"  # один крок змінився (лише наживо)
STEPS_EVENT = "tool_steps"  # усі кроки виклику разом (у artifact'і)

StepStatus = Literal["running", "done", "failed"]
Step = dict[str, str]  # key, title, detail, status


class StepLog:
    """Журнал кроків одного виклику. emit — куди повідомляти про зміни; без нього лише збирає."""

    def __init__(self, emit: Callable[[Step], None] | None = None) -> None:
        self._emit = emit
        self._steps: dict[str, Step] = {}

    def start(self, key: str, title: str, detail: str = "") -> None:
        self._set({"key": key, "title": title, "detail": detail, "status": "running"})

    def update(self, key: str, detail: str, status: StepStatus = "running") -> None:
        self._set({**self._steps[key], "detail": detail, "status": status})

    def done(self, key: str, detail: str) -> None:
        self.update(key, detail, "done")

    def fail(self, detail: str) -> None:
        """Інструмент зупинився на кроці, який зараз виконується."""
        for key, step in list(self._steps.items()):
            if step["status"] == "running":
                self.update(key, detail, "failed")

    def _set(self, step: Step) -> None:
        self._steps[step["key"]] = step
        if self._emit is not None:
            self._emit(step)

    def artifact(self) -> dict[str, Any] | None:
        if not self._steps:
            return None
        return {"type": STEPS_EVENT, "steps": list(self._steps.values())}
