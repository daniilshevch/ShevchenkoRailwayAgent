"""Контекст одного запиту до агента: те, що інструментам потрібно, але що НЕ вирішує модель.

Передається в граф через graph.ainvoke(..., context=AgentContext(...)), а інструменти
отримують його через runtime.context. Модель цих значень не бачить і не може підмінити:
наприклад, JWT береться із заголовка запиту користувача, а не з аргументів інструмента.
"""

from dataclasses import dataclass

from railway_agent.backend_client import BackendClient
from railway_agent.stations import StationResolver


@dataclass(frozen=True)
class AgentContext:
    backend: BackendClient
    stations: StationResolver
    # JWT поточного користувача (None — анонімний). Пересилається в .NET API як є.
    token: str | None = None
