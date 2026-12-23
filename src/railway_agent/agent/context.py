"""Контекст одного запиту до агента: те, що інструментам потрібно, але що НЕ вирішує модель.

Передається в граф через graph.ainvoke(..., context=AgentContext(...)), а інструменти
отримують його через runtime.context. Модель цих значень не бачить і не може підмінити:
наприклад, JWT береться із заголовка запиту користувача, а не з аргументів інструмента.
"""

import asyncio
from dataclasses import dataclass, field

from railway_agent.adapters.reservation import CartTicket
from railway_agent.agent.purchase import PurchaseDecision
from railway_agent.backend_client import BackendClient
from railway_agent.stations import StationResolver


@dataclass(frozen=True)
class CartSeat:
    """Місце, яке вже лежить у кошику користувача."""

    train_race_id: str
    carriage: int
    place: int
    # Дані броні, потрібні для купівлі; None — місце лише обрано на сайті, ще не заброньовано
    ticket: CartTicket | None = None


@dataclass
class Cart:
    """Кошик на час одного запиту. Справжній кошик живе в браузері: фронтенд надсилає його стан.

    Модель може попросити кілька броней одразу, і ToolNode виконає їх паралельно. lock ставить
    їх у чергу, а щойно заброньоване місце додається в seats: інакше два виклики обрали б
    те саме місце або разом перевищили ліміт.
    """

    seats: list[CartSeat] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(frozen=True)
class AgentContext:
    backend: BackendClient
    stations: StationResolver
    # JWT поточного користувача (None — анонімний). Пересилається в .NET API як є.
    token: str | None = None
    cart: Cart = field(default_factory=Cart)
    # Що користувач бачить зараз — опис з agent/pages.describe_page (не сирий шлях з браузера)
    page: str | None = None
    # Рішення щодо покупки (лише в запиті з картки підтвердження). Імена пасажирів є тільки тут:
    # контекст, на відміну від стану графа, не зберігається
    decision: PurchaseDecision | None = None
