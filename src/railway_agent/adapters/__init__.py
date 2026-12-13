"""Адаптери: перетворюють відповіді .NET API на компактний вигляд для LLM і картки для UI."""

from railway_agent.adapters.carriages import (
    CarriagesCard,
    CompactCarriages,
    carriages_card,
    compact_carriages,
)
from railway_agent.adapters.schedule import (
    CompactSchedule,
    ScheduleCard,
    compact_schedule,
    schedule_card,
)
from railway_agent.adapters.search import (
    CompactSearchResult,
    CompactTrain,
    TrainCard,
    compact_search,
    train_cards,
)

__all__ = [
    "CarriagesCard",
    "CompactCarriages",
    "CompactSchedule",
    "CompactSearchResult",
    "CompactTrain",
    "ScheduleCard",
    "TrainCard",
    "carriages_card",
    "compact_carriages",
    "compact_schedule",
    "compact_search",
    "schedule_card",
    "train_cards",
]
